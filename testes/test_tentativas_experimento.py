"""Retentativas por etapa e diario do executor sem chamadas externas ou esperas reais."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import numpy as np

from iguia_ai.experimentos.comparar_recuperacao import gerar_comparacao
from iguia_ai.experimentos.estado_experimento import carregar_registros
from iguia_ai.experimentos.retentativas import PoliticaRetentativas
from iguia_ai.geracao.cliente import ErroGeracaoLlm, RespostaLlm
from testes.test_arquiteturas_rag import ClienteLlmFalso


class TestesTentativasExperimento(unittest.TestCase):
    def preparar_fluxo(self):
        from testes.test_experimento_recuperacao import TestesExperimentoRecuperacao

        base = TestesExperimentoRecuperacao("test_a1_nao_chama_llm_e_preserva_texto_ids_paginas_e_ordem")
        base.setUp()
        return base

    def preparar_comando(self):
        from testes.test_experimento_recuperacao import TestesComandoExperimento

        base = TestesComandoExperimento("test_cli_a1_executa_busca_sem_preparar_gemini")
        self.addCleanup(base.doCleanups)
        base.setUp()
        return base

    def test_429_repete_mesma_entrada_e_contabiliza_todas_chamadas_sem_fabricar_acerto(self):
        base = self.preparar_fluxo()
        cliente = ClienteLlmFalso([
            ErroGeracaoLlm("HTTP 429 controlado.", modelo="falso", codigo_http=429,
                           tokens_entrada=2, tokens_saida=0, tokens_pensamento=0, tokens_total=2),
            ErroGeracaoLlm("HTTP 429 controlado.", modelo="falso", codigo_http=429,
                           tokens_entrada=3, tokens_saida=0, tokens_pensamento=0, tokens_total=3),
            RespostaLlm("Hipotese concluida.", "falso", tokens_entrada=10,
                        tokens_saida=5, tokens_pensamento=0, tokens_total=15),
        ])
        eventos = []
        with patch("iguia_ai.experimentos.retentativas.sleep") as dormir, redirect_stdout(io.StringIO()):
            registro = base.executar("A2", cliente=cliente, politica_retentativas=PoliticaRetentativas(),
                                     registrar_tentativa=eventos.append)
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(registro["errors"], [])
        self.assertEqual(registro["llm_calls"], 3)
        self.assertEqual(registro["total_tokens"], 20)
        self.assertEqual([chamada["status"] for chamada in registro["chamadas_llm"]], ["erro", "erro", "sucesso"])
        self.assertEqual(registro["retentativas"]["quantidade_repeticoes"], 2)
        self.assertEqual([chamada.args[0] for chamada in dormir.call_args_list], [30.0, 60.0])
        base.modelo.modelo.encode.assert_called_once()
        self.assertEqual(registro["retrieval_calls"], 1)
        self.assertEqual(registro["texto_efetivo_busca"], "Hipotese concluida.")
        self.assertEqual(registro["retrieved_context_ids"], ["chunk_2", "chunk_3", "chunk_1", "chunk_0", "chunk_4"])
        self.assertEqual(len(eventos), 5)  # Tres geracoes, um embedding e uma busca.

    def test_busca_transitoria_nao_refaz_hipotese_nem_embedding(self):
        base = self.preparar_fluxo()
        from iguia_ai.recuperacao.recuperador import buscar_por_vetor

        eventos = []
        cliente = base.cliente()
        resultado = buscar_por_vetor(base.indice, np.array([0.6, 0.8], dtype=np.float32), 5)
        with (
            patch("iguia_ai.experimentos.fluxo_recuperacao.buscar_por_vetor", side_effect=[ConnectionError("Rede indisponivel."), resultado]) as buscar,
            patch("iguia_ai.experimentos.retentativas.sleep"), redirect_stdout(io.StringIO()),
        ):
            registro = base.executar("A2", cliente=cliente, politica_retentativas=PoliticaRetentativas(),
                                     registrar_tentativa=eventos.append)
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(len(cliente.chamadas), 1)
        base.modelo.modelo.encode.assert_called_once()
        self.assertEqual(buscar.call_count, 2)
        self.assertEqual(registro["retrieval_calls"], 2)
        self.assertFalse(registro["hipotese_reutilizada"])
        self.assertEqual([evento["etapa"] for evento in eventos], ["geracao_hyde", "embeddings", "busca_vetorial", "busca_vetorial"])

    def test_tempos_incluem_espera_real_da_politica_sem_esconder_falha(self):
        base = self.preparar_fluxo()
        cliente = ClienteLlmFalso([
            ErroGeracaoLlm("HTTP 429 controlado.", modelo="falso", codigo_http=429),
            RespostaLlm("Hipotese concluida.", "falso"),
        ])
        tempo = [0.0]

        def esperar(segundos):
            tempo[0] += segundos

        with (
            patch("iguia_ai.experimentos.retentativas.sleep", side_effect=esperar),
            patch("iguia_ai.experimentos.retentativas.perf_counter", side_effect=lambda: tempo[0]),
            patch("iguia_ai.experimentos.fluxo_recuperacao.perf_counter", side_effect=lambda: tempo[0]),
            redirect_stdout(io.StringIO()),
        ):
            registro = base.executar("A2", cliente=cliente, politica_retentativas=PoliticaRetentativas())
        self.assertEqual(registro["latencias"]["hyde_ms"], 30000.0)
        self.assertEqual(registro["latencias"]["total_ms"], 30000.0)
        self.assertEqual(registro["retentativas"]["espera_total_ms"], 30000.0)
        self.assertEqual(registro["llm_calls"], 2)

    def test_timeout_embedding_repete_etapa_sem_nova_geracao(self):
        base = self.preparar_fluxo()
        base.modelo.modelo.encode.side_effect = [TimeoutError("Timeout controlado."), np.array([[0.6, 0.8]], dtype=np.float32)]
        with patch("iguia_ai.experimentos.retentativas.sleep"), redirect_stdout(io.StringIO()):
            registro = base.executar("A2", cliente=base.cliente(), politica_retentativas=PoliticaRetentativas())
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(base.modelo.modelo.encode.call_count, 2)
        self.assertEqual(registro["retentativas"]["quantidade_repeticoes"], 1)

    def test_erro_permanente_nao_e_repetido_nem_tratado_como_sucesso(self):
        base = self.preparar_fluxo()
        cliente = ClienteLlmFalso([ErroGeracaoLlm("HTTP 403 controlado.", modelo="falso", codigo_http=403)])
        with patch("iguia_ai.experimentos.retentativas.sleep") as dormir:
            registro = base.executar("A2", cliente=cliente, politica_retentativas=PoliticaRetentativas())
        dormir.assert_not_called()
        self.assertEqual(registro["status"], "erro")
        self.assertIsNone(registro["metricas"])
        self.assertEqual(registro["llm_calls"], 1)
        base.modelo.modelo.encode.assert_not_called()

    def test_cli_a2_cria_diario_e_compara_com_a1_preservada(self):
        base = self.preparar_comando()
        base.executar(extras=("--saida", str(base.saida)))
        a1_original = base.saida.read_bytes()
        base.modelo.modelo.encode.reset_mock()
        saida_a2 = base.raiz / "A2.jsonl"
        cliente = ClienteLlmFalso([
            ErroGeracaoLlm("HTTP 429 controlado.", modelo="falso", codigo_http=429),
            RespostaLlm("Hipotese um.", "falso"), RespostaLlm("Hipotese dois.", "falso"),
        ])
        cliente.encerrar = Mock()
        with patch("iguia_ai.experimentos.retentativas.sleep") as dormir:
            console, _, _, _, _, _ = base.executar("A2", ("--saida", str(saida_a2)), cliente={"return_value": cliente})
        registros = carregar_registros(saida_a2)
        self.assertEqual(len(registros), 2)
        self.assertTrue(all(registro["status"] == "sucesso" for registro in registros.values()))
        self.assertEqual(registros["caso_0"]["llm_calls"], 2)
        self.assertIsNone(registros["caso_0"]["total_tokens"])  # Uso da falha nao informado.
        self.assertEqual(base.saida.read_bytes(), a1_original)
        dormir.assert_called_once_with(30.0)
        diario = saida_a2.with_suffix(".tentativas.jsonl")
        eventos = [json.loads(linha) for linha in diario.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(eventos), 7)
        self.assertEqual(eventos[0]["status"], "erro")
        self.assertEqual(eventos[0]["codigo_http"], 429)
        self.assertEqual(eventos[1]["case_id"], eventos[0]["case_id"])
        self.assertIn("arquivo_tentativas", console)
        comparacao = gerar_comparacao(base.saida, saida_a2, base.raiz / "comparacao")
        self.assertEqual(comparacao["resumo"]["comparacao_principal"]["quantidade_pares_sucesso"], 2)
        self.assertEqual(comparacao["resumo"]["resultados_individuais"]["A2"]["consumo_todos_registros"]["llm_calls"], 3)

    def test_diario_existente_bloqueia_antes_de_preparar_servicos(self):
        base = self.preparar_comando()
        diario = base.saida.with_suffix(".tentativas.jsonl")
        diario.write_text("Historico preservado.\n", encoding="utf-8")
        _, _, indice, modelo, cliente, _ = base.executar("A2", ("--saida", str(base.saida)), codigo_esperado=2)
        indice.assert_not_called()
        modelo.assert_not_called()
        cliente.assert_not_called()
        self.assertFalse(base.saida.exists())
        self.assertEqual(diario.read_text(encoding="utf-8"), "Historico preservado.\n")


if __name__ == "__main__":
    unittest.main()
