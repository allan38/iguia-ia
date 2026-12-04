"""Integracao do reranking com recuperacao e HyDE usando somente dubles locais."""

import json
import unittest
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from iguia_ai.configuracao.groq import ConfiguracaoGroq
from iguia_ai.configuracao.reranking import ConfiguracaoReranking
from iguia_ai.experimentos import executar_recuperacao as comando
from iguia_ai.experimentos.fluxo_recuperacao import executar_caso
from iguia_ai.geracao.cliente import RespostaLlm
from iguia_ai.geracao.consulta_hyde import construir_consulta_hyde
from iguia_ai.recuperacao.indice import IndiceVetorial
from iguia_ai.recuperacao.recuperador import buscar_por_vetor
from testes.test_arquiteturas_rag import ClienteLlmFalso
from testes.test_recuperacao import criar_chunk, metadados_modelo


class RerankerSimulado:
    """Promove o final da lista para tornar observavel a troca do ranking."""
    def __init__(self, configuracao=None, **opcoes):
        self.configuracao = configuracao or ConfiguracaoReranking()
        self.chamadas = []
        self.carregar_modelo = Mock()

    def metadados_publicos(self):
        return {"tempo_carregamento_ms": 13.0, "modelo_simulado": True}

    def reordenar(self, consulta, candidatos):
        self.chamadas.append((consulta, tuple(candidatos)))
        quantidade = len(candidatos)
        auditoria = []
        for posicao, item in enumerate(candidatos, 1):
            nova_posicao = quantidade - posicao + 1
            auditoria.append({**asdict(item.chunk), "rank_vetorial": posicao,
                              "similaridade": item.similaridade, "score_reranker": float(posicao),
                              "rank_reranking": nova_posicao, "selecionado": nova_posicao <= 5})
        return SimpleNamespace(
            candidatos=tuple(sorted(auditoria, key=lambda item: item["rank_reranking"])),
            selecionados=tuple(reversed(candidatos))[:5], tokens_pares=(),
        )


class TestesIntegracaoReranking(unittest.TestCase):
    def setUp(self):
        bloqueio = patch("socket.socket.connect", side_effect=AssertionError("Rede proibida nos testes."))
        bloqueio.start()
        self.addCleanup(bloqueio.stop)

    def preparar_fluxo(self, arquitetura="A1", composicao="completa", versao="1", quantidade=20):
        from testes.test_experimento_recuperacao import TestesExperimentoRecuperacao
        base = TestesExperimentoRecuperacao("test_a1_nao_chama_llm_e_preserva_texto_ids_paginas_e_ordem")
        base.setUp()
        base.chunks = tuple(criar_chunk(f"chunk_{numero}") for numero in range(50))
        base.indice = IndiceVetorial(base.chunks, np.tile(np.array([[.6, .8]], dtype=np.float32), (50, 1)),
                                    metadados_modelo(base.modelo))
        base.proveniencia["composicao_consulta"] = composicao
        if arquitetura == "A2":
            base.proveniencia["configuracao_hyde"].update(composicao_consulta_hyde=composicao, versao_prompt_hyde=versao)
        else:
            base.proveniencia["configuracao_hyde"] = None
        configuracao = ConfiguracaoReranking(quantidade_candidatos=quantidade)
        base.proveniencia["configuracao_reranking"] = configuracao.publica()
        return base, RerankerSimulado(configuracao)

    def preparar_comando(self):
        from testes.test_experimento_recuperacao import TestesComandoExperimento
        base = TestesComandoExperimento("test_cli_a1_executa_busca_sem_preparar_gemini")
        self.addCleanup(base.doCleanups)
        base.setUp()
        base.configuracao_gemini = ConfiguracaoGroq("chave-ficticia", "openai/gpt-oss-120b", esforco_raciocinio="low")
        return base

    def cliente(self, *textos):
        cliente = ClienteLlmFalso([RespostaLlm(texto, "falso") for texto in textos])
        cliente.encerrar = Mock()
        return cliente

    def test_cinco_variantes_recuperam20_mas_reranqueiam_consulta_original(self):
        for arquitetura, composicao, versao, identidade in (
            ("A1", "completa", "1", "A1-R"), ("A1", "normativa", "1", "A1.2-R"),
            ("A2", "completa", "1", "A2.1-R"), ("A2", "normativa", "1", "A2.2-R"),
            ("A2", "normativa", "2", "A2.3-R"),
        ):
            with self.subTest(identidade=identidade):
                base, reranker = self.preparar_fluxo(arquitetura, composicao, versao)
                cliente = self.cliente("Hipotese exclusiva para o embedding.") if arquitetura == "A2" else Mock()
                with patch("iguia_ai.experimentos.fluxo_recuperacao.buscar_por_vetor", wraps=buscar_por_vetor) as buscar:
                    registro = base.executar(arquitetura, cliente=cliente, reranker=reranker)
                self.assertEqual(registro["status"], "sucesso")
                self.assertEqual(registro["configuracao_experimental"], identidade)
                self.assertEqual(buscar.call_args.args[2], 20)
                self.assertEqual(buscar.call_count, 1)
                consulta, candidatos = reranker.chamadas[0]
                self.assertEqual(consulta, construir_consulta_hyde(base.caso.solicitacao, composicao))
                self.assertEqual(len(candidatos), 20)
                self.assertNotIn("Hipotese exclusiva", consulta)
                self.assertEqual(len(registro["reranking"]["candidatos"]), 20)
                self.assertEqual(registro["retrieved_context_ids"], [f"chunk_{numero}" for numero in (19,18,17,16,15)])
                self.assertEqual(registro["retrieved_context_ids_antes_reranking"], [f"chunk_{numero}" for numero in range(5)])
                self.assertEqual(registro["metricas"]["recall_5"], 0)
                self.assertEqual(registro["metricas_antes_reranking"]["recall_5"], 1)
                self.assertEqual(registro["resultados"][0]["fragmentos"], asdict(base.chunks[19])["fragmentos"])
                self.assertGreaterEqual(registro["latencias"]["reranking_ms"], 0)
                self.assertEqual(registro["preparacao_reranker"]["tempo_carregamento_ms"], 13)
                if arquitetura == "A1":
                    cliente.gerar.assert_not_called()
                    self.assertEqual(registro["llm_calls"], 0)
                else:
                    self.assertEqual(registro["llm_calls"], 1)
                    self.assertEqual(base.modelo.modelo.encode.call_args.args[0], ["Hipotese exclusiva para o embedding."])
                    self.assertEqual(registro["variante_hyde"], identidade.removesuffix("-R"))

    def test_quantidade_de_candidatos_e_configuravel_sem_mudar_top5(self):
        for quantidade in (10, 30, 50):
            with self.subTest(quantidade=quantidade):
                base, reranker = self.preparar_fluxo(quantidade=quantidade)
                registro = base.executar(reranker=reranker)
                self.assertEqual(registro["status"], "sucesso")
                self.assertEqual(len(reranker.chamadas[0][1]), quantidade)
                self.assertEqual(len(registro["resultados"]), 5)

    def test_desabilitado_preserva_top5_e_nao_utiliza_reranker(self):
        base, reranker = self.preparar_fluxo()
        base.proveniencia.pop("configuracao_reranking")
        reranker.reordenar = Mock(side_effect=AssertionError("Reranker desabilitado."))
        registro = base.executar(reranker=reranker)
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(registro["configuracao_experimental"], "A1")
        self.assertEqual(registro["retrieved_context_ids"], [f"chunk_{numero}" for numero in range(5)])
        self.assertNotIn("reranking_ms", registro["latencias"])
        reranker.reordenar.assert_not_called()

    def test_falha_reranking_preserva_candidatos_sem_fallback_de_sucesso(self):
        base, reranker = self.preparar_fluxo()
        reranker.reordenar = Mock(side_effect=RuntimeError("Falha local simulada."))
        registro = base.executar(reranker=reranker)
        self.assertEqual(registro["status"], "erro")
        self.assertEqual(registro["etapa_erro"], "reranking")
        self.assertEqual(registro["categoria_erro"], "reranking")
        self.assertEqual(len(registro["reranking"]["candidatos"]), 20)
        self.assertEqual(registro["retrieved_context_ids"], [])
        self.assertEqual(registro["resultados"], [])
        self.assertIsNone(registro["metricas"])
        self.assertIsNotNone(registro["metricas_antes_reranking"])
        self.assertTrue(all(c["score_reranker"] is None for c in registro["reranking"]["candidatos"]))

    def test_a23_reuso_controlado_faz_nova_busca_sem_criar_cliente_llm(self):
        base = self.preparar_comando()
        origem = base.raiz / "original" / "rodada_01" / "A2_3.jsonl"
        origem.parent.mkdir(parents=True)
        base.executar("A2", ("--composicao-consulta", "normativa", "--versao-prompt-hyde", "2", "--saida", str(origem)),
                      cliente={"return_value": self.cliente("Hipotese um.", "Hipotese dois.")})
        original = origem.read_bytes()
        saida = base.raiz / "reranking" / "rodada_01" / "A2_3_R.jsonl"
        modelo = RerankerSimulado()
        with patch.object(comando, "RerankerBge", return_value=modelo) as construir_reranker:
            _, _, _, _, criar_llm, _ = base.executar("A2", (
                "--composicao-consulta", "normativa", "--versao-prompt-hyde", "2", "--reranking",
                "--reutilizar-hipoteses", str(origem), "--saida", str(saida),
            ))
        criar_llm.assert_not_called()
        construir_reranker.assert_called_once()
        modelo.carregar_modelo.assert_called_once()
        self.assertEqual(len(modelo.chamadas), 2)
        registros = [json.loads(linha) for linha in saida.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(r["status"] == "sucesso" and r["llm_calls"] == 0 and r["retrieval_calls"] == 1 for r in registros))
        self.assertTrue(all(r["hipotese_reutilizada"] and r["reutilizacao_hipotese_reranking"] for r in registros))
        self.assertTrue(all(r["rodada_hyde_origem"]["rotulo"] == "rodada_01" for r in registros))
        self.assertEqual(origem.read_bytes(), original)

    def test_preflight_reranking_nao_carrega_pesos_banco_ou_cliente(self):
        base = self.preparar_comando()
        with patch.object(comando, "RerankerBge") as reranker:
            texto, _, indice, modelo, cliente, _ = base.executar("A1", (
                "--reranking", "--composicao-consulta", "normativa", "--somente-validar",
            ))
        dados = json.loads(texto)
        self.assertEqual(dados["configuracao_experimental"], "A1.2-R")
        self.assertFalse(dados["reranker_carregado"])
        self.assertEqual(dados["proveniencia"]["configuracao_reranking"]["quantidade_candidatos"], 20)
        reranker.assert_not_called()
        indice.assert_not_called()
        modelo.assert_not_called()
        cliente.assert_not_called()

    def test_reranking_nao_importa_ranking_a1_legado(self):
        base = self.preparar_comando()
        with patch.object(comando, "RerankerBge") as reranker:
            _, _, indice, modelo, cliente, _ = base.executar("A1", (
                "--reranking", "--reaproveitar-a1", str(base.raiz / "nao_abrir.jsonl"), "--somente-validar",
            ), codigo_esperado=2)
        reranker.assert_not_called()
        indice.assert_not_called()
        modelo.assert_not_called()
        cliente.assert_not_called()

    def test_retomada_reranking_nao_pode_fabricar_outra_rodada(self):
        base = self.preparar_comando()
        origem = base.raiz / "rodada_01" / "A1_R.jsonl"
        with patch.object(comando, "RerankerBge", return_value=RerankerSimulado()):
            base.executar("A1", ("--reranking", "--saida", str(origem)))
        with patch.object(comando, "RerankerBge") as reranker:
            _, _, indice, modelo, cliente, _ = base.executar("A1", (
                "--reranking", "--retomar", str(origem), "--rodada-experimento", "rodada_02", "--somente-validar",
            ), codigo_esperado=2)
        reranker.assert_not_called()
        indice.assert_not_called()
        modelo.assert_not_called()
        cliente.assert_not_called()

    def test_retomada_reranking_mesma_rodada_preserva_sucessos_sem_novas_operacoes(self):
        base = self.preparar_comando()
        origem = base.raiz / "rodada_01" / "A1_R.jsonl"
        with patch.object(comando, "RerankerBge", return_value=RerankerSimulado()):
            base.executar("A1", ("--reranking", "--saida", str(origem)))
        saida = origem.with_name("A1_R_retomada.jsonl")
        with patch.object(comando, "RerankerBge") as reranker:
            _, _, indice, modelo, cliente, _ = base.executar("A1", (
                "--reranking", "--retomar", str(origem), "--saida", str(saida),
            ))
        reranker.assert_not_called()
        indice.assert_not_called()
        modelo.assert_not_called()
        cliente.assert_not_called()
        registros = [json.loads(linha) for linha in saida.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(r["registro_reutilizado"] and r["retrieval_calls"] == 0 for r in registros))

    def test_reuso_recusa_rodada_errada_sem_preparar_servicos(self):
        base = self.preparar_comando()
        origem = base.raiz / "rodada_01" / "A2.jsonl"
        origem.parent.mkdir()
        base.executar("A2", ("--saida", str(origem)), cliente={"return_value": self.cliente("Um.", "Dois.")})
        with patch.object(comando, "RerankerBge") as reranker:
            _, _, indice, modelo, cliente, _ = base.executar("A2", (
                "--reranking", "--reutilizar-hipoteses", str(origem), "--rodada-experimento", "rodada_02", "--somente-validar",
            ), codigo_esperado=2)
        reranker.assert_not_called()
        indice.assert_not_called()
        modelo.assert_not_called()
        cliente.assert_not_called()


if __name__ == "__main__":
    unittest.main()
