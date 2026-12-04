"""Composicao HyDE nos fluxos reais com todos os servicos substituidos por dubles."""

import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from unittest.mock import Mock, patch

from iguia_ai.configuracao.groq import ConfiguracaoGroq
from iguia_ai.experimentos.comparar_recuperacao import gerar_comparacao
from iguia_ai.experimentos.fluxo_recuperacao import executar_caso
from iguia_ai.experimentos.retentativas import PoliticaRetentativas
from iguia_ai.geracao.a2_hyde import executar_a2
from iguia_ai.geracao.cliente import ErroGeracaoLlm, RespostaLlm
from iguia_ai.geracao.consulta_hyde import construir_consulta_hyde
from iguia_ai.geracao.prompts import INSTRUCOES_HYDE
from testes.test_arquiteturas_rag import ClienteLlmFalso


class TestesIntegracaoConsultaHyde(unittest.TestCase):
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
        base.configuracao_gemini = ConfiguracaoGroq("chave-ficticia", "openai/gpt-oss-120b", esforco_raciocinio="low")
        return base

    def cliente(self, *respostas):
        cliente = ClienteLlmFalso(list(respostas))
        cliente.encerrar = Mock()
        return cliente

    def test_consulta_normativa_e_enviada_a_llm_e_somente_hipotese_vai_ao_embedding(self):
        base = self.preparar_fluxo()
        proveniencia = deepcopy(base.proveniencia)
        proveniencia["configuracao_hyde"]["composicao_consulta_hyde"] = "normativa"
        cliente = self.cliente(RespostaLlm("Hipotese usada na busca.", "falso"))
        registro = executar_caso(base.caso, base.referencia, base.modelo, base.indice,
                                 "A2", proveniencia, cliente=cliente)
        self.assertEqual(registro["status"], "sucesso")
        prompt = cliente.chamadas[0][0]
        self.assertEqual(prompt.instrucoes, INSTRUCOES_HYDE)
        self.assertEqual(prompt.entrada, construir_consulta_hyde(base.caso.solicitacao, "normativa"))
        for texto in (base.caso.solicitacao.caderno.titulo, base.caso.solicitacao.caderno.produto_servico,
                      base.caso.solicitacao.secao.conteudo):
            self.assertNotIn(texto, prompt.entrada)
        self.assertEqual(registro["consulta_hyde"], prompt.entrada)
        self.assertEqual(registro["composicao_consulta_hyde"], "normativa")
        self.assertEqual(registro["variante_hyde"], "A2.2")
        self.assertIn(base.caso.solicitacao.secao.conteudo, registro["consulta_recuperacao"])
        self.assertEqual(registro["solicitacao"]["secao"]["conteudo"], base.caso.solicitacao.secao.conteudo)
        self.assertEqual(base.modelo.modelo.encode.call_args.args[0], ["Hipotese usada na busca."])

    def test_fluxo_completo_muda_somente_entrada_da_hipotese(self):
        base = self.preparar_fluxo()
        cliente = self.cliente(RespostaLlm("HIPOTESE", "falso"), RespostaLlm("Orientacao final.", "falso"))
        registro = executar_a2(base.caso.solicitacao, base.modelo, base.indice, cliente,
                                composicao_consulta_hyde="normativa")
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(len(cliente.chamadas), 2)
        primeiro, segundo = [chamada[0] for chamada in cliente.chamadas]
        self.assertEqual(primeiro.entrada, construir_consulta_hyde(base.caso.solicitacao, "normativa"))
        self.assertEqual(primeiro.instrucoes, INSTRUCOES_HYDE)
        self.assertIn(base.caso.solicitacao.secao.conteudo.strip().splitlines()[0], segundo.entrada)
        self.assertEqual(registro["variante_hyde"], "A2.2")
        self.assertEqual(base.modelo.modelo.encode.call_args.args[0], ["HIPOTESE"])

    def test_cli_preflight_registra_selecao_sem_abrir_servicos(self):
        base = self.preparar_comando()
        for composicao in ("completa", "normativa"):
            with self.subTest(composicao=composicao):
                texto, _, indice, modelo, cliente, _ = base.executar(
                    "A2", ("--somente-validar", "--composicao-hyde", composicao),
                )
                dados = json.loads(texto)
                self.assertEqual(dados["proveniencia"]["configuracao_hyde"]["composicao_consulta_hyde"], composicao)
                self.assertEqual(dados["llm_calls"], 0)
                indice.assert_not_called()
                modelo.assert_not_called()
                cliente.assert_not_called()

    def test_cli_normativa_compara_com_a1_e_preserva_arquivo_original(self):
        base = self.preparar_comando()
        base.executar(extras=("--saida", str(base.saida)))
        a1_antes = base.saida.read_bytes()
        nova_saida = base.raiz / "A2_normativa.jsonl"
        cliente = self.cliente(RespostaLlm("Hipotese um.", "falso"), RespostaLlm("Hipotese dois.", "falso"))
        base.executar("A2", ("--saida", str(nova_saida), "--composicao-hyde", "normativa"),
                      cliente={"return_value": cliente})
        registros = [json.loads(linha) for linha in nova_saida.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(registro["variante_hyde"] == "A2.2" for registro in registros))
        self.assertTrue(all(registro["status"] == "sucesso" for registro in registros))
        self.assertTrue(all("Conteúdo original da seção" not in prompt.entrada for prompt, _ in cliente.chamadas))
        self.assertEqual(base.saida.read_bytes(), a1_antes)
        resultado = gerar_comparacao(base.saida, nova_saida, base.raiz / "comparacao_normativa")
        self.assertEqual(resultado["resumo"]["comparacao_principal"]["quantidade_pares_sucesso"], 2)
        self.assertEqual(resultado["resumo"]["controle_experimental"]["configuracao_hyde"]["composicao_consulta_hyde"], "normativa")

    def test_cli_nao_reutiliza_resultado_completo_em_variante_normativa(self):
        base = self.preparar_comando()
        cliente = self.cliente(RespostaLlm("Hipotese um.", "falso"), RespostaLlm("Hipotese dois.", "falso"))
        base.executar("A2", ("--saida", str(base.saida)), cliente={"return_value": cliente})
        anterior = base.saida.read_bytes()
        _, _, indice, modelo, criar_cliente, _ = base.executar(
            "A2", ("--somente-validar", "--retomar", str(base.saida), "--composicao-hyde", "normativa"),
            codigo_esperado=2,
        )
        indice.assert_not_called()
        modelo.assert_not_called()
        criar_cliente.assert_not_called()
        self.assertEqual(base.saida.read_bytes(), anterior)

    def test_reuso_programatico_entre_variantes_e_bloqueado_antes_de_buscar(self):
        for origem, destino in (("completa", "normativa"), ("normativa", "completa")):
            with self.subTest(origem=origem, destino=destino):
                base = self.preparar_fluxo()
                proveniencia = deepcopy(base.proveniencia)
                proveniencia["configuracao_hyde"]["composicao_consulta_hyde"] = origem
                anterior = executar_caso(base.caso, base.referencia, base.modelo, base.indice, "A2", proveniencia,
                                         cliente=self.cliente(RespostaLlm("Hipotese anterior.", "falso")))
                destino_proveniencia = deepcopy(proveniencia)
                destino_proveniencia["configuracao_hyde"]["composicao_consulta_hyde"] = destino
                base.modelo.modelo.encode.reset_mock()
                cliente = Mock()
                registro = executar_caso(base.caso, base.referencia, base.modelo, base.indice, "A2", destino_proveniencia,
                                         cliente=cliente, hipotese_anterior=anterior)
                self.assertEqual(registro["status"], "erro")
                cliente.gerar.assert_not_called()
                base.modelo.modelo.encode.assert_not_called()

    def test_retentativa_mantem_mesma_consulta_normativa(self):
        base = self.preparar_fluxo()
        proveniencia = deepcopy(base.proveniencia)
        proveniencia["configuracao_hyde"]["composicao_consulta_hyde"] = "normativa"
        cliente = self.cliente(ErroGeracaoLlm("Falha transitoria.", modelo="falso", codigo_http=429),
                               RespostaLlm("Hipotese concluida.", "falso"))
        with patch("iguia_ai.experimentos.retentativas.sleep"), redirect_stdout(io.StringIO()):
            registro = executar_caso(base.caso, base.referencia, base.modelo, base.indice, "A2", proveniencia,
                                     cliente=cliente, politica_retentativas=PoliticaRetentativas())
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(registro["llm_calls"], 2)
        self.assertEqual(cliente.chamadas[0][0], cliente.chamadas[1][0])
        self.assertEqual(cliente.chamadas[0][0].entrada, registro["consulta_hyde"])
        self.assertEqual(registro["retentativas"]["quantidade_repeticoes"], 1)

    def test_normativa_e_aceita_para_a1_sem_preparar_recursos(self):
        base = self.preparar_comando()
        texto, _, indice, modelo, cliente, carregar_llm = base.executar(
            "A1", ("--somente-validar", "--composicao-hyde", "normativa"),
        )
        self.assertEqual(json.loads(texto)["configuracao_experimental"], "A1.2")
        indice.assert_not_called()
        modelo.assert_not_called()
        cliente.assert_not_called()
        carregar_llm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
