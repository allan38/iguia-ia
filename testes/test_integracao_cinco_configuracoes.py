"""Cinco configuracoes do experimento com encoder, indice e LLM simulados."""

import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from unittest.mock import Mock, patch

from iguia_ai.configuracao.groq import ConfiguracaoGroq
from iguia_ai.experimentos.fluxo_recuperacao import executar_caso
from iguia_ai.experimentos.retentativas import PoliticaRetentativas
from iguia_ai.geracao.cliente import ErroGeracaoLlm, RespostaLlm
from iguia_ai.geracao.consulta_hyde import construir_consulta_hyde
from iguia_ai.geracao.prompts import INSTRUCOES_HYDE, INSTRUCOES_HYDE_RECALIBRADO
from testes.test_arquiteturas_rag import ClienteLlmFalso


class TestesIntegracaoCincoConfiguracoes(unittest.TestCase):
    def setUp(self):
        bloqueio = patch("socket.socket.connect", side_effect=AssertionError("Rede proibida nos testes."))
        bloqueio.start()
        self.addCleanup(bloqueio.stop)

    def preparar_fluxo(self, arquitetura="A2", composicao="normativa", versao="1"):
        from testes.test_experimento_recuperacao import TestesExperimentoRecuperacao

        base = TestesExperimentoRecuperacao("test_a1_nao_chama_llm_e_preserva_texto_ids_paginas_e_ordem")
        base.setUp()
        base.proveniencia["composicao_consulta"] = composicao
        if arquitetura == "A2":
            base.proveniencia["configuracao_hyde"].update(
                composicao_consulta_hyde=composicao, versao_prompt_hyde=versao,
            )
        else:
            base.proveniencia["configuracao_hyde"] = None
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

    def test_a1_2_embedding_e_identico_a_entrada_llm_a2_2_sem_chamar_llm(self):
        a1 = self.preparar_fluxo("A1")
        cliente_proibido = Mock()
        direto = a1.executar(cliente=cliente_proibido)
        self.assertEqual(direto["status"], "sucesso")
        self.assertEqual(direto["configuracao_experimental"], "A1.2")
        self.assertEqual(direto["llm_calls"], 0)
        self.assertIsNone(direto["hipotese_hyde"])
        cliente_proibido.gerar.assert_not_called()
        texto_embedding = a1.modelo.modelo.encode.call_args.args[0][0]
        self.assertEqual(texto_embedding, construir_consulta_hyde(a1.caso.solicitacao, "normativa"))
        self.assertEqual(direto["consulta_direta"], texto_embedding)
        a2 = self.preparar_fluxo()
        cliente = a2.cliente()
        a2.executar("A2", cliente=cliente)
        self.assertEqual(texto_embedding, cliente.chamadas[0][0].entrada)
        self.assertEqual(direto["solicitacao"]["secao"]["conteudo"], a1.caso.solicitacao.secao.conteudo)
        self.assertIn(a1.caso.solicitacao.secao.conteudo, direto["consulta_recuperacao"])

    def test_a2_3_muda_apenas_instrucoes_e_embeda_somente_hipotese(self):
        base = self.preparar_fluxo(versao="2")
        cliente = self.cliente(RespostaLlm("Trecho normativo hipotetico.", "falso", tokens_entrada=20, tokens_saida=7, tokens_total=27))
        registro = base.executar("A2", cliente=cliente)
        self.assertEqual(registro["status"], "sucesso")
        prompt, parametros = cliente.chamadas[0]
        self.assertEqual(prompt.instrucoes, INSTRUCOES_HYDE_RECALIBRADO)
        self.assertEqual(prompt.versao, "2")
        self.assertEqual(prompt.entrada, construir_consulta_hyde(base.caso.solicitacao, "normativa"))
        self.assertEqual(parametros, base.parametros)
        self.assertEqual(registro["configuracao_experimental"], "A2.3")
        self.assertEqual(registro["variante_hyde"], "A2.3")
        self.assertEqual(registro["versao_prompt_hyde"], "2")
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(registro["total_tokens"], 27)
        self.assertEqual(base.modelo.modelo.encode.call_args.args[0], ["Trecho normativo hipotetico."])
        self.assertEqual(len(registro["retrieved_context_ids"]), 5)
        self.assertNotIn(base.caso.solicitacao.secao.conteudo, prompt.entrada)
        self.assertNotIn(base.referencia.justificativa, prompt.entrada)

    def test_a2_2_preserva_texto_literal_das_instrucoes_anteriores(self):
        base = self.preparar_fluxo()
        cliente = base.cliente()
        registro = base.executar("A2", cliente=cliente)
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(cliente.chamadas[0][0].instrucoes, INSTRUCOES_HYDE)
        self.assertEqual(hashlib.sha256(INSTRUCOES_HYDE.encode("utf-8")).hexdigest(),
                         "d6155c6c79d59927b98c864e39132b15f4c95ca7c35bfb9a4b0f348705b59c19")

    def test_preflight_das_cinco_configuracoes_nao_abre_servicos(self):
        base = self.preparar_comando()
        for arquitetura, composicao, versao, identidade in (
            ("A1", "completa", "1", "A1"), ("A1", "normativa", "1", "A1.2"),
            ("A2", "completa", "1", "A2.1"), ("A2", "normativa", "1", "A2.2"),
            ("A2", "normativa", "2", "A2.3"),
        ):
            with self.subTest(identidade=identidade):
                texto, _, indice, modelo, cliente, carregar_llm = base.executar(arquitetura, (
                    "--somente-validar", "--composicao-consulta", composicao, "--versao-prompt-hyde", versao,
                ))
                dados = json.loads(texto)
                self.assertEqual(dados["configuracao_experimental"], identidade)
                self.assertEqual(dados["proveniencia"]["composicao_consulta"], composicao)
                self.assertEqual(dados["llm_calls"], 0)
                self.assertNotIn("chave-ficticia", texto)
                indice.assert_not_called()
                modelo.assert_not_called()
                cliente.assert_not_called()
                if arquitetura == "A1":
                    carregar_llm.assert_not_called()

    def test_opcoes_invalidas_falham_antes_dos_servicos(self):
        base = self.preparar_comando()
        for arquitetura, extras in (
            ("A1", ("--versao-prompt-hyde", "2")),
            ("A2", ("--versao-prompt-hyde", "2")),
            ("A2", ("--composicao-consulta", "completa", "--composicao-hyde", "normativa")),
        ):
            with self.subTest(arquitetura=arquitetura, extras=extras):
                _, _, indice, modelo, cliente, carregar_llm = base.executar(
                    arquitetura, ("--somente-validar", *extras), codigo_esperado=2,
                )
                indice.assert_not_called()
                modelo.assert_not_called()
                cliente.assert_not_called()
                carregar_llm.assert_not_called()

    def test_a2_3_rejeita_cache_explicito_de_outra_rodada(self):
        base = self.preparar_comando()
        for opcao in ("--reutilizar-hipoteses", "--reutilizar-hipoteses-entre-corpus"):
            with self.subTest(opcao=opcao):
                _, _, indice, modelo, cliente, carregar_llm = base.executar("A2", (
                    "--somente-validar", "--composicao-consulta", "normativa", "--versao-prompt-hyde", "2",
                    opcao, str(base.raiz / "nao_abrir.jsonl"),
                ), codigo_esperado=2)
                indice.assert_not_called()
                modelo.assert_not_called()
                cliente.assert_not_called()
                carregar_llm.assert_not_called()

    def test_retomada_a1_completa_nao_pode_ser_rebatizada_normativa(self):
        base = self.preparar_comando()
        base.executar("A1", ("--saida", str(base.saida)))
        original = base.saida.read_bytes()
        _, _, indice, modelo, cliente, _ = base.executar("A1", (
            "--somente-validar", "--composicao-consulta", "normativa", "--retomar", str(base.saida),
        ), codigo_esperado=2)
        indice.assert_not_called()
        modelo.assert_not_called()
        cliente.assert_not_called()
        self.assertEqual(base.saida.read_bytes(), original)

    def test_a2_3_rejeita_retomada_a2_2_antes_de_chamar_llm(self):
        base = self.preparar_comando()
        cliente = self.cliente(RespostaLlm("Hipotese um.", "falso"), RespostaLlm("Hipotese dois.", "falso"))
        base.executar("A2", ("--saida", str(base.saida), "--composicao-consulta", "normativa"), cliente={"return_value": cliente})
        _, _, indice, modelo, criar_cliente, _ = base.executar("A2", (
            "--somente-validar", "--composicao-consulta", "normativa", "--versao-prompt-hyde", "2", "--retomar", str(base.saida),
        ), codigo_esperado=2)
        indice.assert_not_called()
        modelo.assert_not_called()
        criar_cliente.assert_not_called()

    def test_a2_3_retentativa_preserva_prompt_versao_e_contagem(self):
        base = self.preparar_fluxo(versao="2")
        cliente = self.cliente(ErroGeracaoLlm("Falha transitoria.", modelo="falso", codigo_http=429),
                               RespostaLlm("Hipotese valida.", "falso"))
        with patch("iguia_ai.experimentos.retentativas.sleep"), redirect_stdout(io.StringIO()):
            registro = base.executar("A2", cliente=cliente, politica_retentativas=PoliticaRetentativas())
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(registro["llm_calls"], 2)
        self.assertEqual(cliente.chamadas[0][0], cliente.chamadas[1][0])
        self.assertEqual(cliente.chamadas[0][0].versao, "2")
        self.assertEqual(registro["retentativas"]["quantidade_repeticoes"], 1)

    def test_cli_novas_configuracoes_gravam_resultados_e_inspecao(self):
        for arquitetura, versao, identidade in (("A1", "1", "A1.2"), ("A2", "2", "A2.3")):
            with self.subTest(identidade=identidade):
                base = self.preparar_comando()
                cliente = self.cliente(RespostaLlm("Hipotese um.", "falso"), RespostaLlm("Hipotese dois.", "falso"))
                opcoes_servicos = {"cliente": {"return_value": cliente}} if arquitetura == "A2" else {}
                _, _, _, _, criar_cliente, carregar_llm = base.executar(arquitetura, (
                    "--saida", str(base.saida), "--inspecao", "--composicao-consulta", "normativa",
                    "--versao-prompt-hyde", versao,
                ), **opcoes_servicos)
                registros = [json.loads(linha) for linha in base.saida.read_text(encoding="utf-8").splitlines()]
                self.assertTrue(all(r["status"] == "sucesso" and r["configuracao_experimental"] == identidade for r in registros))
                html = base.saida.with_suffix(".inspecao.html").read_text(encoding="utf-8")
                self.assertIn(identidade, html)
                if arquitetura == "A1":
                    criar_cliente.assert_not_called()
                    carregar_llm.assert_not_called()
                    self.assertTrue(all(r["llm_calls"] == 0 for r in registros))
                else:
                    self.assertTrue(base.saida.with_suffix(".tentativas.jsonl").is_file())
                    self.assertTrue(all(r["chamadas_llm"][0]["prompt"]["versao"] == "2" for r in registros))

    def test_rodadas_novas_a2_3_geram_hipoteses_independentes(self):
        base = self.preparar_fluxo(versao="2")
        cliente = self.cliente(RespostaLlm("Hipotese primeira.", "falso"), RespostaLlm("Hipotese segunda.", "falso"))
        primeira = base.executar("A2", cliente=cliente)
        segunda = base.executar("A2", cliente=cliente)
        self.assertEqual(len(cliente.chamadas), 2)
        self.assertNotEqual(primeira["hipotese_hyde"], segunda["hipotese_hyde"])
        self.assertNotEqual(primeira["run_id"], segunda["run_id"])
        self.assertFalse(primeira["hipotese_reutilizada"])
        self.assertFalse(segunda["hipotese_reutilizada"])

    def test_reuso_programatico_bloqueia_prompt_de_outra_versao(self):
        for origem, destino in (("1", "2"), ("2", "1")):
            with self.subTest(origem=origem, destino=destino):
                base = self.preparar_fluxo(versao=origem)
                anterior = base.executar("A2", cliente=base.cliente())
                proveniencia = deepcopy(base.proveniencia)
                proveniencia["configuracao_hyde"]["versao_prompt_hyde"] = destino
                base.modelo.modelo.encode.reset_mock()
                cliente = Mock()
                registro = executar_caso(base.caso, base.referencia, base.modelo, base.indice, "A2", proveniencia,
                                         cliente=cliente, hipotese_anterior=anterior)
                self.assertEqual(registro["status"], "erro")
                cliente.gerar.assert_not_called()
                base.modelo.modelo.encode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
