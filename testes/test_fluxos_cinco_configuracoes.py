"""Composicao e prompt independentes com servicos substituidos por dubles locais."""

import hashlib
import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from iguia_ai.experimentos.executar_rag import principal
from iguia_ai.geracao.arquiteturas import ArquiteturaRag, executar_arquitetura
from iguia_ai.geracao.consulta_hyde import (
    construir_consulta_hyde, identificar_configuracao_experimental, validar_versao_prompt_hyde,
)
from iguia_ai.geracao.prompts import (
    INSTRUCOES_HYDE, INSTRUCOES_HYDE_RECALIBRADO, construir_prompt_hyde,
)
from testes.test_arquiteturas_rag import ClienteLlmFalso, resposta_falsa


class TestesFluxosCincoConfiguracoes(unittest.TestCase):
    def setUp(self):
        bloqueio = patch("socket.socket.connect", side_effect=AssertionError("Rede proibida neste teste."))
        bloqueio.start()
        self.addCleanup(bloqueio.stop)

    def preparar_fluxo(self):
        from testes.test_arquiteturas_rag import TestesArquiteturasRag

        base = TestesArquiteturasRag("test_naive_embeda_consulta_completa_e_gera_uma_orientacao")
        self.addCleanup(base.doCleanups)
        base.setUp()
        return base

    def preparar_comando(self):
        from testes.test_execucao_rag import TestesExecucaoRag

        base = TestesExecucaoRag("test_argumento_modelo_prevalece_sobre_ambiente_na_validacao")
        self.addCleanup(base.doCleanups)
        base.setUp()
        return base

    def test_identifica_exatamente_as_cinco_condicoes_previstas(self):
        condicoes = (
            ("A1", "completa", "1", "A1"), ("A1", "normativa", "1", "A1.2"),
            ("A2", "completa", "1", "A2.1"), ("A2", "normativa", "1", "A2.2"),
            ("A2", "normativa", "2", "A2.3"),
        )
        for arquitetura, composicao, versao, identificador in condicoes:
            with self.subTest(identificador=identificador):
                self.assertEqual(identificar_configuracao_experimental(arquitetura, composicao, versao), identificador)

    def test_rejeita_configuracoes_fora_do_protocolo_e_versoes_nao_canonicas(self):
        for arquitetura, composicao, versao in (
            ("A1", "normativa", "2"), ("A1", "completa", "2"),
            ("A2", "completa", "2"), ("A3", "normativa", "1"),
        ):
            with self.subTest(arquitetura=arquitetura, composicao=composicao), self.assertRaises(ValueError):
                identificar_configuracao_experimental(arquitetura, composicao, versao)
        for valor in (None, True, 1, 2, "", "3", [], "recalibrado"):
            with self.subTest(valor=valor), self.assertRaises(ValueError):
                validar_versao_prompt_hyde(valor)

    def test_instrucoes_historicas_e_prompt_padrao_permanecem_literais(self):
        self.assertEqual(hashlib.sha256(INSTRUCOES_HYDE.encode("utf-8")).hexdigest(),
                         "d6155c6c79d59927b98c864e39132b15f4c95ca7c35bfb9a4b0f348705b59c19")
        prompt = construir_prompt_hyde("Consulta original.")
        self.assertEqual(prompt.versao, "1")
        self.assertEqual(prompt.instrucoes, INSTRUCOES_HYDE)

    def test_prompt_recalibrado_corresponde_ao_texto_solicitado_sem_exemplo(self):
        self.assertEqual(hashlib.sha256(INSTRUCOES_HYDE_RECALIBRADO.encode("utf-8")).hexdigest(),
                         "535c88a2114118e234f568cca8d5fe0381bf84e0e6a0e95cdff232770ef934d6")
        prompt = construir_prompt_hyde("Entrada normativa.", versao_prompt_hyde="2")
        self.assertEqual(prompt.versao, "2")
        self.assertEqual(prompt.instrucoes, INSTRUCOES_HYDE_RECALIBRADO)
        self.assertEqual(prompt.entrada, "Entrada normativa.")
        self.assertNotIn("viticultura", prompt.instrucoes.lower())

    def test_a1_normativa_embeda_exatamente_a_entrada_hyde_normativa(self):
        base = self.preparar_fluxo()
        cliente = ClienteLlmFalso([resposta_falsa()])
        registro = executar_arquitetura(base.solicitacao, base.modelo, base.indice, cliente,
                                       composicao_consulta="normativa")
        consulta = construir_consulta_hyde(base.solicitacao, "normativa")
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(registro["configuracao_experimental"], "A1.2")
        self.assertEqual(registro["consulta_direta"], consulta)
        self.assertEqual(registro["texto_efetivo_busca"], consulta)
        self.assertEqual(base.modelo.modelo.encode.call_args.args[0], [consulta])
        # O executor de RAG completo ainda produz orientacao; nao ha geracao HyDE.
        self.assertEqual([prompt.finalidade for prompt, _ in cliente.chamadas], ["orientacao"])
        self.assertEqual(registro["solicitacao"]["secao"]["conteudo"], base.solicitacao.secao.conteudo)
        self.assertIn(base.solicitacao.secao.conteudo, registro["consulta_recuperacao"])

    def test_a1_padrao_conserva_consulta_completa_e_identidade(self):
        base = self.preparar_fluxo()
        registro = base.executar(ClienteLlmFalso([resposta_falsa()]))
        self.assertEqual(registro["configuracao_experimental"], "A1")
        self.assertEqual(registro["consulta_direta"], base.consulta)
        self.assertEqual(registro["texto_efetivo_busca"], base.consulta)

    def test_a2_recalibrada_muda_somente_instrucoes_e_versao_do_prompt(self):
        base = self.preparar_fluxo()
        clientes = []
        registros = []
        for versao in ("1", "2"):
            cliente = ClienteLlmFalso([resposta_falsa("Hipotese controlada."), resposta_falsa()])
            clientes.append(cliente)
            registros.append(executar_arquitetura(
                base.solicitacao, base.modelo, base.indice, cliente, ArquiteturaRag.A2_HYDE,
                composicao_consulta="normativa", versao_prompt_hyde=versao,
            ))
        anterior, recalibrado = [cliente.chamadas[0][0] for cliente in clientes]
        self.assertEqual(anterior.entrada, recalibrado.entrada)
        self.assertEqual(anterior.entrada, construir_consulta_hyde(base.solicitacao, "normativa"))
        self.assertEqual(anterior.instrucoes, INSTRUCOES_HYDE)
        self.assertEqual(recalibrado.instrucoes, INSTRUCOES_HYDE_RECALIBRADO)
        self.assertEqual(clientes[0].chamadas[0][1], clientes[1].chamadas[0][1])
        self.assertEqual(clientes[0].chamadas[1][0], clientes[1].chamadas[1][0])
        for registro, versao in zip(registros, ("1", "2"), strict=True):
            self.assertEqual(registro["status"], "sucesso")
            self.assertEqual(registro["versao_prompt_hyde"], versao)
            self.assertEqual(registro["versoes_prompts"]["hipotese_hyde"], versao)
            self.assertEqual(registro["texto_efetivo_busca"], "Hipotese controlada.")
        self.assertEqual(registros[1]["configuracao_experimental"], "A2.3")
        self.assertEqual(registros[0]["retrieved_context_ids"], registros[1]["retrieved_context_ids"])

    def test_a2_recalibrada_gera_hipotese_nova_em_cada_execucao(self):
        base = self.preparar_fluxo()
        cliente = ClienteLlmFalso([
            resposta_falsa("Hipotese da primeira rodada."), resposta_falsa(),
            resposta_falsa("Hipotese da segunda rodada."), resposta_falsa(),
        ])
        for texto in ("Hipotese da primeira rodada.", "Hipotese da segunda rodada."):
            registro = executar_arquitetura(
                base.solicitacao, base.modelo, base.indice, cliente, ArquiteturaRag.A2_HYDE,
                composicao_consulta="normativa", versao_prompt_hyde="2",
            )
            self.assertEqual(registro["hipotese_hyde"], texto)
            self.assertEqual(base.modelo.modelo.encode.call_args.args[0], [texto])
        self.assertEqual(len(cliente.chamadas), 4)

    def test_alias_historico_programatico_continua_disponivel(self):
        base = self.preparar_fluxo()
        cliente = ClienteLlmFalso([resposta_falsa("Hipotese."), resposta_falsa()])
        registro = executar_arquitetura(base.solicitacao, base.modelo, base.indice, cliente,
                                       ArquiteturaRag.A2_HYDE, composicao_consulta_hyde="normativa")
        self.assertEqual(registro["configuracao_experimental"], "A2.2")
        self.assertEqual(registro["versao_prompt_hyde"], "1")

    def test_argumentos_programaticos_contraditorios_falham_antes_de_servicos(self):
        base = self.preparar_fluxo()
        cliente = ClienteLlmFalso([])
        with self.assertRaisesRegex(ValueError, "contraditorios"):
            executar_arquitetura(base.solicitacao, base.modelo, base.indice, cliente,
                                ArquiteturaRag.A2_HYDE, composicao_consulta_hyde="normativa",
                                composicao_consulta="completa")
        self.assertEqual(cliente.chamadas, [])
        base.modelo.modelo.encode.assert_not_called()

    def test_preflight_rag_aceita_cinco_condicoes_sem_abrir_servicos(self):
        base = self.preparar_comando()
        with patch.dict(os.environ, {"PROVEDOR_LLM": "groq", "GROQ_API_KEY": "chave-ficticia",
                                    "GROQ_MODEL": "openai/gpt-oss-120b"}):
            for arquitetura, composicao, versao, identificador in (
                ("A1_NAIVE", "completa", "1", "A1"), ("A1_NAIVE", "normativa", "1", "A1.2"),
                ("A2_HYDE", "completa", "1", "A2.1"), ("A2_HYDE", "normativa", "1", "A2.2"),
                ("A2_HYDE", "normativa", "2", "A2.3"),
            ):
                with self.subTest(identificador=identificador):
                    dados = base.executar("--somente-validar", "--arquitetura", arquitetura,
                                          "--composicao-consulta", composicao, "--versao-prompt-hyde", versao)
                    self.assertEqual(dados["configuracao_experimental"], identificador)
                    self.assertEqual(dados["composicao_consulta"], composicao)
                    self.assertEqual(dados["chamadas_api_reais"], 0)
                    self.assertFalse(dados["bge_carregado"])
                    self.assertFalse(dados["conexao_banco_executada"])
        self.assertEqual(base.cliente.chamadas, [])

    def test_cli_a2_recalibrada_registra_configuracao_e_prompt_efetivo(self):
        base = self.preparar_comando()
        base.cliente.respostas = [resposta_falsa("Hipotese."), resposta_falsa()]
        registro = base.executar("--arquitetura", "A2_HYDE", "--composicao-hyde", "normativa",
                                 "--versao-prompt-hyde", "2")
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(registro["configuracao_experimental"], "A2.3")
        self.assertEqual(registro["configuracao_llm"]["versao_prompt_hyde"], "2")
        self.assertEqual(registro["chamadas_llm"][0]["prompt"]["instrucoes"], INSTRUCOES_HYDE_RECALIBRADO)

    def test_cli_rejeita_combinacao_invalida_antes_de_preparar_dependencias(self):
        base = self.preparar_comando()
        with (
            patch("sys.argv", base.argumentos("--arquitetura", "A2_HYDE", "--versao-prompt-hyde", "2", "--somente-validar")),
            patch("iguia_ai.experimentos.executar_rag.carregar_configuracao_llm") as carregar_llm,
            redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()), self.assertRaises(SystemExit),
        ):
            principal()
        carregar_llm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
