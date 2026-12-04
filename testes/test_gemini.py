import os
import unittest
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from iguia_ai.configuracao.gemini import ConfiguracaoGemini
from iguia_ai.geracao.arquiteturas import ArquiteturaRag, executar_arquitetura
from iguia_ai.geracao.cliente import ErroGeracaoLlm, ParametrosGeracao, PromptLlm
from iguia_ai.geracao.execucao import chamar_llm
from iguia_ai.geracao.gemini import ClienteGemini
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.recuperacao.indice import IndiceVetorial
from iguia_ai.solicitacoes import solicitacao_de_dados
from testes.test_consulta_contextualizada import dados_solicitacao
from testes.test_recuperacao import criar_chunk, criar_modelo_falso, metadados_modelo


class TipoSdkFalso:
    def __init__(self, **campos):
        self.__dict__.update(campos)


def resposta_google_falsa(texto="  Orientação literal.  ", motivo="STOP", uso=None, partes=None):
    if uso is None:
        uso = SimpleNamespace(
            prompt_token_count=23, candidates_token_count=5,
            thoughts_token_count=7, total_token_count=35, cached_content_token_count=3,
        )
    candidato = SimpleNamespace(
        finish_reason=motivo,
        content=SimpleNamespace(parts=[SimpleNamespace(text=texto, thought=False)] if partes is None else partes),
    )
    return SimpleNamespace(
        candidates=[candidato], usage_metadata=uso,
        model_version="modelo-efetivamente-retornado", prompt_feedback=None,
        automatic_function_calling_history=None,
    )


class TestesClienteGemini(unittest.TestCase):
    def setUp(self):
        ambiente_controlado = patch.dict(os.environ, {"GEMINI_HABILITADO": "true"}, clear=True)
        ambiente_controlado.start()
        self.addCleanup(ambiente_controlado.stop)
        loader = patch("iguia_ai.configuracao.gemini.carregar_ambiente", return_value=False)
        loader.start()
        self.addCleanup(loader.stop)
        self.configuracao = ConfiguracaoGemini(chave_api="chave-ficticia", modelo="modelo-ficticio")
        self.cliente = ClienteGemini(self.configuracao)
        self.sdk = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock(return_value=resposta_google_falsa())),
            close=Mock(),
        )
        tipos = ModuleType("google.genai.types")
        for nome in ("HttpOptions", "HttpRetryOptions", "GenerateContentConfig", "AutomaticFunctionCallingConfig"):
            setattr(tipos, nome, TipoSdkFalso)
        genai = ModuleType("google.genai")
        genai.types = tipos
        genai.Client = Mock(return_value=self.sdk)
        google = ModuleType("google")
        google.genai = genai
        self.criar_sdk = genai.Client
        sdk_controlado = patch.dict("sys.modules", {"google": google, "google.genai": genai, "google.genai.types": tipos})
        sdk_controlado.start()
        self.addCleanup(sdk_controlado.stop)
        self.prompt = PromptLlm("orientacao", "1", "Instruções da tarefa.", '  Entrada com "citação".\n  ')
        self.parametros = ParametrosGeracao(temperatura=0.2, limite_tokens_saida=256)

    def test_gemini_desabilitado_nao_constroi_sdk_nem_envia_requisicao(self):
        with patch.dict(os.environ, {"GEMINI_HABILITADO": "false"}), self.assertRaisesRegex(ErroGeracaoLlm, "desabilitado") as falha:
            self.cliente.gerar(self.prompt, self.parametros)
        self.assertEqual(falha.exception.categoria, "configuracao")
        self.assertEqual(self.cliente.chamadas_api, 0)
        self.criar_sdk.assert_not_called()
        self.sdk.models.generate_content.assert_not_called()

    def test_desabilitar_gemini_bloqueia_tambem_cliente_sdk_ja_preparado(self):
        self.cliente.gerar(self.prompt, self.parametros)
        self.sdk.models.generate_content.reset_mock()
        with patch.dict(os.environ, {"GEMINI_HABILITADO": "false"}), self.assertRaisesRegex(ErroGeracaoLlm, "desabilitado"):
            self.cliente.gerar(self.prompt, self.parametros)
        self.assertEqual(self.cliente.chamadas_api, 1)
        self.sdk.models.generate_content.assert_not_called()

    def test_bloqueio_gemini_impede_carga_direta_do_sdk(self):
        with patch.dict(os.environ, {"GEMINI_HABILITADO": "false"}), self.assertRaisesRegex(ErroGeracaoLlm, "desabilitado"):
            self.cliente._carregar_cliente()
        self.criar_sdk.assert_not_called()
        self.assertEqual(self.cliente.chamadas_api, 0)

    def test_uma_chamada_textual_preserva_prompt_sem_tools_retries_ou_vertex(self):
        resposta = self.cliente.gerar(self.prompt, self.parametros)
        self.assertEqual(resposta.texto, "  Orientação literal.  ")
        self.assertEqual(resposta.modelo, "modelo-efetivamente-retornado")
        self.assertEqual(resposta.motivo_finalizacao, "STOP")
        self.assertFalse(self.cliente.simulado)
        self.assertEqual(self.cliente.chamadas_api, 1)
        self.sdk.models.generate_content.assert_called_once()
        chamada = self.sdk.models.generate_content.call_args.kwargs
        self.assertEqual(chamada["contents"], self.prompt.entrada)
        self.assertEqual(chamada["model"], "modelo-ficticio")
        self.assertEqual(chamada["config"].system_instruction, self.prompt.instrucoes)
        self.assertEqual(chamada["config"].temperature, 0.2)
        self.assertEqual(chamada["config"].max_output_tokens, 256)
        self.assertEqual(chamada["config"].candidate_count, 1)
        self.assertTrue(chamada["config"].automatic_function_calling.disable)
        self.assertFalse(getattr(chamada["config"], "tools", None))
        opcoes = self.criar_sdk.call_args.kwargs
        self.assertEqual(opcoes["api_key"], "chave-ficticia")
        self.assertIs(opcoes["vertexai"], False)
        self.assertEqual(opcoes["http_options"].timeout, 30000)
        self.assertEqual(opcoes["http_options"].retry_options.attempts, 1)

    def test_usage_do_provedor_separa_pensamento_sem_somar_cache_novamente(self):
        resposta = self.cliente.gerar(self.prompt, self.parametros)
        self.assertEqual(resposta.tokens_entrada, 23)
        self.assertEqual(resposta.tokens_saida, 5)
        self.assertEqual(resposta.tokens_pensamento, 7)
        self.assertEqual(resposta.tokens_total, 35)

    def test_texto_de_pensamento_nao_e_entregue_como_resposta(self):
        partes = [
            SimpleNamespace(text="PENSAMENTO_INTERNO", thought=True),
            SimpleNamespace(text="  Texto visível.", thought=False),
            SimpleNamespace(text="\nContinuação.  ", thought=False),
        ]
        self.sdk.models.generate_content.return_value = resposta_google_falsa(partes=partes)
        resposta = self.cliente.gerar(self.prompt, self.parametros)
        self.assertEqual(resposta.texto, "  Texto visível.\nContinuação.  ")
        self.assertNotIn("PENSAMENTO_INTERNO", resposta.texto)

    def test_usage_ausente_nao_vira_estimativa_ou_zero(self):
        resposta_sdk = resposta_google_falsa()
        resposta_sdk.usage_metadata = None
        self.sdk.models.generate_content.return_value = resposta_sdk
        resposta = self.cliente.gerar(self.prompt, self.parametros)
        self.assertIsNone(resposta.tokens_entrada)
        self.assertIsNone(resposta.tokens_saida)
        self.assertIsNone(resposta.tokens_pensamento)
        self.assertIsNone(resposta.tokens_total)

    def test_bloqueio_vazio_e_truncamento_rejeitados_preservam_usage_sem_retry(self):
        bloqueada = resposta_google_falsa()
        bloqueada.prompt_feedback = SimpleNamespace(block_reason="SAFETY")
        sem_candidato = resposta_google_falsa()
        sem_candidato.candidates = []
        respostas = (bloqueada, sem_candidato, resposta_google_falsa(texto=" \n "), resposta_google_falsa(motivo="MAX_TOKENS"))
        for resposta_sdk in respostas:
            with self.subTest(resposta=resposta_sdk):
                self.sdk.models.generate_content.reset_mock()
                self.sdk.models.generate_content.return_value = resposta_sdk
                with self.assertRaises(ErroGeracaoLlm) as falha:
                    self.cliente.gerar(self.prompt, self.parametros)
                erro = falha.exception
                self.assertEqual(erro.modelo, "modelo-efetivamente-retornado")
                self.assertEqual(erro.tokens_entrada, 23)
                self.assertEqual(erro.tokens_saida, 5)
                self.assertEqual(erro.tokens_pensamento, 7)
                self.assertEqual(erro.tokens_total, 35)
                self.sdk.models.generate_content.assert_called_once()
        self.assertEqual(self.cliente.chamadas_api, len(respostas))

    def test_resposta_com_ferramenta_e_rejeitada_preservando_usage(self):
        self.sdk.models.generate_content.return_value = resposta_google_falsa(
            partes=[SimpleNamespace(text=None, function_call=SimpleNamespace(name="ferramenta_inesperada"))],
        )
        with self.assertRaises(ErroGeracaoLlm) as falha:
            self.cliente.gerar(self.prompt, self.parametros)
        self.assertEqual(falha.exception.tokens_total, 35)
        self.assertEqual(self.cliente.chamadas_api, 1)

    def test_falha_externa_nao_expoe_chave_ou_url_e_nao_e_retentada(self):
        self.sdk.models.generate_content.side_effect = RuntimeError("https://api.invalid/?key=chave-ficticia")
        with self.assertRaises(ErroGeracaoLlm) as falha:
            self.cliente.gerar(self.prompt, self.parametros)
        self.assertNotIn("chave-ficticia", str(falha.exception))
        self.assertNotIn("https://", str(falha.exception))
        self.assertIsNone(falha.exception.tokens_total)
        self.assertEqual(self.cliente.chamadas_api, 1)
        self.sdk.models.generate_content.assert_called_once()

    def test_falhas_timeout_conexao_e_provedor_possuem_categorias_sem_expor_detalhes(self):
        for erro, categoria in (
            (TimeoutError("URL privada com chave-ficticia"), "timeout"),
            (ConnectionError("URL privada com chave-ficticia"), "conexao"),
            (RuntimeError("URL privada com chave-ficticia"), "llm"),
        ):
            self.sdk.models.generate_content.reset_mock()
            self.sdk.models.generate_content.side_effect = erro
            with self.subTest(categoria=categoria), self.assertRaises(ErroGeracaoLlm) as falha:
                self.cliente.gerar(self.prompt, self.parametros)
            self.assertEqual(falha.exception.categoria, categoria)
            self.assertNotIn("chave-ficticia", str(falha.exception))
            self.assertNotIn("URL privada", str(falha.exception))
            self.sdk.models.generate_content.assert_called_once()

    def test_http_429_preserva_codigo_e_maior_espera_publica_sem_repetir_chamada(self):
        erro_sdk = RuntimeError("https://api.invalid/?key=chave-ficticia")
        erro_sdk.code = 429
        erro_sdk.response = SimpleNamespace(headers={"Retry-After": "30", "Authorization": "segredo-interno"})
        erro_sdk.details = {"error": {"message": "chave-ficticia", "details": [
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "45.5s"},
        ]}}
        self.sdk.models.generate_content.side_effect = erro_sdk
        with self.assertRaises(ErroGeracaoLlm) as capturado:
            self.cliente.gerar(self.prompt, self.parametros)
        erro = capturado.exception
        self.assertEqual(erro.codigo_http, 429)
        self.assertEqual(erro.espera_recomendada_segundos, 45.5)
        self.assertEqual(erro.categoria, "llm")
        self.assertEqual(str(erro), "A chamada Gemini falhou (HTTP 429).")
        self.assertNotIn("segredo", repr(erro))
        self.assertNotIn("chave-ficticia", repr(erro))
        self.assertIsNone(erro.tokens_total)
        self.sdk.models.generate_content.assert_called_once()

    def test_http_autenticacao_requisicao_e_servidor_conservam_codigo_sanitizado(self):
        for codigo in (400, 401, 403, 404, 408, 500, 502, 503, 504):
            with self.subTest(codigo=codigo):
                erro_sdk = RuntimeError("Erro com chave-ficticia e URL privada.")
                erro_sdk.code = codigo
                self.sdk.models.generate_content.reset_mock()
                self.sdk.models.generate_content.side_effect = erro_sdk
                with self.assertRaises(ErroGeracaoLlm) as capturado:
                    self.cliente.gerar(self.prompt, self.parametros)
                self.assertEqual(capturado.exception.codigo_http, codigo)
                self.assertIsNone(capturado.exception.espera_recomendada_segundos)
                self.assertNotIn("chave-ficticia", str(capturado.exception))
                self.sdk.models.generate_content.assert_called_once()

    def test_header_numerico_sem_retryinfo_e_preservado(self):
        erro_sdk = RuntimeError("Detalhes privados.")
        erro_sdk.code = 429
        erro_sdk.response = SimpleNamespace(headers={"retry-after": "60"})
        self.sdk.models.generate_content.side_effect = erro_sdk
        with self.assertRaises(ErroGeracaoLlm) as capturado:
            self.cliente.gerar(self.prompt, self.parametros)
        self.assertEqual(capturado.exception.espera_recomendada_segundos, 60.0)

    def test_metadados_invalidos_de_espera_e_codigo_nao_entram_na_telemetria(self):
        for valor in ("nan", "inf", "-1", "chave-ficticia", True, {}):
            with self.subTest(valor=valor):
                erro_sdk = RuntimeError("URL privada com chave-ficticia")
                erro_sdk.code = "429 com chave-ficticia"
                erro_sdk.response = SimpleNamespace(headers={"Retry-After": valor})
                erro_sdk.details = {"error": {"details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "inf s"},
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": valor},
                ]}}
                self.sdk.models.generate_content.side_effect = erro_sdk
                with self.assertRaises(ErroGeracaoLlm) as capturado:
                    self.cliente.gerar(self.prompt, self.parametros)
                self.assertIsNone(capturado.exception.codigo_http)
                self.assertIsNone(capturado.exception.espera_recomendada_segundos)
                self.assertNotIn("chave-ficticia", str(capturado.exception))

    def test_chamada_registrada_expoe_codigo_e_espera_e_sucesso_nao_inventa_valores(self):
        erro_sdk = RuntimeError("URL privada com chave-ficticia")
        erro_sdk.code = 429
        erro_sdk.response = SimpleNamespace(headers={"Retry-After": "15"})
        self.sdk.models.generate_content.side_effect = erro_sdk
        registro = {"llm_calls": 0, "chamadas_llm": []}
        with self.assertRaises(ErroGeracaoLlm):
            chamar_llm(self.cliente, self.prompt, self.parametros, registro)
        chamada = registro["chamadas_llm"][0]
        self.assertEqual(chamada["codigo_http"], 429)
        self.assertEqual(chamada["espera_recomendada_segundos"], 15.0)
        self.assertEqual(chamada["status"], "erro")
        self.assertNotIn("chave-ficticia", str(chamada))
        self.sdk.models.generate_content.side_effect = None
        chamar_llm(self.cliente, self.prompt, self.parametros, registro)
        sucesso = registro["chamadas_llm"][1]
        self.assertIsNone(sucesso["codigo_http"])
        self.assertIsNone(sucesso["espera_recomendada_segundos"])
        self.assertEqual(sucesso["status"], "sucesso")
        self.assertEqual(registro["llm_calls"], 2)

    def test_limite_local_bloqueia_envio_sem_truncar_ou_construir_sdk(self):
        limite = len(self.prompt.instrucoes) + len(self.prompt.entrada) - 1
        cliente = ClienteGemini(replace(self.configuracao, limite_caracteres_entrada=limite))
        original = self.prompt.entrada
        with self.assertRaises(ErroGeracaoLlm):
            cliente.gerar(self.prompt, self.parametros)
        self.assertEqual(self.prompt.entrada, original)
        self.assertEqual(cliente.chamadas_api, 0)
        self.criar_sdk.assert_not_called()
        self.sdk.models.generate_content.assert_not_called()

    def test_encerrar_sem_uso_nao_constroi_sdk_e_uso_encerrado_fecha_cliente(self):
        self.cliente.encerrar()
        self.criar_sdk.assert_not_called()
        self.cliente.gerar(self.prompt, self.parametros)
        self.cliente.encerrar()
        self.sdk.close.assert_called_once()

    def preparar_rag(self):
        modelo = criar_modelo_falso(limite_tokens=2048)
        chunks = (criar_chunk("chunk_a"), criar_chunk("chunk_b"))
        indice = IndiceVetorial(chunks, np.array([[0.6, 0.8], [0.0, 1.0]], dtype=np.float32), metadados_modelo(modelo))
        return modelo, indice, solicitacao_de_dados(dados_solicitacao())

    def test_a1_a2_usam_mesmo_prompt_final_e_somente_hipotese_no_embedding_a2(self):
        modelo, indice, solicitacao = self.preparar_rag()
        self.sdk.models.generate_content.side_effect = [
            resposta_google_falsa("Orientação final."),
            resposta_google_falsa("HIPOTESE_EXCLUSIVA"),
            resposta_google_falsa("Orientação final."),
        ]
        a1 = executar_arquitetura(solicitacao, modelo, indice, self.cliente)
        a2 = executar_arquitetura(solicitacao, modelo, indice, self.cliente, arquitetura=ArquiteturaRag.A2_HYDE)
        chamadas = self.sdk.models.generate_content.call_args_list
        self.assertEqual(a1["status"], "sucesso")
        self.assertEqual(a2["status"], "sucesso")
        self.assertEqual(a1["llm_calls"], 1)
        self.assertEqual(a2["llm_calls"], 2)
        self.assertEqual(self.cliente.chamadas_api, 3)
        self.assertEqual(chamadas[0].kwargs["contents"], chamadas[2].kwargs["contents"])
        self.assertEqual(chamadas[0].kwargs["config"].system_instruction, chamadas[2].kwargs["config"].system_instruction)
        self.assertNotIn("HIPOTESE_EXCLUSIVA", chamadas[2].kwargs["contents"])
        self.assertEqual([chamada.args[0] for chamada in modelo.modelo.encode.call_args_list], [[construir_consulta(solicitacao)], ["HIPOTESE_EXCLUSIVA"]])
        self.assertEqual(a2["input_tokens"], 46)
        self.assertEqual(a2["output_tokens"], 10)
        self.assertEqual(a2["total_tokens"], 70)

    def test_total_informado_pelo_provedor_prevalece_sobre_soma_das_parcelas(self):
        modelo, indice, solicitacao = self.preparar_rag()
        resposta = resposta_google_falsa()
        resposta.usage_metadata.total_token_count = 41
        self.sdk.models.generate_content.return_value = resposta
        registro = executar_arquitetura(solicitacao, modelo, indice, self.cliente)
        self.assertEqual(registro["total_tokens"], 41)
        resposta.usage_metadata.prompt_token_count = None
        resposta.usage_metadata.candidates_token_count = None
        resposta.usage_metadata.thoughts_token_count = None
        registro = executar_arquitetura(solicitacao, modelo, indice, self.cliente)
        self.assertEqual(registro["total_tokens"], 41)
        self.assertIsNone(registro["input_tokens"])
        self.assertIsNone(registro["output_tokens"])

    def test_total_e_calculado_sem_provedor_apenas_quando_todas_parcelas_conhecidas(self):
        modelo, indice, solicitacao = self.preparar_rag()
        resposta = resposta_google_falsa()
        resposta.usage_metadata.total_token_count = None
        self.sdk.models.generate_content.return_value = resposta
        registro = executar_arquitetura(solicitacao, modelo, indice, self.cliente)
        self.assertEqual(registro["total_tokens"], 35)
        resposta.usage_metadata.thoughts_token_count = None
        registro = executar_arquitetura(solicitacao, modelo, indice, self.cliente)
        self.assertIsNone(registro["total_tokens"])

    def test_erro_final_preserva_hipotese_e_usage_informado_da_resposta_rejeitada(self):
        modelo, indice, solicitacao = self.preparar_rag()
        self.sdk.models.generate_content.side_effect = [
            resposta_google_falsa("Hipótese para busca."), resposta_google_falsa("Orientação parcial.", motivo="MAX_TOKENS"),
        ]
        registro = executar_arquitetura(solicitacao, modelo, indice, self.cliente, arquitetura=ArquiteturaRag.A2_HYDE)
        self.assertEqual(registro["status"], "erro")
        self.assertIsNone(registro["generated_response"])
        self.assertEqual(registro["llm_calls"], 2)
        self.assertEqual(registro["retrieval_calls"], 1)
        self.assertEqual(registro["input_tokens"], 46)
        self.assertEqual(registro["output_tokens"], 10)
        self.assertEqual(registro["total_tokens"], 70)
        self.assertEqual(registro["chamadas_llm"][1]["status"], "erro")
        self.assertEqual(registro["chamadas_llm"][1]["tokens_pensamento"], 7)
        self.assertEqual(registro["chamadas_llm"][1]["motivo_finalizacao"], "MAX_TOKENS")


if __name__ == "__main__":
    unittest.main()
