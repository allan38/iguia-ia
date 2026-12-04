"""Adaptador Groq validado com SDK simulado, sem chamadas externas."""

import os
import unittest
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from iguia_ai.configuracao.groq import ConfiguracaoGroq, carregar_configuracao_groq
from iguia_ai.geracao.cliente import ErroGeracaoLlm, ParametrosGeracao, PromptLlm
from iguia_ai.geracao.execucao import chamar_llm
from iguia_ai.geracao.groq import ClienteGroq


def resposta_groq_falsa(texto="  Hipotese literal.\n ", motivo="stop", uso=None):
    if uso is None:
        uso = SimpleNamespace(prompt_tokens=20, completion_tokens=7, total_tokens=27)
    return SimpleNamespace(
        model="modelo-retornado",
        usage=uso,
        choices=[SimpleNamespace(
            finish_reason=motivo,
            message=SimpleNamespace(content=texto, role="assistant", tool_calls=None, function_call=None, refusal=None),
        )],
    )


class TestesConfiguracaoGroq(unittest.TestCase):
    def setUp(self):
        ambiente = patch.dict(os.environ, {}, clear=True)
        ambiente.start()
        self.addCleanup(ambiente.stop)
        carregamento = patch("iguia_ai.configuracao.groq.carregar_ambiente", return_value=False)
        self.carregar_ambiente = carregamento.start()
        self.addCleanup(carregamento.stop)

    def test_carrega_somente_variaveis_groq_sem_modelo_implicito(self):
        os.environ.update({
            "GROQ_API_KEY": "segredo-ficticio-groq", "GROQ_MODEL": "openai/gpt-oss-120b",
            "GROQ_TEMPERATURE": "0.2", "GROQ_MAX_OUTPUT_TOKENS": "512",
            "GROQ_TIMEOUT_MS": "45000", "GROQ_MAX_INPUT_CHARS": "2000",
            "GROQ_REASONING_EFFORT": "low", "GEMINI_API_KEY": "nao-usar", "GEMINI_MODEL": "nao-usar",
        })
        configuracao = carregar_configuracao_groq()
        self.assertEqual(configuracao.provedor, "groq")
        self.assertEqual(configuracao.modelo, "openai/gpt-oss-120b")
        self.assertEqual(configuracao.parametros, ParametrosGeracao(0.2, 512))
        self.assertEqual(configuracao.tempo_limite_ms, 45000)
        self.assertEqual(configuracao.limite_caracteres_entrada, 2000)
        self.assertEqual(configuracao.esforco_raciocinio, "low")
        self.assertFalse(configuracao.incluir_raciocinio)
        self.assertNotIn("segredo-ficticio", repr(configuracao))
        self.carregar_ambiente.assert_called_once()

    def test_modelo_cli_prevalece_e_ausencia_nao_usa_gemini(self):
        os.environ.update({"GROQ_API_KEY": "segredo-ficticio", "GEMINI_MODEL": "nao-usar"})
        self.assertEqual(carregar_configuracao_groq("modelo-explicito").modelo, "modelo-explicito")
        with self.assertRaisesRegex(ValueError, "GROQ_MODEL"):
            carregar_configuracao_groq()

    def test_sem_chave_groq_nao_utiliza_chave_gemini(self):
        os.environ.update({"GROQ_MODEL": "modelo", "GEMINI_API_KEY": "segredo-ficticio"})
        with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
            carregar_configuracao_groq()

    def test_rejeita_configuracoes_invalidas_sem_expor_valores(self):
        os.environ.update({"GROQ_API_KEY": "segredo-ficticio", "GROQ_MODEL": "modelo"})
        for nome, valor in (
            ("GROQ_TIMEOUT_MS", "0"), ("GROQ_TIMEOUT_MS", "segredo-invalido"),
            ("GROQ_MAX_INPUT_CHARS", "-1"), ("GROQ_MAX_OUTPUT_TOKENS", "0"),
            ("GROQ_TEMPERATURE", "nan"), ("GROQ_TEMPERATURE", "3"),
            ("GROQ_TEMPERATURE", "segredo-invalido"), ("GROQ_REASONING_EFFORT", "none"),
        ):
            with self.subTest(campo=nome, valor=valor), patch.dict(os.environ, {nome: valor}):
                with self.assertRaises(ValueError) as falha:
                    carregar_configuracao_groq()
                self.assertNotIn("segredo-invalido", str(falha.exception))

    def test_dataclass_valida_tipos_de_limites_parametros_e_raciocinio(self):
        configuracao = ConfiguracaoGroq("segredo-ficticio", "modelo")
        for campos in (
            {"tempo_limite_ms": True}, {"limite_caracteres_entrada": 0},
            {"parametros": None}, {"esforco_raciocinio": False}, {"incluir_raciocinio": "false"},
        ):
            with self.subTest(campos=campos), self.assertRaises(ValueError):
                replace(configuracao, **campos)


class TestesClienteGroq(unittest.TestCase):
    def setUp(self):
        self.configuracao = ConfiguracaoGroq("segredo-ficticio-groq", "openai/gpt-oss-120b", esforco_raciocinio="low")
        self.cliente = ClienteGroq(self.configuracao)
        self.prompt = PromptLlm("hipotese_hyde", "1", "  Instrucoes literais.\n", '  Entrada "literal".\n ')
        self.parametros = ParametrosGeracao(0.0, 1024)
        self.sdk = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(return_value=resposta_groq_falsa()))),
            close=Mock(),
        )
        modulo = ModuleType("groq")
        modulo.Groq = Mock(return_value=self.sdk)
        self.criar_sdk = modulo.Groq
        simulacao = patch.dict("sys.modules", {"groq": modulo})
        simulacao.start()
        self.addCleanup(simulacao.stop)

    def test_uma_chamada_preserva_payload_e_desativa_retentativas_e_raciocinio_visivel(self):
        resposta = self.cliente.gerar(self.prompt, self.parametros)
        self.assertEqual(resposta.texto, "  Hipotese literal.\n ")
        self.assertEqual(resposta.modelo, "modelo-retornado")
        self.assertEqual(resposta.motivo_finalizacao, "STOP")
        self.assertEqual(self.cliente.chamadas_api, 1)
        self.assertEqual(self.cliente.provedor, "groq")
        self.assertFalse(self.cliente.simulado)
        self.criar_sdk.assert_called_once_with(
            api_key="segredo-ficticio-groq", base_url="https://api.groq.com", timeout=30.0, max_retries=0,
        )
        chamada = self.sdk.chat.completions.create.call_args.kwargs
        self.assertEqual(chamada, {
            "model": "openai/gpt-oss-120b",
            "messages": [{"role": "system", "content": self.prompt.instrucoes}, {"role": "user", "content": self.prompt.entrada}],
            "temperature": 0.0, "max_completion_tokens": 1024, "n": 1,
            "stream": False, "response_format": {"type": "text"},
            "include_reasoning": False, "reasoning_effort": "low",
        })
        self.assertEqual(self.cliente.parametros_publicos, {"incluir_raciocinio": False, "esforco_raciocinio": "low"})
        self.assertNotIn("segredo-ficticio", repr(self.cliente.parametros_publicos))

    def test_modelo_sem_raciocinio_nao_recebe_opcoes_especificas(self):
        cliente = ClienteGroq(ConfiguracaoGroq("segredo-ficticio", "modelo-sem-raciocinio"))
        cliente.gerar(self.prompt, self.parametros)
        chamada = self.sdk.chat.completions.create.call_args.kwargs
        self.assertNotIn("include_reasoning", chamada)
        self.assertNotIn("reasoning_effort", chamada)

    def test_gpt_oss_sem_esforco_configurado_oculta_raciocinio_sem_escolher_esforco(self):
        cliente = ClienteGroq(replace(self.configuracao, esforco_raciocinio=None))
        cliente.gerar(self.prompt, self.parametros)
        chamada = self.sdk.chat.completions.create.call_args.kwargs
        self.assertFalse(chamada["include_reasoning"])
        self.assertNotIn("reasoning_effort", chamada)

    def test_campo_reasoning_separado_nao_e_adicionado_ao_texto(self):
        resposta = resposta_groq_falsa()
        resposta.choices[0].message.reasoning = "raciocinio-nao-utilizado"
        self.sdk.chat.completions.create.return_value = resposta
        resultado = self.cliente.gerar(self.prompt, self.parametros)
        self.assertNotIn("raciocinio-nao-utilizado", resultado.texto)
        self.assertEqual(resultado.texto, resposta.choices[0].message.content)

    def test_uso_informado_e_ausencia_de_pensamento_preservados(self):
        resposta = self.cliente.gerar(self.prompt, self.parametros)
        self.assertEqual((resposta.tokens_entrada, resposta.tokens_saida, resposta.tokens_total), (20, 7, 27))
        self.assertIsNone(resposta.tokens_pensamento)

    def test_parcela_reasoning_nao_e_somada_duas_vezes_no_total(self):
        uso = SimpleNamespace(prompt_tokens=20, completion_tokens=7, total_tokens=None,
                              completion_tokens_details={"reasoning_tokens": 2})
        self.sdk.chat.completions.create.return_value = resposta_groq_falsa(uso=uso)
        registro = {"chamadas_llm": [], "llm_calls": 0}
        resposta = chamar_llm(self.cliente, self.prompt, self.parametros, registro)
        self.assertEqual((resposta.tokens_saida, resposta.tokens_pensamento), (5, 2))
        self.assertIsNone(resposta.tokens_total)
        chamada = registro["chamadas_llm"][0]
        self.assertEqual(sum(chamada[campo] for campo in ("tokens_entrada", "tokens_saida", "tokens_pensamento")), 27)

    def test_uso_ausente_ou_invalido_nao_vira_zero(self):
        respostas = (None, SimpleNamespace(prompt_tokens=True, completion_tokens=-1, total_tokens="27"))
        for uso in respostas:
            with self.subTest(uso=uso):
                resposta = resposta_groq_falsa()
                resposta.usage = uso
                self.sdk.chat.completions.create.return_value = resposta
                resultado = self.cliente.gerar(self.prompt, self.parametros)
                for campo in ("tokens_entrada", "tokens_saida", "tokens_pensamento", "tokens_total"):
                    self.assertIsNone(getattr(resultado, campo))

    def test_contagem_de_raciocinio_inconsistente_e_rejeitada(self):
        uso = SimpleNamespace(prompt_tokens=20, completion_tokens=1, total_tokens=21,
                              completion_tokens_details=SimpleNamespace(reasoning_tokens=2))
        self.sdk.chat.completions.create.return_value = resposta_groq_falsa(uso=uso)
        with self.assertRaisesRegex(ErroGeracaoLlm, "inconsistentes") as falha:
            self.cliente.gerar(self.prompt, self.parametros)
        self.assertEqual(falha.exception.tokens_entrada, 20)
        self.assertEqual(falha.exception.tokens_total, 21)
        self.assertIsNone(falha.exception.tokens_saida)
        self.assertEqual(self.cliente.chamadas_api, 1)

    def test_rejeita_vazio_truncamento_multiplas_respostas_ferramentas_e_recusa(self):
        com_ferramenta = resposta_groq_falsa()
        com_ferramenta.choices[0].message.tool_calls = [SimpleNamespace(id="ferramenta")]
        com_funcao = resposta_groq_falsa()
        com_funcao.choices[0].message.function_call = SimpleNamespace(name="ferramenta")
        recusada = resposta_groq_falsa()
        recusada.choices[0].message.refusal = "recusa"
        multiplas = resposta_groq_falsa()
        multiplas.choices *= 2
        sem_alternativas = resposta_groq_falsa()
        sem_alternativas.choices = []
        for resposta in (
            resposta_groq_falsa(texto=" \n "), resposta_groq_falsa(texto=["formato-invalido"]),
            resposta_groq_falsa(motivo="length"), resposta_groq_falsa(motivo="tool_calls"),
            resposta_groq_falsa(motivo="content_filter"), resposta_groq_falsa(motivo="segredo-invalido"),
            com_ferramenta, com_funcao, recusada, multiplas, sem_alternativas,
        ):
            with self.subTest(resposta=resposta):
                self.sdk.chat.completions.create.reset_mock()
                self.sdk.chat.completions.create.return_value = resposta
                with self.assertRaises(ErroGeracaoLlm) as falha:
                    self.cliente.gerar(self.prompt, self.parametros)
                self.assertEqual(falha.exception.tokens_entrada, 20)
                self.assertEqual(falha.exception.tokens_saida, 7)
                self.assertEqual(falha.exception.tokens_total, 27)
                self.assertNotIn("segredo-invalido", str(falha.exception))
                self.sdk.chat.completions.create.assert_called_once()

    def test_limite_local_ou_parametro_invalido_impede_chamada_sdk(self):
        cliente = ClienteGroq(replace(self.configuracao, limite_caracteres_entrada=1))
        with self.assertRaisesRegex(ErroGeracaoLlm, "limite local"):
            cliente.gerar(self.prompt, self.parametros)
        with self.assertRaises(ValueError):
            self.cliente.gerar(self.prompt, ParametrosGeracao(3, 10))
        self.criar_sdk.assert_not_called()
        self.assertEqual(cliente.chamadas_api, 0)

    def test_falhas_http_preservam_codigo_e_espera_sem_expor_headers_ou_segredos(self):
        for codigo in (400, 401, 403, 404, 408, 429, 500, 502, 503, 504):
            with self.subTest(codigo=codigo):
                erro = RuntimeError("https://api.invalid/?key=segredo-ficticio-groq")
                erro.status_code = codigo
                erro.response = SimpleNamespace(headers={"Retry-After": "45", "Authorization": "segredo-ficticio-groq"})
                self.sdk.chat.completions.create.reset_mock()
                self.sdk.chat.completions.create.side_effect = erro
                with self.assertRaises(ErroGeracaoLlm) as falha:
                    self.cliente.gerar(self.prompt, self.parametros)
                self.assertEqual(falha.exception.codigo_http, codigo)
                self.assertEqual(falha.exception.espera_recomendada_segundos, 45)
                self.assertNotIn("segredo-ficticio", str(falha.exception))
                self.assertNotIn("https://", str(falha.exception))
                self.assertIsNone(falha.exception.tokens_total)
                self.sdk.chat.completions.create.assert_called_once()

    def test_falhas_conexao_timeout_e_esperas_invalidas_sao_sanitizadas(self):
        for erro, categoria in ((TimeoutError("segredo"), "timeout"), (ConnectionError("segredo"), "conexao"), (RuntimeError("segredo"), "llm")):
            for espera in ("nan", "inf", "-1", "segredo", True):
                with self.subTest(tipo=type(erro).__name__, espera=espera):
                    erro.response = SimpleNamespace(headers={"retry-after": espera})
                    self.sdk.chat.completions.create.side_effect = erro
                    with self.assertRaises(ErroGeracaoLlm) as falha:
                        self.cliente.gerar(self.prompt, self.parametros)
                    self.assertEqual(falha.exception.categoria, categoria)
                    self.assertIsNone(falha.exception.espera_recomendada_segundos)
                    self.assertNotIn("segredo", str(falha.exception))

    def test_contador_telemetria_registra_erro_com_codigo_http(self):
        erro = RuntimeError("mensagem-privada")
        erro.status_code = 429
        self.sdk.chat.completions.create.side_effect = erro
        registro = {"chamadas_llm": [], "llm_calls": 0}
        with self.assertRaises(ErroGeracaoLlm):
            chamar_llm(self.cliente, self.prompt, self.parametros, registro)
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(registro["chamadas_llm"][0]["codigo_http"], 429)
        self.assertEqual(registro["chamadas_llm"][0]["status"], "erro")

    def test_cliente_so_e_criado_uma_vez_e_encerramento_e_explicito(self):
        self.cliente.gerar(self.prompt, self.parametros)
        self.cliente.gerar(self.prompt, self.parametros)
        self.criar_sdk.assert_called_once()
        self.assertEqual(self.cliente.chamadas_api, 2)
        self.cliente.encerrar()
        self.cliente.encerrar()
        self.sdk.close.assert_called_once()
        self.assertIsNone(self.cliente._cliente)

    def test_encerramento_com_falha_nao_expoe_credenciais(self):
        self.cliente.gerar(self.prompt, self.parametros)
        self.sdk.close.side_effect = RuntimeError("segredo-ficticio-groq")
        with self.assertRaises(OSError) as falha:
            self.cliente.encerrar()
        self.assertNotIn("segredo-ficticio", str(falha.exception))
        self.assertIsNone(self.cliente._cliente)


if __name__ == "__main__":
    unittest.main()
