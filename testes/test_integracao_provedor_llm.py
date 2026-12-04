"""Integracao local dos provedores, sem acesso a rede ou credenciais reais."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from iguia_ai.configuracao.groq import ConfiguracaoGroq
from iguia_ai.experimentos import executar_recuperacao
from iguia_ai.experimentos.comparar_recuperacao import gerar_comparacao


class TestesIntegracaoProvedorLlm(unittest.TestCase):
    def preparar(self):
        from testes.test_experimento_recuperacao import TestesComandoExperimento

        base = TestesComandoExperimento("test_cli_a1_executa_busca_sem_preparar_gemini")
        self.addCleanup(base.doCleanups)
        base.setUp()
        return base

    def test_a2_groq_usa_sdk_com_transporte_falso_e_retentativa_sem_gemini(self):
        import httpx
        from groq import Groq

        base = self.preparar()
        base.executar(extras=("--saida", str(base.saida)))
        a1_antes = base.saida.read_bytes()
        saida_a2 = base.raiz / "A2_groq.jsonl"
        requisicoes = []

        def responder(requisicao):
            self.assertEqual(requisicao.url.host, "api.groq.com")
            self.assertEqual(requisicao.url.path, "/openai/v1/chat/completions")
            dados = json.loads(requisicao.content)
            requisicoes.append(dados)
            if len(requisicoes) == 1:
                return httpx.Response(429, headers={"retry-after": "0"}, json={
                    "error": {"message": "Detalhe privado ficticio; nao registrar.", "type": "rate_limit_error"},
                })
            return httpx.Response(200, json={
                "id": "resposta-falsa", "object": "chat.completion", "created": 0,
                "model": "openai/gpt-oss-120b",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": "  Hipotese literal.\n",
                    "reasoning": "Raciocinio ficticio separado, fora do embedding.",
                }}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30,
                          "completion_tokens_details": {"reasoning_tokens": 4}},
            })

        sdk = Groq(api_key="chave-ficticia-exclusiva-transporte-local", max_retries=0,
                   http_client=httpx.Client(transport=httpx.MockTransport(responder)))
        self.addCleanup(sdk.close)
        configuracao = ConfiguracaoGroq("chave-ficticia-exclusiva-transporte-local", "openai/gpt-oss-120b",
                                      esforco_raciocinio="low")
        console = io.StringIO()
        with (
            patch("sys.argv", base.argumentos("A2", "--provedor", "groq", "--saida", str(saida_a2))),
            patch.object(executar_recuperacao, "carregar_configuracao_llm", return_value=configuracao),
            patch.object(executar_recuperacao, "carregar_pgvector_configurado", return_value=base.indice),
            patch.object(executar_recuperacao, "EmbeddingsBge", return_value=base.modelo),
            patch("groq.Groq", return_value=sdk) as criar_groq,
            patch("iguia_ai.geracao.provedores.ClienteGemini", side_effect=AssertionError("Gemini proibido.")) as gemini,
            patch("iguia_ai.experimentos.retentativas.sleep") as dormir,
            patch("socket.socket.connect", side_effect=AssertionError("Rede proibida.")),
            redirect_stdout(console),
        ):
            executar_recuperacao.principal()
        gemini.assert_not_called()
        criar_groq.assert_called_once()
        self.assertEqual(criar_groq.call_args.kwargs["max_retries"], 0)
        dormir.assert_called_once_with(30.0)
        self.assertEqual(len(requisicoes), 3)
        for requisicao in requisicoes:
            self.assertEqual(requisicao["model"], "openai/gpt-oss-120b")
            self.assertFalse(requisicao["include_reasoning"])
            self.assertEqual(requisicao["reasoning_effort"], "low")
            self.assertEqual([mensagem["role"] for mensagem in requisicao["messages"]], ["system", "user"])
        registros = [json.loads(linha) for linha in saida_a2.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(registro["status"] == "sucesso" for registro in registros))
        self.assertTrue(all(registro["provedor_llm"] == "groq" for registro in registros))
        self.assertEqual(registros[0]["llm_calls"], 2)
        self.assertEqual(registros[1]["input_tokens"], 20)
        self.assertEqual(registros[1]["output_tokens"], 6)
        self.assertEqual(registros[1]["thought_tokens"], 4)
        self.assertEqual(registros[1]["total_tokens"], 30)
        self.assertTrue(all(registro["texto_efetivo_busca"] == "  Hipotese literal.\n" for registro in registros))
        self.assertNotIn("Detalhe privado ficticio", saida_a2.read_text(encoding="utf-8"))
        self.assertNotIn(configuracao.chave_api, saida_a2.read_text(encoding="utf-8"))
        self.assertEqual(base.saida.read_bytes(), a1_antes)
        comparacao = gerar_comparacao(base.saida, saida_a2, base.raiz / "comparacao_groq")
        self.assertEqual(comparacao["resumo"]["comparacao_principal"]["quantidade_pares_sucesso"], 2)
        self.assertEqual(comparacao["resumo"]["controle_experimental"]["configuracao_hyde"]["provedor"], "groq")

    def test_groq_sem_chave_nao_tenta_gemini_nem_prepara_dependencias(self):
        base = self.preparar()
        with (
            patch("sys.argv", base.argumentos("A2", "--provedor", "groq", "--saida", str(base.raiz / "A2.jsonl"))),
            patch("iguia_ai.configuracao.llm.carregar_ambiente", return_value=False),
            patch("iguia_ai.configuracao.groq.carregar_ambiente", return_value=False),
            patch.dict("os.environ", {"GROQ_MODEL": "openai/gpt-oss-120b", "GROQ_API_KEY": "",
                                      "GEMINI_API_KEY": "chave-ficticia-nao-usar", "GEMINI_HABILITADO": "false"}),
            patch.object(executar_recuperacao, "criar_cliente_llm") as criar_cliente,
            patch.object(executar_recuperacao, "EmbeddingsBge") as modelo,
            patch.object(executar_recuperacao, "carregar_pgvector_configurado") as indice,
            patch("sys.stderr", new=io.StringIO()),
            self.assertRaises(SystemExit) as erro,
        ):
            executar_recuperacao.principal()
        self.assertEqual(erro.exception.code, 2)
        criar_cliente.assert_not_called()
        modelo.assert_not_called()
        indice.assert_not_called()


if __name__ == "__main__":
    unittest.main()
