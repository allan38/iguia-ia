"""Seleção explícita de LLM e bloqueio de Gemini, com clientes totalmente simulados."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from iguia_ai.configuracao.gemini import ConfiguracaoGemini
from iguia_ai.configuracao.groq import ConfiguracaoGroq
from iguia_ai.configuracao.llm import carregar_configuracao_llm, obter_provedor_llm
from iguia_ai.geracao.cliente import ErroGeracaoLlm, ParametrosGeracao
from iguia_ai.geracao.provedores import criar_cliente_llm


class TestesSelecaoProvedor(unittest.TestCase):
    def setUp(self):
        ambiente = patch.dict(os.environ, {}, clear=True)
        ambiente.start()
        self.addCleanup(ambiente.stop)
        for modulo in ("llm", "gemini", "groq"):
            loader = patch(f"iguia_ai.configuracao.{modulo}.carregar_ambiente", return_value=False)
            loader.start()
            self.addCleanup(loader.stop)

    def test_provedor_padrao_e_groq_sem_consultar_configuracao_gemini(self):
        configuracao = Mock()
        with (
            patch("iguia_ai.configuracao.llm.carregar_configuracao_groq", return_value=configuracao) as groq,
            patch("iguia_ai.configuracao.llm.carregar_configuracao_gemini") as gemini,
        ):
            self.assertEqual(obter_provedor_llm(), "groq")
            self.assertIs(carregar_configuracao_llm(modelo="modelo-explicito"), configuracao)
        groq.assert_called_once_with(modelo="modelo-explicito")
        gemini.assert_not_called()

    def test_chave_gemini_presente_nao_altera_provedor_padrao(self):
        os.environ.update(GEMINI_API_KEY="chave-ficticia", GEMINI_MODEL="modelo-gemini", GEMINI_HABILITADO="false")
        self.assertEqual(obter_provedor_llm(), "groq")

    def test_argumento_explicito_prevalece_e_provedor_invalido_e_rejeitado_sem_expo_lo(self):
        os.environ["PROVEDOR_LLM"] = "gemini"
        self.assertEqual(obter_provedor_llm("GROQ"), "groq")
        for valor in ("", "provedor-nao-suportado", "segredo-ficticio", 1, False):
            with self.subTest(valor=valor), self.assertRaises(ValueError) as erro:
                obter_provedor_llm(valor)
            self.assertNotIn("segredo-ficticio", str(erro.exception))

    def test_falha_groq_nao_tenta_gemini(self):
        with (
            patch("iguia_ai.configuracao.llm.carregar_configuracao_groq", side_effect=ValueError("Configuração Groq inválida.")) as groq,
            patch("iguia_ai.configuracao.llm.carregar_configuracao_gemini") as gemini,
            self.assertRaisesRegex(ValueError, "Groq"),
        ):
            carregar_configuracao_llm("groq")
        groq.assert_called_once()
        gemini.assert_not_called()

    def test_selecao_gemini_desabilitado_falha_antes_de_criar_cliente(self):
        os.environ.update(PROVEDOR_LLM="gemini", GEMINI_HABILITADO="false")
        with self.assertRaisesRegex(ValueError, "desabilitado"):
            carregar_configuracao_llm()


class TestesFabricaClienteLlm(unittest.TestCase):
    def setUp(self):
        ambiente = patch.dict(os.environ, {"GEMINI_HABILITADO": "false"}, clear=True)
        ambiente.start()
        self.addCleanup(ambiente.stop)
        loader = patch("iguia_ai.configuracao.gemini.carregar_ambiente", return_value=False)
        loader.start()
        self.addCleanup(loader.stop)

    def test_cliente_groq_e_criado_sem_instanciar_gemini(self):
        configuracao = ConfiguracaoGroq("chave-ficticia", "modelo-ficticio")
        cliente = Mock()
        with (
            patch("iguia_ai.geracao.provedores.ClienteGroq", return_value=cliente) as groq,
            patch("iguia_ai.geracao.provedores.ClienteGemini") as gemini,
        ):
            self.assertIs(criar_cliente_llm(configuracao), cliente)
        groq.assert_called_once_with(configuracao)
        gemini.assert_not_called()

    def test_erro_na_criacao_groq_nao_faz_fallback(self):
        configuracao = ConfiguracaoGroq("chave-ficticia", "modelo-ficticio")
        with (
            patch("iguia_ai.geracao.provedores.ClienteGroq", side_effect=ErroGeracaoLlm("Falha Groq.", modelo="modelo-ficticio")),
            patch("iguia_ai.geracao.provedores.ClienteGemini") as gemini,
            self.assertRaises(ErroGeracaoLlm),
        ):
            criar_cliente_llm(configuracao)
        gemini.assert_not_called()

    def test_gemini_desabilitado_e_bloqueado_mesmo_com_configuracao_construida_diretamente(self):
        configuracao = ConfiguracaoGemini("chave-ficticia", "modelo-ficticio")
        with patch("iguia_ai.geracao.provedores.ClienteGemini") as gemini, self.assertRaisesRegex(ValueError, "desabilitado"):
            criar_cliente_llm(configuracao)
        gemini.assert_not_called()

    def test_habilitacao_explicita_constroi_apenas_cliente_gemini_simulado(self):
        configuracao = ConfiguracaoGemini("chave-ficticia", "modelo-ficticio")
        with (
            patch.dict(os.environ, {"GEMINI_HABILITADO": "true"}),
            patch("iguia_ai.geracao.provedores.ClienteGemini", return_value=Mock()) as gemini,
            patch("iguia_ai.geracao.provedores.ClienteGroq") as groq,
        ):
            self.assertIs(criar_cliente_llm(configuracao), gemini.return_value)
        gemini.assert_called_once_with(configuracao)
        groq.assert_not_called()

    def test_configuracao_sem_provedor_conhecido_nao_e_aceita(self):
        with self.assertRaises(ValueError):
            criar_cliente_llm(SimpleNamespace(provedor="groq", parametros=ParametrosGeracao()))


if __name__ == "__main__":
    unittest.main()
