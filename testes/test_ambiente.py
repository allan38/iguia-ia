import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from iguia_ai.configuracao import ambiente
from iguia_ai.configuracao.ambiente import carregar_ambiente
from iguia_ai.configuracao.gemini import carregar_configuracao_gemini


class TestesArquivoAmbiente(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.caminho = self.raiz / ".env"
        self.ambiente_controlado = patch.dict(os.environ, {}, clear=True)
        self.ambiente_controlado.start()
        self.addCleanup(self.ambiente_controlado.stop)

    def test_arquivo_controlado_preserva_ambiente_existente_e_valores_literais(self):
        self.caminho.write_text(
            "GEMINI_API_KEY=chave-ficticia-arquivo\nGEMINI_MODEL=modelo-arquivo\n"
            "VALOR_LITERAL=prefixo_${OUTRA_VARIAVEL}\n",
            encoding="utf-8",
        )
        os.environ.update(GEMINI_API_KEY="chave-ficticia-ambiente", OUTRA_VARIAVEL="nao_expandir")
        self.assertTrue(carregar_ambiente(self.caminho))
        self.assertEqual(os.environ["GEMINI_API_KEY"], "chave-ficticia-ambiente")
        self.assertEqual(os.environ["GEMINI_MODEL"], "modelo-arquivo")
        self.assertEqual(os.environ["VALOR_LITERAL"], "prefixo_${OUTRA_VARIAVEL}")

    def test_caminho_padrao_e_explicito_na_raiz_sem_depender_do_diretorio_atual(self):
        carregar = Mock(return_value=True)
        esperado = Path(ambiente.__file__).resolve().parents[3] / ".env"
        self.assertEqual(ambiente.CAMINHO_AMBIENTE, esperado)
        self.caminho.write_text("GEMINI_MODEL=modelo-ficticio\n", encoding="utf-8")
        with (
            patch.object(ambiente, "CAMINHO_AMBIENTE", self.caminho),
            patch.dict("sys.modules", {"dotenv": SimpleNamespace(load_dotenv=carregar)}),
            patch("os.getcwd", return_value=str(self.raiz)),
        ):
            carregar_ambiente()
        carregar.assert_called_once()
        opcoes = carregar.call_args.kwargs
        caminho = opcoes.get("dotenv_path", carregar.call_args.args[0] if carregar.call_args.args else None)
        self.assertEqual(Path(caminho), self.caminho)
        self.assertIs(opcoes["override"], False)
        self.assertIs(opcoes["interpolate"], False)

    def test_arquivo_ausente_nao_modifica_ambiente_controlado(self):
        os.environ["GEMINI_MODEL"] = "modelo-ambiente"
        self.assertFalse(carregar_ambiente(self.raiz / "nao_existe.env"))
        self.assertEqual(dict(os.environ), {"GEMINI_MODEL": "modelo-ambiente"})


class TestesConfiguracaoGemini(unittest.TestCase):
    def setUp(self):
        ambiente_controlado = patch.dict(
            os.environ, {"GEMINI_API_KEY": "chave-ficticia", "GEMINI_MODEL": "modelo-ficticio", "GEMINI_HABILITADO": "true"}, clear=True,
        )
        ambiente_controlado.start()
        self.addCleanup(ambiente_controlado.stop)
        loader = patch("iguia_ai.configuracao.gemini.carregar_ambiente", return_value=False)
        loader.start()
        self.addCleanup(loader.stop)

    def test_configuracao_preserva_modelo_explicito_e_oculta_chave(self):
        configuracao = carregar_configuracao_gemini(modelo="modelo-escolhido-no-argumento")
        self.assertEqual(configuracao.modelo, "modelo-escolhido-no-argumento")
        self.assertEqual(configuracao.tempo_limite_ms, 30000)
        self.assertEqual(configuracao.limite_caracteres_entrada, 60000)
        self.assertEqual(configuracao.parametros.temperatura, 0)
        self.assertEqual(configuracao.parametros.limite_tokens_saida, 1024)
        self.assertNotIn("chave-ficticia", repr(configuracao))
        with self.assertRaises(FrozenInstanceError):
            configuracao.modelo = "modelo-alterado"

    def test_gemini_exige_habilitacao_explicita_mesmo_com_chave_configurada(self):
        for valor in ("false", "", "0", "invalido"):
            with self.subTest(valor=valor), patch.dict(os.environ, {"GEMINI_HABILITADO": valor}), self.assertRaisesRegex(ValueError, "desabilitado"):
                carregar_configuracao_gemini()
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "desabilitado"):
            carregar_configuracao_gemini()

    def test_modelo_e_chave_sao_obrigatorios_sem_escolha_automatica(self):
        for campo in ("GEMINI_MODEL", "GEMINI_API_KEY"):
            with self.subTest(campo=campo), patch.dict(os.environ, {campo: ""}), self.assertRaises(ValueError):
                carregar_configuracao_gemini()

    def test_parametros_do_ambiente_controlam_timeout_entrada_e_saida(self):
        os.environ.update(
            GEMINI_TIMEOUT_MS="7000", GEMINI_MAX_INPUT_CHARS="9000",
            GEMINI_TEMPERATURE="0.2", GEMINI_MAX_OUTPUT_TOKENS="256",
        )
        configuracao = carregar_configuracao_gemini()
        self.assertEqual(configuracao.tempo_limite_ms, 7000)
        self.assertEqual(configuracao.limite_caracteres_entrada, 9000)
        self.assertEqual(configuracao.parametros.temperatura, 0.2)
        self.assertEqual(configuracao.parametros.limite_tokens_saida, 256)

    def test_configuracoes_invalidas_falham_sem_expor_chave(self):
        invalidos = (
            ("GEMINI_TIMEOUT_MS", "0"), ("GEMINI_MAX_INPUT_CHARS", "-1"),
            ("GEMINI_MAX_OUTPUT_TOKENS", "0"), ("GEMINI_TEMPERATURE", "nan"),
            ("GEMINI_TIMEOUT_MS", "valor-invalido"),
        )
        for campo, valor in invalidos:
            with self.subTest(campo=campo), patch.dict(os.environ, {campo: valor}), self.assertRaises(ValueError) as falha:
                carregar_configuracao_gemini()
            self.assertNotIn("chave-ficticia", str(falha.exception))


if __name__ == "__main__":
    unittest.main()
