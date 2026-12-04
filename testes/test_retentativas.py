"""Retentativas controladas sem rede, modelos ou esperas reais."""

import errno
import io
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from unittest.mock import Mock, patch

from iguia_ai.experimentos.retentativas import PoliticaRetentativas, executar_etapa_com_retentativas
from iguia_ai.geracao.cliente import ErroGeracaoLlm


def erro_http(codigo, espera=None):
    erro = ErroGeracaoLlm("Falha publica e sanitizada.", modelo="modelo-falso")
    erro.codigo_http = codigo
    erro.espera_recomendada_segundos = espera
    return erro


class TestesPoliticaRetentativas(unittest.TestCase):
    def setUp(self):
        self.registro = {"case_id": "caso_1", "run_id": "run_1", "rodada_id": "rodada_1", "chamadas_llm": []}

    def executar(self, operacao, **opcoes):
        with patch("iguia_ai.experimentos.retentativas.sleep") as dormir, redirect_stdout(io.StringIO()):
            resultado = executar_etapa_com_retentativas(
                operacao, etapa="geracao_hyde", registro=self.registro,
                politica=opcoes.pop("politica", PoliticaRetentativas()), **opcoes,
            )
        return resultado, dormir

    def test_politica_rejeita_limites_e_esperas_invalidos(self):
        for valor in (-1, True, 1.5):
            with self.subTest(valor=valor), self.assertRaises(ValueError):
                PoliticaRetentativas(limite_tentativas=valor)
        for campo in ("espera_inicial_segundos", "espera_maxima_segundos"):
            for valor in (0, -1, True, float("nan"), float("inf")):
                with self.subTest(campo=campo, valor=valor), self.assertRaises(ValueError):
                    PoliticaRetentativas(**{campo: valor})
        with self.assertRaises(ValueError):
            PoliticaRetentativas(espera_inicial_segundos=40, espera_maxima_segundos=30)

    def test_sem_politica_preserva_execucao_unica_e_registro_original(self):
        antes = deepcopy(self.registro)
        operacao = Mock(return_value="resultado")
        self.assertEqual(executar_etapa_com_retentativas(operacao, etapa="geracao_hyde", registro=self.registro), "resultado")
        operacao.assert_called_once()
        self.assertEqual(self.registro, antes)

    def test_resultado_tecnico_vazio_nao_e_motivo_para_repetir(self):
        operacao = Mock(return_value=[])
        resultado, dormir = self.executar(operacao)
        self.assertEqual(resultado, [])
        operacao.assert_called_once()
        dormir.assert_not_called()
        self.assertEqual(self.registro["retentativas"]["quantidade_repeticoes"], 0)

    def test_429_repete_ate_sucesso_e_checkpoint_antecede_espera(self):
        eventos = []
        operacao = Mock(side_effect=[erro_http(429), erro_http(429), "hipotese"])
        with patch("iguia_ai.experimentos.retentativas.sleep", side_effect=lambda espera: eventos.append(("espera", espera))), redirect_stdout(io.StringIO()):
            resultado = executar_etapa_com_retentativas(
                operacao, etapa="geracao_hyde", registro=self.registro, politica=PoliticaRetentativas(),
                ao_registrar=lambda evento: eventos.append(("checkpoint", evento["status"])),
            )
        self.assertEqual(resultado, "hipotese")
        self.assertEqual(eventos, [("checkpoint", "erro"), ("espera", 30), ("checkpoint", "erro"), ("espera", 60), ("checkpoint", "sucesso")])
        auditoria = self.registro["retentativas"]
        self.assertEqual(auditoria["quantidade_repeticoes"], 2)
        self.assertEqual([e["numero"] for e in auditoria["tentativas"]], [1, 2, 3])
        self.assertEqual([e["codigo_http"] for e in auditoria["tentativas"]], [429, 429, None])

    def test_backoff_respeita_teto_e_espera_recomendada(self):
        operacao = Mock(side_effect=[erro_http(503), erro_http(503), erro_http(503), erro_http(503), erro_http(503), erro_http(429, 700), "fim"])
        resultado, dormir = self.executar(operacao)
        self.assertEqual(resultado, "fim")
        self.assertEqual([chamada.args[0] for chamada in dormir.call_args_list], [30, 60, 120, 240, 300, 700])

    def test_erros_http_permanentes_nao_repetem(self):
        for codigo in (400, 401, 403, 404, 501, 505):
            with self.subTest(codigo=codigo), patch("iguia_ai.experimentos.retentativas.sleep") as dormir:
                registro = {"chamadas_llm": []}
                operacao = Mock(side_effect=erro_http(codigo))
                with self.assertRaises(ErroGeracaoLlm):
                    executar_etapa_com_retentativas(operacao, etapa="geracao_hyde", registro=registro, politica=PoliticaRetentativas())
                operacao.assert_called_once()
                dormir.assert_not_called()
                self.assertFalse(registro["retentativas"]["tentativas"][0]["repetir"])

    def test_bloqueio_saida_incompleta_ou_runtime_desconhecido_nao_repetem(self):
        erros = [ErroGeracaoLlm("Conteudo bloqueado.", modelo="falso", motivo_finalizacao="SAFETY"),
                 ErroGeracaoLlm("Saida incompleta.", modelo="falso", motivo_finalizacao="MAX_TOKENS"),
                 RuntimeError("Falha permanente desconhecida."), ValueError("Entrada invalida."), OSError("Falha generica.")]
        for erro in erros:
            with self.subTest(erro=erro), patch("iguia_ai.experimentos.retentativas.sleep") as dormir:
                with self.assertRaises(type(erro)):
                    self.executar(Mock(side_effect=erro))
                dormir.assert_not_called()

    def test_timeout_conexao_e_http_transitorios_repetem(self):
        erros = [TimeoutError("Timeout."), ConnectionError("Conexao."), OSError(errno.ECONNRESET, "Conexao interrompida.")]
        erros += [erro_http(codigo) for codigo in (408, 500, 502, 503, 504)]
        for erro in erros:
            with self.subTest(erro=erro):
                resultado, dormir = self.executar(Mock(side_effect=[erro, "ok"]))
                self.assertEqual(resultado, "ok")
                dormir.assert_called_once_with(30)

    def test_classificacao_percorre_causa_e_sqlstate_sem_importar_driver(self):
        causa = RuntimeError("Falha SQL transitoria.")
        causa.sqlstate = "40001"
        erro = OSError("Falha publica do armazenamento.")
        erro.__cause__ = causa
        resultado, dormir = self.executar(Mock(side_effect=[erro, "ok"]))
        self.assertEqual(resultado, "ok")
        dormir.assert_called_once()

    def test_sqlstate_de_sintaxe_nao_repetivel(self):
        causa = RuntimeError("Erro de SQL.")
        causa.sqlstate = "42601"
        erro = OSError("Falha publica do armazenamento.")
        erro.__cause__ = causa
        with self.assertRaises(OSError):
            self.executar(Mock(side_effect=erro))

    def test_sqlstate_no_contexto_privado_e_reconhecido_sem_expor_mensagem(self):
        for codigo in ("08006", "40001", "53300"):
            with self.subTest(codigo=codigo):
                causa = RuntimeError("senha-privada-do-driver-nao-deve-aparecer")
                causa.sqlstate = codigo
                erro = OSError("Mensagem publica do armazenamento.")
                erro.__context__ = causa
                erro.__suppress_context__ = True
                eventos = []
                resultado, dormir = self.executar(Mock(side_effect=[erro, "ok"]), ao_registrar=eventos.append)
                self.assertEqual(resultado, "ok")
                dormir.assert_called_once()
                self.assertNotIn("senha-privada", repr(eventos))
                self.assertEqual(eventos[0]["errors"], ["Mensagem publica do armazenamento."])

    def test_sqlstate_permanente_no_contexto_privado_nao_repete(self):
        for codigo in ("28000", "28P01", "42601"):
            with self.subTest(codigo=codigo):
                causa = RuntimeError("Mensagem privada.")
                causa.sqlstate = codigo
                erro = OSError("Mensagem publica.")
                erro.__context__ = causa
                erro.__suppress_context__ = True
                operacao = Mock(side_effect=erro)
                with self.assertRaises(OSError):
                    self.executar(operacao, politica=PoliticaRetentativas(limite_tentativas=2))
                operacao.assert_called_once()

    def test_limite_configurado_interrompe_preservando_ultimo_erro(self):
        erros = [erro_http(429), erro_http(429)]
        operacao = Mock(side_effect=erros)
        with patch("iguia_ai.experimentos.retentativas.sleep") as dormir, redirect_stdout(io.StringIO()):
            with self.assertRaises(ErroGeracaoLlm) as capturado:
                executar_etapa_com_retentativas(
                    operacao, etapa="geracao_hyde", registro=self.registro,
                    politica=PoliticaRetentativas(limite_tentativas=2),
                )
        self.assertIs(capturado.exception, erros[-1])
        self.assertEqual(operacao.call_count, 2)
        dormir.assert_called_once()
        self.assertEqual(self.registro["retentativas"]["quantidade_repeticoes"], 1)

    def test_preserva_consumo_e_log_de_cada_chamada_sem_duplicar(self):
        chamadas = [{"tokens_entrada": 10, "status": "erro"}, {"tokens_entrada": 20, "status": "sucesso"}]
        def operacao():
            numero = len(self.registro["chamadas_llm"])
            self.registro["chamadas_llm"].append(deepcopy(chamadas[numero]))
            if numero == 0:
                raise erro_http(429)
            return "ok"
        eventos = []
        self.executar(operacao, ao_registrar=eventos.append)
        self.assertEqual(self.registro["chamadas_llm"], chamadas)
        self.assertEqual([e["chamadas_llm"] for e in eventos], [[chamadas[0]], [chamadas[1]]])
        eventos[0]["chamadas_llm"][0]["tokens_entrada"] = 999
        self.assertEqual(self.registro["retentativas"]["tentativas"][0]["chamadas_llm"][0]["tokens_entrada"], 10)

    def test_erro_na_verificacao_dos_insumos_nao_e_repetido(self):
        operacao = Mock()
        verificar = Mock(side_effect=ValueError("Corpus alterado."))
        with self.assertRaises(ValueError):
            self.executar(operacao, verificar_insumos=verificar)
        operacao.assert_not_called()

    def test_reverifica_insumos_apos_espera_antes_de_repetir_operacao(self):
        operacao = Mock(side_effect=[erro_http(429), "ok"])
        verificar = Mock(side_effect=[None, ValueError("Corpus alterado durante espera.")])
        with self.assertRaises(ValueError):
            self.executar(operacao, verificar_insumos=verificar)
        operacao.assert_called_once()
        self.assertEqual(self.registro["retentativas"]["quantidade_repeticoes"], 0)

    def test_falha_no_checkpoint_nao_aciona_outra_chamada(self):
        operacao = Mock(side_effect=erro_http(429))
        with self.assertRaises(OSError):
            self.executar(operacao, ao_registrar=Mock(side_effect=OSError("Disco indisponivel.")))
        operacao.assert_called_once()

    def test_ctrl_c_durante_operacao_e_registrado_e_propagado(self):
        with self.assertRaises(KeyboardInterrupt):
            self.executar(Mock(side_effect=KeyboardInterrupt()))
        self.assertEqual(self.registro["retentativas"]["tentativas"][0]["status"], "interrompido")

    def test_ctrl_c_durante_espera_preserva_erro_ja_gravado(self):
        eventos = []
        operacao = Mock(side_effect=erro_http(429))
        with patch("iguia_ai.experimentos.retentativas.sleep", side_effect=KeyboardInterrupt()), redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                executar_etapa_com_retentativas(
                    operacao, etapa="geracao_hyde", registro=self.registro,
                    politica=PoliticaRetentativas(), ao_registrar=eventos.append,
                )
        self.assertEqual(len(eventos), 1)
        self.assertEqual(eventos[0]["status"], "erro")
        operacao.assert_called_once()


if __name__ == "__main__":
    unittest.main()
