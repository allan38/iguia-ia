"""Cross-encoder, lotes e rastreabilidade com tokenizer e pesos simulados."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from iguia_ai.configuracao.reranking import (
    CONFIGURACAO_RERANKING_PADRAO, REVISAO_RERANKER, ConfiguracaoReranking,
    carregar_configuracao_reranking,
)
from iguia_ai.experimentos import preparar_reranker
from iguia_ai.recuperacao.recuperador import ResultadoRecuperacao
from iguia_ai.reranking import bge
from iguia_ai.reranking.bge import RerankerBge
from testes.test_recuperacao import criar_chunk


class TokenizerFalso:
    def __init__(self):
        self.truncation_side = "left"
        self.chamadas = []

    def __call__(self, textos, **opcoes):
        self.chamadas.append((textos, opcoes))
        def codificar(texto):
            return list(range(len(texto.split())))
        return {"input_ids": [codificar(texto) for texto in textos] if isinstance(textos, list) else codificar(textos)}

    def num_special_tokens_to_add(self, pair=False):
        return 4 if pair else 2


class TestesRerankerBge(unittest.TestCase):
    def setUp(self):
        bloqueio = patch("socket.socket.connect", side_effect=AssertionError("Teste sem rede ou pesos reais."))
        bloqueio.start()
        self.addCleanup(bloqueio.stop)
        self.configuracao = ConfiguracaoReranking()

    def candidatos(self, quantidade=7):
        return [ResultadoRecuperacao(criar_chunk(f"chunk_{numero}"), .99 - numero / 100)
                for numero in range(quantidade)]

    def preparar_modelo(self, scores):
        modelo = RerankerBge(self.configuracao)
        modelo.modelo = SimpleNamespace(tokenizer=TokenizerFalso(), compute_score=Mock(return_value=scores))
        modelo.tempo_carregamento_ms = 5.0
        return modelo

    def test_configuracao_inicial_e_publica(self):
        configuracao = carregar_configuracao_reranking()
        dados = configuracao.publica()
        self.assertEqual(configuracao.quantidade_candidatos, 20)
        self.assertEqual(configuracao.quantidade_final, 5)
        self.assertEqual(configuracao.limite_tokens_consulta, 256)
        self.assertEqual(configuracao.limite_tokens, 1024)
        self.assertEqual(dados["revisao"], REVISAO_RERANKER)
        self.assertEqual(dados["precisao"], "float32")
        self.assertNotIn("diretorio_modelos", dados)
        self.assertNotIn("tempo_carregamento_ms", dados)
        with self.assertRaises(FrozenInstanceError):
            configuracao.quantidade_candidatos = 30

    def test_override_quantidade_nao_edita_configuracao(self):
        antes = CONFIGURACAO_RERANKING_PADRAO.read_bytes()
        self.assertEqual(carregar_configuracao_reranking(quantidade_candidatos=50).quantidade_candidatos, 50)
        self.assertEqual(CONFIGURACAO_RERANKING_PADRAO.read_bytes(), antes)

    def test_configuracoes_invalidas_sao_rejeitadas_sem_modelo(self):
        for alteracoes in ({"quantidade_candidatos": 4}, {"quantidade_candidatos": True},
                           {"quantidade_final": 6}, {"tamanho_lote": 0}, {"limite_tokens": 9000},
                           {"limite_tokens_consulta": 1024}, {"dispositivo": "cuda"},
                           {"modelo": "outro"}, {"revisao": "main"}, {"backend": "outro"},
                           {"normalizar_scores": True}, {"campo_documento": "conteudo"}):
            with self.subTest(alteracoes=alteracoes), self.assertRaises(ValueError):
                replace(self.configuracao, **alteracoes)

    def test_arquivo_configuracao_rejeita_campos_desconhecidos(self):
        with tempfile.TemporaryDirectory() as temporario:
            arquivo = Path(temporario) / "reranking.json"
            arquivo.write_text(json.dumps({"senha": "nao-aceitar"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "desconhecidos"):
                carregar_configuracao_reranking(arquivo)

    def test_construtor_nao_carrega_pesos_nem_flagembedding(self):
        with patch.dict("sys.modules", {"FlagEmbedding": None}):
            modelo = RerankerBge(self.configuracao)
            self.assertIsNone(modelo.modelo)
            self.assertIsNone(modelo.tempo_carregamento_ms)

    def test_carregamento_uma_vez_com_snapshot_cpu_e_lotes_fixados(self):
        carregado = SimpleNamespace(tokenizer=TokenizerFalso())
        fabrica = Mock(return_value=carregado)
        with (
            patch.dict("sys.modules", {"FlagEmbedding": SimpleNamespace(FlagReranker=fabrica)}),
            patch("huggingface_hub.snapshot_download", return_value=str(Path("snapshots") / REVISAO_RERANKER)) as download,
            patch.object(bge, "version", return_value="1.4.2"),
        ):
            modelo = RerankerBge(self.configuracao, diretorio_modelos=Path("modelos"))
            modelo.carregar_modelo()
            tempo = modelo.tempo_carregamento_ms
            modelo.carregar_modelo()
        download.assert_called_once()
        self.assertTrue(download.call_args.kwargs["local_files_only"])
        self.assertEqual(download.call_args.kwargs["revision"], REVISAO_RERANKER)
        fabrica.assert_called_once()
        opcoes = fabrica.call_args.kwargs
        self.assertEqual(opcoes["devices"], ["cpu"])
        self.assertIs(opcoes["use_fp16"], False)
        self.assertEqual(opcoes["batch_size"], 2)
        self.assertEqual(opcoes["max_length"], 1024)
        self.assertEqual(opcoes["query_max_length"], 256)
        self.assertFalse(opcoes["normalize"])
        self.assertEqual(modelo.modelo.tokenizer.truncation_side, "right")
        self.assertEqual(modelo.tempo_carregamento_ms, tempo)
        self.assertGreaterEqual(tempo, 0)

    def test_snapshot_de_outra_revisao_e_rejeitado(self):
        fabrica = Mock()
        with (
            patch.dict("sys.modules", {"FlagEmbedding": SimpleNamespace(FlagReranker=fabrica)}),
            patch("huggingface_hub.snapshot_download", return_value="snapshots/outra-revisao"),
            patch.object(bge, "version", return_value="1.4.2"),
        ):
            with self.assertRaisesRegex(ValueError, "snapshot"):
                RerankerBge(self.configuracao).carregar_modelo()
        fabrica.assert_not_called()

    def test_reordena_scores_brutos_com_desempate_vetorial(self):
        candidatos = self.candidatos()
        antes = deepcopy(candidatos)
        modelo = self.preparar_modelo([0, 2, 2, -4, 3, 1, .5])
        resultado = modelo.reordenar("Consulta de referencia.", candidatos)
        self.assertEqual([item.chunk.id_chunk for item in resultado.selecionados],
                         ["chunk_4", "chunk_1", "chunk_2", "chunk_5", "chunk_6"])
        self.assertEqual(candidatos, antes)
        self.assertEqual([item["rank_vetorial"] for item in resultado.candidatos], [5, 2, 3, 6, 7, 1, 4])
        self.assertEqual([item["rank_reranking"] for item in resultado.candidatos], list(range(1, 8)))
        self.assertEqual(sum(item["selecionado"] for item in resultado.candidatos), 5)
        self.assertEqual(resultado.candidatos[0]["score_reranker"], 3)
        self.assertEqual(resultado.candidatos[-1]["score_reranker"], -4)
        self.assertEqual(resultado.candidatos[0]["similaridade"], candidatos[4].similaridade)
        self.assertIs(resultado.selecionados[0], candidatos[4])

    def test_pares_preservam_consulta_original_e_texto_indexado_integral(self):
        modelo = self.preparar_modelo([1])
        consulta = "  Consulta original\nsem reescrita.  "
        candidato = self.candidatos(1)[0]
        resultado = modelo.reordenar(consulta, [candidato])
        modelo.modelo.compute_score.assert_called_once_with(
            [[consulta, candidato.chunk.texto_recuperacao]], batch_size=2, max_length=1024,
            query_max_length=256, normalize=False,
        )
        self.assertEqual(resultado.candidatos[0]["conteudo"], candidato.chunk.conteudo)
        self.assertEqual(resultado.candidatos[0]["fragmentos"], asdict(candidato.chunk)["fragmentos"])

    def test_audita_truncamento_sem_alterar_os_textos(self):
        modelo = self.preparar_modelo([1])
        candidato = self.candidatos(1)[0]
        documento = " ".join(["palavra"] * 2000)
        candidato = ResultadoRecuperacao(replace(candidato.chunk, texto_recuperacao=documento), candidato.similaridade)
        consulta = " ".join(["consulta"] * 300)
        resultado = modelo.reordenar(consulta, [candidato])
        auditoria = resultado.tokens_pares[0]
        self.assertEqual(auditoria["tokens_consulta_original"], 300)
        self.assertEqual(auditoria["tokens_consulta_utilizados"], 256)
        self.assertEqual(auditoria["tokens_documento_original"], 2000)
        self.assertEqual(auditoria["tokens_documento_utilizados"], 764)
        self.assertEqual(auditoria["tokens_par_utilizados"], 1024)
        self.assertTrue(auditoria["consulta_truncada"])
        self.assertTrue(auditoria["documento_truncado"])
        self.assertEqual(resultado.candidatos[0]["texto_recuperacao"], documento)
        self.assertEqual(modelo.modelo.compute_score.call_args.args[0][0][0], consulta)

    def test_scores_nao_finitos_ou_quantidades_incorretas_sao_erros(self):
        for scores in ([float("nan")], [float("inf")], [], [1, 2], None):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                self.preparar_modelo(scores).reordenar("Consulta", self.candidatos(1))

    def test_aceita_score_unico_e_array_numpy(self):
        for scores in (1.5, np.array([1.5], dtype=np.float32)):
            with self.subTest(scores=scores):
                resultado = self.preparar_modelo(scores).reordenar("Consulta", self.candidatos(1))
                self.assertEqual(resultado.candidatos[0]["score_reranker"], 1.5)

    def test_candidatos_vazios_nao_carregam_modelo(self):
        modelo = RerankerBge(self.configuracao)
        with patch.object(modelo, "carregar_modelo") as carregar:
            resultado = modelo.reordenar("Consulta", [])
        carregar.assert_not_called()
        self.assertEqual(resultado.selecionados, ())
        self.assertEqual(resultado.candidatos, ())

    def test_candidatos_invalidos_ou_repetidos_falham_antes_dos_pesos(self):
        modelo = RerankerBge(self.configuracao)
        candidato = self.candidatos(1)[0]
        for candidatos in ([None], [candidato, candidato], self.candidatos(21),
                           [ResultadoRecuperacao(candidato.chunk, float("nan"))]):
            with self.subTest(candidatos=candidatos), patch.object(modelo, "carregar_modelo") as carregar:
                with self.assertRaises(ValueError):
                    modelo.reordenar("Consulta", candidatos)
                carregar.assert_not_called()

    def test_consulta_invalida_falha_antes_dos_pesos(self):
        modelo = RerankerBge(self.configuracao)
        for consulta in (None, "", "   "):
            with self.subTest(consulta=consulta), self.assertRaises(ValueError):
                modelo.reordenar(consulta, self.candidatos(1))
        self.assertIsNone(modelo.modelo)

    def test_metadados_registram_versoes_sem_caminhos_e_sem_carregar(self):
        modelo = RerankerBge(self.configuracao, diretorio_modelos=Path("caminho/privado"))
        with patch.object(bge, "version", return_value="versao-teste"):
            dados = modelo.metadados_publicos()
        self.assertEqual(dados["versoes_bibliotecas"]["FlagEmbedding"], "versao-teste")
        self.assertFalse(dados["modelo_carregado"])
        self.assertIsNone(dados["tempo_carregamento_ms"])
        self.assertNotIn("privado", json.dumps(dados))

    def test_preparacao_so_permite_rede_quando_download_e_explicito(self):
        for baixar in (False, True):
            with self.subTest(baixar=baixar):
                argumentos = ["preparar_reranker", *( ["--baixar-modelo"] if baixar else [])]
                falso = Mock()
                falso.metadados_publicos.return_value = {"modelo_carregado": True}
                with patch("sys.argv", argumentos), patch.object(preparar_reranker, "RerankerBge", return_value=falso) as fabrica, redirect_stdout(io.StringIO()):
                    preparar_reranker.principal()
                self.assertEqual(fabrica.call_args.kwargs["somente_local"], not baixar)
                falso.carregar_modelo.assert_called_once()

    def test_preparacao_com_falha_local_nao_reporta_sucesso(self):
        falso = Mock()
        falso.carregar_modelo.side_effect = RuntimeError("Pesos locais ausentes.")
        with patch("sys.argv", ["preparar_reranker"]), patch.object(preparar_reranker, "RerankerBge", return_value=falso), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as erro:
                preparar_reranker.principal()
        self.assertEqual(erro.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
