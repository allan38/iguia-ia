"""Integracao dos controles de curadoria com os comandos, sem servicos reais."""

import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

from iguia_ai.experimentos import executar_recuperacao
from iguia_ai.experimentos.dataset import carregar_casos, carregar_referencias
from iguia_ai.experimentos.estado_experimento import (
    construir_proveniencia, validar_hipotese_entre_corpus, validar_reutilizacao,
)
from iguia_ai.experimentos.fluxo_recuperacao import executar_caso
from iguia_ai.experimentos.migrar_pgvector import migrar_pgvector
from iguia_ai.experimentos.preparar_indice import carregar_configuracao
from iguia_ai.geracao.cliente import ParametrosGeracao, RespostaLlm
from iguia_ai.recuperacao.indice import carregar_indice
from testes.test_arquiteturas_rag import ClienteLlmFalso
from testes import test_curadoria_corpus as preparacao_curadoria
from testes.test_recuperacao import criar_modelo_falso


class TestesIntegracaoCuradoria(unittest.TestCase):
    def setUp(self):
        # Usa o mesmo corpus sintetico que verifica os invariantes do construtor.
        self.preparacao = preparacao_curadoria.TestesCuradoriaCorpus()
        self.preparacao.setUp()
        self.addCleanup(self.preparacao.doCleanups)
        self.preparacao.preparar()
        self.config_curada_path = self.preparacao.saida / "configuracao_recuperacao.json"
        self.config_curada = carregar_configuracao(self.config_curada_path)
        self.casos_path = self.preparacao.referencias[0].with_name("casos.jsonl")
        self.refs_path = self.preparacao.referencias[0]
        self.caso = carregar_casos(self.casos_path)[0]
        self.referencia = carregar_referencias(self.refs_path)[0]

    def proveniencia(self, configuracao, caminho_configuracao, hyde=None):
        caminhos = {
            "casos": self.casos_path, "referencias": self.refs_path,
            "corpus": Path(configuracao["arquivo_chunks"]), "configuracao": caminho_configuracao,
            "metadados_indice": Path(configuracao["diretorio_indice"]) / "metadados.json",
        }
        return construir_proveniencia(configuracao, caminhos, hyde)

    def test_a1_valida_gabarito_original_no_subconjunto_sem_modelo_banco_ou_llm(self):
        argumentos = [
            "experimento", "--arquitetura", "A1", "--casos", str(self.casos_path),
            "--referencias", str(self.refs_path), "--configuracao", str(self.config_curada_path),
            "--somente-validar",
        ]
        saida = io.StringIO()
        with patch("sys.argv", argumentos), redirect_stdout(saida), \
             patch.object(executar_recuperacao, "EmbeddingsBge") as modelo, \
             patch.object(executar_recuperacao, "criar_cliente_llm") as llm, \
             patch.object(executar_recuperacao, "carregar_pgvector_configurado") as indice:
            executar_recuperacao.principal()
        registro = json.loads(saida.getvalue())
        self.assertEqual(registro["quantidade_casos"], 1)
        self.assertEqual(registro["proveniencia"]["versao_corpus"], "corpus_curado_estrito_v2")
        self.assertNotEqual(registro["proveniencia"]["hashes_entrada_sha256"]["corpus"], self.referencia.hash_corpus_sha256)
        self.assertEqual(registro["proveniencia"]["hash_corpus_origem_sha256"], self.referencia.hash_corpus_sha256)
        modelo.assert_not_called()
        llm.assert_not_called()
        indice.assert_not_called()

    def test_manifesto_alterado_bloqueia_loader_e_migracao_antes_da_conexao(self):
        self.preparacao.manifesto.write_text("{}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            carregar_configuracao(self.config_curada_path)
        with patch("iguia_ai.experimentos.migrar_pgvector.conectar_postgres") as conectar:
            with self.assertRaises(ValueError):
                migrar_pgvector(self.config_curada)
            conectar.assert_not_called()

    def test_mutacao_do_outro_gabarito_tambem_invalida_rodada_em_andamento(self):
        proveniencia = self.proveniencia(self.config_curada, self.config_curada_path)
        caminhos = {
            "casos": self.casos_path, "referencias": self.refs_path,
            "corpus": Path(self.config_curada["arquivo_chunks"]),
            "configuracao": self.config_curada_path,
            "metadados_indice": Path(self.config_curada["diretorio_indice"]) / "metadados.json",
        }
        executar_recuperacao._verificar_insumos(caminhos, proveniencia)
        self.preparacao.referencias[1].write_text("{}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            executar_recuperacao._verificar_insumos(caminhos, proveniencia)

    def test_hipotese_pode_ser_fixa_entre_corpora_sem_reaproveitar_a_busca(self):
        parametros = ParametrosGeracao()
        hyde = {"modelo": ClienteLlmFalso.nome_modelo, "parametros_geracao": asdict(parametros)}
        prov_original = self.proveniencia(self.preparacao.configuracao, self.preparacao.caminho_configuracao, hyde)
        prov_curada = self.proveniencia(self.config_curada, self.config_curada_path, hyde)
        modelo = criar_modelo_falso(limite_tokens=8192)
        original = self.preparacao.indice
        cliente = ClienteLlmFalso([RespostaLlm("Hipotese normativa controlada.", ClienteLlmFalso.nome_modelo)])
        anterior = executar_caso(self.caso, self.referencia, modelo, original, "A2", prov_original, cliente=cliente)
        self.assertEqual(anterior["status"], "sucesso")
        validar_hipotese_entre_corpus(anterior, self.caso, self.referencia, prov_curada)
        with self.assertRaises(ValueError):
            validar_reutilizacao(anterior, self.caso, self.referencia, prov_curada, "A2", exigir_hyde=True)
        curado = carregar_indice(Path(self.config_curada["diretorio_indice"]), Path(self.config_curada["arquivo_chunks"]))
        proibido = Mock()
        atual = executar_caso(
            self.caso, self.referencia, modelo, curado, "A2", prov_curada,
            cliente=proibido, hipotese_anterior=anterior,
        )
        self.assertEqual(atual["status"], "sucesso")
        self.assertEqual(atual["hipotese_hyde"], anterior["hipotese_hyde"])
        self.assertEqual(atual["retrieval_calls"], 1)
        self.assertEqual(atual["llm_calls"], 0)
        self.assertTrue(atual["hipotese_reutilizada"])
        self.assertTrue(set(atual["retrieved_context_ids"]) <= set(curado.metadados["ids_chunks"]))
        proibido.gerar.assert_not_called()
        self.assertEqual(atual["hyde_origem"]["proveniencia_geracao"], prov_original)
        self.assertEqual(atual["hyde_origem"]["assinatura_recuperacao_geracao"], prov_original["assinatura_recuperacao"])
        self.assertEqual(atual["hyde_origem"]["assinatura_recuperacao"], prov_curada["assinatura_recuperacao"])
        validar_reutilizacao(atual, self.caso, self.referencia, prov_curada, "A2", exigir_hyde=True)

    def test_nao_aceita_hipotese_se_consulta_gabarito_ou_configuracao_mudou(self):
        parametros = ParametrosGeracao()
        hyde = {"modelo": ClienteLlmFalso.nome_modelo, "parametros_geracao": asdict(parametros)}
        anterior = executar_caso(
            self.caso, self.referencia, criar_modelo_falso(limite_tokens=8192), self.preparacao.indice,
            "A2", self.proveniencia(self.preparacao.configuracao, self.preparacao.caminho_configuracao, hyde),
            cliente=ClienteLlmFalso([RespostaLlm("Hipotese.", ClienteLlmFalso.nome_modelo)]),
        )
        for campo in ("consulta_recuperacao", "reference_context_ids", "hipotese_hyde"):
            adulterado = deepcopy(anterior)
            adulterado[campo] = ["Regra::6"] if campo == "reference_context_ids" else "Texto adulterado"
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                validar_hipotese_entre_corpus(
                    adulterado, self.caso, self.referencia,
                    self.proveniencia(self.config_curada, self.config_curada_path, hyde),
                )
