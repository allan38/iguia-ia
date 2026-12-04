import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from iguia_ai.configuracao.postgres import carregar_configuracao_postgres, conectar_postgres
from iguia_ai.experimentos.avaliar_recuperacao import avaliar_casos
from iguia_ai.experimentos.dataset import CasoExperimento, OrigemCaso, ReferenciasCaso
from iguia_ai.experimentos.migrar_pgvector import migrar_pgvector
from iguia_ai.geracao.arquiteturas import ArquiteturaRag, executar_arquitetura
from iguia_ai.recuperacao.armazenamento import carregar_pgvector_configurado
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.recuperacao.pgvector import carregar_indice_pgvector, importar_indice_pgvector
from iguia_ai.recuperacao.recuperador import buscar_por_vetor, principal, recuperar
from iguia_ai.solicitacoes import solicitacao_de_dados
from testes.test_arquiteturas_rag import ClienteLlmFalso, resposta_falsa
from testes.test_consulta_contextualizada import dados_solicitacao
from testes.test_pgvector import ConexaoPostgresFalsa, criar_indice_teste


class TestesIntegracaoPgvectorOffline(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.modelo, self.local, self.caminho_corpus = criar_indice_teste(self.raiz)
        self.conexao = ConexaoPostgresFalsa()
        self.postgres = importar_indice_pgvector(self.conexao, self.local)
        self.solicitacao = solicitacao_de_dados(dados_solicitacao())
        self.configuracao = {
            "arquivo_chunks": self.caminho_corpus,
            "diretorio_indice": self.raiz / "indice",
            "diretorio_modelos": self.raiz / "modelos",
            "modelo_embeddings": self.modelo.nome_modelo,
            "revisao_modelo": self.modelo.revisao,
            "top_k": 3, "tamanho_lote": 2, "dispositivo": "cpu",
        }
        self.caminho_configuracao = self.raiz / "configuracao.json"
        self.caminho_configuracao.write_text(
            json.dumps({chave: str(valor) if isinstance(valor, Path) else valor for chave, valor in self.configuracao.items()}),
            encoding="utf-8",
        )

    def test_recuperador_despacha_para_pgvector_sem_mudar_texto_ou_chunks(self):
        texto = '  Consulta com "citação".\nEspaços preservados.  '
        resultados = recuperar(texto, self.modelo, self.postgres, top_k=2)
        self.modelo.modelo.encode.assert_called_once()
        self.assertEqual(self.modelo.modelo.encode.call_args.args[0], [texto])
        self.assertEqual([item.chunk for item in resultados], list(self.local.chunks[:2]))
        self.assertIs(resultados[0].chunk, self.postgres.chunks[0])

    def test_a1_e_a2_compartilham_prompt_final_e_contexto_sem_hipotese(self):
        cliente_a1 = ClienteLlmFalso([resposta_falsa()])
        cliente_a2 = ClienteLlmFalso([resposta_falsa("HIPOTESE_SOMENTE_BUSCA"), resposta_falsa()])
        a1 = executar_arquitetura(self.solicitacao, self.modelo, self.postgres, cliente_a1)
        a2 = executar_arquitetura(
            self.solicitacao, self.modelo, self.postgres, cliente_a2,
            arquitetura=ArquiteturaRag.A2_HYDE,
        )
        self.assertEqual(a1["status"], "sucesso")
        self.assertEqual(a2["status"], "sucesso")
        self.assertEqual(a1["llm_calls"], 1)
        self.assertEqual(a2["llm_calls"], 2)
        self.assertEqual(a1["retrieval_calls"], 1)
        self.assertEqual(a2["retrieval_calls"], 1)
        self.assertEqual(cliente_a1.chamadas[0][0], cliente_a2.chamadas[1][0])
        self.assertNotIn("HIPOTESE_SOMENTE_BUSCA", cliente_a2.chamadas[1][0].entrada)
        self.assertEqual(
            [chamada.args[0] for chamada in self.modelo.modelo.encode.call_args_list],
            [[construir_consulta(self.solicitacao)], ["HIPOTESE_SOMENTE_BUSCA"]],
        )
        for registro in (a1, a2):
            self.assertEqual(registro["armazenamento_vetorial"], "pgvector")
            self.assertEqual(registro["identificador_indice_pgvector"], self.postgres.identificador)
            self.assertEqual(registro["solicitacao"], asdict(self.solicitacao))
            self.assertEqual(registro["final_context_ids"], [chunk.id_chunk for chunk in self.local.chunks])
            for resultado, chunk in zip(registro["resultados"], self.local.chunks, strict=True):
                self.assertEqual({campo: resultado[campo] for campo in asdict(chunk)}, asdict(chunk))
            self.assertNotIn("reference_context_ids", registro)

    def test_divergencia_do_modelo_impede_llm_e_embedding_antes_da_busca(self):
        divergente = replace(self.postgres, metadados={**self.postgres.metadados, "revisao_modelo": "outra-revisao"})
        cliente = ClienteLlmFalso([])
        with self.assertRaises(ValueError):
            executar_arquitetura(
                self.solicitacao, self.modelo, divergente, cliente,
                arquitetura=ArquiteturaRag.A2_HYDE,
            )
        self.assertFalse(cliente.chamadas)
        self.modelo.modelo.encode.assert_not_called()

    def test_avaliador_altera_apenas_metricas_quando_ground_truth_muda(self):
        caso = CasoExperimento(
            "caso_ficticio", self.solicitacao,
            OrigemCaso("Caderno fictício", "https://exemplo.invalid/caderno.pdf", "Seção fictícia", True),
        )
        def referencia(ids):
            return ReferenciasCaso(
                caso.identificador, ids, "Anotação fictícia de teste.", self.local.metadados["hash_corpus_sha256"],
            )
        primeira = avaliar_casos((caso,), (referencia(("z_primeiro",)),), self.modelo, self.postgres)[0]
        segunda = avaliar_casos((caso,), (referencia(("z_primeiro", "a_segundo")),), self.modelo, self.postgres)[0]
        self.assertEqual(primeira["consulta_recuperacao"], segunda["consulta_recuperacao"])
        self.assertEqual(primeira["retrieved_context_ids"], segunda["retrieved_context_ids"])
        self.assertEqual(primeira["resultados"], segunda["resultados"])
        self.assertEqual(primeira["metricas"]["context_precision"], 1 / 3)
        self.assertEqual(segunda["metricas"]["context_precision"], 2 / 3)
        self.assertEqual(primeira["armazenamento_vetorial"], "pgvector")
        self.assertEqual(primeira["llm_calls"], 0)
        consulta = construir_consulta(self.solicitacao)
        self.assertEqual([chamada.args[0] for chamada in self.modelo.modelo.encode.call_args_list], [[consulta], [consulta]])

    def test_loader_configurado_carrega_a_mesma_versao_sem_ler_matriz_numpy(self):
        with (
            patch("iguia_ai.recuperacao.armazenamento.carregar_configuracao_postgres", return_value=object()),
            patch("iguia_ai.recuperacao.armazenamento.conectar_postgres", return_value=self.conexao),
            patch("numpy.load") as carregar_matriz,
        ):
            indice = carregar_pgvector_configurado(self.configuracao)
        self.assertEqual(indice.identificador, self.postgres.identificador)
        self.assertEqual(indice.chunks, self.local.chunks)
        carregar_matriz.assert_not_called()
        self.assertFalse(self.conexao.fechada)

    def test_loader_corpus_alterado_falha_antes_de_conectar(self):
        self.caminho_corpus.write_text("Corpus alterado.\n", encoding="utf-8")
        with (
            patch("iguia_ai.recuperacao.armazenamento.conectar_postgres") as conectar,
            self.assertRaises(ValueError),
        ):
            carregar_pgvector_configurado(self.configuracao)
        conectar.assert_not_called()

    def test_loader_fecha_conexao_quando_versao_nao_esta_importada(self):
        self.conexao.indices.clear()
        with (
            patch("iguia_ai.recuperacao.armazenamento.carregar_configuracao_postgres", return_value=object()),
            patch("iguia_ai.recuperacao.armazenamento.conectar_postgres", return_value=self.conexao),
            self.assertRaises(ValueError),
        ):
            carregar_pgvector_configurado(self.configuracao)
        self.assertTrue(self.conexao.fechada)

    def test_migracao_reverte_importacao_inteira_se_validacao_falhar(self):
        conexao = ConexaoPostgresFalsa()
        with (
            patch("iguia_ai.experimentos.migrar_pgvector.carregar_configuracao_postgres", return_value=object()),
            patch("iguia_ai.experimentos.migrar_pgvector.conectar_postgres", return_value=conexao),
            patch("iguia_ai.experimentos.migrar_pgvector.validar_recuperacao_pgvector", side_effect=ValueError("Divergência simulada de recuperação.")) as validar,
            self.assertRaisesRegex(ValueError, "Divergência simulada"),
        ):
            migrar_pgvector(self.configuracao, validar=True)
        validar.assert_called_once()
        self.assertEqual(conexao.indices, {})
        self.assertEqual(conexao.chunks, {})
        self.assertTrue(conexao.fechada)
        self.modelo.modelo.encode.assert_not_called()

    def test_cli_pgvector_preserva_texto_e_fecha_conexao(self):
        texto = '  Texto livre com "aspas".  '
        saida = io.StringIO()
        with (
            patch("sys.argv", ["recuperador", "--texto", texto, "--armazenamento", "pgvector", "--configuracao", str(self.caminho_configuracao)]),
            patch("iguia_ai.recuperacao.armazenamento.carregar_pgvector_configurado", return_value=self.postgres),
            patch("iguia_ai.recuperacao.recuperador.EmbeddingsBge", return_value=self.modelo),
            patch("iguia_ai.recuperacao.recuperador.carregar_indice") as carregar_numpy,
            redirect_stdout(saida),
        ):
            principal()
        registro = json.loads(saida.getvalue())
        self.assertEqual(registro["texto_entrada"], texto)
        self.assertEqual(registro["armazenamento_vetorial"], "pgvector")
        self.assertEqual(registro["identificador_indice_pgvector"], self.postgres.identificador)
        carregar_numpy.assert_not_called()
        self.assertTrue(self.conexao.fechada)

    def test_cli_fecha_conexao_se_encoder_falhar(self):
        self.modelo.modelo.encode.side_effect = RuntimeError("Falha fictícia de encoder.")
        with (
            patch("sys.argv", ["recuperador", "--texto", "Consulta", "--armazenamento", "pgvector", "--configuracao", str(self.caminho_configuracao)]),
            patch("iguia_ai.recuperacao.armazenamento.carregar_pgvector_configurado", return_value=self.postgres),
            patch("iguia_ai.recuperacao.recuperador.EmbeddingsBge", return_value=self.modelo),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as encerramento,
        ):
            principal()
        self.assertEqual(encerramento.exception.code, 2)
        self.assertTrue(self.conexao.fechada)

    def test_cli_somente_consulta_dispensa_postgres_e_modelo(self):
        saida = io.StringIO()
        with (
            patch("sys.argv", ["recuperador", "--texto", "Texto literal.", "--armazenamento", "pgvector", "--somente-consulta"]),
            patch("iguia_ai.recuperacao.armazenamento.carregar_pgvector_configurado") as carregar_postgres,
            patch("iguia_ai.recuperacao.recuperador.EmbeddingsBge") as criar_modelo,
            redirect_stdout(saida),
        ):
            principal()
        self.assertEqual(json.loads(saida.getvalue())["consulta_recuperacao"], "Texto literal.")
        carregar_postgres.assert_not_called()
        criar_modelo.assert_not_called()


@unittest.skipUnless(os.environ.get("IGUIA_TESTAR_PGVECTOR") == "1", "Requer ativação explícita de IGUIA_TESTAR_PGVECTOR=1.")
class TestesPgvectorBancoReal(unittest.TestCase):
    def test_roundtrip_reimportacao_e_cosseno_real_equivalem_ao_numpy(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        modelo, local, _ = criar_indice_teste(Path(temporario.name))
        with conectar_postgres(carregar_configuracao_postgres()) as conexao:
            # Todos os INSERT/DDL deste teste são revertidos, inclusive se uma assertiva falhar.
            with conexao.transaction(force_rollback=True):
                postgres = importar_indice_pgvector(conexao, local)
                repetido = importar_indice_pgvector(conexao, local)
                carregado = carregar_indice_pgvector(conexao, postgres.identificador)
                self.assertEqual(postgres.identificador, repetido.identificador)
                self.assertEqual(carregado.chunks, local.chunks)
                self.assertEqual(carregado.metadados, local.metadados)
                for vetor in (np.array([6.0, 8.0]), np.array([0.0, 5.0]), np.array([-3.0, -4.0])):
                    esperado = buscar_por_vetor(local, vetor, top_k=5)
                    obtido = buscar_por_vetor(postgres, vetor, top_k=5)
                    self.assertEqual([item.chunk.id_chunk for item in obtido], [item.chunk.id_chunk for item in esperado])
                    np.testing.assert_allclose(
                        [item.similaridade for item in obtido], [item.similaridade for item in esperado],
                        rtol=1e-5, atol=1e-6,
                    )
                    self.assertEqual([asdict(item.chunk) for item in obtido], [asdict(item.chunk) for item in esperado])
        modelo.modelo.encode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
