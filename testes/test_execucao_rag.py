import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from iguia_ai.experimentos.executar_rag import principal
from iguia_ai.geracao.cliente import ErroGeracaoLlm
from iguia_ai.recuperacao.pgvector import importar_indice_pgvector
from iguia_ai.solicitacoes import solicitacao_de_dados
from testes.test_arquiteturas_rag import ClienteLlmFalso, resposta_falsa
from testes.test_consulta_contextualizada import dados_solicitacao
from testes.test_pgvector import ConexaoPostgresFalsa, criar_indice_teste


class ClienteGeminiFalso(ClienteLlmFalso):
    def __init__(self, respostas):
        super().__init__(respostas)
        self.chamadas_api = 0
        self.fechado = False

    def gerar(self, prompt, parametros):
        self.chamadas_api += 1
        return super().gerar(prompt, parametros)

    def encerrar(self):
        self.fechado = True


class TestesExecucaoRag(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.modelo, self.indice, self.caminho_corpus = criar_indice_teste(self.raiz)
        self.conexao = ConexaoPostgresFalsa()
        self.postgres = importar_indice_pgvector(self.conexao, self.indice)
        self.cliente = ClienteGeminiFalso([resposta_falsa()])
        self.caminho_solicitacao = self.raiz / "solicitacao.json"
        self.dados = dados_solicitacao()
        self.caminho_solicitacao.write_text(json.dumps(self.dados, ensure_ascii=False), encoding="utf-8")
        self.caminho_saida = self.raiz / "resultado.json"
        self.caminho_configuracao = self.raiz / "configuracao.json"
        configuracao = {
            "arquivo_chunks": str(self.caminho_corpus), "diretorio_indice": str(self.raiz / "indice"),
            "diretorio_modelos": str(self.raiz / "modelos"), "modelo_embeddings": self.modelo.nome_modelo,
            "revisao_modelo": self.modelo.revisao, "dispositivo": "cpu", "tamanho_lote": 2, "top_k": 3,
        }
        self.caminho_configuracao.write_text(json.dumps(configuracao), encoding="utf-8")
        caminho_ambiente = self.raiz / ".env"
        caminho_ambiente.write_text("", encoding="utf-8")
        ambiente_controlado = patch.dict(
            os.environ, {"PROVEDOR_LLM": "gemini", "GEMINI_HABILITADO": "true", "GEMINI_API_KEY": "chave-ficticia", "GEMINI_MODEL": "modelo-ficticio", "PGPASSWORD": "senha-ficticia"},
            clear=True,
        )
        ambiente_controlado.start()
        self.addCleanup(ambiente_controlado.stop)
        caminho_controlado = patch("iguia_ai.configuracao.ambiente.CAMINHO_AMBIENTE", caminho_ambiente)
        caminho_controlado.start()
        self.addCleanup(caminho_controlado.stop)

    def argumentos(self, *opcoes):
        return [
            "executar_rag", "--solicitacao", str(self.caminho_solicitacao),
            "--configuracao", str(self.caminho_configuracao), *opcoes,
        ]

    def executar(self, *opcoes):
        saida = io.StringIO()
        with (
            patch("sys.argv", self.argumentos(*opcoes)),
            patch("iguia_ai.experimentos.executar_rag.criar_cliente_llm", return_value=self.cliente),
            patch("iguia_ai.experimentos.executar_rag.EmbeddingsBge", return_value=self.modelo),
            patch("iguia_ai.experimentos.executar_rag.carregar_pgvector_configurado", return_value=self.postgres),
            redirect_stdout(saida),
        ):
            principal()
        return json.loads(saida.getvalue())

    def test_somente_validar_preserva_entrada_sem_chave_clientes_banco_ou_bge(self):
        saida = io.StringIO()
        with (
            patch("sys.argv", self.argumentos("--somente-validar")),
            patch("iguia_ai.experimentos.executar_rag.criar_cliente_llm") as criar_cliente,
            patch("iguia_ai.experimentos.executar_rag.EmbeddingsBge") as criar_bge,
            patch("iguia_ai.experimentos.executar_rag.carregar_pgvector_configurado") as carregar_pg,
            patch("iguia_ai.experimentos.executar_rag.carregar_indice") as carregar_numpy,
            redirect_stdout(saida),
        ):
            principal()
        registro = json.loads(saida.getvalue())
        self.assertEqual(registro["status"], "configuracao_validada_localmente")
        self.assertEqual(registro["solicitacao"], self.dados)
        self.assertEqual(registro["arquitetura"], "A1_NAIVE")
        self.assertEqual(registro["armazenamento_vetorial"], "pgvector")
        self.assertEqual(registro["chamadas_api_reais"], 0)
        self.assertFalse(registro["conexao_banco_executada"])
        self.assertFalse(registro["bge_carregado"])
        self.assertFalse(registro["autenticacao_provedor_validada"])
        self.assertNotIn("chave-ficticia", saida.getvalue())
        self.assertNotIn("senha-ficticia", saida.getvalue())
        criar_cliente.assert_not_called()
        criar_bge.assert_not_called()
        carregar_pg.assert_not_called()
        carregar_numpy.assert_not_called()

    def test_argumento_modelo_prevalece_sobre_ambiente_na_validacao(self):
        registro = self.executar("--somente-validar", "--modelo", "modelo-do-argumento")
        self.assertEqual(registro["gemini"]["modelo"], "modelo-do-argumento")

    def test_solicitacao_invalida_falha_antes_de_preparar_dependencias(self):
        self.dados["secao"]["reference_context_ids"] = ["id_ground_truth_indevido"]
        self.caminho_solicitacao.write_text(json.dumps(self.dados), encoding="utf-8")
        with (
            patch("sys.argv", self.argumentos("--somente-validar")),
            patch("iguia_ai.experimentos.executar_rag.criar_cliente_llm") as criar_cliente,
            patch("iguia_ai.experimentos.executar_rag.EmbeddingsBge") as criar_bge,
            patch("iguia_ai.experimentos.executar_rag.carregar_pgvector_configurado") as carregar_pg,
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as encerramento,
        ):
            principal()
        self.assertEqual(encerramento.exception.code, 2)
        criar_cliente.assert_not_called()
        criar_bge.assert_not_called()
        carregar_pg.assert_not_called()

    def test_saida_existente_nao_e_sobrescrita_e_impede_chamadas(self):
        self.caminho_saida.write_text("Resultado anterior.\n", encoding="utf-8")
        with (
            patch("sys.argv", self.argumentos("--saida", str(self.caminho_saida))),
            patch("iguia_ai.experimentos.executar_rag.criar_cliente_llm") as criar_cliente,
            patch("iguia_ai.experimentos.executar_rag.carregar_pgvector_configurado") as carregar_pg,
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as encerramento,
        ):
            principal()
        self.assertEqual(encerramento.exception.code, 2)
        self.assertEqual(self.caminho_saida.read_text(encoding="utf-8"), "Resultado anterior.\n")
        criar_cliente.assert_not_called()
        carregar_pg.assert_not_called()

    def test_execucao_numpy_grava_novo_registro_com_origem_e_sem_segredos(self):
        registro = self.executar("--armazenamento", "numpy", "--saida", str(self.caminho_saida))
        salvo = json.loads(self.caminho_saida.read_text(encoding="utf-8"))
        self.assertEqual(salvo, registro)
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(registro["architecture"], "A1_NAIVE")
        self.assertEqual(registro["armazenamento_vetorial"], "numpy")
        self.assertEqual(registro["solicitacao"], self.dados)
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(registro["retrieval_calls"], 1)
        self.assertIn("matriz", registro["hashes_entrada_sha256"])
        self.assertTrue(self.cliente.fechado)
        self.assertNotIn("chave-ficticia", self.caminho_saida.read_text(encoding="utf-8"))
        self.assertNotIn("reference_context_ids", registro)
        self.assertNotIn("faithfulness", registro)

    def test_execucao_a2_pgvector_gera_duas_chamadas_e_fecha_recursos(self):
        self.cliente.respostas = [resposta_falsa("HIPOTESE_EXCLUSIVA"), resposta_falsa()]
        registro = self.executar("--arquitetura", "A2_HYDE")
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(registro["architecture"], "A2_HYDE")
        self.assertEqual(registro["llm_calls"], 2)
        self.assertEqual(registro["chamadas_api_reais"], 2)
        self.assertEqual(registro["retrieval_calls"], 1)
        self.assertEqual(self.modelo.modelo.encode.call_args.args[0], ["HIPOTESE_EXCLUSIVA"])
        self.assertNotIn("HIPOTESE_EXCLUSIVA", self.cliente.chamadas[1][0].entrada)
        self.assertTrue(self.cliente.fechado)
        self.assertTrue(self.conexao.fechada)

    def test_falha_de_geracao_preserva_registro_parcial_sem_nota_de_qualidade(self):
        self.cliente.respostas = [ErroGeracaoLlm(
            "Resposta incompleta de teste.", modelo="modelo-ficticio",
            tokens_entrada=9, tokens_saida=2, tokens_pensamento=4,
            tokens_total=15, motivo_finalizacao="MAX_TOKENS",
        )]
        saida = io.StringIO()
        with (
            patch("sys.argv", self.argumentos("--saida", str(self.caminho_saida))),
            patch("iguia_ai.experimentos.executar_rag.criar_cliente_llm", return_value=self.cliente),
            patch("iguia_ai.experimentos.executar_rag.EmbeddingsBge", return_value=self.modelo),
            patch("iguia_ai.experimentos.executar_rag.carregar_pgvector_configurado", return_value=self.postgres),
            redirect_stdout(saida),
            self.assertRaises(SystemExit) as encerramento,
        ):
            principal()
        registro = json.loads(saida.getvalue())
        self.assertEqual(encerramento.exception.code, 1)
        self.assertEqual(registro["status"], "erro")
        self.assertIsNone(registro["generated_response"])
        self.assertEqual(registro["total_tokens"], 15)
        self.assertEqual(registro["llm_calls"], 1)
        self.assertTrue(registro["errors"])
        self.assertNotIn("context_precision", registro)
        self.assertNotIn("faithfulness", registro)
        self.assertEqual(json.loads(self.caminho_saida.read_text(encoding="utf-8")), registro)
        self.assertTrue(self.cliente.fechado)
        self.assertTrue(self.conexao.fechada)

    def test_falha_preparando_bge_fecha_recursos_sem_chamada_llm(self):
        self.modelo.carregar_modelo = Mock(side_effect=RuntimeError("Falha fictícia preparando encoder."))
        with (
            patch("sys.argv", self.argumentos("--saida", str(self.caminho_saida))),
            patch("iguia_ai.experimentos.executar_rag.criar_cliente_llm", return_value=self.cliente),
            patch("iguia_ai.experimentos.executar_rag.EmbeddingsBge", return_value=self.modelo),
            patch("iguia_ai.experimentos.executar_rag.carregar_pgvector_configurado", return_value=self.postgres),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as encerramento,
        ):
            principal()
        self.assertEqual(encerramento.exception.code, 2)
        self.assertEqual(self.cliente.chamadas_api, 0)
        self.assertFalse(self.cliente.chamadas)
        self.assertFalse(self.caminho_saida.exists())
        self.assertTrue(self.cliente.fechado)
        self.assertTrue(self.conexao.fechada)

    def test_erro_encerrando_cliente_preserva_resposta_e_usage_no_json_final(self):
        self.cliente.encerrar = Mock(side_effect=OSError("Falha fictícia encerrando cliente."))
        saida = io.StringIO()
        with (
            patch("sys.argv", self.argumentos("--saida", str(self.caminho_saida))),
            patch("iguia_ai.experimentos.executar_rag.criar_cliente_llm", return_value=self.cliente),
            patch("iguia_ai.experimentos.executar_rag.EmbeddingsBge", return_value=self.modelo),
            patch("iguia_ai.experimentos.executar_rag.carregar_pgvector_configurado", return_value=self.postgres),
            redirect_stdout(saida),
            self.assertRaises(SystemExit) as encerramento,
        ):
            principal()
        registro = json.loads(saida.getvalue())
        self.assertEqual(encerramento.exception.code, 1)
        self.assertEqual(registro["status"], "erro")
        self.assertEqual(registro["generated_response"], "Orientação de teste.")
        self.assertEqual(registro["input_tokens"], 17)
        self.assertEqual(registro["output_tokens"], 8)
        self.assertEqual(registro["total_tokens"], 25)
        self.assertEqual(registro["llm_calls"], 1)
        self.assertTrue(registro["errors"])
        self.assertEqual(json.loads(self.caminho_saida.read_text(encoding="utf-8")), registro)
        self.cliente.encerrar.assert_called_once()
        self.assertTrue(self.conexao.fechada)

    def test_solicitacao_alterada_pelo_loader_falha_antes_de_chamada_api(self):
        solicitacao = solicitacao_de_dados(self.dados)
        def carregar_e_alterar(caminho):
            alterados = json.loads(json.dumps(self.dados))
            alterados["secao"]["conteudo"] += " Alteração durante a leitura."
            caminho.write_text(json.dumps(alterados, ensure_ascii=False), encoding="utf-8")
            return solicitacao
        with (
            patch("sys.argv", self.argumentos("--saida", str(self.caminho_saida))),
            patch("iguia_ai.experimentos.executar_rag.carregar_solicitacao", side_effect=carregar_e_alterar),
            patch("iguia_ai.experimentos.executar_rag.criar_cliente_llm", return_value=self.cliente),
            patch("iguia_ai.experimentos.executar_rag.EmbeddingsBge", return_value=self.modelo),
            patch("iguia_ai.experimentos.executar_rag.carregar_pgvector_configurado", return_value=self.postgres),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as encerramento,
        ):
            principal()
        self.assertEqual(encerramento.exception.code, 2)
        self.assertEqual(self.cliente.chamadas_api, 0)
        self.assertFalse(self.cliente.chamadas)
        self.assertFalse(self.caminho_saida.exists())


if __name__ == "__main__":
    unittest.main()
