import io
import json
import os
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from iguia_ai.experimentos import testar_a1, testar_a2, testar_recuperacao
from iguia_ai.recuperacao import recuperador
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.recuperacao.pgvector import importar_indice_pgvector
from iguia_ai.solicitacoes import solicitacao_de_dados
from testes.test_arquiteturas_rag import resposta_falsa
from testes.test_consulta_contextualizada import dados_solicitacao
from testes.test_execucao_rag import ClienteGeminiFalso
from testes.test_pgvector import ConexaoPostgresFalsa, criar_indice_teste


class TestesComandosInspecao(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.modelo, self.indice, caminho_corpus = criar_indice_teste(self.raiz)
        self.dados = dados_solicitacao()
        self.solicitacao = solicitacao_de_dados(self.dados)
        caminho_solicitacao = self.raiz / "solicitacao.json"
        caminho_solicitacao.write_text(json.dumps(self.dados, ensure_ascii=False), encoding="utf-8")
        caminho_configuracao = self.raiz / "configuracao.json"
        caminho_configuracao.write_text(json.dumps({
            "arquivo_chunks": str(caminho_corpus), "diretorio_indice": str(self.raiz / "indice"),
            "diretorio_modelos": str(self.raiz / "modelos"), "modelo_embeddings": self.modelo.nome_modelo,
            "revisao_modelo": self.modelo.revisao, "dispositivo": "cpu", "tamanho_lote": 2, "top_k": 3,
        }), encoding="utf-8")
        caminho_ambiente = self.raiz / ".env"
        caminho_ambiente.write_text("", encoding="utf-8")
        self.saidas = self.raiz / "saidas"
        self.clientes = []
        self.conexoes = []
        self.respostas = [resposta_falsa()]
        pilha = ExitStack()
        self.addCleanup(pilha.close)
        pilha.enter_context(patch.dict(os.environ, {
            "PROVEDOR_LLM": "gemini", "GEMINI_HABILITADO": "true", "GEMINI_API_KEY": "chave-ficticia", "GEMINI_MODEL": "modelo-ficticio", "PGPASSWORD": "senha-ficticia",
        }, clear=True))
        for nome, valor in (
            ("iguia_ai.configuracao.ambiente.CAMINHO_AMBIENTE", caminho_ambiente),
            ("iguia_ai.experimentos.inspecao.DIRETORIO_SAIDAS", self.saidas),
            ("iguia_ai.experimentos.inspecao.SOLICITACAO_PADRAO", caminho_solicitacao),
            ("iguia_ai.experimentos.executar_rag.SOLICITACAO_PADRAO", caminho_solicitacao),
            ("iguia_ai.experimentos.executar_rag.CONFIGURACAO_PADRAO", caminho_configuracao),
            ("iguia_ai.experimentos.preparar_indice.CONFIGURACAO_PADRAO", caminho_configuracao),
        ):
            pilha.enter_context(patch(nome, valor))
        self.criar_cliente = pilha.enter_context(patch("iguia_ai.experimentos.executar_rag.criar_cliente_llm", side_effect=self.novo_cliente))
        self.criar_bge_rag = pilha.enter_context(patch("iguia_ai.experimentos.executar_rag.EmbeddingsBge", return_value=self.modelo))
        self.criar_bge_recuperacao = pilha.enter_context(patch("iguia_ai.recuperacao.recuperador.EmbeddingsBge", return_value=self.modelo))
        self.carregar_pg_rag = pilha.enter_context(patch("iguia_ai.experimentos.executar_rag.carregar_pgvector_configurado", side_effect=self.novo_pgvector))
        self.carregar_pg_recuperacao = pilha.enter_context(patch("iguia_ai.recuperacao.armazenamento.carregar_pgvector_configurado", side_effect=self.novo_pgvector))

    def novo_cliente(self, configuracao):
        cliente = ClienteGeminiFalso(list(self.respostas))
        self.clientes.append(cliente)
        return cliente

    def novo_pgvector(self, configuracao):
        conexao = ConexaoPostgresFalsa()
        self.conexoes.append(conexao)
        return importar_indice_pgvector(conexao, self.indice)

    def executar(self, comando, *opcoes):
        saida = io.StringIO()
        with patch("sys.argv", ["comando_inspecao", *opcoes]), redirect_stdout(saida):
            comando()
        return json.loads(saida.getvalue())

    def verificar_json_salvo(self, registro):
        caminho = Path(registro["arquivo_saida"])
        self.assertEqual(caminho.parent, self.saidas)
        self.assertEqual(json.loads(caminho.read_text(encoding="utf-8")), registro)

    def test_recuperacao_sem_argumentos_preserva_texto_e_fragmentos_sem_llm(self):
        registro = self.executar(testar_recuperacao.principal)
        self.verificar_json_salvo(registro)
        self.assertEqual(registro["armazenamento_vetorial"], "pgvector")
        self.assertEqual(registro["solicitacao"], self.dados)
        self.assertEqual(registro["texto_efetivo_busca"], construir_consulta(self.solicitacao))
        self.assertEqual(self.modelo.modelo.encode.call_args.args[0], [registro["texto_efetivo_busca"]])
        self.assertEqual(registro["llm_calls"], 0)
        for resultado, chunk in zip(registro["resultados"], self.indice.chunks, strict=True):
            esperado = json.loads(json.dumps(asdict(chunk)))
            self.assertEqual({campo: resultado[campo] for campo in esperado}, esperado)
        self.criar_cliente.assert_not_called()
        self.assertTrue(self.conexoes[0].fechada)

    def test_a1_a2_sem_argumentos_registram_as_etapas_e_prompts_na_ordem(self):
        for comando, arquitetura, respostas in (
            (testar_a1.principal, "A1_NAIVE", [resposta_falsa("Orientação A1.")]),
            (testar_a2.principal, "A2_HYDE", [resposta_falsa("HIPOTESE_EXCLUSIVA"), resposta_falsa("Orientação A2.")]),
        ):
            with self.subTest(arquitetura=arquitetura):
                self.respostas = respostas
                registro = self.executar(comando)
                self.verificar_json_salvo(registro)
                self.assertEqual(registro["architecture"], arquitetura)
                self.assertEqual(registro["status"], "sucesso")
                self.assertEqual(registro["armazenamento_vetorial"], "pgvector")
                self.assertEqual(registro["solicitacao"], self.dados)
                self.assertEqual(registro["llm_calls"], len(respostas))
                self.assertEqual([chamada["resposta"] for chamada in registro["chamadas_llm"]], [resposta.texto for resposta in respostas])
                cliente = self.clientes[-1]
                for chamada, (prompt, parametros) in zip(registro["chamadas_llm"], cliente.chamadas, strict=True):
                    self.assertEqual(chamada["prompt"], asdict(prompt))
                    self.assertEqual(chamada["parametros_geracao"], asdict(parametros))
                if arquitetura == "A2_HYDE":
                    self.assertNotIn("HIPOTESE_EXCLUSIVA", registro["chamadas_llm"][1]["prompt"]["entrada"])
                self.assertTrue(cliente.fechado)
                self.assertTrue(self.conexoes[-1].fechada)

    def test_execucoes_repetidas_geram_arquivos_unicos_sem_substituir_resultado(self):
        primeiro = self.executar(testar_a1.principal)
        primeiro_caminho = Path(primeiro["arquivo_saida"])
        primeiro_conteudo = primeiro_caminho.read_bytes()
        segundo = self.executar(testar_a1.principal)
        self.assertNotEqual(primeiro["arquivo_saida"], segundo["arquivo_saida"])
        self.assertEqual(primeiro_caminho.read_bytes(), primeiro_conteudo)
        self.verificar_json_salvo(segundo)

    def test_saida_existente_e_rejeitada_antes_de_bge_banco_ou_llm(self):
        caminho = self.raiz / "resultado_existente.json"
        caminho.write_text("Resultado anterior.\n", encoding="utf-8")
        for comando in (testar_recuperacao.principal, testar_a1.principal, testar_a2.principal):
            with (
                self.subTest(comando=comando.__module__),
                patch("sys.argv", ["comando_inspecao", "--saida", str(caminho)]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as encerramento,
            ):
                comando()
            self.assertEqual(encerramento.exception.code, 2)
        self.assertEqual(caminho.read_text(encoding="utf-8"), "Resultado anterior.\n")
        self.criar_cliente.assert_not_called()
        self.criar_bge_rag.assert_not_called()
        self.criar_bge_recuperacao.assert_not_called()
        self.carregar_pg_rag.assert_not_called()
        self.carregar_pg_recuperacao.assert_not_called()

    def test_modos_de_consulta_e_validacao_nao_criam_clientes_ou_saidas(self):
        consulta = self.executar(testar_recuperacao.principal, "--somente-consulta")
        self.assertEqual(consulta["consulta_recuperacao"], construir_consulta(self.solicitacao))
        for comando in (testar_a1.principal, testar_a2.principal):
            registro = self.executar(comando, "--somente-validar")
            self.assertEqual(registro["chamadas_api_reais"], 0)
            self.assertFalse(registro["bge_carregado"])
            self.assertFalse(registro["conexao_banco_executada"])
        self.assertFalse(self.saidas.exists())
        self.criar_cliente.assert_not_called()
        self.criar_bge_rag.assert_not_called()
        self.criar_bge_recuperacao.assert_not_called()
        self.carregar_pg_rag.assert_not_called()
        self.carregar_pg_recuperacao.assert_not_called()

    def test_recuperacao_legacy_mantem_entrada_obrigatoria_e_numpy_padrao(self):
        with patch("sys.argv", ["recuperador"]), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as encerramento:
            recuperador.principal()
        self.assertEqual(encerramento.exception.code, 2)
        registro = self.executar(recuperador.principal, "--texto", "  Consulta livre.  ")
        self.assertEqual(registro["armazenamento_vetorial"], "numpy")
        self.assertEqual(registro["texto_efetivo_busca"], "  Consulta livre.  ")
        self.assertNotIn("arquivo_saida", registro)
        self.assertFalse(self.saidas.exists())
        self.carregar_pg_recuperacao.assert_not_called()


if __name__ == "__main__":
    unittest.main()
