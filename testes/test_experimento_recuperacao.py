"""Execução controlada e retomada, com todos os serviços substituídos por dublês."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from iguia_ai.configuracao.gemini import ConfiguracaoGemini
from iguia_ai.experimentos import executar_recuperacao as comando
from iguia_ai.experimentos.dataset import CasoExperimento, OrigemCaso, ReferenciasCaso
from iguia_ai.experimentos.estado_experimento import carregar_registros, validar_reutilizacao
from iguia_ai.experimentos.fluxo_recuperacao import executar_caso, reutilizar_sucesso
from iguia_ai.geracao.cliente import ErroGeracaoLlm, ParametrosGeracao, RespostaLlm
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.recuperacao.indice import IndiceVetorial, calcular_hash
from iguia_ai.solicitacoes import DadosCaderno, DadosSecao, SolicitacaoOrientacao
from testes.test_arquiteturas_rag import ClienteLlmFalso
from testes.test_recuperacao import criar_chunk, criar_modelo_falso, gravar_chunks, metadados_modelo


class TestesExperimentoRecuperacao(unittest.TestCase):
    def setUp(self):
        self.modelo = criar_modelo_falso(limite_tokens=1000)
        self.chunks = tuple(criar_chunk(f"chunk_{numero}") for numero in range(5))
        self.indice = IndiceVetorial(
            self.chunks,
            np.array([[1, 0], [0, 1], [.6, .8], [.8, .6], [-1, 0]], dtype=np.float32),
            metadados_modelo(self.modelo),
        )
        self.caso = CasoExperimento(
            "caso_1", SolicitacaoOrientacao(
                DadosCaderno("Caderno de teste", "IP", "Produto de teste"),
                DadosSecao("Nome geográfico", ' Texto original.\nPreservar "acentuação". ', ("NOME_GEOGRAFICO",)),
            ), OrigemCaso("Documento de teste", "https://exemplo.invalid/caderno.pdf", "Página 2", True),
        )
        self.referencia = ReferenciasCaso("caso_1", ("chunk_2", "chunk_0"), "Justificativa secreta para pontuação.", "a" * 64)
        self.parametros = ParametrosGeracao()
        self.configuracao_hyde = {"modelo": ClienteLlmFalso.nome_modelo, "parametros_geracao": asdict(self.parametros)}
        self.proveniencia = {
            "versao_registro": 3, "assinatura_recuperacao": "assinatura-teste",
            "configuracao_hyde": self.configuracao_hyde,
            "configuracao_recuperacao": {
                "top_k": 5, "modelo_embeddings": self.modelo.nome_modelo,
                "revisao_modelo": self.modelo.revisao,
            }, "identificador_indice_pgvector": "indice-teste",
            "hashes_entrada_sha256": {nome: nome for nome in ("casos", "referencias", "corpus", "configuracao", "metadados_indice")},
        }

    def cliente(self, texto="Hipótese hipotética exclusiva para recuperação.", **uso):
        resposta = RespostaLlm(texto, ClienteLlmFalso.nome_modelo, **uso)
        cliente = ClienteLlmFalso([resposta])
        cliente.encerrar = Mock()
        return cliente

    def executar(self, arquitetura="A1", **opcoes):
        return executar_caso(
            self.caso, self.referencia, self.modelo, self.indice, arquitetura,
            self.proveniencia, parametros=self.parametros, **opcoes,
        )

    def test_a1_nao_chama_llm_e_preserva_texto_ids_paginas_e_ordem(self):
        cliente = Mock()
        registro = self.executar(cliente=cliente)
        self.assertEqual(registro["status"], "sucesso")
        cliente.gerar.assert_not_called()
        self.assertEqual(registro["llm_calls"], 0)
        self.assertEqual(registro["input_tokens"], 0)
        self.assertEqual(registro["texto_efetivo_busca"], construir_consulta(self.caso.solicitacao))
        self.assertEqual(self.modelo.modelo.encode.call_args.args[0], [registro["consulta_recuperacao"]])
        self.assertEqual(registro["retrieved_context_ids"], ["chunk_2", "chunk_3", "chunk_1", "chunk_0", "chunk_4"])
        self.assertEqual(registro["metricas"]["recall_5"], 1)
        self.assertEqual(registro["metricas"]["precision_5"], .4)
        self.assertEqual([item["rank"] for item in registro["resultados"]], [1, 2, 3, 4, 5])
        self.assertEqual(registro["resultados"][0]["fragmentos"], asdict(self.chunks[2])["fragmentos"])
        self.assertEqual(registro["solicitacao"]["secao"]["conteudo"], self.caso.solicitacao.secao.conteudo)
        self.assertIsNone(registro["latencias"]["hyde_ms"])
        for nome in ("embeddings_ms", "busca_vetorial_ms", "total_ms"):
            self.assertGreaterEqual(registro["latencias"][nome], 0)

    def test_a2_chama_somente_hyde_sem_prompt_final_e_sem_vazamento_do_gabarito(self):
        cliente = self.cliente(tokens_entrada=20, tokens_saida=8, tokens_pensamento=2, tokens_total=30)
        registro = self.executar("A2", cliente=cliente)
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(len(cliente.chamadas), 1)
        prompt, parametros = cliente.chamadas[0]
        self.assertEqual(prompt.finalidade, "hipotese_hyde")
        self.assertEqual(prompt.entrada, construir_consulta(self.caso.solicitacao))
        self.assertEqual(parametros.temperatura, 0)
        for texto in (*self.referencia.ids_contexto, self.referencia.justificativa):
            self.assertNotIn(texto, prompt.entrada)
            self.assertNotIn(texto, prompt.instrucoes)
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(registro["texto_efetivo_busca"], registro["hipotese_hyde"])
        self.assertEqual(self.modelo.modelo.encode.call_args.args[0], [registro["hipotese_hyde"]])
        self.assertEqual(registro["total_tokens"], 30)
        self.assertNotIn("generated_response", registro)
        self.assertIsNone(registro["estimativa_custo"])
        self.assertGreaterEqual(registro["latencias"]["hyde_ms"], 0)
        validar_reutilizacao(registro, self.caso, self.referencia, self.proveniencia, "A2", exigir_hyde=True)

    def test_tokens_desconhecidos_permanecem_null(self):
        cliente = self.cliente(tokens_entrada=None, tokens_saida=8, tokens_pensamento=None, tokens_total=None)
        registro = self.executar("A2", cliente=cliente)
        self.assertEqual(registro["status"], "sucesso")
        self.assertIsNone(registro["input_tokens"])
        self.assertIsNone(registro["thought_tokens"])
        self.assertIsNone(registro["total_tokens"])
        self.assertEqual(registro["output_tokens"], 8)

    def test_falha_hyde_para_antes_do_encoder_preservando_consumo_conhecido(self):
        cliente = ClienteLlmFalso([ErroGeracaoLlm("Falha de teste.", modelo="falso", tokens_entrada=12)])
        registro = self.executar("A2", cliente=cliente)
        self.assertEqual(registro["status"], "erro")
        self.assertEqual(registro["etapa_erro"], "geracao_hyde")
        self.assertEqual(registro["categoria_erro"], "llm")
        self.assertEqual(registro["input_tokens"], 12)
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(registro["retrieval_calls"], 0)
        self.assertIsNone(registro["metricas"])
        self.modelo.modelo.encode.assert_not_called()

    def test_categoria_conexao_da_llm_e_preservada_apos_encapsulamento(self):
        cliente = ClienteLlmFalso([ErroGeracaoLlm("Conexão de teste indisponível.", modelo="falso", categoria="conexao")])
        registro = self.executar("A2", cliente=cliente)
        self.assertEqual(registro["etapa_erro"], "geracao_hyde")
        self.assertEqual(registro["categoria_erro"], "conexao")
        self.assertEqual(registro["llm_calls"], 1)

    def test_falha_embedding_preserva_hipotese_e_timeout_e_identificado(self):
        self.modelo.modelo.encode.side_effect = TimeoutError("Timeout controlado no encoder.")
        registro = self.executar("A2", cliente=self.cliente())
        self.assertEqual(registro["etapa_erro"], "embeddings")
        self.assertEqual(registro["categoria_erro"], "timeout")
        self.assertTrue(registro["hipotese_hyde"])
        self.assertEqual(registro["retrieval_calls"], 0)
        self.assertIsNone(registro["latencias"]["busca_vetorial_ms"])

    def test_falha_busca_e_diferenciada_de_falha_llm(self):
        with patch("iguia_ai.experimentos.fluxo_recuperacao.buscar_por_vetor", side_effect=ConnectionError("Conexão controlada.")):
            registro = self.executar("A2", cliente=self.cliente())
        self.assertEqual(registro["etapa_erro"], "busca_vetorial")
        self.assertEqual(registro["categoria_erro"], "conexao")
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(registro["retrieval_calls"], 1)
        self.assertIsNone(registro["metricas"])

    def test_modelo_incompativel_falha_antes_de_chamar_llm(self):
        self.indice.metadados["revisao_modelo"] = "outra revisão"
        cliente = self.cliente()
        registro = self.executar("A2", cliente=cliente)
        self.assertEqual(registro["etapa_erro"], "validacao_configuracao")
        self.assertEqual(cliente.chamadas, [])
        self.modelo.modelo.encode.assert_not_called()

    def test_cache_hyde_evitar_nova_chamada_e_continua_reutilizavel(self):
        anterior = self.executar("A2", cliente=self.cliente(tokens_entrada=20, tokens_saida=8))
        cliente = Mock()
        registro = self.executar("A2", cliente=cliente, hipotese_anterior=anterior)
        self.assertEqual(registro["status"], "sucesso")
        cliente.gerar.assert_not_called()
        self.assertTrue(registro["hipotese_reutilizada"])
        self.assertEqual(registro["llm_calls"], 0)
        self.assertEqual(registro["total_tokens"], 0)
        self.assertEqual(registro["latencias"]["hyde_ms"], 0)
        self.assertEqual(registro["hyde_origem"]["chamadas_llm"], anterior["chamadas_llm"])
        validar_reutilizacao(registro, self.caso, self.referencia, self.proveniencia, "A2", exigir_hyde=True)

    def test_retomada_sucesso_preserva_ranking_e_uso_original_apos_varios_ciclos(self):
        anterior = self.executar("A2", cliente=self.cliente(tokens_entrada=20, tokens_saida=8))
        primeiro = reutilizar_sucesso(anterior, "rodada_2")
        segundo = reutilizar_sucesso(primeiro, "rodada_3")
        for registro in (primeiro, segundo):
            self.assertEqual(registro["retrieved_context_ids"], anterior["retrieved_context_ids"])
            self.assertEqual(registro["llm_calls"], 0)
            self.assertEqual(registro["retrieval_calls"], 0)
            self.assertEqual(registro["uso_origem"]["llm_calls"], 1)
            self.assertEqual(registro["uso_origem"]["run_id"], anterior["run_id"])
            self.assertTrue(registro["registro_reutilizado"])
            validar_reutilizacao(registro, self.caso, self.referencia, self.proveniencia, "A2", exigir_hyde=True)


class TestesComandoExperimento(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.modelo = criar_modelo_falso(limite_tokens=1000)
        self.chunks = tuple(criar_chunk(f"chunk_{numero}") for numero in range(5))
        self.indice = IndiceVetorial(
            self.chunks, np.array([[1, 0], [0, 1], [.6, .8], [.8, .6], [-1, 0]], dtype=np.float32),
            metadados_modelo(self.modelo),
        )
        self.corpus = self.raiz / "chunks.jsonl"
        gravar_chunks(self.corpus, self.chunks)
        self.casos = self.raiz / "casos.jsonl"
        self.referencias = self.raiz / "referencias.jsonl"
        self.metadados = self.raiz / "metadados.json"
        self.configuracao = self.raiz / "configuracao.json"
        self.saida = self.raiz / "resultado.jsonl"
        self.registros_casos = []
        for numero in range(2):
            self.registros_casos.append({
                "case_id": f"caso_{numero}",
                "solicitacao": {
                    "caderno": {"titulo": "Caderno fictício", "especie_ig": "IP", "produto_servico": "Produto de teste"},
                    "secao": {"titulo": "Nome", "conteudo": f"Texto original {numero}.", "requisitos_normativos": ["NOME_GEOGRAFICO"]},
                },
                "origem": {"documento": "Documento de teste", "referencia": "https://exemplo.invalid/falso.pdf", "localizacao": "Página 2", "caderno_aprovado": True},
            })
        self.gravar(self.casos, self.registros_casos)
        self.gravar(self.referencias, [{
            "case_id": caso["case_id"], "reference_context_ids": ["chunk_2", "chunk_0"],
            "justificativa": "Referências fictícias.", "hash_corpus_sha256": calcular_hash(self.corpus),
        } for caso in self.registros_casos])
        self.metadados.write_text(json.dumps({
            **metadados_modelo(self.modelo), "hash_corpus_sha256": calcular_hash(self.corpus),
            "ids_chunks": [chunk.id_chunk for chunk in self.chunks],
        }), encoding="utf-8")
        self.configuracao.write_text(json.dumps({
            "modelo_embeddings": self.modelo.nome_modelo, "revisao_modelo": self.modelo.revisao,
            "top_k": 5, "arquivo_chunks": str(self.corpus), "diretorio_indice": str(self.raiz),
            "diretorio_modelos": str(self.raiz / "modelo"), "dispositivo": "cpu", "tamanho_lote": 2,
        }), encoding="utf-8")
        self.configuracao_gemini = ConfiguracaoGemini(
            "chave-ficticia-exclusiva-teste", "llm-controlada-de-teste",
            parametros=ParametrosGeracao(temperatura=1, limite_tokens_saida=1024),
        )

    def gravar(self, caminho, registros):
        caminho.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in registros), encoding="utf-8")

    def argumentos(self, arquitetura="A1", *extras):
        return [
            "experimento", "--arquitetura", arquitetura, "--casos", str(self.casos),
            "--referencias", str(self.referencias), "--configuracao", str(self.configuracao), *extras,
        ]

    def executar(self, arquitetura="A1", extras=(), codigo_esperado=None, **servicos):
        saida, erros = io.StringIO(), io.StringIO()
        with (
            patch("sys.argv", self.argumentos(arquitetura, *extras)), redirect_stdout(saida), redirect_stderr(erros),
            patch.object(comando, "carregar_pgvector_configurado", **servicos.get("indice", {"return_value": self.indice})) as indice,
            patch.object(comando, "EmbeddingsBge", **servicos.get("modelo", {"return_value": self.modelo})) as modelo,
            patch.object(comando, "criar_cliente_llm", **servicos.get("cliente", {"side_effect": AssertionError("Cliente não esperado.")})) as cliente,
            patch.object(comando, "carregar_configuracao_llm", return_value=self.configuracao_gemini) as carregar_gemini,
        ):
            if codigo_esperado is None:
                comando.principal()
            else:
                with self.assertRaises(SystemExit) as capturado:
                    comando.principal()
                self.assertEqual(capturado.exception.code, codigo_esperado, erros.getvalue())
        return saida.getvalue(), erros.getvalue(), indice, modelo, cliente, carregar_gemini

    def test_somente_validar_a1_e_a2_nao_prepara_servicos_ou_expoe_chave(self):
        for arquitetura in ("A1", "A2"):
            texto, _, indice, modelo, cliente, carregar_gemini = self.executar(arquitetura, ("--somente-validar",))
            registro = json.loads(texto)
            self.assertEqual(registro["status"], "experimento_validado_localmente")
            self.assertEqual(registro["quantidade_casos"], 2)
            self.assertEqual(registro["llm_calls"], 0)
            self.assertNotIn("chave-ficticia", texto)
            indice.assert_not_called()
            modelo.assert_not_called()
            cliente.assert_not_called()
            if arquitetura == "A1":
                carregar_gemini.assert_not_called()
            else:
                self.assertEqual(registro["proveniencia"]["configuracao_hyde"]["parametros_geracao"]["temperatura"], 0)

    def test_saida_existente_e_preservada_antes_de_preparar_servicos(self):
        self.saida.write_text("conteúdo anterior", encoding="utf-8")
        _, _, indice, modelo, cliente, _ = self.executar(extras=("--saida", str(self.saida)), codigo_esperado=2)
        self.assertEqual(self.saida.read_text(encoding="utf-8"), "conteúdo anterior")
        indice.assert_not_called()
        modelo.assert_not_called()
        cliente.assert_not_called()

    def test_falha_preparacao_indice_grava_checkpoint_para_todos_casos(self):
        _, _, _, modelo, cliente, _ = self.executar(
            extras=("--saida", str(self.saida)), codigo_esperado=1,
            indice={"side_effect": ConnectionError("Conexão indisponível para teste.")},
        )
        registros = carregar_registros(self.saida)
        self.assertEqual(len(registros), 2)
        self.assertTrue(all(item["etapa_erro"] == "preparacao_indice" for item in registros.values()))
        self.assertTrue(all(item["categoria_erro"] == "conexao" for item in registros.values()))
        self.assertTrue(all(item["metricas"] is None for item in registros.values()))
        modelo.assert_not_called()
        cliente.assert_not_called()

    def test_cli_a1_executa_busca_sem_preparar_gemini(self):
        _, _, indice, modelo, cliente, carregar_gemini = self.executar(extras=("--saida", str(self.saida)))
        registros = carregar_registros(self.saida)
        self.assertEqual(len(registros), 2)
        self.assertTrue(all(item["status"] == "sucesso" and item["llm_calls"] == 0 for item in registros.values()))
        indice.assert_called_once()
        modelo.assert_called_once()
        cliente.assert_not_called()
        carregar_gemini.assert_not_called()

    def test_cli_a2_gera_apenas_uma_hipotese_por_caso_e_fecha_cliente(self):
        cliente = ClienteLlmFalso([
            RespostaLlm("Hipótese do primeiro caso.", "modelo-falso", tokens_entrada=12, tokens_saida=5),
            RespostaLlm("Hipótese do segundo caso.", "modelo-falso", tokens_entrada=13, tokens_saida=6),
        ])
        cliente.encerrar = Mock()
        self.executar("A2", ("--saida", str(self.saida)), cliente={"return_value": cliente})
        registros = carregar_registros(self.saida)
        self.assertEqual(len(cliente.chamadas), 2)
        self.assertEqual([prompt.finalidade for prompt, _ in cliente.chamadas], ["hipotese_hyde", "hipotese_hyde"])
        self.assertTrue(all(parametros.temperatura == 0 for _, parametros in cliente.chamadas))
        self.assertTrue(all(item["llm_calls"] == 1 for item in registros.values()))
        cliente.encerrar.assert_called_once()

    def test_retomar_reprocessa_somente_falhas_e_preserva_sucessos(self):
        self.modelo.modelo.encode.side_effect = [np.array([[.6, .8]], dtype=np.float32), RuntimeError("Falha de teste no segundo caso.")]
        self.executar(extras=("--saida", str(self.saida)), codigo_esperado=1)
        anteriores = carregar_registros(self.saida)
        self.assertEqual(anteriores["caso_0"]["status"], "sucesso")
        self.assertEqual(anteriores["caso_1"]["status"], "erro")
        novo_modelo = criar_modelo_falso(limite_tokens=1000)
        novo = self.raiz / "retomada.jsonl"
        self.executar(extras=("--retomar", str(self.saida), "--saida", str(novo)), modelo={"return_value": novo_modelo})
        resultados = carregar_registros(novo)
        novo_modelo.modelo.encode.assert_called_once()
        self.assertTrue(resultados["caso_0"]["registro_reutilizado"])
        self.assertFalse(resultados["caso_1"]["registro_reutilizado"])
        self.assertTrue(all(item["status"] == "sucesso" for item in resultados.values()))
        self.assertEqual(carregar_registros(self.saida), anteriores)

    def test_retomar_todos_sucessos_nao_abre_servicos(self):
        self.executar(extras=("--saida", str(self.saida)))
        novo = self.raiz / "retomada_integral.jsonl"
        _, _, indice, modelo, cliente, _ = self.executar(extras=("--retomar", str(self.saida), "--saida", str(novo)))
        indice.assert_not_called()
        modelo.assert_not_called()
        cliente.assert_not_called()
        self.assertTrue(all(item["registro_reutilizado"] for item in carregar_registros(novo).values()))

    def test_cli_a2_retomadas_sucessivas_validam_origem_do_hyde_sem_novas_chamadas(self):
        cliente = ClienteLlmFalso([
            RespostaLlm("Hipótese um.", "modelo-falso", tokens_entrada=12, tokens_saida=5),
            RespostaLlm("Hipótese dois.", "modelo-falso", tokens_entrada=13, tokens_saida=6),
        ])
        cliente.encerrar = Mock()
        self.executar("A2", ("--saida", str(self.saida)), cliente={"return_value": cliente})
        anterior = self.saida
        for numero in range(2):
            novo = self.raiz / f"a2_retomada_{numero}.jsonl"
            _, _, indice, modelo, construtor, _ = self.executar("A2", ("--retomar", str(anterior), "--saida", str(novo)))
            indice.assert_not_called()
            modelo.assert_not_called()
            construtor.assert_not_called()
            registros = carregar_registros(novo)
            self.assertTrue(all(item["registro_reutilizado"] for item in registros.values()))
            self.assertTrue(all(item["llm_calls"] == 0 for item in registros.values()))
            self.assertTrue(all(item["uso_origem"]["llm_calls"] == 1 for item in registros.values()))
            anterior = novo
        self.assertEqual(len(cliente.chamadas), 2)

    def test_cli_a2_falha_embedding_reutiliza_hipotese_ao_retomar(self):
        cliente = ClienteLlmFalso([
            RespostaLlm("Hipótese um.", "modelo-falso", tokens_entrada=12, tokens_saida=5),
            RespostaLlm("Hipótese dois.", "modelo-falso", tokens_entrada=13, tokens_saida=6),
        ])
        cliente.encerrar = Mock()
        self.modelo.modelo.encode.side_effect = RuntimeError("Falha controlada nos embeddings.")
        self.executar("A2", ("--saida", str(self.saida)), codigo_esperado=1, cliente={"return_value": cliente})
        anteriores = carregar_registros(self.saida)
        self.assertTrue(all(item["etapa_erro"] == "embeddings" for item in anteriores.values()))
        novo = self.raiz / "a2_embeddings_retomados.jsonl"
        cliente_cache = ClienteLlmFalso([])
        cliente_cache.encerrar = Mock()
        self.executar(
            "A2", ("--retomar", str(self.saida), "--saida", str(novo)),
            modelo={"return_value": criar_modelo_falso(limite_tokens=1000)},
            cliente={"return_value": cliente_cache},
        )
        registros = carregar_registros(novo)
        self.assertTrue(all(item["status"] == "sucesso" for item in registros.values()))
        self.assertTrue(all(item["hipotese_reutilizada"] and item["llm_calls"] == 0 for item in registros.values()))
        self.assertEqual(cliente_cache.chamadas, [])
        self.assertEqual(carregar_registros(self.saida), anteriores)

    def test_importacao_legada_e_offline_antes_de_preparar_servicos(self):
        # O helper de conversão tem testes próprios de integridade dos 125 históricos.
        caminho_legado = self.raiz / "legado.jsonl"
        self.gravar(caminho_legado, [{"case_id": "legado"}])
        convertido = {
            "case_id": "caso_0", "status": "sucesso", "llm_calls": 0,
            "metricas": {"precision_5": .4, "recall_5": 1, "mrr_5": 1},
            "latencias": {"total_ms": None}, "registro_reutilizado": True,
        }
        with patch.object(comando, "importar_a1_legada", return_value=[convertido]) as importar:
            _, _, indice, modelo, cliente, _ = self.executar(extras=("--reaproveitar-a1", str(caminho_legado), "--saida", str(self.saida)))
        importar.assert_called_once()
        indice.assert_not_called()
        modelo.assert_not_called()
        cliente.assert_not_called()
        self.assertEqual(carregar_registros(self.saida)["caso_0"], convertido)


if __name__ == "__main__":
    unittest.main()
