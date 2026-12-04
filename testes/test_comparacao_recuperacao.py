import builtins
import copy
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from iguia_ai.experimentos.comparar_recuperacao import comparar_registros, gerar_comparacao, principal
from iguia_ai.experimentos.metricas_ranking import METRICAS_RANKING


def criar_registro_comparacao(arquitetura="A1", identificador="caso_1", recuperados=None, referencias=None, **alteracoes):
    recuperados = ["a", "b", "x", "y", "z"] if recuperados is None else recuperados
    referencias = ["a", "b"] if referencias is None else referencias
    consulta = f"Consulta original para {identificador}."
    hipotese = f"Hipótese normativa para {identificador}." if arquitetura == "A2" else None
    registro = {
        "versao_registro": 3, "case_id": identificador, "run_id": f"run_{arquitetura}_{identificador}",
        "rodada_id": f"rodada_{arquitetura}", "arquitetura": arquitetura,
        "solicitacao": {
            "caderno": {"titulo": "Caderno de teste", "especie_ig": "IP", "produto_servico": "Vinhos"},
            "secao": {"titulo": "Identificação", "conteudo": f"Texto original de {identificador}.",
                      "requisitos_normativos": ["NOME_GEOGRAFICO", "DESCRICAO_PRODUTO"]},
        },
        "origem": {"documento": "Caderno de teste", "necessita_conferencia_transcricao": True},
        "consulta_recuperacao": consulta, "texto_efetivo_busca": hipotese or consulta,
        "hipotese_hyde": hipotese, "top_k": 5,
        "reference_context_ids": list(referencias), "retrieved_context_ids": list(recuperados),
        "resultados": [{"rank": posicao, "id_chunk": identificador_chunk, "texto": "Conteúdo normativo de teste"}
                       for posicao, identificador_chunk in enumerate(recuperados, 1)],
        "metricas": {"recall_5": -99},
        "latencias": {"hyde_ms": 0 if arquitetura == "A1" else 20, "embeddings_ms": 3,
                      "busca_vetorial_ms": 2, "total_ms": 5 if arquitetura == "A1" else 25},
        "status": "sucesso", "errors": [], "llm_calls": 0 if arquitetura == "A1" else 1,
        "input_tokens": 0 if arquitetura == "A1" else 100, "output_tokens": 0 if arquitetura == "A1" else 40,
        "thought_tokens": 0 if arquitetura == "A1" else None, "total_tokens": 0 if arquitetura == "A1" else None,
        "hipotese_reutilizada": False, "registro_reutilizado": False,
        "proveniencia": {
            "assinatura_recuperacao": "a" * 64,
            "hashes_entrada_sha256": {"casos": "b" * 64, "referencias": "c" * 64, "corpus": "d" * 64, "configuracao": "e" * 64},
            "configuracao_recuperacao": {"modelo_embeddings": "BAAI/bge-m3", "revisao_modelo": "revisao_fixa", "top_k": 5},
            "identificador_indice_pgvector": "indice_teste",
            "configuracao_hyde": {"modelo": "modelo_falso", "temperatura": 0, "versao_prompt": "1"} if arquitetura == "A2" else None,
        },
    }
    registro.update(alteracoes)
    return registro


def gravar_jsonl(caminho, registros):
    caminho.write_text("".join(json.dumps(registro, ensure_ascii=False) + "\n" for registro in registros), encoding="utf-8")


class TestesComparacaoRecuperacao(unittest.TestCase):
    def test_pareamento_por_id_independe_da_ordem_e_recalcula_notas(self):
        a1 = [criar_registro_comparacao(identificador="caso_b", recuperados=["x", "a"]),
              criar_registro_comparacao(identificador="caso_a", recuperados=["x"])]
        a2 = [criar_registro_comparacao("A2", "caso_a", recuperados=["a", "b"]),
              criar_registro_comparacao("A2", "caso_b", recuperados=["a", "b"])]
        antes = copy.deepcopy((a1, a2))
        resultado = comparar_registros(a1, a2)
        self.assertEqual((a1, a2), antes)
        self.assertEqual([linha["case_id"] for linha in resultado["comparacoes"]], ["caso_a", "caso_b"])
        principal = resultado["resumo"]["comparacao_principal"]
        self.assertEqual(principal["quantidade_pares_sucesso"], 2)
        recall = principal["metricas"]["recall_5"]
        self.assertEqual(recall["media_a1"], 0.25)
        self.assertEqual(recall["media_a2"], 1)
        self.assertEqual(recall["variacao_percentual"], 300)
        self.assertEqual(principal["movimentos"]["recall_5"]["melhorias"], 2)
        self.assertEqual(resultado["comparacoes"][0]["recall_5_a1"], 0)

    def test_falhas_e_ids_ausentes_nao_recebem_notas_e_nao_entram_na_media_pareada(self):
        a1 = [criar_registro_comparacao(identificador="comum"),
              criar_registro_comparacao(identificador="falhou"),
              criar_registro_comparacao(identificador="somente_a1")]
        a2 = [criar_registro_comparacao("A2", "comum", recuperados=["x"]),
              criar_registro_comparacao("A2", "falhou", recuperados=[], status="erro", errors=["Timeout sanitizado"], etapa_erro="hyde", categoria_erro="timeout"),
              criar_registro_comparacao("A2", "somente_a2")]
        resultado = comparar_registros(a1, a2)
        resumo = resultado["resumo"]
        self.assertEqual(resumo["quantidade_casos"], 4)
        self.assertEqual(resumo["comparacao_principal"]["quantidade_pares_sucesso"], 1)
        self.assertEqual(resumo["resultados_individuais"]["A1"]["sucessos"], 3)
        self.assertEqual(resumo["resultados_individuais"]["A2"]["falhas"], 1)
        self.assertEqual(resumo["pareamento"]["ausentes_a1"], ["somente_a2"])
        self.assertEqual(resumo["pareamento"]["ausentes_a2"], ["somente_a1"])
        self.assertEqual(resumo["pareamento"]["falhas_em_pares"], ["falhou"])
        falha = next(linha for linha in resultado["comparacoes"] if linha["case_id"] == "falhou")
        self.assertIsNone(falha["recall_5_a2"])
        self.assertIsNone(falha["delta_recall_5"])
        self.assertEqual(falha["etapa_erro_a2"], "hyde")
        self.assertEqual(falha["categoria_erro_a2"], "timeout")
        self.assertEqual(resumo["resultados_individuais"]["A2"]["erros"][0]["categoria"], "timeout")
        self.assertEqual(resumo["comparacao_principal"]["movimentos"]["recall_5"]["pioras"], 1)

    def test_sem_gabarito_e_zero_resultados_tem_denominadores_distintos(self):
        a1 = [criar_registro_comparacao(identificador="vazio", referencias=[]),
              criar_registro_comparacao(identificador="sem_resultados", recuperados=[])]
        a2 = [criar_registro_comparacao("A2", "vazio", referencias=[]),
              criar_registro_comparacao("A2", "sem_resultados", recuperados=["a"])]
        resumo = comparar_registros(a1, a2)["resumo"]
        self.assertEqual(resumo["comparacao_principal"]["quantidade_pares_sucesso"], 2)
        recall = resumo["comparacao_principal"]["metricas"]["recall_5"]
        self.assertEqual(recall["quantidade_pares_avaliaveis"], 1)
        self.assertEqual(recall["media_a1"], 0)
        self.assertEqual(recall["media_a2"], 0.5)
        self.assertIsNone(recall["variacao_percentual"])
        self.assertEqual(resumo["por_acerto"]["A1"]["sem_acerto"]["case_ids"], ["sem_resultados"])

    def test_grupos_multirrequisito_nao_duplicam_geral_e_oito_grupos_sao_visiveis(self):
        a1 = criar_registro_comparacao()
        a2 = criar_registro_comparacao("A2")
        resumo = comparar_registros([a1], [a2])["resumo"]
        self.assertEqual(resumo["quantidade_casos"], 1)
        self.assertEqual(len(resumo["por_requisito_normativo"]), 8)
        for requisito in ("NOME_GEOGRAFICO", "DESCRICAO_PRODUTO"):
            self.assertEqual(resumo["por_requisito_normativo"][requisito]["quantidade_casos"], 1)
        self.assertEqual(resumo["por_requisito_normativo"]["SANCOES"]["quantidade_casos"], 0)
        self.assertEqual(resumo["por_especie_ig"]["IP"]["quantidade_casos"], 1)
        self.assertEqual(resumo["por_especie_ig"]["DO"]["quantidade_casos"], 0)
        self.assertEqual(resumo["conferencia_transcricao_pendente"], ["caso_1"])

    def test_movimentos_recall_mrr_ndcg_indicam_melhorias_empates_pioras(self):
        a1 = [criar_registro_comparacao(identificador="melhor", recuperados=["x"]),
              criar_registro_comparacao(identificador="empate"),
              criar_registro_comparacao(identificador="pior")]
        a2 = [criar_registro_comparacao("A2", "melhor"),
              criar_registro_comparacao("A2", "empate"),
              criar_registro_comparacao("A2", "pior", recuperados=["x"])]
        resumo = comparar_registros(a1, a2)["resumo"]
        for nome in ("recall_5", "mrr_5", "ndcg_5_provisorio"):
            movimento = resumo["comparacao_principal"]["movimentos"][nome]
            self.assertEqual((movimento["melhorias"], movimento["empates"], movimento["pioras"]), (1, 1, 1))
            self.assertEqual(movimento["quantidade_pares_avaliaveis"], 3)
            self.assertAlmostEqual(movimento["percentual_melhorias"], 100 / 3)
        self.assertEqual(resumo["maiores_melhorias"][0]["case_id"], "melhor")
        self.assertEqual(resumo["maiores_pioras"][0]["case_id"], "pior")

    def test_latencias_p95_linear_e_cache_nao_e_confundido_com_geracao_nova(self):
        a1, a2 = [], []
        for numero, tempo in enumerate((10, 20, 30, 40)):
            a1.append(criar_registro_comparacao(identificador=f"caso_{numero}"))
            registro = criar_registro_comparacao("A2", f"caso_{numero}")
            registro["latencias"]["total_ms"] = tempo
            if numero == 0:
                registro.update(hipotese_reutilizada=True, llm_calls=0, input_tokens=0, output_tokens=0, thought_tokens=0, total_tokens=0)
            a2.append(registro)
        resumo = comparar_registros(a1, a2)["resumo"]
        agregado = resumo["resultados_individuais"]["A2"]
        tempos = agregado["latencias_ms"]["total_ms"]
        self.assertEqual(tempos["media"], 25)
        self.assertEqual(tempos["mediana"], 25)
        self.assertAlmostEqual(tempos["p95"], 38.5)
        novas = agregado["latencias_execucoes_novas_ms"]["total_ms"]
        self.assertEqual(novas["quantidade"], 3)
        self.assertEqual(novas["media"], 30)
        consumo = agregado["consumo_todos_registros"]
        self.assertEqual(consumo["llm_calls"], 3)
        self.assertEqual(consumo["hipoteses_reutilizadas"], 1)
        self.assertEqual(consumo["tokens"]["total_tokens"]["registros_desconhecidos"], 3)
        self.assertEqual(consumo["tokens"]["input_tokens"]["soma_conhecida"], 300)
        self.assertIsNone(consumo["custo_estimado"])
        tempos_pareados = resumo["comparacao_principal"]["latencias_execucoes_novas_ms"]["total_ms"]
        self.assertEqual(tempos_pareados["quantidade_pares_avaliaveis"], 3)
        self.assertEqual(tempos_pareados["media_a2"], 30)
        self.assertEqual(resumo["comparacao_principal"]["latencias_ms"]["total_ms"]["quantidade_pares_avaliaveis"], 4)

    def test_tempos_legacy_desconhecidos_nao_entram_em_medias_nem_pareamentos(self):
        a1 = criar_registro_comparacao(registro_reutilizado=True)
        a1["latencias"] = {"hyde_ms": None, "embeddings_ms": None, "busca_vetorial_ms": None,
                           "total_ms": None, "recuperacao_conjunta_ms": 123.0}
        a2 = criar_registro_comparacao("A2")
        resumo = comparar_registros([a1], [a2])["resumo"]
        self.assertEqual(resumo["comparacao_principal"]["metricas"]["recall_5"]["quantidade_pares_avaliaveis"], 1)
        self.assertEqual(resumo["comparacao_principal"]["latencias_ms"]["total_ms"]["quantidade_pares_avaliaveis"], 0)
        tempos = resumo["resultados_individuais"]["A1"]["latencias_ms"]["total_ms"]
        self.assertEqual(tempos["quantidade"], 0)
        self.assertIsNone(tempos["media"])

    def test_rejeita_duplicatas_e_incompatibilidade_dos_dados_do_mesmo_caso(self):
        a1, a2 = criar_registro_comparacao(), criar_registro_comparacao("A2")
        with self.assertRaisesRegex(ValueError, "duplicado"):
            comparar_registros([a1, copy.deepcopy(a1)], [a2])
        for campo, valor in (
            ("reference_context_ids", ["b", "a"]), ("consulta_recuperacao", "Consulta diferente"),
            ("origem", {"documento": "Outra origem"}),
        ):
            alterado = copy.deepcopy(a2)
            alterado[campo] = valor
            with self.subTest(campo=campo), self.assertRaisesRegex(ValueError, "diferente"):
                comparar_registros([a1], [alterado])
        alterado = copy.deepcopy(a2)
        alterado["solicitacao"]["secao"]["conteudo"] = "Outra seção analisada."
        with self.assertRaisesRegex(ValueError, "solicitacao diferente"):
            comparar_registros([a1], [alterado])

    def test_rejeita_mistura_de_corpus_assinatura_configuracao_e_indice(self):
        a1, a2 = criar_registro_comparacao(), criar_registro_comparacao("A2")
        for campo, valor in (
            ("assinatura_recuperacao", "f" * 64), ("identificador_indice_pgvector", "outro_indice"),
            ("configuracao_recuperacao", {"top_k": 4}),
        ):
            alterado = copy.deepcopy(a2)
            alterado["proveniencia"][campo] = valor
            with self.subTest(campo=campo), self.assertRaisesRegex(ValueError, "diferem"):
                comparar_registros([a1], [alterado])
        for nome in ("casos", "referencias", "corpus", "configuracao"):
            alterado = copy.deepcopy(a2)
            alterado["proveniencia"]["hashes_entrada_sha256"][nome] = "f" * 64
            with self.subTest(hash=nome), self.assertRaisesRegex(ValueError, "diferem"):
                comparar_registros([a1], [alterado])

    def test_rejeita_rank_incoerente_chamadas_proibidas_e_schema_antigo(self):
        a1, a2 = criar_registro_comparacao(), criar_registro_comparacao("A2")
        for campo, valor in (("versao_registro", 2), ("top_k", 4), ("llm_calls", 1)):
            alterado = copy.deepcopy(a1)
            alterado[campo] = valor
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                comparar_registros([alterado], [a2])
        alterado = copy.deepcopy(a2)
        alterado["resultados"][0]["rank"] = 0
        with self.assertRaisesRegex(ValueError, "ranks"):
            comparar_registros([a1], [alterado])
        alterado = copy.deepcopy(a2)
        alterado["llm_calls"] = 2
        with self.assertRaisesRegex(ValueError, "somente a chamada HyDE"):
            comparar_registros([a1], [alterado])

    def test_artefatos_offline_csv_json_md_sem_importar_servicos_nem_alterar_entradas(self):
        with tempfile.TemporaryDirectory() as temporario:
            raiz = Path(temporario)
            a1, a2 = raiz / "a1.jsonl", raiz / "a2.jsonl"
            gravar_jsonl(a1, [criar_registro_comparacao()])
            gravar_jsonl(a2, [criar_registro_comparacao("A2")])
            antes = (a1.read_bytes(), a2.read_bytes())
            importar_original = builtins.__import__
            def importar(nome, *argumentos, **opcoes):
                proibidos = ("iguia_ai.embeddings", "iguia_ai.geracao", "iguia_ai.recuperacao.pgvector", "psycopg", "torch", "sentence_transformers", "google.genai")
                if any(nome.startswith(prefixo) for prefixo in proibidos):
                    raise AssertionError(f"A comparação offline tentou importar serviço: {nome}")
                return importar_original(nome, *argumentos, **opcoes)
            with patch("builtins.__import__", side_effect=importar):
                resultado = gerar_comparacao(a1, a2, raiz / "comparacao")
            self.assertEqual((a1.read_bytes(), a2.read_bytes()), antes)
            arquivos = resultado["arquivos"]
            self.assertTrue(Path(arquivos["comparacao_csv"]).name.endswith("_1.csv"))
            with Path(arquivos["comparacao_csv"]).open(encoding="utf-8", newline="") as arquivo:
                linhas = list(csv.DictReader(arquivo))
            self.assertEqual(linhas[0]["case_id"], "caso_1")
            self.assertEqual(float(linhas[0]["recall_5_a1"]), 1)
            self.assertEqual(json.loads(linhas[0]["requisitos_normativos"]), ["NOME_GEOGRAFICO", "DESCRICAO_PRODUTO"])
            resumo = json.loads(Path(arquivos["resumo_json"]).read_text(encoding="utf-8"))
            self.assertEqual(resumo["quantidade_casos"], 1)
            self.assertEqual(len(resumo["entradas_comparacao"]["hashes_sha256"]["a1"]), 64)
            texto = Path(arquivos["relatorio_md"]).read_text(encoding="utf-8")
            self.assertIn("provisório", texto)
            self.assertIn("revisão humana", texto)
            self.assertIn("p95", texto)
            self.assertIn("Cache", texto)
            antes_saida = {caminho: caminho.read_bytes() for caminho in (raiz / "comparacao").iterdir()}
            with self.assertRaisesRegex(ValueError, "novo ou vazio"):
                gerar_comparacao(a1, a2, raiz / "comparacao")
            self.assertEqual({caminho: caminho.read_bytes() for caminho in antes_saida}, antes_saida)

    def test_csv_mantem_todos_os_ids_inclusive_falhas_e_pares_incompletos(self):
        with tempfile.TemporaryDirectory() as temporario:
            raiz = Path(temporario)
            a1, a2 = raiz / "a1.jsonl", raiz / "a2.jsonl"
            gravar_jsonl(a1, [criar_registro_comparacao(identificador="falha"), criar_registro_comparacao(identificador="ausente")])
            gravar_jsonl(a2, [criar_registro_comparacao("A2", "falha", status="erro", recuperados=[], errors=["Falha, conexão; temporária"])])
            resultado = gerar_comparacao(a1, a2, raiz / "comparacao")
            with Path(resultado["arquivos"]["comparacao_csv"]).open(encoding="utf-8", newline="") as arquivo:
                linhas = {linha["case_id"]: linha for linha in csv.DictReader(arquivo)}
            self.assertEqual(set(linhas), {"ausente", "falha"})
            self.assertEqual(linhas["falha"]["recall_5_a2"], "")
            self.assertEqual(linhas["falha"]["delta_recall_5"], "")
            self.assertEqual(linhas["ausente"]["status_a2"], "ausente")
            self.assertEqual(json.loads(linhas["falha"]["errors_a2"]), ["Falha, conexão; temporária"])

    def test_cli_compara_arquivos_e_informa_zero_novas_chamadas(self):
        with tempfile.TemporaryDirectory() as temporario:
            raiz = Path(temporario)
            a1, a2 = raiz / "a1.jsonl", raiz / "a2.jsonl"
            gravar_jsonl(a1, [criar_registro_comparacao()])
            gravar_jsonl(a2, [criar_registro_comparacao("A2")])
            saida = io.StringIO()
            with patch("sys.argv", ["comparar", "--a1", str(a1), "--a2", str(a2), "--diretorio-saida", str(raiz / "comparacao")]), redirect_stdout(saida):
                principal()
            registro = json.loads(saida.getvalue())
            self.assertEqual(registro["novas_chamadas_llm"], 0)
            self.assertEqual(registro["pares_sucesso"], 1)
            self.assertEqual(len(registro["arquivos"]), 3)

    def test_cli_erro_prepara_nenhum_artefato(self):
        with tempfile.TemporaryDirectory() as temporario:
            raiz = Path(temporario)
            a1, a2 = raiz / "a1.jsonl", raiz / "a2.jsonl"
            a1.write_text("{json inválido}\n", encoding="utf-8")
            gravar_jsonl(a2, [criar_registro_comparacao("A2")])
            with patch("sys.argv", ["comparar", "--a1", str(a1), "--a2", str(a2), "--diretorio-saida", str(raiz / "comparacao")]), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as erro:
                principal()
            self.assertEqual(erro.exception.code, 2)
            self.assertFalse((raiz / "comparacao").exists())


if __name__ == "__main__":
    unittest.main()
