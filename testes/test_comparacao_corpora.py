import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from iguia_ai.experimentos.comparar_corpora import (
    CODIGO_CONTROLADO, CONDICOES, comparar_condicoes, gerar_comparacao_corpora, principal,
)
from iguia_ai.geracao.prompts import construir_prompt_hyde
from testes.test_comparacao_recuperacao import criar_registro_comparacao, gravar_jsonl


def criar_condicoes(identificadores=("caso_1",)):
    condicoes = {}
    for nome in CONDICOES:
        arquitetura = nome[:2].upper()
        curado = nome.endswith("curado")
        registros = []
        for identificador in identificadores:
            registro = criar_registro_comparacao(arquitetura, identificador)
            proveniencia = registro["proveniencia"]
            proveniencia["hashes_codigo_sha256"] = {arquivo: "f" * 64 for arquivo in CODIGO_CONTROLADO}
            proveniencia["configuracao_recuperacao"].update(
                dispositivo="cpu", tamanho_lote=2, arquivo_chunks="chunks_original.jsonl",
                diretorio_indice="indice_original", diretorio_modelos="modelos",
            )
            proveniencia["hash_corpus_origem_sha256"] = "d" * 64
            proveniencia["versao_corpus"] = "corpus_original_v1"
            proveniencia["curadoria"] = None
            if curado:
                curadoria = {
                    "perfil": "estrito", "versao_corpus": "corpus_curado_estrito_v2",
                    "hash_manifesto_sha256": "1" * 64, "hash_corpus_origem_sha256": "d" * 64,
                }
                proveniencia.update(versao_corpus=curadoria["versao_corpus"], curadoria=curadoria,
                                    assinatura_recuperacao="2" * 64, identificador_indice_pgvector="indice_curado")
                proveniencia["hashes_entrada_sha256"].update(corpus="3" * 64, configuracao="4" * 64)
                proveniencia["configuracao_recuperacao"].update(
                    arquivo_chunks="chunks_curado.jsonl", diretorio_indice="indice_curado", curadoria=curadoria,
                )
            if arquitetura == "A2":
                parametros = {"temperatura": 0, "limite_tokens_saida": 1024}
                proveniencia["configuracao_hyde"] = {"modelo": "modelo_falso", "parametros_geracao": parametros}
                registro["chamadas_llm"] = [{
                    "finalidade": "hipotese_hyde", "status": "sucesso", "resposta": registro["hipotese_hyde"],
                    "prompt": asdict(construir_prompt_hyde(registro["consulta_recuperacao"])),
                    "parametros_geracao": parametros, "modelo": "modelo_falso",
                }]
            registros.append(registro)
        condicoes[nome] = registros
    return condicoes


def alterar_recuperados(registro, identificadores):
    registro["retrieved_context_ids"] = identificadores
    registro["resultados"] = [{"id_chunk": identificador, "rank": posicao} for posicao, identificador in enumerate(identificadores, 1)]


class TestesComparacaoCorpora(unittest.TestCase):
    def test_quatro_condicoes_recalculam_notas_e_separam_fatores(self):
        condicoes = criar_condicoes(("caso_2", "caso_1"))
        for registro in condicoes["a1_original"]:
            alterar_recuperados(registro, ["a", "x"])
        for registro in condicoes["a2_original"]:
            alterar_recuperados(registro, ["x"])
        antes = copy.deepcopy(condicoes)
        resultado = comparar_condicoes(condicoes)
        self.assertEqual(condicoes, antes)
        self.assertEqual([linha["case_id"] for linha in resultado["comparacoes"]], ["caso_1", "caso_2"])
        resumo = resultado["resumo"]
        self.assertEqual(resumo["efeitos_pareados"]["quantidade_quatro_sucessos"], 2)
        efeito = resumo["efeitos_pareados"]["corpus"]["A1"]["metricas"]["recall_5"]
        self.assertEqual(efeito["media_original"], .5)
        self.assertEqual(efeito["media_curado"], 1)
        self.assertEqual(efeito["diferenca_absoluta_curado_original"], .5)
        self.assertNotIn("media_a1", efeito)
        arquitetura = resumo["efeitos_pareados"]["arquitetura"]["original"]["metricas"]["recall_5"]
        self.assertEqual(arquitetura["diferenca_absoluta_a2_a1"], -.5)
        self.assertEqual(resumo["por_especie_ig"]["IP"]["efeitos_pareados"]["quantidade_casos"], 2)
        self.assertEqual(resumo["por_requisito_normativo"]["NOME_GEOGRAFICO"]["efeitos_pareados"]["quantidade_casos"], 2)

    def test_rejeita_ids_duplicados_ausentes_e_campo_por_caso_divergente(self):
        for tipo in ("duplicado", "ausente", "gabarito", "consulta", "origem"):
            with self.subTest(tipo=tipo):
                condicoes = criar_condicoes(("caso_1", "caso_2"))
                if tipo == "duplicado":
                    condicoes["a1_curado"].append(copy.deepcopy(condicoes["a1_curado"][0]))
                elif tipo == "ausente":
                    condicoes["a1_curado"].pop()
                elif tipo == "gabarito":
                    condicoes["a1_curado"][0]["reference_context_ids"].reverse()
                elif tipo == "consulta":
                    condicoes["a1_curado"][0]["consulta_recuperacao"] = "Outra consulta"
                    condicoes["a1_curado"][0]["texto_efetivo_busca"] = "Outra consulta"
                else:
                    condicoes["a1_curado"][0]["origem"]["documento"] = "Outro documento"
                with self.assertRaises(ValueError):
                    comparar_condicoes(condicoes)

    def test_rejeita_mudanca_de_entrada_codigo_modelo_e_top_k(self):
        for tipo in ("casos", "referencias", "codigo", "modelo", "top_k", "parametro_novo"):
            with self.subTest(tipo=tipo):
                condicoes = criar_condicoes()
                for nome in ("a1_curado", "a2_curado"):
                    p = condicoes[nome][0]["proveniencia"]
                    if tipo in ("casos", "referencias"):
                        p["hashes_entrada_sha256"][tipo] = "8" * 64
                    elif tipo == "codigo":
                        p["hashes_codigo_sha256"]["embeddings/bge.py"] = "8" * 64
                    elif tipo == "modelo":
                        p["configuracao_recuperacao"]["modelo_embeddings"] = "outro"
                    elif tipo == "top_k":
                        p["configuracao_recuperacao"]["top_k"] = 3
                    else:
                        p["configuracao_recuperacao"]["filtro_por_requisito"] = True
                with self.assertRaises(ValueError):
                    comparar_condicoes(condicoes)

    def test_nao_aceita_corpus_iguais_ou_origem_diferente(self):
        for tipo in ("mesmo_hash", "mesmo_indice", "mesma_assinatura", "outra_origem", "sem_manifesto", "mistura_interna"):
            with self.subTest(tipo=tipo):
                condicoes = criar_condicoes()
                for nome in ("a1_curado", "a2_curado"):
                    p = condicoes[nome][0]["proveniencia"]
                    if tipo == "mesmo_hash":
                        p["hashes_entrada_sha256"]["corpus"] = "d" * 64
                    elif tipo == "mesmo_indice":
                        p["identificador_indice_pgvector"] = "indice_teste"
                    elif tipo == "mesma_assinatura":
                        p["assinatura_recuperacao"] = "a" * 64
                    elif tipo == "outra_origem":
                        p["hash_corpus_origem_sha256"] = "9" * 64
                        p["curadoria"]["hash_corpus_origem_sha256"] = "9" * 64
                    elif tipo == "sem_manifesto":
                        p["curadoria"].pop("hash_manifesto_sha256")
                if tipo == "mistura_interna":
                    condicoes["a2_curado"][0]["proveniencia"]["assinatura_recuperacao"] = "5" * 64
                with self.assertRaises(ValueError):
                    comparar_condicoes(condicoes)

    def test_baseline_antigo_sem_rotulo_versao_tem_fallback_compativel(self):
        condicoes = criar_condicoes()
        for nome in ("a1_original", "a2_original"):
            p = condicoes[nome][0]["proveniencia"]
            for campo in ("versao_corpus", "curadoria", "hash_corpus_origem_sha256"):
                p.pop(campo)
        resumo = comparar_condicoes(condicoes)["resumo"]
        self.assertEqual(resumo["controle_experimental"]["corpora"]["original"]["versao_corpus"], "corpus_original_v1")

    def test_falhas_ficam_fora_de_todos_contrastes_principais(self):
        condicoes = criar_condicoes(("caso_1", "caso_2"))
        condicoes["a2_curado"][1].update(status="erro", errors=["Falha sanitizada"], etapa_erro="busca")
        resumo = comparar_condicoes(condicoes)["resumo"]
        self.assertEqual(resumo["efeitos_pareados"]["quantidade_quatro_sucessos"], 1)
        self.assertEqual(resumo["condicoes"]["a2_curado"]["falhas"], 1)
        self.assertEqual(resumo["pareamento"]["casos_com_falha"]["a2_curado"], ["caso_2"])
        self.assertEqual(resumo["efeitos_pareados"]["corpus"]["A1"]["metricas"]["recall_5"]["quantidade_pares_avaliaveis"], 1)

    def test_cache_preserva_origem_e_nao_estima_geracao_nova(self):
        condicoes = criar_condicoes()
        registro = condicoes["a2_curado"][0]
        registro["hyde_origem"] = {
            "hipotese_hyde": registro["hipotese_hyde"], "chamadas_llm": registro["chamadas_llm"],
            "configuracao_hyde": registro["proveniencia"]["configuracao_hyde"],
        }
        registro.update(hipotese_reutilizada=True, chamadas_llm=[], llm_calls=0,
                        input_tokens=0, output_tokens=0, total_tokens=0)
        resumo = comparar_condicoes(condicoes)["resumo"]
        self.assertEqual(resumo["hipoteses_hyde"]["case_ids_cache_curado"], ["caso_1"])
        self.assertEqual(resumo["condicoes"]["a2_curado"]["latencias_execucoes_novas_ms"]["total_ms"]["quantidade"], 0)
        self.assertEqual(resumo["condicoes"]["a2_curado"]["consumo_todos_registros"]["llm_calls"], 0)
        registro["hyde_origem"]["hipotese_hyde"] = "Texto diferente"
        with self.assertRaises(ValueError):
            comparar_condicoes(condicoes)

    def test_hipotese_nova_diferente_e_aviso_e_prompt_mudado_e_erro(self):
        condicoes = criar_condicoes()
        registro = condicoes["a2_curado"][0]
        registro["hipotese_hyde"] = registro["texto_efetivo_busca"] = "Nova hipótese documentada."
        registro["chamadas_llm"][0]["resposta"] = registro["hipotese_hyde"]
        resumo = comparar_condicoes(condicoes)["resumo"]
        self.assertFalse(resumo["hipoteses_hyde"]["efeito_corpus_a2_com_hipotese_constante"])
        self.assertEqual(resumo["hipoteses_hyde"]["case_ids_diferentes"], ["caso_1"])
        registro["chamadas_llm"][0]["prompt"]["instrucoes"] = "Novo prompt"
        with self.assertRaises(ValueError):
            comparar_condicoes(condicoes)

    def test_alias_do_modelo_pode_resolver_revisao_e_diferencas_ficam_explicitas(self):
        condicoes = criar_condicoes()
        condicoes["a2_original"][0]["chamadas_llm"][0]["modelo"] = "modelo_falso_revisao_1"
        condicoes["a2_curado"][0]["chamadas_llm"][0]["modelo"] = "modelo_falso_revisao_2"
        resumo = comparar_condicoes(condicoes)["resumo"]
        self.assertEqual(resumo["hipoteses_hyde"]["case_ids_modelos_resolvidos_diferentes"], ["caso_1"])
        self.assertEqual(resumo["controle_experimental"]["configuracao_hyde"]["modelo"], "modelo_falso")

    def test_retomada_de_registro_curado_preserva_hipotese_propria(self):
        condicoes = criar_condicoes()
        registro = condicoes["a2_curado"][0]
        registro["hipotese_hyde"] = registro["texto_efetivo_busca"] = "Hipótese nova de rodada curada anterior."
        registro["chamadas_llm"][0]["resposta"] = registro["hipotese_hyde"]
        registro["hyde_origem"] = {
            "hipotese_hyde": registro["hipotese_hyde"], "chamadas_llm": registro["chamadas_llm"],
            "configuracao_hyde": registro["proveniencia"]["configuracao_hyde"],
        }
        registro.update(registro_reutilizado=True, chamadas_llm=[], llm_calls=0)
        resumo = comparar_condicoes(condicoes)["resumo"]
        self.assertEqual(resumo["hipoteses_hyde"]["case_ids_cache_curado"], ["caso_1"])
        self.assertEqual(resumo["hipoteses_hyde"]["case_ids_diferentes"], ["caso_1"])
        registro["reutilizacao_hipotese_entre_corpus"] = True
        with self.assertRaises(ValueError):
            comparar_condicoes(condicoes)

    def test_apenas_loader_e_runner_podem_diferir_sem_mudar_algoritmo(self):
        condicoes = criar_condicoes()
        condicoes["a1_curado"][0]["proveniencia"]["hashes_codigo_sha256"].update({
            "recuperacao/armazenamento.py": "0" * 64, "experimentos/executar_recuperacao.py": "0" * 64,
        })
        self.assertEqual(comparar_condicoes(condicoes)["resumo"]["quantidade_casos"], 1)

    def test_tres_artefatos_sao_criados_sem_sobrescrever_ou_modificar_fontes(self):
        with tempfile.TemporaryDirectory() as temporario:
            raiz = Path(temporario)
            condicoes = criar_condicoes()
            caminhos = [raiz / (nome + ".jsonl") for nome in CONDICOES]
            for caminho, nome in zip(caminhos, CONDICOES, strict=True):
                gravar_jsonl(caminho, condicoes[nome])
            antes = [p.read_bytes() for p in caminhos]
            resultado = gerar_comparacao_corpora(*caminhos, raiz / "saida")
            self.assertEqual([p.read_bytes() for p in caminhos], antes)
            self.assertEqual(set(resultado["arquivos"]), {"comparacao_corpora.csv", "resumo_corpora.json", "relatorio_corpora.md"})
            self.assertIn("caso_1", (raiz / "saida/comparacao_corpora.csv").read_text(encoding="utf-8"))
            self.assertIn("exploratória", (raiz / "saida/relatorio_corpora.md").read_text(encoding="utf-8"))
            with self.assertRaises(ValueError):
                gerar_comparacao_corpora(*caminhos, raiz / "saida")
            with self.assertRaises(ValueError):
                gerar_comparacao_corpora(raiz / ".env", *caminhos[1:], raiz / "outra")
            self.assertFalse((raiz / "outra").exists())

    def test_cli_sem_servicos_e_entrada_invalida_nao_cria_saida(self):
        with tempfile.TemporaryDirectory() as temporario:
            raiz = Path(temporario)
            caminhos = []
            condicoes = criar_condicoes()
            argumentos = ["comparar_corpora"]
            for nome in CONDICOES:
                caminho = raiz / (nome + ".jsonl")
                caminhos.append(caminho)
                gravar_jsonl(caminho, condicoes[nome])
                argumentos += ["--" + nome.replace("_", "-"), str(caminho)]
            argumentos += ["--diretorio-saida", str(raiz / "saida")]
            with patch("sys.argv", argumentos), redirect_stdout(io.StringIO()) as console:
                principal()
            self.assertEqual(json.loads(console.getvalue())["novas_chamadas_llm"], 0)
            caminhos[0].write_text("{JSON inválido}\n", encoding="utf-8")
            argumentos[-1] = str(raiz / "invalida")
            with patch("sys.argv", argumentos), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as erro:
                principal()
            self.assertEqual(erro.exception.code, 2)
            self.assertFalse((raiz / "invalida").exists())


if __name__ == "__main__":
    unittest.main()
