"""Consolidacao local das configuracoes e repeticoes, sem executar recuperacao."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from iguia_ai.experimentos.comparar_configuracoes import (
    CONFIGURACOES, comparar_configuracoes, gerar_comparacao_configuracoes, principal,
)
from iguia_ai.geracao.consulta_hyde import construir_consulta_hyde
from iguia_ai.geracao.prompts import construir_prompt_hyde
from iguia_ai.solicitacoes import solicitacao_de_dados
from testes.test_comparacao_recuperacao import criar_registro_comparacao


def criar_registro(nome, rodada=1, caso="caso_1", recuperados=None):
    arquitetura = "A1" if nome in ("A1", "A1.2") else "A2"
    registro = criar_registro_comparacao(arquitetura, caso, recuperados=recuperados)
    registro.update(run_id=f"execucao_{nome}_{rodada}_{caso}", rodada_id=f"rodada_{nome}_{rodada}")
    composicao = "completa" if nome in ("A1", "A2.1") else "normativa"
    consulta = construir_consulta_hyde(solicitacao_de_dados(registro["solicitacao"]), composicao)
    if nome == "A1.2":
        registro.update(configuracao_experimental=nome, composicao_consulta=composicao,
                        consulta_direta=consulta, texto_efetivo_busca=consulta)
    if arquitetura == "A2":
        versao = "2" if nome == "A2.3" else "1"
        consulta = consulta if composicao == "normativa" else registro["consulta_recuperacao"]
        configuracao = {"provedor": "groq", "modelo": "modelo-falso",
                        "parametros_geracao": {"temperatura": 0.0, "limite_tokens_saida": 1024}}
        if nome != "A2.1":
            configuracao.update(composicao_consulta_hyde=composicao, versao_prompt_hyde=versao)
            registro.update(configuracao_experimental=nome, composicao_consulta=composicao,
                            composicao_consulta_hyde=composicao, variante_hyde=nome,
                            consulta_hyde=consulta, versao_prompt_hyde=versao)
        registro["proveniencia"]["configuracao_hyde"] = configuracao
        registro["chamadas_llm"] = [{"finalidade": "hipotese_hyde", "provedor": "groq",
                                    "prompt": asdict(construir_prompt_hyde(consulta, versao_prompt_hyde=versao))}]
    return registro


def criar_fontes(nomes=CONFIGURACOES, quantidade_rodadas=3, casos=("caso_1", "caso_2")):
    return {f"{nome}/rodada_{rodada:02d}/resultado.jsonl": [criar_registro(nome, rodada, caso) for caso in casos]
            for nome in nomes for rodada in range(1, quantidade_rodadas + 1)}


def falhar(registro):
    registro.update(status="erro", errors=["Falha tecnica ficticia."], etapa_erro="embeddings")


class TestesComparacaoCincoConfiguracoes(unittest.TestCase):
    def setUp(self):
        bloqueio = patch("socket.socket.connect", side_effect=AssertionError("A consolidacao deve ser offline."))
        bloqueio.start()
        self.addCleanup(bloqueio.stop)

    def test_cinco_configuracoes_tres_rodadas_e_cinco_contrastes_sem_mutacao(self):
        fontes = criar_fontes()
        antes = deepcopy(fontes)
        resultado = comparar_configuracoes(fontes)
        self.assertEqual(fontes, antes)
        resumo = resultado["resumo"]
        self.assertEqual(resumo["quantidade_casos_distintos"], 2)
        self.assertEqual(resumo["quantidade_observacoes"], 30)
        self.assertEqual(len(resultado["comparacoes"]), 30)
        self.assertEqual(set(resumo["contrastes"]), {
            "A1_vs_A1.2", "A2.1_vs_A2.2", "A1.2_vs_A2.2", "A2.2_vs_A2.3", "A1.2_vs_A2.3",
        })
        for dados in resumo["configuracoes"].values():
            self.assertEqual(dados["quantidade_rodadas"], 3)
            self.assertEqual(dados["quantidade_rodadas_inteiramente_novas"], 3)
            self.assertEqual(dados["sucessos"], 6)
            self.assertTrue(dados["protocolo_tres_rodadas_completo"])
        self.assertEqual(resumo["contrastes"]["A2.2_vs_A2.3"]["rodadas_pareadas"], 3)

    def test_dois_arquivos_sem_rotulo_permitem_contraste_generico(self):
        fontes = {"primeiro.jsonl": [criar_registro("A1")], "segundo.jsonl": [criar_registro("A2.1")]}
        resultado = comparar_configuracoes(fontes)["resumo"]
        self.assertEqual(resultado["contrastes"]["A1_vs_A2.1"]["rodadas_pareadas"], 1)
        self.assertFalse(resultado["configuracoes"]["A1"]["protocolo_tres_rodadas_completo"])

    def test_pareia_por_rotulo_da_pasta_e_nao_por_uuid(self):
        resultado = comparar_configuracoes(criar_fontes(("A1", "A1.2"), 1))["resumo"]
        rodada = resultado["contrastes"]["A1_vs_A1.2"]["por_rodada"][0]
        self.assertNotEqual(rodada["rodada_id_esquerda"], rodada["rodada_id_direita"])
        self.assertEqual(rodada["quantidade_pares_sucesso"], 2)

    def test_rodadas_sem_par_sao_explicitas_sem_pareamento_artificial(self):
        fontes = {"A1/rodada_01/A1.jsonl": [criar_registro("A1", 1)],
                  "A1.2/rodada_02/A1.jsonl": [criar_registro("A1.2", 2)]}
        contraste = comparar_configuracoes(fontes)["resumo"]["contrastes"]["A1_vs_A1.2"]
        self.assertEqual(contraste["rodadas_pareadas"], 0)
        self.assertEqual(contraste["rotulos_sem_par_esquerda"], ["rodada_01"])
        self.assertIsNone(contraste["media_das_rodadas"]["recall_5"]["media_esquerda"]["media"])

    def test_medias_das_rodadas_nao_ponderam_quantidades_diferentes_de_sucessos(self):
        fontes = criar_fontes(("A1",))
        for indice in (2, 3):
            registros = fontes[f"A1/rodada_{indice:02d}/resultado.jsonl"]
            falhar(registros[1])
            registros[0]["retrieved_context_ids"] = []
            registros[0]["resultados"] = []
        resumo = comparar_configuracoes(fontes)["resumo"]["configuracoes"]["A1"]
        self.assertAlmostEqual(resumo["media_das_rodadas"]["metricas"]["recall_5"]["media"], 1 / 3)
        self.assertEqual(resumo["sucessos"], 4)
        self.assertEqual(resumo["falhas"], 2)
        self.assertNotEqual(resumo["media_das_rodadas"]["metricas"]["recall_5"]["media"], 0.5)

    def test_mediana_e_p95_sao_calculados_por_rodada_antes_da_media(self):
        fontes = criar_fontes(("A1",))
        for indice, tempos in enumerate(((10, 20), (100, 200), (1000, 2000)), 1):
            for registro, tempo in zip(fontes[f"A1/rodada_{indice:02d}/resultado.jsonl"], tempos, strict=True):
                registro["latencias"]["total_ms"] = tempo
        tempos = comparar_configuracoes(fontes)["resumo"]["configuracoes"]["A1"]["media_das_rodadas"]["latencias_ms"]["total_ms"]
        self.assertEqual(tempos["media"]["media"], 555)
        self.assertEqual(tempos["mediana"]["media"], 555)
        self.assertEqual(tempos["p95"]["media"], 721.5)

    def test_recalcula_metricas_e_mantem_consumo_desconhecido(self):
        fontes = criar_fontes(("A2.2", "A2.3"), 1)
        for registros in fontes.values():
            for registro in registros:
                registro["metricas"] = {"recall_5": -99}
        resumo = comparar_configuracoes(fontes)["resumo"]
        consumo = resumo["configuracoes"]["A2.3"]["consumo_todos_registros"]
        self.assertEqual(consumo["llm_calls"], 2)
        self.assertEqual(consumo["tokens"]["thought_tokens"]["registros_desconhecidos"], 2)
        self.assertIsNone(consumo["custo_estimado"])
        self.assertEqual(resumo["configuracoes"]["A2.3"]["media_das_rodadas"]["metricas"]["recall_5"]["media"], 1)

    def test_falha_final_nao_recebe_zero_e_denominador_pareado_e_explicito(self):
        fontes = criar_fontes(("A1.2", "A2.3"), 1)
        falhar(fontes["A2.3/rodada_01/resultado.jsonl"][0])
        resultado = comparar_configuracoes(fontes)
        contraste = resultado["resumo"]["contrastes"]["A1.2_vs_A2.3"]["por_rodada"][0]
        self.assertEqual(contraste["quantidade_pares_sucesso"], 1)
        self.assertEqual(contraste["casos_com_falha"], ["caso_1"])
        linha = next(linha for linha in resultado["comparacoes"] if linha["configuracao_experimental"] == "A2.3" and linha["case_id"] == "caso_1")
        self.assertIsNone(linha["recall_5"])

    def test_cache_nao_e_rotulado_como_repeticao_inteiramente_nova(self):
        fontes = criar_fontes(("A1",))
        fontes["A1/rodada_02/resultado.jsonl"][0]["registro_reutilizado"] = True
        resumo = comparar_configuracoes(fontes)["resumo"]["configuracoes"]["A1"]
        self.assertEqual(resumo["quantidade_rodadas_inteiramente_novas"], 2)
        self.assertFalse(resumo["rodadas"][1]["execucao_inteiramente_nova"])
        self.assertEqual(resumo["rodadas"][1]["latencias_execucoes_novas_ms"]["total_ms"]["quantidade"], 1)

    def test_rejeita_ids_de_execucao_repetidos_entre_fontes(self):
        fontes = criar_fontes(("A1",))
        fontes["A1/rodada_02/resultado.jsonl"][0]["run_id"] = fontes["A1/rodada_01/resultado.jsonl"][0]["run_id"]
        with self.assertRaisesRegex(ValueError, "run_id repetido"):
            comparar_configuracoes(fontes)

    def test_rejeita_uuid_de_rodada_repetido_para_configuracao(self):
        fontes = criar_fontes(("A1",))
        for registro in fontes["A1/rodada_02/resultado.jsonl"]:
            registro["rodada_id"] = "rodada_A1_1"
        with self.assertRaisesRegex(ValueError, "mesma rodada"):
            comparar_configuracoes(fontes)

    def test_rejeita_mistura_de_configuracoes_e_uuid_no_mesmo_arquivo(self):
        for alterar in ("configuracao", "rodada"):
            fontes = criar_fontes(("A1",), 1)
            registros = next(iter(fontes.values()))
            if alterar == "configuracao":
                registros[1] = criar_registro("A1.2", caso="caso_2")
            else:
                registros[1]["rodada_id"] = "outro-uuid"
            with self.subTest(alterar=alterar), self.assertRaisesRegex(ValueError, "misturar configuracoes.*rodadas"):
                comparar_configuracoes(fontes)

    def test_rejeita_casos_gabarito_e_controles_diferentes(self):
        for campo in ("casos", "gabarito", "indice"):
            fontes = criar_fontes(("A1", "A1.2"), 1)
            registros = fontes["A1.2/rodada_01/resultado.jsonl"]
            if campo == "casos":
                registros.pop()
            elif campo == "gabarito":
                registros[0]["reference_context_ids"].reverse()
            else:
                registros[0]["proveniencia"]["identificador_indice_pgvector"] = "outro-indice"
            with self.subTest(campo=campo), self.assertRaisesRegex(ValueError, "mesmos casos|controles de recuperacao"):
                comparar_configuracoes(fontes)

    def test_rejeita_mudanca_de_parametros_llm_entre_variantes(self):
        fontes = criar_fontes(("A2.2", "A2.3"), 1)
        for registro in fontes["A2.3/rodada_01/resultado.jsonl"]:
            registro["proveniencia"]["configuracao_hyde"]["parametros_geracao"]["temperatura"] = 0.7
        with self.assertRaisesRegex(ValueError, "controles de geracao"):
            comparar_configuracoes(fontes)

    def test_rejeita_instrucoes_diferentes_para_mesma_versao(self):
        fontes = criar_fontes(("A2.1", "A2.2"), 1)
        fontes["A2.2/rodada_01/resultado.jsonl"][0]["chamadas_llm"][0]["prompt"]["instrucoes"] = "Outra instrucao historica."
        with self.assertRaisesRegex(ValueError, "mesma versao.*instrucoes"):
            comparar_configuracoes(fontes)

    def test_multiplas_rodadas_exigem_rotulos_no_caminho(self):
        fontes = {"a.jsonl": [criar_registro("A1", 1)], "b.jsonl": [criar_registro("A1", 2)]}
        with self.assertRaisesRegex(ValueError, "diretorios rodada_01"):
            comparar_configuracoes(fontes)

    def test_geracao_de_artefatos_preserva_origens_e_impede_sobrescrita(self):
        with tempfile.TemporaryDirectory() as temporario:
            raiz = Path(temporario)
            caminhos = []
            for nome in ("A1", "A1.2"):
                caminho = raiz / "rodada_01" / f"{nome}.jsonl"
                caminho.parent.mkdir(exist_ok=True)
                caminho.write_text(json.dumps(criar_registro(nome), ensure_ascii=False) + "\n", encoding="utf-8")
                caminhos.append(caminho)
            antes = [caminho.read_bytes() for caminho in caminhos]
            resultado = gerar_comparacao_configuracoes(caminhos, raiz / "comparacao")
            self.assertEqual([caminho.read_bytes() for caminho in caminhos], antes)
            self.assertEqual(set(resultado["arquivos"]), {"resultados_configuracoes.csv", "resumo_configuracoes.json", "relatorio_configuracoes.md"})
            self.assertEqual(len(resultado["resumo"]["entradas_comparacao_sha256"]), 2)
            relatorio = Path(resultado["arquivos"]["relatorio_configuracoes.md"]).read_text(encoding="utf-8")
            self.assertIn("A1 x A1.2", relatorio)
            self.assertIn("media dos p95 nao e um percentil global", relatorio)
            with self.assertRaisesRegex(ValueError, "novo ou vazio"):
                gerar_comparacao_configuracoes(caminhos, raiz / "comparacao")

    def test_cli_e_integralmente_offline(self):
        with tempfile.TemporaryDirectory() as temporario:
            raiz = Path(temporario)
            caminho = raiz / "A1.jsonl"
            caminho.write_text(json.dumps(criar_registro("A1")) + "\n", encoding="utf-8")
            with patch("sys.argv", ["comparar_configuracoes", "--resultados", str(caminho), "--diretorio-saida", str(raiz / "saida")]), redirect_stdout(io.StringIO()) as saida:
                principal()
            self.assertEqual(json.loads(saida.getvalue())["novas_chamadas_llm"], 0)

    def test_rejeita_entrada_vazia_credenciais_e_fontes_repetidas(self):
        with self.assertRaises(ValueError):
            comparar_configuracoes({})
        with self.assertRaisesRegex(ValueError, "credenciais"):
            gerar_comparacao_configuracoes([Path(".env")], Path("nao-criar"))
        with tempfile.TemporaryDirectory() as temporario:
            caminho = Path(temporario) / "A1.jsonl"
            with self.assertRaisesRegex(ValueError, "mesmo arquivo"):
                gerar_comparacao_configuracoes([caminho, caminho], Path(temporario) / "nao-criar")


if __name__ == "__main__":
    unittest.main()
