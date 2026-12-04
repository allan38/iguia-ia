"""Consolidacao e inspecao das dez condicoes, sem modelo ou servicos reais."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from iguia_ai.experimentos.comparar_configuracoes import comparar_configuracoes, gerar_comparacao_configuracoes
from iguia_ai.experimentos.comparar_recuperacao import _agregar, _validar_registro, comparar_registros
from iguia_ai.experimentos.inspecionar_recuperacao import gerar_html, preparar_inspecao
from iguia_ai.experimentos.metricas_ranking import avaliar_ranking
from testes.test_comparacao_cinco_configuracoes import criar_registro
from testes.test_estado_reranking import adicionar_reranking


def criar_fontes_reranking(quantidade_rodadas=3):
    fontes = {}
    for rodada in range(1, quantidade_rodadas + 1):
        for nome in ("A1", "A1.2", "A2.1", "A2.2", "A2.3"):
            for habilitado in (False, True):
                identidade = nome + ("-R" if habilitado else "")
                registro = criar_registro(nome, rodada)
                if habilitado:
                    adicionar_reranking(registro)
                    registro["run_id"] += "_reranking"
                    registro["rodada_id"] += "_reranking"
                fontes[f"{identidade}/rodada_{rodada:02d}/resultado.jsonl"] = [registro]
    return fontes


class TestesComparacaoReranking(unittest.TestCase):
    def setUp(self):
        bloqueio = patch("socket.socket.connect", side_effect=AssertionError("Consolidacao exclusivamente offline."))
        bloqueio.start()
        self.addCleanup(bloqueio.stop)

    def test_consolida_dez_configuracoes_e_cinco_contrastes_com_reranking(self):
        fontes = criar_fontes_reranking()
        antes = deepcopy(fontes)
        resumo = comparar_configuracoes(fontes)["resumo"]
        self.assertEqual(fontes, antes)
        self.assertEqual(len(resumo["configuracoes"]), 10)
        self.assertEqual(resumo["quantidade_observacoes"], 30)
        for nome in ("A1", "A1.2", "A2.1", "A2.2", "A2.3"):
            self.assertEqual(resumo["contrastes"][nome + "_vs_" + nome + "-R"]["rodadas_pareadas"], 3)
        self.assertEqual(len(resumo["rankings_descritivos"]["geral"]), 10)
        self.assertEqual(len(resumo["rankings_descritivos"]["somente_reranking"]), 5)

    def test_metricas_recalculadas_usam_cinco_finais_e_cinco_anteriores(self):
        registro = adicionar_reranking(criar_registro("A1"))
        registro["metricas"] = {"recall_5": -99}
        registro["metricas_antes_reranking"] = {"recall_5": -99}
        validado = _validar_registro(registro, "A1")
        self.assertEqual(validado["metricas"], avaliar_ranking(registro["retrieved_context_ids"], registro["reference_context_ids"]))
        self.assertEqual(validado["metricas_antes_reranking"], avaliar_ranking(registro["retrieved_context_ids_antes_reranking"], registro["reference_context_ids"]))
        self.assertEqual(validado["metricas"]["recall_5"], 0)
        self.assertEqual(validado["metricas_antes_reranking"]["recall_5"], 1)
        self.assertEqual(len(validado["reranking"]["candidatos"]), 20)

    def test_legados_sem_latencia_reranking_continuam_validos(self):
        registro = criar_registro("A1")
        validado = _validar_registro(registro, "A1")
        agregado = _agregar([validado])
        self.assertEqual(agregado["latencias_ms"]["reranking_ms"]["quantidade"], 0)
        self.assertEqual(agregado["latencias_ms"]["total_ms"]["quantidade"], 1)

    def test_carregamento_modelo_nao_e_somado_a_latencia_de_inferencia(self):
        registro = _validar_registro(adicionar_reranking(criar_registro("A1")), "A1")
        outro = deepcopy(registro)
        outro["case_id"] = "caso_2"
        agregado = _agregar([registro, outro])
        self.assertEqual(agregado["latencias_ms"]["reranking_ms"]["media"], 7)
        self.assertEqual(len(agregado["carregamento_reranker"]), 1)
        self.assertEqual(agregado["carregamento_reranker"][0]["tempo_carregamento_ms"], 25)

    def test_hipotese_reutilizada_conta_recuperacao_nova_mas_nao_pipeline_novo(self):
        fontes = criar_fontes_reranking()
        for nome, registros in fontes.items():
            if nome.startswith("A2") and "-R/" in nome:
                registro = registros[0]
                registro.update(hipotese_reutilizada=True, llm_calls=0)
                registro["hyde_origem"] = {
                    "configuracao_hyde": deepcopy(registro["proveniencia"]["configuracao_hyde"]),
                    "chamadas_llm": registro.pop("chamadas_llm"),
                }
                registro["chamadas_llm"] = []
        resumo = comparar_configuracoes(fontes)["resumo"]
        cfg = resumo["configuracoes"]["A2.3-R"]
        self.assertEqual(cfg["quantidade_rodadas_inteiramente_novas"], 0)
        self.assertEqual(cfg["quantidade_rodadas_recuperacao_nova"], 3)
        self.assertTrue(cfg["protocolo_tres_recuperacoes_novas_completo"])
        self.assertFalse(cfg["protocolo_tres_rodadas_completo"])
        self.assertIsNotNone(cfg["media_das_rodadas"]["latencias_recuperacoes_novas_ms"]["total_ms"]["media"]["media"])
        self.assertIsNone(cfg["media_das_rodadas"]["latencias_execucoes_novas_ms"]["total_ms"]["media"]["media"])

    def test_mistura_de_revisoes_ou_quantidades_candidatos_e_rejeitada(self):
        fontes = criar_fontes_reranking(1)
        registro = fontes["A1-R/rodada_01/resultado.jsonl"][0]
        registro["configuracao_reranking"]["revisao"] = "2" * 40
        registro["proveniencia"]["configuracao_reranking"]["revisao"] = "2" * 40
        with self.assertRaisesRegex(ValueError, "reranker diferem"):
            comparar_configuracoes(fontes)

    def test_comparador_anterior_aceita_a1_r_e_a2_r(self):
        a1 = adicionar_reranking(criar_registro("A1"))
        a2 = adicionar_reranking(criar_registro("A2.1"))
        resultado = comparar_registros([a1], [a2])["resumo"]
        self.assertEqual(resultado["controle_experimental"]["configuracao_experimental_a1"], "A1-R")
        self.assertEqual(resultado["controle_experimental"]["configuracao_experimental_a2"], "A2.1-R")

    def test_inspecao_mostra_a23_r_com_prompt_dois_e_todos_candidatos(self):
        registro = adicionar_reranking(criar_registro("A2.3"))
        preparado = preparar_inspecao([registro], "resultado.jsonl")[0]
        self.assertEqual(preparado["configuracao_experimental"], "A2.3-R")
        self.assertEqual(preparado["configuracao_base"], "A2.3")
        self.assertEqual(preparado["variante_hyde"], "A2.3")
        self.assertEqual(preparado["versao_prompt_hyde"], "2")
        self.assertEqual(preparado["reranking"]["consulta"], registro["consulta_hyde"])
        self.assertEqual(len(preparado["reranking"]["candidatos"]), 20)
        html = gerar_html([preparado])
        self.assertIn("Re-ranking dos candidatos", html)
        self.assertIn("Consulta original utilizada pelo reranker", html)

    def test_comparacao_gera_artefatos_novos_e_preserva_fontes(self):
        with tempfile.TemporaryDirectory() as temporario:
            raiz = Path(temporario)
            caminhos = []
            for fonte, registros in criar_fontes_reranking(1).items():
                caminho = raiz / fonte
                caminho.parent.mkdir(parents=True, exist_ok=True)
                caminho.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in registros), encoding="utf-8")
                caminhos.append(caminho)
            anteriores = {caminho: caminho.read_bytes() for caminho in caminhos}
            destino = raiz / "comparacao"
            resultado = gerar_comparacao_configuracoes(caminhos, destino)
            self.assertEqual({caminho: caminho.read_bytes() for caminho in caminhos}, anteriores)
            self.assertEqual(len(resultado["arquivos"]), 3)
            texto = (destino / "relatorio_configuracoes.md").read_text(encoding="utf-8")
            self.assertIn("Rankings descritivos", texto)
            self.assertIn("Top-5 vetorial antes", texto)
            with self.assertRaises(ValueError):
                gerar_comparacao_configuracoes(caminhos, destino)

    def test_registros_do_executor_real_passam_na_consolidacao_e_inspecao(self):
        from iguia_ai.experimentos import executar_recuperacao as comando
        from testes.test_integracao_reranking import TestesIntegracaoReranking, RerankerSimulado

        integracao = TestesIntegracaoReranking("test_preflight_reranking_nao_carrega_pesos_banco_ou_cliente")
        integracao.setUp()
        self.addCleanup(integracao.doCleanups)
        base = integracao.preparar_comando()
        self.addCleanup(base.doCleanups)
        fontes = {}
        for arquitetura, composicao, versao, identidade in (
            ("A1", "completa", "1", "A1-R"), ("A1", "normativa", "1", "A1.2-R"),
            ("A2", "completa", "1", "A2.1-R"), ("A2", "normativa", "1", "A2.2-R"),
            ("A2", "normativa", "2", "A2.3-R"),
        ):
            caminho = base.raiz / identidade / "rodada_01" / "resultado.jsonl"
            opcoes = {"cliente": {"return_value": integracao.cliente("Hipotese um.", "Hipotese dois.")}} if arquitetura == "A2" else {}
            with patch.object(comando, "RerankerBge", return_value=RerankerSimulado()):
                base.executar(arquitetura, ("--composicao-consulta", composicao, "--versao-prompt-hyde", versao,
                                           "--reranking", "--saida", str(caminho)), **opcoes)
            registros = [json.loads(linha) for linha in caminho.read_text(encoding="utf-8").splitlines()]
            for registro in registros:
                _validar_registro(registro, arquitetura)
            self.assertTrue(all(r["configuracao_experimental"] == identidade for r in registros))
            self.assertEqual(len(preparar_inspecao(registros, str(caminho))), 2)
            fontes[str(caminho)] = registros
        resumo = comparar_configuracoes(fontes)["resumo"]
        self.assertEqual(len(resumo["configuracoes"]), 5)
        self.assertEqual(len(resumo["rankings_descritivos"]["somente_reranking"]), 5)

        origem = base.raiz / "baseline" / "rodada_01" / "A2_3.jsonl"
        base.executar("A2", ("--composicao-consulta", "normativa", "--versao-prompt-hyde", "2", "--saida", str(origem)),
                      cliente={"return_value": integracao.cliente("Hipotese original um.", "Hipotese original dois.")})
        destino = base.raiz / "controlado" / "rodada_01" / "A2_3_R.jsonl"
        with patch.object(comando, "RerankerBge", return_value=RerankerSimulado()):
            _, _, _, _, cliente, _ = base.executar("A2", (
                "--composicao-consulta", "normativa", "--versao-prompt-hyde", "2", "--reranking",
                "--reutilizar-hipoteses", str(origem), "--saida", str(destino),
            ))
        cliente.assert_not_called()
        registros = [json.loads(linha) for linha in destino.read_text(encoding="utf-8").splitlines()]
        for registro in registros:
            _validar_registro(registro, "A2")
        resumo_cache = comparar_configuracoes({str(destino): registros})["resumo"]
        self.assertEqual(resumo_cache["configuracoes"]["A2.3-R"]["quantidade_recuperacoes_com_hipotese_reutilizada"], 2)


if __name__ == "__main__":
    unittest.main()
