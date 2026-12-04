import math
import unittest

from iguia_ai.experimentos.metricas_ranking import METRICAS_RANKING, avaliar_ranking


class TestesMetricasRanking(unittest.TestCase):
    def test_cobertura_completa_com_tres_referencias_tem_precision_tres_quintos(self):
        notas = avaliar_ranking(["a", "b", "c", "x", "y"], ["a", "b", "c"])
        self.assertEqual(notas["precision_5"], 0.6)
        for nome in ("recall_5", "hit_5", "cobertura_completa_5", "mrr_5", "priority_1_1", "ndcg_5_provisorio"):
            self.assertEqual(notas[nome], 1)
        self.assertEqual(notas["quantidade_relevantes"], 3)
        self.assertEqual(notas["posicoes_referencias"], [
            {"id_chunk": "a", "prioridade": 1, "posicao": 1},
            {"id_chunk": "b", "prioridade": 2, "posicao": 2},
            {"id_chunk": "c", "prioridade": 3, "posicao": 3},
        ])

    def test_ordem_afeta_mrr_prioridade_e_ndcg_sem_mudar_recall(self):
        ideal = avaliar_ranking(["a", "b", "c"], ["a", "b", "c"])
        invertida = avaliar_ranking(["x", "c", "b", "a"], ["a", "b", "c"])
        self.assertEqual(ideal["recall_5"], invertida["recall_5"])
        self.assertEqual(invertida["mrr_5"], 0.5)
        self.assertEqual(invertida["priority_1_1"], 0)
        dcg = 1 / math.log2(3) + 2 / math.log2(4) + 3 / math.log2(5)
        ideal_dcg = 3 + 2 / math.log2(3) + 1 / math.log2(4)
        self.assertAlmostEqual(invertida["ndcg_5_provisorio"], dcg / ideal_dcg)
        self.assertLess(invertida["ndcg_5_provisorio"], 1)

    def test_corte_cinco_exclui_sexta_posicao_e_preserva_ausentes_com_null(self):
        notas = avaliar_ranking(["x", "a", "y", "z", "w", "b"], ["a", "b", "c"])
        self.assertEqual(notas["quantidade_recuperados"], 5)
        self.assertEqual(notas["precision_5"], 1 / 5)
        self.assertEqual(notas["recall_5"], 1 / 3)
        self.assertEqual(notas["cobertura_completa_5"], 0)
        self.assertEqual(notas["posicoes_referencias"][1]["posicao"], None)
        self.assertEqual(notas["posicoes_referencias"][2]["posicao"], None)

    def test_busca_vazia_com_gabarito_recebe_zero_sem_inventar_falha(self):
        notas = avaliar_ranking([], ["a"])
        for nome in METRICAS_RANKING:
            self.assertEqual(notas[nome], 0)
        self.assertEqual(notas["estado"], "calculadas")
        self.assertEqual(notas["posicoes_referencias"][0]["posicao"], None)

    def test_gabarito_vazio_nao_permite_julgar_qualidade(self):
        for recuperados in ([], ["a"]):
            notas = avaliar_ranking(recuperados, [])
            for nome in METRICAS_RANKING:
                self.assertIsNone(notas[nome])
            self.assertEqual(notas["estado"], "sem_referencias_anotadas")
            self.assertEqual(notas["posicoes_referencias"], [])

    def test_ndcg_ideal_considera_somente_cinco_prioridades_quando_ha_mais_referencias(self):
        notas = avaliar_ranking(["a", "b", "c", "d", "e"], ["a", "b", "c", "d", "e", "f"])
        self.assertEqual(notas["ndcg_5_provisorio"], 1)
        self.assertEqual(notas["recall_5"], 5 / 6)
        self.assertEqual(notas["cobertura_completa_5"], 0)

    def test_rejeita_duplicatas_ordem_ambigua_ids_invalidos_e_corte_invalido(self):
        for recuperados, referencias in (
            (["a", "a"], ["a"]), (["a"], ["a", "a"]), ({"a"}, ["a"]),
            (["a"], {"a"}), ("a", ["a"]), (["a"], [""]), ([4], ["a"]),
        ):
            with self.subTest(recuperados=recuperados, referencias=referencias), self.assertRaises(ValueError):
                avaliar_ranking(recuperados, referencias)
        for corte in (0, -1, True, 1.5):
            with self.subTest(corte=corte), self.assertRaises(ValueError):
                avaliar_ranking(["a"], ["a"], corte)

    def test_corte_configuravel_reflete_nome_da_metrica_e_denominador(self):
        notas = avaliar_ranking(["a"], ["a", "b"], 2)
        self.assertEqual(notas["precision_2"], 0.5)
        self.assertEqual(notas["recall_2"], 0.5)
        self.assertEqual(notas["top_k"], 2)


if __name__ == "__main__":
    unittest.main()
