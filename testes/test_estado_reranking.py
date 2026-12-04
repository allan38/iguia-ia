"""Identidade, proveniencia e auditoria do reranking, somente com dados locais."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from iguia_ai.experimentos.estado_experimento import (
    construir_proveniencia, obter_configuracao_base, obter_configuracao_experimental,
    obter_configuracao_reranking, validar_registro_reranking, validar_reutilizacao,
    validar_reutilizacao_hipotese,
)
from iguia_ai.experimentos.metricas_ranking import avaliar_ranking
from iguia_ai.geracao.consulta_hyde import identificar_configuracao_experimental


def configuracao_reranking_falsa(candidatos=20):
    return {
        "habilitado": True, "modelo": "BAAI/bge-reranker-v2-m3", "revisao": "1" * 40,
        "dispositivo": "cpu", "backend": "transformers", "tamanho_lote": 2,
        "limite_tokens": 1024, "limite_tokens_consulta": 256,
        "quantidade_candidatos": candidatos, "quantidade_final": 5,
        "campo_documento": "texto_recuperacao", "normalizar_scores": False,
        "truncamento": "consulta limitada e documento only_second",
    }


def adicionar_reranking(registro, configuracao=None):
    """Acrescenta uma auditoria completa sem executar busca ou avaliar pares reais."""
    cfg = deepcopy(configuracao or configuracao_reranking_falsa())
    base = obter_configuracao_base(registro)
    registro.update(configuracao_base=base, configuracao_experimental=base + "-R", configuracao_reranking=cfg)
    registro["proveniencia"]["configuracao_reranking"] = deepcopy(cfg)
    registro.setdefault("latencias", {})["reranking_ms"] = 7.0
    consulta = registro.get("consulta_hyde", registro["consulta_recuperacao"]) if registro["arquitetura"] == "A2" else registro.get("consulta_direta", registro["consulta_recuperacao"])
    referencias = registro["reference_context_ids"]
    candidatos = []
    for posicao in range(1, cfg["quantidade_candidatos"] + 1):
        identificador = referencias[posicao - 1] if posicao <= len(referencias) else f"candidato_{posicao}"
        candidatos.append({
            "id_chunk": identificador, "fonte": "fonte", "caminho_estrutural": str(posicao),
            "tipo_bloco": "SECAO", "pagina_inicio": 1, "pagina_fim": 1,
            "conteudo": "Conteudo normativo ficticio.", "texto_recuperacao": "Texto indexado ficticio.",
            "fragmentos": [{"numero_pagina": 1, "texto": "Conteudo normativo ficticio."}],
            "fragmentos_contexto": [], "rank_vetorial": posicao,
            "similaridade": 1.0 - posicao / 100, "score_reranker": float((posicao - 1) % 4 - 2),
        })
    ordenados = sorted(candidatos, key=lambda item: (-item["score_reranker"], item["rank_vetorial"]))
    for posicao, candidato in enumerate(ordenados, 1):
        candidato.update(rank_reranking=posicao, selecionado=posicao <= 5)
    registro["retrieved_context_ids_antes_reranking"] = [item["id_chunk"] for item in candidatos[:5]]
    registro["metricas_antes_reranking"] = avaliar_ranking(registro["retrieved_context_ids_antes_reranking"], referencias)
    registro["retrieved_context_ids"] = [item["id_chunk"] for item in ordenados[:5]]
    registro["resultados"] = [{**item, "rank": posicao} for posicao, item in enumerate(ordenados[:5], 1)]
    registro["metricas"] = avaliar_ranking(registro["retrieved_context_ids"], referencias)
    registro["reranking"] = {"consulta": consulta, "candidatos": candidatos,
                             "quantidade_candidatos_recuperados": len(candidatos),
                             "quantidade_candidatos_avaliados": len(candidatos),
                             "quantidade_selecionados": len(ordenados[:5]), "tokens_pares": []}
    registro["preparacao_reranker"] = {"tempo_carregamento_ms": 25.0, "compartilhado_no_processo": True}
    return registro


class TestesEstadoReranking(unittest.TestCase):
    def setUp(self):
        bloqueio = patch("socket.socket.connect", side_effect=AssertionError("Rede proibida nos testes."))
        bloqueio.start()
        self.addCleanup(bloqueio.stop)

    def preparar(self):
        from testes.test_estado_experimento import TestesEstadoExperimento
        base = TestesEstadoExperimento("test_proveniencia_publica_compartilha_assinatura_entre_a1_e_a2")
        base.setUp()
        self.addCleanup(base.doCleanups)
        return base

    def test_dez_identidades_preservam_as_cinco_anteriores(self):
        for arquitetura, composicao, versao, identidade in (
            ("A1", "completa", "1", "A1"), ("A1", "normativa", "1", "A1.2"),
            ("A2", "completa", "1", "A2.1"), ("A2", "normativa", "1", "A2.2"), ("A2", "normativa", "2", "A2.3"),
        ):
            self.assertEqual(identificar_configuracao_experimental(arquitetura, composicao, versao), identidade)
            self.assertEqual(identificar_configuracao_experimental(arquitetura, composicao, versao, reranking_habilitado=True), identidade + "-R")

    def test_reranking_fica_fora_da_assinatura_vetorial_e_dentro_da_pipeline(self):
        base = self.preparar()
        cfg = configuracao_reranking_falsa()
        sem = construir_proveniencia(base.configuracao, base.caminhos, None)
        com = construir_proveniencia(base.configuracao, base.caminhos, None, configuracao_reranking=cfg)
        outra = construir_proveniencia(base.configuracao, base.caminhos, None, configuracao_reranking={**cfg, "quantidade_candidatos": 30})
        self.assertEqual(sem["assinatura_recuperacao"], com["assinatura_recuperacao"])
        self.assertNotEqual(sem["assinatura_pipeline"], com["assinatura_pipeline"])
        self.assertNotEqual(com["assinatura_pipeline"], outra["assinatura_pipeline"])

    def test_configuracoes_publicas_contraditorias_e_invalidas_sao_rejeitadas(self):
        base = self.preparar()
        registro = adicionar_reranking(base.registro())
        registro["proveniencia"]["configuracao_reranking"]["quantidade_candidatos"] = 30
        with self.assertRaisesRegex(ValueError, "divergem"):
            obter_configuracao_reranking(registro)
        for campo, valor in (("revisao", "main"), ("quantidade_candidatos", 4), ("quantidade_final", 6),
                             ("normalizar_scores", True), ("limite_tokens", True)):
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                construir_proveniencia(base.configuracao, base.caminhos, None,
                                       configuracao_reranking={**configuracao_reranking_falsa(), campo: valor})

    def test_base_e_identidade_reranking_sao_distintas_sem_mudar_variante_hyde(self):
        base = self.preparar()
        registro = adicionar_reranking(base.registro("A2"))
        registro["variante_hyde"] = "A2.1"
        self.assertEqual(obter_configuracao_base(registro), "A2.1")
        self.assertEqual(obter_configuracao_experimental(registro), "A2.1-R")
        registro["configuracao_experimental"] = "A2.1"
        with self.assertRaises(ValueError):
            obter_configuracao_experimental(registro)

    def test_auditoria_inclui_todos_candidatos_e_desempata_pela_ordem_vetorial(self):
        base = self.preparar()
        registro = adicionar_reranking(base.registro())
        antes = deepcopy(registro)
        notas = validar_registro_reranking(registro)
        self.assertEqual(registro, antes)
        self.assertEqual(notas, registro["metricas_antes_reranking"])
        self.assertEqual([r["rank_vetorial"] for r in registro["resultados"]], [4, 8, 12, 16, 20])
        self.assertEqual(len(registro["reranking"]["candidatos"]), 20)
        self.assertTrue(any(c["score_reranker"] < 0 for c in registro["reranking"]["candidatos"]))

    def test_rejeita_candidatos_ou_finais_adulterados(self):
        base = self.preparar()
        registro = adicionar_reranking(base.registro())
        for alteracao in ("score", "duplicado", "rank", "final", "anterior"):
            adulterado = deepcopy(registro)
            if alteracao == "score":
                adulterado["reranking"]["candidatos"][0]["score_reranker"] = float("nan")
            elif alteracao == "duplicado":
                adulterado["reranking"]["candidatos"][1]["id_chunk"] = adulterado["reranking"]["candidatos"][0]["id_chunk"]
            elif alteracao == "rank":
                adulterado["reranking"]["candidatos"][3]["rank_reranking"] = 9
            elif alteracao == "final":
                adulterado["retrieved_context_ids"] = adulterado["retrieved_context_ids_antes_reranking"]
            else:
                adulterado["retrieved_context_ids_antes_reranking"] = []
            with self.subTest(alteracao=alteracao), self.assertRaises(ValueError):
                validar_registro_reranking(adulterado)

    def test_consulta_do_reranker_nao_pode_ser_a_hipotese(self):
        base = self.preparar()
        registro = adicionar_reranking(base.registro("A2"))
        registro["reranking"]["consulta"] = registro["hipotese_hyde"]
        with self.assertRaisesRegex(ValueError, "consulta original"):
            validar_registro_reranking(registro)

    def test_retomada_exige_mesmo_reranker_candidatos_e_revisao(self):
        base = self.preparar()
        registro = adicionar_reranking(base.registro())
        atual = deepcopy(registro["proveniencia"])
        validar_reutilizacao(registro, base.caso, base.referencia, atual, "A1")
        for campo, valor in (("quantidade_candidatos", 30), ("revisao", "2" * 40)):
            destino = deepcopy(atual)
            destino["configuracao_reranking"][campo] = valor
            with self.subTest(campo=campo), self.assertRaisesRegex(ValueError, "assinatura do pipeline"):
                validar_reutilizacao(registro, base.caso, base.referencia, destino, "A1")

    def test_hipotese_baseline_pode_ser_reutilizada_sem_reutilizar_ranking(self):
        base = self.preparar()
        registro = base.registro("A2")
        antes = deepcopy(registro)
        destino = deepcopy(base.proveniencia)
        destino["configuracao_reranking"] = configuracao_reranking_falsa()
        validar_reutilizacao_hipotese(registro, base.caso, base.referencia, destino)
        self.assertEqual(registro, antes)
        with self.assertRaises(ValueError):
            validar_reutilizacao(registro, base.caso, base.referencia, destino, "A2")
        registro["chamadas_llm"][0]["prompt"]["entrada"] += " Alteracao."
        with self.assertRaises(ValueError):
            validar_reutilizacao_hipotese(registro, base.caso, base.referencia, destino)

    def test_falha_do_reranker_nao_pode_ser_fallback_silencioso(self):
        base = self.preparar()
        registro = adicionar_reranking(base.registro())
        registro.update(status="erro", etapa_erro="reranking")
        with self.assertRaisesRegex(ValueError, "ranking vetorial"):
            validar_registro_reranking(registro)
        registro.update(retrieved_context_ids=[], resultados=[])
        validar_registro_reranking(registro)


if __name__ == "__main__":
    unittest.main()
