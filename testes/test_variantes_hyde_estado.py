"""Identidade e auditoria das variantes HyDE, exclusivamente com dados fictícios."""

import json
import unittest
from copy import deepcopy
from dataclasses import asdict
from unittest.mock import patch

from iguia_ai.experimentos.comparar_corpora import comparar_condicoes
from iguia_ai.experimentos.comparar_recuperacao import comparar_registros
from iguia_ai.experimentos.estado_experimento import (
    configuracoes_hyde_compativeis, obter_composicao_hyde,
    validar_consulta_hyde_registrada, validar_hipotese_entre_corpus, validar_reutilizacao,
)
from iguia_ai.experimentos.inspecionar_recuperacao import gerar_html, preparar_inspecao
from iguia_ai.experimentos.fluxo_recuperacao import reutilizar_sucesso
from iguia_ai.geracao.consulta_hyde import construir_consulta_hyde
from iguia_ai.geracao.prompts import construir_prompt_hyde
from iguia_ai.solicitacoes import solicitacao_de_dados
from testes.test_comparacao_corpora import criar_condicoes
from testes.test_comparacao_recuperacao import criar_registro_comparacao
from testes.test_inspecao_recuperacao import registro_inspecao


def usar_normativa(registro):
    """Seleciona a variante sem trocar a entrada original nem a hipótese fictícia."""
    # Simula a leitura JSON das fixtures que usam asdict e tuplas em memória.
    registro["solicitacao"] = json.loads(json.dumps(registro["solicitacao"], ensure_ascii=False))
    configuracoes = [registro["proveniencia"].setdefault("configuracao_hyde", {})]
    if registro.get("configuracao_hyde") is not None:
        configuracoes.append(registro["configuracao_hyde"])
    for configuracao in configuracoes:
        configuracao["composicao_consulta_hyde"] = "normativa"
    registro.update(composicao_consulta_hyde="normativa", variante_hyde="A2.2", composicao_consulta="normativa")
    registro["proveniencia"]["composicao_consulta"] = "normativa"
    registro["consulta_hyde"] = construir_consulta_hyde(
        solicitacao_de_dados(registro["solicitacao"]), "normativa",
    )
    for chamada in registro.get("chamadas_llm", []):
        if chamada.get("finalidade") == "hipotese_hyde":
            chamada["prompt"] = asdict(construir_prompt_hyde(registro["consulta_hyde"]))
    return registro


class TestesVariantesHydeEstado(unittest.TestCase):
    def setUp(self):
        bloqueio = patch("socket.socket.connect", side_effect=AssertionError("Teste offline: rede proibida."))
        bloqueio.start()
        self.addCleanup(bloqueio.stop)

    def preparar_estado(self):
        from testes.test_estado_experimento import TestesEstadoExperimento

        base = TestesEstadoExperimento("test_proveniencia_publica_compartilha_assinatura_entre_a1_e_a2")
        base.setUp()
        self.addCleanup(base.doCleanups)
        return base

    def test_configuracao_antiga_equivale_a_completa_explicita_sem_alterar_dados(self):
        antiga = {"modelo": "modelo-falso", "provedor": "groq"}
        antes = deepcopy(antiga)
        completa = {**antiga, "composicao_consulta_hyde": "completa"}
        normativa = {**antiga, "composicao_consulta_hyde": "normativa"}
        self.assertEqual(obter_composicao_hyde(antiga), "completa")
        self.assertIsNone(obter_composicao_hyde(None))
        self.assertTrue(configuracoes_hyde_compativeis(antiga, completa))
        self.assertFalse(configuracoes_hyde_compativeis(antiga, normativa))
        self.assertEqual(antiga, antes)

    def test_configuracao_rejeita_composicoes_desconhecidas(self):
        for valor in (None, "", "A2.2", "NORMATIVA", 1, []):
            with self.subTest(valor=valor), self.assertRaises(ValueError):
                obter_composicao_hyde({"composicao_consulta_hyde": valor})

    def test_reuso_historico_completo_nao_exige_hash_do_compositor_novo(self):
        base = self.preparar_estado()
        anterior = base.registro("A2")
        anterior["proveniencia"]["hashes_codigo_sha256"].pop("geracao/consulta_hyde.py", None)
        atual = deepcopy(base.proveniencia)
        atual["configuracao_hyde"]["composicao_consulta_hyde"] = "completa"
        validar_reutilizacao(anterior, base.caso, base.referencia, atual, "A2", exigir_hyde=True)

    def test_reuso_rejeita_troca_de_composicao_nos_dois_sentidos(self):
        base = self.preparar_estado()
        for origem, destino in (("completa", "normativa"), ("normativa", "completa")):
            registro = base.registro("A2")
            if origem == "normativa":
                usar_normativa(registro)
            atual = deepcopy(base.proveniencia)
            atual["configuracao_hyde"]["composicao_consulta_hyde"] = destino
            for exigir_hyde in (False, True):
                with self.subTest(origem=origem, exigir_hyde=exigir_hyde), self.assertRaisesRegex(ValueError, "HyDE mudou"):
                    validar_reutilizacao(registro, base.caso, base.referencia, atual, "A2", exigir_hyde=exigir_hyde)

    def test_reuso_normativo_confere_consulta_salva_e_entrada_literal(self):
        base = self.preparar_estado()
        registro = usar_normativa(base.registro("A2"))
        atual = deepcopy(registro["proveniencia"])
        validar_reutilizacao(registro, base.caso, base.referencia, atual, "A2", exigir_hyde=True)
        for campo in ("consulta_hyde", "entrada_prompt", "variante_hyde"):
            alterado = deepcopy(registro)
            if campo == "entrada_prompt":
                alterado["chamadas_llm"][0]["prompt"]["entrada"] = registro["consulta_recuperacao"]
            else:
                alterado[campo] = registro["consulta_recuperacao"] if campo == "consulta_hyde" else "A2.1"
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                validar_reutilizacao(alterado, base.caso, base.referencia, atual, "A2", exigir_hyde=True)

    def test_todas_as_tentativas_usam_a_mesma_entrada_normativa(self):
        base = self.preparar_estado()
        registro = usar_normativa(base.registro("A2"))
        falha = deepcopy(registro["chamadas_llm"][0])
        falha.update(status="erro", resposta=None, errors=["Falha transitória fictícia."])
        registro["chamadas_llm"].insert(0, falha)
        self.assertEqual(validar_consulta_hyde_registrada(registro), registro["consulta_hyde"])
        falha["prompt"]["entrada"] = registro["consulta_recuperacao"]
        with self.assertRaisesRegex(ValueError, "tentativas HyDE"):
            validar_consulta_hyde_registrada(registro)

    def test_origem_da_hipotese_nao_pode_disfarcar_outra_composicao(self):
        base = self.preparar_estado()
        registro = usar_normativa(base.registro("A2"))
        registro["hyde_origem"] = {
            "configuracao_hyde": deepcopy(registro["configuracao_hyde"]),
            "chamadas_llm": registro.pop("chamadas_llm"),
        }
        validar_consulta_hyde_registrada(registro)
        registro["hyde_origem"]["configuracao_hyde"].pop("composicao_consulta_hyde")
        with self.assertRaisesRegex(ValueError, "outra composição"):
            validar_consulta_hyde_registrada(registro)

    def test_reuso_normativo_confere_texto_efetivo_apesar_de_adicao_no_modulo(self):
        base = self.preparar_estado()
        registro = usar_normativa(base.registro("A2"))
        atual = deepcopy(registro["proveniencia"])
        atual["hashes_codigo_sha256"]["geracao/consulta_hyde.py"] = "f" * 64
        validar_reutilizacao(registro, base.caso, base.referencia, atual, "A2", exigir_hyde=True)
        registro["consulta_hyde"] = "Consulta adulterada."
        with self.assertRaises(ValueError):
            validar_reutilizacao(registro, base.caso, base.referencia, atual, "A2", exigir_hyde=True)

    def test_retomada_normativa_preserva_configuracao_nas_duas_origens(self):
        base = self.preparar_estado()
        registro = usar_normativa(base.registro("A2"))
        registro.update(rodada_id="rodada-ficticia", latencias={
            "hyde_ms": 4, "embeddings_ms": 3, "busca_vetorial_ms": 2, "total_ms": 9,
        })
        retomado = reutilizar_sucesso(registro, "retomada-ficticia")
        for campo in ("uso_origem", "hyde_origem"):
            self.assertEqual(retomado[campo]["configuracao_hyde"]["composicao_consulta_hyde"], "normativa")
        self.assertEqual(retomado["chamadas_llm"], [])
        validar_reutilizacao(
            retomado, base.caso, base.referencia, registro["proveniencia"], "A2", exigir_hyde=True,
        )

    def test_metadados_de_variante_nao_podem_contradizer_configuracoes(self):
        base = self.preparar_estado()
        for local in ("registro", "configuracao", "proveniencia"):
            registro = usar_normativa(base.registro("A2"))
            if local == "registro":
                registro["variante_hyde"] = "A2.1"
            elif local == "configuracao":
                registro["configuracao_hyde"]["composicao_consulta_hyde"] = "completa"
            else:
                registro["proveniencia"]["composicao_consulta_hyde"] = "completa"
            with self.subTest(local=local), self.assertRaises(ValueError):
                validar_consulta_hyde_registrada(registro)

    def test_reuso_entre_corpora_preserva_variante_e_controla_compositor(self):
        base = self.preparar_estado()
        registro = usar_normativa(base.registro("A2"))
        atual = deepcopy(registro["proveniencia"])
        atual["curadoria"] = {"perfil": "ficticio"}
        atual["configuracao_recuperacao"].setdefault("revisao_modelo", None)
        atual["configuracao_recuperacao"].setdefault("tamanho_lote", None)
        validar_hipotese_entre_corpus(registro, base.caso, base.referencia, atual)
        atual["hashes_codigo_sha256"]["geracao/consulta_hyde.py"] = "f" * 64
        validar_hipotese_entre_corpus(registro, base.caso, base.referencia, atual)
        registro["chamadas_llm"][0]["prompt"]["entrada"] = "Entrada adulterada."
        with self.assertRaises(ValueError):
            validar_hipotese_entre_corpus(registro, base.caso, base.referencia, atual)

    def test_comparador_identifica_variantes_e_preserva_metricas(self):
        a1, a2 = criar_registro_comparacao(), criar_registro_comparacao("A2")
        legado = comparar_registros([a1], [a2])["resumo"]
        usar_normativa(a2)
        antes = deepcopy((a1, a2))
        resultado = comparar_registros([a1], [a2])
        controle = resultado["resumo"]["controle_experimental"]
        self.assertEqual(controle["variante_hyde"], "A2.2")
        self.assertEqual(controle["composicao_consulta_hyde"], "normativa")
        self.assertFalse(controle["composicao_hyde_inferida_do_historico"])
        self.assertEqual(resultado["comparacoes"][0]["variante_hyde_a2"], "A2.2")
        self.assertEqual(resultado["resumo"]["comparacao_principal"], legado["comparacao_principal"])
        self.assertEqual((a1, a2), antes)
        self.assertTrue(legado["controle_experimental"]["composicao_hyde_inferida_do_historico"])
        self.assertEqual(legado["controle_experimental"]["variante_hyde"], "A2.1")

    def test_comparador_rejeita_mistura_de_variantes_no_mesmo_arquivo_a2(self):
        a1 = [criar_registro_comparacao(identificador=caso) for caso in ("caso_1", "caso_2")]
        a2 = [criar_registro_comparacao("A2", caso) for caso in ("caso_1", "caso_2")]
        usar_normativa(a2[1])
        with self.assertRaisesRegex(ValueError, "mistura.*composições"):
            comparar_registros(a1, a2)

    def test_comparador_offline_preserva_instrucoes_historicas_salvas(self):
        condicoes = criar_condicoes()
        for nome in ("a2_original", "a2_curado"):
            condicoes[nome][0]["chamadas_llm"][0]["prompt"]["instrucoes"] = "Instruções históricas preservadas."
        comparar_condicoes(condicoes)
        condicoes["a2_curado"][0]["chamadas_llm"][0]["prompt"]["entrada"] = "Entrada adulterada."
        with self.assertRaisesRegex(ValueError, "entrada das tentativas"):
            comparar_condicoes(condicoes)

    def test_comparacao_corpora_normativa_confere_consulta_apos_adicao_no_modulo(self):
        condicoes = criar_condicoes()
        for nome in ("a2_original", "a2_curado"):
            registro = usar_normativa(condicoes[nome][0])
            registro["proveniencia"]["hashes_codigo_sha256"]["geracao/consulta_hyde.py"] = "e" * 64
        resultado = comparar_condicoes(condicoes)
        self.assertEqual(resultado["resumo"]["controle_experimental"]["variante_hyde"], "A2.2")
        self.assertEqual(resultado["comparacoes"][0]["composicao_consulta_hyde"], "normativa")
        condicoes["a2_curado"][0]["proveniencia"]["hashes_codigo_sha256"]["geracao/consulta_hyde.py"] = "d" * 64
        comparar_condicoes(condicoes)
        condicoes["a2_curado"][0]["chamadas_llm"][0]["prompt"]["entrada"] = "Entrada adulterada."
        with self.assertRaises(ValueError):
            comparar_condicoes(condicoes)

    def test_comparacao_corpora_rejeita_variantes_distintas(self):
        condicoes = criar_condicoes()
        registro = usar_normativa(condicoes["a2_curado"][0])
        registro["proveniencia"]["hashes_codigo_sha256"]["geracao/consulta_hyde.py"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "composição"):
            comparar_condicoes(condicoes)

    def test_inspecao_separa_entrada_llm_da_consulta_original_e_embedding(self):
        registro = usar_normativa(registro_inspecao("A2"))
        registro["chamadas_llm"][0]["prompt"]["instrucoes"] = "Instrução histórica literal."
        preparado = preparar_inspecao([registro], "a2_normativa.jsonl")[0]
        self.assertEqual(preparado["consulta_hyde"], registro["chamadas_llm"][0]["prompt"]["entrada"])
        self.assertEqual(preparado["consulta_recuperacao"], registro["consulta_recuperacao"])
        self.assertEqual(preparado["texto_efetivo_busca"], registro["hipotese_hyde"])
        self.assertEqual(preparado["variante_hyde"], "A2.2")
        self.assertFalse(preparado["composicao_hyde_inferida_do_historico"])
        self.assertEqual(preparado["prompt_hyde"]["instrucoes"], "Instrução histórica literal.")
        self.assertIn("Composição da consulta HyDE", gerar_html([preparado]))

    def test_inspecao_historica_prefere_prompt_salvo_e_nao_inventa_entrada(self):
        registro = registro_inspecao("A2")
        literal = "Entrada histórica literal, diferente da consulta atual."
        registro["chamadas_llm"][0]["prompt"]["entrada"] = literal
        registro["consulta_hyde"] = "Campo preparado antes da chamada."
        preparado = preparar_inspecao([registro], "historico.jsonl")[0]
        self.assertEqual(preparado["consulta_hyde"], literal)
        self.assertEqual(preparado["variante_hyde"], "A2.1")
        self.assertTrue(preparado["composicao_hyde_inferida_do_historico"])
        registro.pop("consulta_hyde")
        registro["chamadas_llm"] = []
        preparado = preparar_inspecao([registro], "sem_prompt.jsonl")[0]
        self.assertIsNone(preparado["consulta_hyde"])
        self.assertIsNone(preparado["prompt_hyde"])

    def test_inspecao_normativa_sem_configuracao_usa_composicao_explicita(self):
        registro = usar_normativa(registro_inspecao("A2"))
        registro["proveniencia"].pop("configuracao_hyde")
        for local in ("registro", "proveniencia"):
            entrada = deepcopy(registro)
            if local == "proveniencia":
                entrada["proveniencia"]["composicao_consulta_hyde"] = entrada.pop("composicao_consulta_hyde")
            preparado = preparar_inspecao([entrada], "retorno_programatico.json")[0]
            with self.subTest(local=local):
                self.assertEqual(preparado["composicao_consulta_hyde"], "normativa")
                self.assertEqual(preparado["variante_hyde"], "A2.2")
                self.assertEqual(preparado["consulta_hyde"], registro["consulta_hyde"])
                self.assertFalse(preparado["composicao_hyde_inferida_do_historico"])

    def test_inspecao_rejeita_composicoes_explicitas_conflitantes_sem_configuracao(self):
        registro = usar_normativa(registro_inspecao("A2"))
        registro["proveniencia"].pop("configuracao_hyde")
        registro["proveniencia"]["composicao_consulta_hyde"] = "completa"
        with self.assertRaisesRegex(ValueError, "composição da consulta"):
            preparar_inspecao([registro], "conflito_programatico.json")


if __name__ == "__main__":
    unittest.main()
