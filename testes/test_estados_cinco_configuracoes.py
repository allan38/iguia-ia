"""Identidade, cache e auditoria das cinco condições, sem serviços externos."""

import json
import unittest
from copy import deepcopy
from dataclasses import asdict
from unittest.mock import patch

from iguia_ai.experimentos.comparar_corpora import comparar_condicoes
from iguia_ai.experimentos.comparar_recuperacao import comparar_registros
from iguia_ai.experimentos.estado_experimento import (
    configuracoes_hyde_compativeis, construir_proveniencia, importar_a1_legada,
    obter_composicao_consulta, obter_configuracao_experimental, obter_versao_prompt_hyde,
    validar_consulta_hyde_registrada, validar_reutilizacao,
)
from iguia_ai.experimentos.fluxo_recuperacao import reutilizar_sucesso
from iguia_ai.experimentos.inspecionar_recuperacao import gerar_html, preparar_inspecao
from iguia_ai.geracao.consulta_hyde import construir_consulta_hyde
from iguia_ai.geracao.prompts import construir_prompt_hyde
from iguia_ai.solicitacoes import solicitacao_de_dados
from testes.test_comparacao_corpora import criar_condicoes
from testes.test_comparacao_recuperacao import criar_registro_comparacao


def selecionar_normativa(registro, versao="1"):
    """Mantém hipótese e ranking fictícios; altera somente a condição da fixture."""
    registro["solicitacao"] = json.loads(json.dumps(registro["solicitacao"]))
    registro["composicao_consulta"] = "normativa"
    registro["proveniencia"]["composicao_consulta"] = "normativa"
    consulta = construir_consulta_hyde(solicitacao_de_dados(registro["solicitacao"]), "normativa")
    if registro["arquitetura"] == "A1":
        registro.update(configuracao_experimental="A1.2", consulta_direta=consulta, texto_efetivo_busca=consulta)
        registro["proveniencia"]["configuracao_hyde"] = None
        return registro
    identidade = "A2.3" if versao == "2" else "A2.2"
    registro.update(configuracao_experimental=identidade, variante_hyde=identidade,
                    consulta_hyde=consulta, composicao_consulta_hyde="normativa", versao_prompt_hyde=versao)
    for configuracao in (registro.get("configuracao_hyde"), registro["proveniencia"].get("configuracao_hyde")):
        if configuracao is not None:
            configuracao.update(composicao_consulta_hyde="normativa", versao_prompt_hyde=versao)
    if "chamadas_llm" not in registro:
        registro["chamadas_llm"] = [{
            "finalidade": "hipotese_hyde", "status": "sucesso", "resposta": registro["hipotese_hyde"],
        }]
    for chamada in registro.get("chamadas_llm", []):
        chamada["prompt"] = asdict(construir_prompt_hyde(consulta, versao_prompt_hyde=versao))
    return registro


class TestesEstadosCincoConfiguracoes(unittest.TestCase):
    def setUp(self):
        bloqueio = patch("socket.socket.connect", side_effect=AssertionError("Rede proibida nos testes locais."))
        bloqueio.start()
        self.addCleanup(bloqueio.stop)

    def preparar_estado(self):
        from testes.test_estado_experimento import TestesEstadoExperimento

        base = TestesEstadoExperimento("test_proveniencia_publica_compartilha_assinatura_entre_a1_e_a2")
        base.setUp()
        self.addCleanup(base.doCleanups)
        return base

    def test_identifica_as_cinco_condicoes_sem_alterar_historicos(self):
        a1 = criar_registro_comparacao()
        a21 = criar_registro_comparacao("A2")
        registros = [a1, selecionar_normativa(deepcopy(a1)), a21,
                     selecionar_normativa(deepcopy(a21)), selecionar_normativa(deepcopy(a21), "2")]
        antes = deepcopy(registros)
        self.assertEqual([obter_configuracao_experimental(item) for item in registros],
                         ["A1", "A1.2", "A2.1", "A2.2", "A2.3"])
        self.assertEqual(registros, antes)

    def test_versao_historica_um_equivale_a_explicita_e_difere_de_dois(self):
        antiga = {"modelo": "ficticio", "composicao_consulta_hyde": "normativa"}
        self.assertEqual(obter_versao_prompt_hyde(antiga), "1")
        self.assertIsNone(obter_versao_prompt_hyde(None))
        self.assertTrue(configuracoes_hyde_compativeis(antiga, {**antiga, "versao_prompt_hyde": "1"}))
        self.assertFalse(configuracoes_hyde_compativeis(antiga, {**antiga, "versao_prompt_hyde": "2"}))

    def test_rejeita_versao_desconhecida_sem_inferir_prompt(self):
        for valor in (None, 1, "3", "recalibrado", ""):
            with self.subTest(valor=valor), self.assertRaises(ValueError):
                obter_versao_prompt_hyde({"versao_prompt_hyde": valor})

    def test_proveniencia_composicao_fora_da_assinatura_comum(self):
        base = self.preparar_estado()
        completa = construir_proveniencia(base.configuracao, base.caminhos, None, composicao_consulta="completa")
        normativa = construir_proveniencia(base.configuracao, base.caminhos, None, composicao_consulta="normativa")
        self.assertEqual(completa["assinatura_recuperacao"], normativa["assinatura_recuperacao"])
        self.assertEqual(normativa["composicao_consulta"], "normativa")

    def test_proveniencia_rejeita_composicao_contraditoria_ao_hyde(self):
        base = self.preparar_estado()
        with self.assertRaisesRegex(ValueError, "diverge"):
            construir_proveniencia(base.configuracao, base.caminhos, base.proveniencia["configuracao_hyde"],
                                   composicao_consulta="normativa")

    def test_retomada_nao_reaproveita_a1_completa_como_a12(self):
        base = self.preparar_estado()
        registro = base.registro("A1")
        atual = deepcopy(registro["proveniencia"])
        atual["composicao_consulta"] = "normativa"
        with self.assertRaisesRegex(ValueError, "configuração experimental"):
            validar_reutilizacao(registro, base.caso, base.referencia, atual, "A1")

    def test_a12_retomada_valida_mas_rejeita_embedding_do_corpo(self):
        base = self.preparar_estado()
        registro = selecionar_normativa(base.registro("A1"))
        atual = deepcopy(registro["proveniencia"])
        validar_reutilizacao(registro, base.caso, base.referencia, atual, "A1")
        registro["texto_efetivo_busca"] = registro["consulta_recuperacao"]
        with self.assertRaisesRegex(ValueError, "embedding"):
            validar_reutilizacao(registro, base.caso, base.referencia, atual, "A1")

    def test_importacao_legada_nao_pode_fabricar_a12(self):
        with self.assertRaisesRegex(ValueError, "legada"):
            importar_a1_legada([], [], {}, {"composicao_consulta": "normativa"})

    def test_a23_aceita_apenas_prompt_recalibrado_e_consulta_normativa(self):
        base = self.preparar_estado()
        registro = selecionar_normativa(base.registro("A2"), "2")
        atual = deepcopy(registro["proveniencia"])
        validar_reutilizacao(registro, base.caso, base.referencia, atual, "A2", exigir_hyde=True)
        registro["chamadas_llm"][0]["prompt"] = asdict(construir_prompt_hyde(registro["consulta_hyde"]))
        with self.assertRaisesRegex(ValueError, "versão"):
            validar_reutilizacao(registro, base.caso, base.referencia, atual, "A2", exigir_hyde=True)

    def test_a23_rejeita_prompt_um_reetiquetado_como_dois(self):
        registro = selecionar_normativa(criar_registro_comparacao("A2"), "2")
        antigo = asdict(construir_prompt_hyde(registro["consulta_hyde"]))
        antigo["versao"] = "2"
        registro["chamadas_llm"][0]["prompt"] = antigo
        with self.assertRaisesRegex(ValueError, "recalibrado"):
            validar_consulta_hyde_registrada(registro)

    def test_a23_nao_aceita_hipotese_sem_documentar_prompt_efetivo(self):
        registro = selecionar_normativa(criar_registro_comparacao("A2"), "2")
        registro.pop("chamadas_llm")
        with self.assertRaisesRegex(ValueError, "prompt efetivamente"):
            validar_consulta_hyde_registrada(registro)

    def test_a22_e_a23_nao_compartilham_cache_em_nenhum_sentido(self):
        base = self.preparar_estado()
        for origem, destino in (("1", "2"), ("2", "1")):
            registro = selecionar_normativa(base.registro("A2"), origem)
            atual = deepcopy(registro["proveniencia"])
            atual["configuracao_hyde"]["versao_prompt_hyde"] = destino
            with self.subTest(origem=origem), self.assertRaisesRegex(ValueError, "HyDE mudou"):
                validar_reutilizacao(registro, base.caso, base.referencia, atual, "A2", exigir_hyde=True)

    def test_a23_retomada_tecnica_preserva_versao_das_origens(self):
        base = self.preparar_estado()
        registro = selecionar_normativa(base.registro("A2"), "2")
        registro.update(rodada_id="rodada-ficticia", latencias={
            "hyde_ms": 1, "embeddings_ms": 1, "busca_vetorial_ms": 1, "total_ms": 3,
        })
        retomado = reutilizar_sucesso(registro, "retomada-ficticia")
        for campo in ("uso_origem", "hyde_origem"):
            self.assertEqual(retomado[campo]["configuracao_hyde"]["versao_prompt_hyde"], "2")
        validar_reutilizacao(retomado, base.caso, base.referencia, registro["proveniencia"], "A2", exigir_hyde=True)

    def test_identificacao_nao_pode_divergir_da_consulta_ou_versao(self):
        registro = selecionar_normativa(criar_registro_comparacao("A2"), "2")
        for campo, valor in (("configuracao_experimental", "A2.2"), ("variante_hyde", "A2.2"),
                             ("versao_prompt_hyde", "1"), ("composicao_consulta", "completa")):
            alterado = deepcopy(registro)
            alterado[campo] = valor
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                obter_configuracao_experimental(alterado)

    def test_inspecao_a12_mostra_identidade_e_consulta_direta(self):
        registro = selecionar_normativa(criar_registro_comparacao())
        preparado = preparar_inspecao([registro], "a12.jsonl")[0]
        self.assertEqual(preparado["configuracao_experimental"], "A1.2")
        self.assertEqual(preparado["consulta_direta"], registro["texto_efetivo_busca"])
        self.assertEqual(preparado["consulta_recuperacao"], registro["consulta_recuperacao"])
        self.assertIn("Consulta direta selecionada", gerar_html([preparado]))

    def test_inspecao_a23_preserva_prompt_literal_e_versao(self):
        registro = selecionar_normativa(criar_registro_comparacao("A2"), "2")
        preparado = preparar_inspecao([registro], "a23.jsonl")[0]
        self.assertEqual(preparado["configuracao_experimental"], "A2.3")
        self.assertEqual(preparado["versao_prompt_hyde"], "2")
        self.assertEqual(preparado["prompt_hyde"], registro["chamadas_llm"][0]["prompt"])

    def test_comparador_anterior_suporta_a12_contra_a23(self):
        a1 = selecionar_normativa(criar_registro_comparacao())
        a2 = selecionar_normativa(criar_registro_comparacao("A2"), "2")
        resultado = comparar_registros([a1], [a2])
        controle = resultado["resumo"]["controle_experimental"]
        self.assertEqual(controle["configuracao_experimental_a1"], "A1.2")
        self.assertEqual(controle["variante_hyde"], "A2.3")
        self.assertEqual(controle["versao_prompt_hyde"], "2")

    def test_comparador_rejeita_arquivo_a1_com_comp_completa_e_normativa(self):
        a1 = [criar_registro_comparacao(identificador=caso) for caso in ("caso_1", "caso_2")]
        a2 = [criar_registro_comparacao("A2", caso) for caso in ("caso_1", "caso_2")]
        selecionar_normativa(a1[1])
        with self.assertRaisesRegex(ValueError, "mistura"):
            comparar_registros(a1, a2)

    def test_comparacao_corpora_suporta_a12_e_a23_sem_trocar_formulas(self):
        condicoes = criar_condicoes()
        for nome, registros in condicoes.items():
            selecionar_normativa(registros[0], "2" if nome.startswith("a2") else "1")
        resultado = comparar_condicoes(condicoes)
        self.assertEqual(resultado["resumo"]["controle_experimental"]["configuracao_experimental_a1"], "A1.2")
        self.assertEqual(resultado["resumo"]["controle_experimental"]["variante_hyde"], "A2.3")

    def test_comparacao_corpora_nao_mistura_a1_e_a12(self):
        condicoes = criar_condicoes()
        selecionar_normativa(condicoes["a1_curado"][0])
        with self.assertRaisesRegex(ValueError, "composição"):
            comparar_condicoes(condicoes)


if __name__ == "__main__":
    unittest.main()
