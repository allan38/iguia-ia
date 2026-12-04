"""Identidade de provedor e comparacao offline sem acessar qualquer API."""

import unittest
from copy import deepcopy

from iguia_ai.experimentos.comparar_corpora import CODIGO_GROQ_CONTROLADO, comparar_condicoes
from iguia_ai.experimentos.comparar_recuperacao import comparar_registros
from iguia_ai.experimentos.estado_experimento import (
    configuracoes_hyde_compativeis, construir_proveniencia, obter_provedor_hyde,
    validar_reutilizacao,
)
from iguia_ai.experimentos.inspecionar_recuperacao import gerar_html, preparar_inspecao
from testes.test_comparacao_corpora import criar_condicoes
from testes.test_comparacao_recuperacao import criar_registro_comparacao
from testes.test_inspecao_recuperacao import registro_inspecao


class TestesProvenienciaProvedores(unittest.TestCase):
    def preparar_estado(self):
        from testes.test_estado_experimento import TestesEstadoExperimento

        base = TestesEstadoExperimento("test_proveniencia_publica_compartilha_assinatura_entre_a1_e_a2")
        self.addCleanup(base.doCleanups)
        base.setUp()
        return base

    def test_configuracao_legada_e_identificada_como_gemini(self):
        self.assertIsNone(obter_provedor_hyde(None))
        self.assertEqual(obter_provedor_hyde({"modelo": "modelo_falso"}), "gemini")
        self.assertEqual(obter_provedor_hyde({"provedor": "groq"}), "groq")
        with self.assertRaises(ValueError):
            obter_provedor_hyde({"provedor": "nao_suportado"})

    def test_comparacao_legada_normaliza_somente_provedor_sem_mutar_origem(self):
        legado = {"modelo": "modelo_falso", "parametros": {"temperatura": 0}}
        antes = deepcopy(legado)
        self.assertTrue(configuracoes_hyde_compativeis(legado, {**legado, "provedor": "gemini"}))
        self.assertFalse(configuracoes_hyde_compativeis(legado, {**legado, "provedor": "groq"}))
        self.assertFalse(configuracoes_hyde_compativeis(legado, {**legado, "parametros": {"temperatura": 1}}))
        self.assertEqual(legado, antes)

    def test_proveniencia_registra_groq_sem_alterar_assinatura_da_recuperacao(self):
        base = self.preparar_estado()
        atual = construir_proveniencia(base.configuracao, base.caminhos, {**base.hyde, "provedor": "groq"})
        self.assertEqual(atual["provedor_llm"], "groq")
        self.assertEqual(atual["configuracao_hyde"]["provedor"], "groq")
        self.assertEqual(atual["assinatura_recuperacao"], base.proveniencia["assinatura_recuperacao"])
        self.assertIn("groq", atual["versoes_bibliotecas"])

    def test_chave_groq_nao_pode_integrar_proveniencia_publica(self):
        base = self.preparar_estado()
        with self.assertRaisesRegex(ValueError, "Credenciais"):
            construir_proveniencia(base.configuracao, base.caminhos, {"groq_api_key": "segredo-ficticio"})

    def test_reuso_rejeita_troca_provedor_mesmo_com_modelo_igual(self):
        base = self.preparar_estado()
        anterior = base.registro("A2")
        atual = deepcopy(base.proveniencia)
        atual["configuracao_hyde"]["provedor"] = "groq"
        atual["provedor_llm"] = "groq"
        with self.assertRaisesRegex(ValueError, "configuração HyDE"):
            validar_reutilizacao(anterior, base.caso, base.referencia, atual, "A2", exigir_hyde=True)

    def test_reuso_aceita_gemini_historico_com_provedor_explicitado(self):
        base = self.preparar_estado()
        atual = deepcopy(base.proveniencia)
        atual["configuracao_hyde"]["provedor"] = "gemini"
        validar_reutilizacao(base.registro("A2"), base.caso, base.referencia, atual, "A2", exigir_hyde=True)

    def test_comparador_rejeita_mistura_de_provedores_no_arquivo_a2(self):
        a1 = [criar_registro_comparacao(identificador=identificador) for identificador in ("caso_1", "caso_2")]
        a2 = [criar_registro_comparacao("A2", identificador) for identificador in ("caso_1", "caso_2")]
        a2[1]["proveniencia"]["configuracao_hyde"]["provedor"] = "groq"
        with self.assertRaisesRegex(ValueError, "provedores"):
            comparar_registros(a1, a2)

    def test_comparador_identifica_provedor_groq_e_preserva_a1_sem_llm(self):
        a1, a2 = criar_registro_comparacao(), criar_registro_comparacao("A2")
        a2["proveniencia"]["configuracao_hyde"]["provedor"] = "groq"
        a2["proveniencia"]["provedor_llm"] = "groq"
        a2["provedor_llm"] = "groq"
        antes = deepcopy((a1, a2))
        resultado = comparar_registros([a1], [a2])
        controle = resultado["resumo"]["controle_experimental"]
        self.assertEqual(controle["provedor_hyde"], "groq")
        self.assertFalse(controle["provedor_hyde_inferido_do_historico"])
        self.assertEqual((a1, a2), antes)
        a2["provedor_llm"] = "gemini"
        with self.assertRaisesRegex(ValueError, "provedor LLM"):
            comparar_registros([a1], [a2])

    def test_chamada_nao_pode_declarar_outro_provedor_que_a_configuracao(self):
        base = self.preparar_estado()
        registro = base.registro("A2")
        registro["chamadas_llm"][0]["provedor"] = "groq"
        with self.assertRaisesRegex(ValueError, "provedor da chamada"):
            validar_reutilizacao(registro, base.caso, base.referencia, base.proveniencia, "A2", exigir_hyde=True)
        a1, a2 = criar_registro_comparacao(), criar_registro_comparacao("A2")
        a2["chamadas_llm"] = [{"provedor": "groq"}]
        with self.assertRaisesRegex(ValueError, "provedor da chamada"):
            comparar_registros([a1], [a2])

    def test_comparacao_corpora_rejeita_troca_de_provedor_com_modelo_igual(self):
        condicoes = criar_condicoes()
        condicoes["a2_curado"][0]["proveniencia"]["configuracao_hyde"]["provedor"] = "groq"
        with self.assertRaisesRegex(ValueError, "Provedor"):
            comparar_condicoes(condicoes)

    def test_comparacao_corpora_aceita_groq_constante_nas_duas_condicoes(self):
        condicoes = criar_condicoes()
        for nome in ("a2_original", "a2_curado"):
            condicoes[nome][0]["proveniencia"]["configuracao_hyde"]["provedor"] = "groq"
        for registros in condicoes.values():
            registros[0]["proveniencia"]["hashes_codigo_sha256"].update({nome: "f" * 64 for nome in CODIGO_GROQ_CONTROLADO})
        resultado = comparar_condicoes(condicoes)
        self.assertEqual(resultado["resumo"]["controle_experimental"]["provedor_hyde"], "groq")
        condicoes["a2_curado"][0]["proveniencia"]["hashes_codigo_sha256"]["geracao/groq.py"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "Código"):
            comparar_condicoes(condicoes)

    def test_inspecao_preserva_textos_e_expoe_mapeamento_groq(self):
        registro = registro_inspecao("A2")
        registro["proveniencia"]["configuracao_hyde"] = {"provedor": "groq", "modelo": "modelo-ficticio"}
        preparado = preparar_inspecao([registro], "groq.jsonl")[0]
        self.assertEqual(preparado["provedor_hyde"], "groq")
        self.assertFalse(preparado["provedor_hyde_inferido_do_historico"])
        self.assertEqual(preparado["prompt_hyde"], registro["chamadas_llm"][0]["prompt"])
        self.assertEqual(preparado["texto_efetivo_busca"], registro["texto_efetivo_busca"])
        self.assertIn("messages[system]", gerar_html([preparado]))
        self.assertIn("messages[user]", gerar_html([preparado]))

    def test_inspecao_identifica_contrato_historico_sem_reconstruir_prompt(self):
        preparado = preparar_inspecao([registro_inspecao("A2")], "historico.jsonl")[0]
        self.assertEqual(preparado["provedor_hyde"], "gemini")
        self.assertTrue(preparado["provedor_hyde_inferido_do_historico"])
        sem_geracao = preparar_inspecao([registro_inspecao("A1")], "a1.jsonl")[0]
        self.assertIsNone(sem_geracao["provedor_hyde"])


if __name__ == "__main__":
    unittest.main()
