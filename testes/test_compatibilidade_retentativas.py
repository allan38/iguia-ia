"""Retentativas auditáveis continuam compatíveis com comparação, reuso e inspeção."""

import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from iguia_ai.experimentos.comparar_recuperacao import comparar_registros, gerar_comparacao
from iguia_ai.experimentos.estado_experimento import validar_reutilizacao
from iguia_ai.experimentos.inspecionar_recuperacao import preparar_inspecao
from iguia_ai.geracao.prompts import construir_prompt_hyde
from testes.test_comparacao_recuperacao import criar_registro_comparacao, gravar_jsonl


def documentar_retentativas(registro):
    parametros = deepcopy(registro["proveniencia"]["configuracao_hyde"].get(
        "parametros_geracao", {"temperatura": 0.0, "limite_tokens_saida": 1024},
    ))
    prompt = asdict(construir_prompt_hyde(registro["consulta_recuperacao"]))
    falha = {
        "finalidade": "hipotese_hyde", "prompt": prompt, "parametros_geracao": parametros,
        "status": "erro", "resposta": None, "errors": ["A chamada Gemini falhou (HTTP 429)."],
        "codigo_http": 429,
    }
    sucesso = {
        "finalidade": "hipotese_hyde", "prompt": deepcopy(prompt), "parametros_geracao": deepcopy(parametros),
        "status": "sucesso", "resposta": registro["hipotese_hyde"], "errors": [],
        "codigo_http": None,
    }
    registro["chamadas_llm"] = [falha, sucesso]
    registro["llm_calls"] = 2
    registro["retentativas"] = {
        "politica": {"limite_tentativas": 0, "espera_inicial_segundos": 30, "espera_maxima_segundos": 300},
        "quantidade_repeticoes": 1, "espera_total_ms": 30000.0,
        "tentativas": [
            {"etapa": "geracao_hyde", "numero": 1, "status": "erro", "repetir": True,
             "codigo_http": 429, "errors": falha["errors"], "chamadas_llm": [deepcopy(falha)]},
            {"etapa": "geracao_hyde", "numero": 2, "status": "sucesso", "repetir": False,
             "codigo_http": None, "errors": [], "chamadas_llm": [deepcopy(sucesso)]},
        ],
    }
    if "configuracao_hyde" in registro:
        registro["configuracao_hyde"]["parametros_geracao"] = parametros
    registro["proveniencia"]["configuracao_hyde"]["parametros_geracao"] = parametros
    return registro


class TestesComparacaoComRetentativas(unittest.TestCase):
    def setUp(self):
        self.a1 = criar_registro_comparacao()
        self.a2 = documentar_retentativas(criar_registro_comparacao("A2"))

    def test_sucesso_apos_429_preserva_qualidade_e_contabiliza_falha_espera_e_chamadas(self):
        antes = deepcopy(self.a2)
        resultado = comparar_registros([self.a1], [self.a2])
        resumo = resultado["resumo"]
        self.assertEqual(resumo["comparacao_principal"]["quantidade_pares_sucesso"], 1)
        self.assertEqual(resumo["comparacao_principal"]["metricas"]["recall_5"]["media_a2"], 1)
        agregado = resumo["resultados_individuais"]["A2"]
        self.assertEqual(agregado["consumo_todos_registros"]["llm_calls"], 2)
        self.assertEqual(agregado["retentativas"]["quantidade_repeticoes"], 1)
        self.assertEqual(agregado["retentativas"]["quantidade_falhas_tentativas"], 1)
        self.assertEqual(agregado["retentativas"]["espera_total_ms"], 30000)
        self.assertEqual(resultado["comparacoes"][0]["repeticoes_etapas_a2"], 1)
        self.assertEqual(self.a2, antes)

    def test_orientacao_final_nao_pode_ser_disfarcada_de_retentativa(self):
        self.a2["chamadas_llm"][0]["finalidade"] = "orientacao"
        self.a2["retentativas"]["tentativas"][0]["chamadas_llm"] = [deepcopy(self.a2["chamadas_llm"][0])]
        with self.assertRaisesRegex(ValueError, "finalidade"):
            comparar_registros([self.a1], [self.a2])

    def test_documentacao_incompleta_e_contagens_incoerentes_nao_liberam_multiplas_chamadas(self):
        for campo, valor in (("retentativas", {}), ("llm_calls", 3)):
            alterado = deepcopy(self.a2)
            alterado[campo] = valor
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                comparar_registros([self.a1], [alterado])
        alterado = deepcopy(self.a2)
        alterado["retentativas"]["quantidade_repeticoes"] = 9
        with self.assertRaisesRegex(ValueError, "quantidade"):
            comparar_registros([self.a1], [alterado])

    def test_espera_agendada_sem_nova_tentativa_nao_e_repeticao_iniciada(self):
        self.a2.update(status="erro", errors=["Execução interrompida antes de repetir."], hipotese_hyde=None,
                       texto_efetivo_busca=None, resultados=[], retrieved_context_ids=[], llm_calls=1)
        self.a2["chamadas_llm"] = self.a2["chamadas_llm"][:1]
        self.a2["retentativas"]["tentativas"] = self.a2["retentativas"]["tentativas"][:1]
        self.a2["retentativas"]["quantidade_repeticoes"] = 0
        agregado = comparar_registros([self.a1], [self.a2])["resumo"]["resultados_individuais"]["A2"]
        self.assertEqual(agregado["falhas"], 1)
        self.assertEqual(agregado["retentativas"]["quantidade_repeticoes"], 0)
        self.assertEqual(agregado["retentativas"]["quantidade_falhas_tentativas"], 1)

    def test_historico_de_sucesso_reutilizado_nao_vira_novas_tentativas(self):
        self.a2.update(registro_reutilizado=True, llm_calls=0, chamadas_llm=[])
        agregado = comparar_registros([self.a1], [self.a2])["resumo"]["resultados_individuais"]["A2"]
        self.assertEqual(agregado["retentativas"]["quantidade_repeticoes"], 0)
        self.assertEqual(agregado["retentativas"]["quantidade_falhas_tentativas"], 0)
        self.assertEqual(agregado["retentativas"]["registros_com_historico_reutilizado"], 1)

    def test_relatorio_explicita_falhas_intermediarias_sem_mudar_formulas(self):
        with tempfile.TemporaryDirectory() as temporario:
            raiz = Path(temporario)
            gravar_jsonl(raiz / "a1.jsonl", [self.a1])
            gravar_jsonl(raiz / "a2.jsonl", [self.a2])
            saida = gerar_comparacao(raiz / "a1.jsonl", raiz / "a2.jsonl", raiz / "comparacao")
            texto = Path(saida["arquivos"]["relatorio_md"]).read_text(encoding="utf-8")
            self.assertIn("Retentativas técnicas", texto)
            self.assertIn("HTTP 429", texto)
            self.assertIn("tentativa 1", texto)
            self.assertIn("Nenhuma entrada terminou com falha técnica", texto)


class TestesReusoComRetentativas(unittest.TestCase):
    def setUp(self):
        from testes.test_estado_experimento import TestesEstadoExperimento

        self.base = TestesEstadoExperimento("test_hash_canonico_ignora_ordem_das_chaves_mas_preserva_ordem_das_listas")
        self.addCleanup(self.base.doCleanups)
        self.base.setUp()
        self.registro = documentar_retentativas(self.base.registro("A2"))

    def validar(self):
        validar_reutilizacao(self.registro, self.base.caso, self.base.referencia,
                             self.base.proveniencia, "A2", exigir_hyde=True)

    def test_reutiliza_hipotese_final_preservando_tentativas_falhas(self):
        self.validar()
        origem = {
            "hipotese_hyde": self.registro["hipotese_hyde"],
            "chamadas_llm": self.registro.pop("chamadas_llm"),
            "retentativas": self.registro.pop("retentativas"),
            "configuracao_hyde": self.registro["configuracao_hyde"],
            "assinatura_recuperacao": self.registro["proveniencia"]["assinatura_recuperacao"],
        }
        self.registro.update(chamadas_llm=[], llm_calls=0, hyde_origem=origem)
        self.validar()

    def test_rejeita_alterar_prompt_ou_parametros_de_uma_tentativa(self):
        for campo in ("prompt", "parametros_geracao"):
            original = deepcopy(self.registro)
            self.registro["chamadas_llm"][0][campo] = {"alterado": True}
            self.registro["retentativas"]["tentativas"][0]["chamadas_llm"] = [deepcopy(self.registro["chamadas_llm"][0])]
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                self.validar()
            self.registro = original

    def test_rejeita_duas_geracoes_bem_sucedidas(self):
        self.registro["chamadas_llm"][0].update(status="sucesso", resposta="Hipótese anterior.", errors=[])
        self.registro["retentativas"]["tentativas"][0]["chamadas_llm"] = [deepcopy(self.registro["chamadas_llm"][0])]
        with self.assertRaisesRegex(ValueError, "última tentativa"):
            self.validar()


class TestesInspecaoComRetentativas(unittest.TestCase):
    def test_painel_seleciona_chamada_bem_sucedida_apos_falha_e_preserva_auditoria(self):
        registro = documentar_retentativas(criar_registro_comparacao("A2"))
        registro["chamadas_llm"][0]["prompt"]["entrada"] = "Entrada da tentativa falha."
        visual = preparar_inspecao([registro], "rodada.jsonl")[0]
        self.assertEqual(visual["prompt_hyde"], registro["chamadas_llm"][1]["prompt"])
        self.assertEqual(visual["resposta_hyde"], registro["hipotese_hyde"])
        self.assertEqual(visual["retentativas"]["quantidade_repeticoes"], 1)
        self.assertEqual(visual["retentativas"]["tentativas"][0]["codigo_http"], 429)
        self.assertEqual(visual["retentativas"]["espera_total_ms"], 30000)
        self.assertEqual(visual["origem_prompt"], "execucao_atual")

    def test_sem_sucesso_exibe_ultima_tentativa_falha_sem_inventar_hipotese(self):
        registro = documentar_retentativas(criar_registro_comparacao("A2"))
        registro.update(status="erro", hipotese_hyde=None, texto_efetivo_busca=None)
        registro["chamadas_llm"][1].update(status="erro", resposta=None, errors=["Falha final."])
        registro["chamadas_llm"][1]["prompt"]["entrada"] = "Última entrada registrada."
        visual = preparar_inspecao([registro], "rodada.jsonl")[0]
        self.assertEqual(visual["prompt_hyde"]["entrada"], "Última entrada registrada.")
        self.assertIsNone(visual["resposta_hyde"])


if __name__ == "__main__":
    unittest.main()
