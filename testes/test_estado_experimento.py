"""Reutilização experimental sem banco, encoder ou provedor de geração."""

import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from iguia_ai.experimentos.dataset import CasoExperimento, OrigemCaso, ReferenciasCaso
from iguia_ai.experimentos.estado_experimento import (
    ARQUIVOS_RECUPERACAO, carregar_registros, construir_proveniencia, hash_objeto,
    importar_a1_legada, validar_reutilizacao,
)
from iguia_ai.geracao.prompts import construir_prompt_hyde
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.solicitacoes import DadosCaderno, DadosSecao, SolicitacaoOrientacao


class TestesEstadoExperimento(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.caminhos = {}
        for nome in ("casos", "referencias", "corpus", "configuracao", "metadados_indice"):
            caminho = self.raiz / f"{nome}.json"
            caminho.write_text(json.dumps({"insumo": nome}), encoding="utf-8")
            self.caminhos[nome] = caminho
        self.configuracao = {
            "modelo_embeddings": "BAAI/bge-m3", "top_k": 5,
            "arquivo_chunks": self.caminhos["corpus"], "dispositivo": "cpu",
        }
        self.hyde = {
            "modelo": "modelo-falso", "parametros_geracao": {"temperatura": 0, "limite_tokens_saida": 1024},
        }
        self.proveniencia = construir_proveniencia(self.configuracao, self.caminhos, self.hyde)
        self.caso = CasoExperimento(
            "caso_1",
            SolicitacaoOrientacao(
                DadosCaderno("Caderno fictício", "IP", "Produto fictício"),
                DadosSecao("Nome", "Texto literal da seção.\nSegunda linha.", ("NOME_GEOGRAFICO",)),
            ),
            OrigemCaso("Documento fictício", "https://exemplo.invalid/teste.pdf", "Página 3", True),
        )
        self.referencia = ReferenciasCaso(
            "caso_1", ("fonte::a", "fonte::b"), "Anotação fictícia.",
            self.proveniencia["hashes_entrada_sha256"]["corpus"],
        )

    def registro(self, arquitetura="A1"):
        consulta = construir_consulta(self.caso.solicitacao)
        registro = {
            "case_id": self.caso.identificador, "run_id": "rodada_anterior", "arquitetura": arquitetura,
            "solicitacao": asdict(self.caso.solicitacao), "origem": asdict(self.caso.origem),
            "consulta_recuperacao": consulta, "texto_efetivo_busca": consulta,
            "reference_context_ids": list(self.referencia.ids_contexto),
            "proveniencia": deepcopy(self.proveniencia), "status": "sucesso",
            "llm_calls": 0, "top_k": 5, "armazenamento_vetorial": "pgvector",
            "identificador_indice_pgvector": self.proveniencia["identificador_indice_pgvector"],
            "retrieved_context_ids": ["fonte::b", "fonte::c"],
            "resultados": [{"id_chunk": "fonte::b"}, {"id_chunk": "fonte::c"}],
            "latencia_recuperacao_ms": 14.2,
        }
        if arquitetura == "A2":
            registro.update(
                hipotese_hyde="Hipótese fictícia.", configuracao_hyde=deepcopy(self.hyde),
                texto_efetivo_busca="Hipótese fictícia.", llm_calls=1,
                chamadas_llm=[{
                    "finalidade": "hipotese_hyde", "status": "sucesso", "resposta": "Hipótese fictícia.",
                    "prompt": asdict(construir_prompt_hyde(consulta)),
                    "parametros_geracao": deepcopy(self.hyde["parametros_geracao"]),
                }],
            )
        return registro

    def legado(self):
        registro = self.registro()
        registro.pop("arquitetura")
        registro["proveniencia"]["versao_registro"] = 2
        registro["proveniencia"]["hashes_entrada_sha256"]["casos"] = "c" * 64
        registro["proveniencia"]["hashes_entrada_sha256"]["referencias"] = "d" * 64
        registros = {registro["case_id"]: registro}
        for numero in range(124):
            adicional = deepcopy(registro)
            adicional["case_id"] = f"outro_{numero}"
            registros[adicional["case_id"]] = adicional
        return registros

    def test_hash_canonico_ignora_ordem_das_chaves_mas_preserva_ordem_das_listas(self):
        self.assertEqual(hash_objeto({"a": 1, "b": [2, 3]}), hash_objeto({"b": [2, 3], "a": 1}))
        self.assertNotEqual(hash_objeto([1, 2]), hash_objeto([2, 1]))
        for invalido in (float("nan"), float("inf"), object()):
            with self.subTest(invalido=type(invalido)), self.assertRaises(ValueError):
                hash_objeto(invalido)

    def test_proveniencia_publica_compartilha_assinatura_entre_a1_e_a2(self):
        a1 = construir_proveniencia(self.configuracao, self.caminhos, None)
        self.assertEqual(a1["assinatura_recuperacao"], self.proveniencia["assinatura_recuperacao"])
        self.assertEqual(a1["versao_registro"], 3)
        self.assertEqual(a1["configuracao_recuperacao"]["arquivo_chunks"], str(self.caminhos["corpus"]))
        self.assertTrue(set(ARQUIVOS_RECUPERACAO) <= a1["hashes_codigo_sha256"].keys())
        # Trocar os arquivos da amostra não muda a representação vetorial do corpus.
        self.caminhos["casos"].write_text("outra amostra", encoding="utf-8")
        outra = construir_proveniencia(self.configuracao, self.caminhos, None)
        self.assertEqual(a1["assinatura_recuperacao"], outra["assinatura_recuperacao"])
        self.assertNotEqual(a1["hashes_entrada_sha256"], outra["hashes_entrada_sha256"])
        self.caminhos["corpus"].write_text("outro corpus", encoding="utf-8")
        self.assertNotEqual(a1["assinatura_recuperacao"], construir_proveniencia(self.configuracao, self.caminhos, None)["assinatura_recuperacao"])

    def test_env_e_credenciais_sao_rejeitados_antes_de_ler_arquivos(self):
        caminhos = dict(self.caminhos, segredo=self.raiz / ".env")
        with self.assertRaisesRegex(ValueError, "env"):
            construir_proveniencia(self.configuracao, caminhos, self.hyde)
        for chave in ("chave_api", "api_key", "senha", "PGPASSWORD"):
            with self.subTest(chave=chave), self.assertRaisesRegex(ValueError, "Credenciais"):
                construir_proveniencia(self.configuracao, self.caminhos, {"interno": {chave: "segredo fictício"}})

    def test_carregamento_por_case_id_rejeita_duplicados_nao_objetos_e_json_invalido(self):
        caminho = self.raiz / "resultados.jsonl"
        caminho.write_text('\ufeff{"case_id":"b"}\n\n{"case_id":"a"}\n', encoding="utf-8")
        self.assertEqual(list(carregar_registros(caminho)), ["b", "a"])
        for texto in ('{"case_id":"a"}\n{"case_id":"a"}', '[]', '{}', '{', '{"case_id":"a","valor":NaN}', ''):
            caminho.write_text(texto, encoding="utf-8")
            with self.subTest(texto=texto), self.assertRaises(ValueError):
                carregar_registros(caminho)

    def test_reutilizacao_valida_exatamente_entrada_origem_ordem_e_hashes(self):
        registro = self.registro()
        validar_reutilizacao(registro, self.caso, self.referencia, self.proveniencia, "A1")
        alteracoes = (
            ("arquitetura", "A2"), ("case_id", "outro"), ("consulta_recuperacao", "outra consulta"),
            ("solicitacao", {}), ("origem", {}),
            ("reference_context_ids", list(reversed(self.referencia.ids_contexto))),
        )
        for campo, valor in alteracoes:
            alterado = deepcopy(registro)
            alterado[campo] = valor
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                validar_reutilizacao(alterado, self.caso, self.referencia, self.proveniencia, "A1")
        for campo in ("assinatura_recuperacao", "identificador_indice_pgvector", "configuracao_recuperacao"):
            alterado = deepcopy(registro)
            alterado["proveniencia"][campo] = "incompatível"
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                validar_reutilizacao(alterado, self.caso, self.referencia, self.proveniencia, "A1")
        for nome in self.caminhos:
            alterado = deepcopy(registro)
            alterado["proveniencia"]["hashes_entrada_sha256"][nome] = "outro hash"
            with self.subTest(hash=nome), self.assertRaises(ValueError):
                validar_reutilizacao(alterado, self.caso, self.referencia, self.proveniencia, "A1")

    def test_cache_hyde_exige_prompt_resposta_e_configuracao_compativeis(self):
        registro = self.registro("A2")
        validar_reutilizacao(registro, self.caso, self.referencia, self.proveniencia, "A2", exigir_hyde=True)
        for campo, valor in (("prompt", {}), ("resposta", "outra hipótese"), ("finalidade", "orientacao"), ("status", "erro")):
            alterado = deepcopy(registro)
            alterado["chamadas_llm"][0][campo] = valor
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                validar_reutilizacao(alterado, self.caso, self.referencia, self.proveniencia, "A2", exigir_hyde=True)
        registro["chamadas_llm"] = []
        with self.assertRaises(ValueError):
            validar_reutilizacao(registro, self.caso, self.referencia, self.proveniencia, "A2", exigir_hyde=True)

    def test_cache_hyde_preserva_rastreabilidade_da_chamada_original(self):
        registro = self.registro("A2")
        registro["hyde_origem"] = {
            "run_id": "rodada_geradora", "hipotese_hyde": registro["hipotese_hyde"],
            "chamadas_llm": registro.pop("chamadas_llm"), "configuracao_hyde": deepcopy(self.hyde),
            "assinatura_recuperacao": self.proveniencia["assinatura_recuperacao"],
        }
        registro["llm_calls"] = 0
        validar_reutilizacao(registro, self.caso, self.referencia, self.proveniencia, "A2", exigir_hyde=True)
        registro["hyde_origem"]["configuracao_hyde"]["modelo"] = "outro"
        with self.assertRaises(ValueError):
            validar_reutilizacao(registro, self.caso, self.referencia, self.proveniencia, "A2", exigir_hyde=True)

    def test_importacao_legada_preserva_originais_e_nao_inventa_decomposicao_temporal(self):
        legados = self.legado()
        copia = deepcopy(legados)
        resultado = importar_a1_legada((self.caso,), (self.referencia,), legados, self.proveniencia)[0]
        self.assertEqual(legados, copia)
        self.assertEqual(resultado["arquitetura"], "A1")
        self.assertEqual(resultado["versao_registro"], 3)
        self.assertTrue(resultado["rodada_id"])
        self.assertEqual([item["rank"] for item in resultado["resultados"]], [1, 2])
        self.assertEqual(resultado["origem_run_id"], "rodada_anterior")
        self.assertNotEqual(resultado["run_id"], "rodada_anterior")
        self.assertTrue(resultado["registro_reutilizado"])
        self.assertEqual(resultado["llm_calls"], 0)
        self.assertEqual(resultado["retrieval_calls"], 0)
        self.assertEqual(resultado["latencias"]["recuperacao_conjunta_ms"], 14.2)
        for campo in ("hyde_ms", "embeddings_ms", "busca_vetorial_ms", "total_ms"):
            self.assertIsNone(resultado["latencias"][campo])
        self.assertTrue(resultado["decomposicao_historica_indisponivel"])
        self.assertIn("recall_5", resultado["metricas"])

    def test_importacao_legada_rejeita_incompatibilidade_e_falha_tecnica(self):
        alteracoes = (
            ("status", "erro"), ("llm_calls", 1), ("top_k", 4),
            ("armazenamento_vetorial", "numpy"), ("texto_efetivo_busca", "outro"),
        )
        for campo, valor in alteracoes:
            legados = self.legado()
            legados["caso_1"][campo] = valor
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                importar_a1_legada((self.caso,), (self.referencia,), legados, self.proveniencia)
        for codigo in ARQUIVOS_RECUPERACAO:
            legados = self.legado()
            legados["caso_1"]["proveniencia"]["hashes_codigo_sha256"][codigo] = "alterado"
            with self.subTest(codigo=codigo), self.assertRaises(ValueError):
                importar_a1_legada((self.caso,), (self.referencia,), legados, self.proveniencia)
        legados = self.legado()
        del legados["outro_0"]
        with self.assertRaises(ValueError):
            importar_a1_legada((self.caso,), (self.referencia,), legados, self.proveniencia)


if __name__ == "__main__":
    unittest.main()
