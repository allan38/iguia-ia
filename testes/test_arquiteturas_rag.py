import json
import unittest
from dataclasses import asdict, replace

import numpy as np

from iguia_ai.geracao.arquiteturas import ArquiteturaRag, executar_arquitetura
from iguia_ai.geracao.cliente import ParametrosGeracao, RespostaLlm
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.recuperacao.indice import IndiceVetorial
from iguia_ai.solicitacoes import solicitacao_de_dados
from testes.test_consulta_contextualizada import dados_solicitacao
from testes.test_recuperacao import criar_chunk, criar_modelo_falso, metadados_modelo


class ClienteLlmFalso:
    """Respostas e usage controlados, sem representar custos reais de um modelo."""

    nome_modelo = "llm-controlada-de-teste"
    simulado = True

    def __init__(self, respostas):
        self.respostas = list(respostas)
        self.chamadas = []

    def gerar(self, prompt, parametros):
        self.chamadas.append((prompt, parametros))
        resposta = self.respostas.pop(0)
        if isinstance(resposta, Exception):
            raise resposta
        return resposta


def resposta_falsa(texto="Orientação de teste.", entrada=17, saida=8):
    return RespostaLlm(
        texto=texto, modelo=ClienteLlmFalso.nome_modelo,
        tokens_entrada=entrada, tokens_saida=saida,
    )


class TestesArquiteturasRag(unittest.TestCase):
    def setUp(self):
        dados = dados_solicitacao()
        dados["secao"]["conteudo"] = '  Texto original com "citação".\n\nAcentuação e espaços finais.  '
        self.solicitacao = solicitacao_de_dados(dados)
        self.consulta = construir_consulta(self.solicitacao)
        self.modelo = criar_modelo_falso(limite_tokens=1000)
        self.chunks = tuple(criar_chunk(identificador) for identificador in ("chunk_a", "chunk_b", "chunk_c"))
        self.indice = IndiceVetorial(
            self.chunks,
            np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32),
            metadados_modelo(self.modelo),
        )
        self.ids_ordenados = ["chunk_c", "chunk_b", "chunk_a"]

    def executar(self, cliente, arquitetura=ArquiteturaRag.A1_NAIVE, **opcoes):
        return executar_arquitetura(
            self.solicitacao, self.modelo, self.indice, cliente,
            arquitetura=arquitetura, **opcoes,
        )

    def verificar_origem(self, registro):
        self.assertEqual(registro["solicitacao"], asdict(self.solicitacao))
        self.assertEqual(registro["retrieved_context_ids"], self.ids_ordenados)
        self.assertEqual(registro["final_context_ids"], self.ids_ordenados)
        self.assertEqual(len(registro["resultados"]), len(self.chunks))
        chunks_por_id = {chunk.id_chunk: chunk for chunk in self.chunks}
        for resultado in registro["resultados"]:
            original = asdict(chunks_por_id[resultado["id_chunk"]])
            self.assertEqual({campo: resultado[campo] for campo in original}, original)

    def test_naive_embeda_consulta_completa_e_gera_uma_orientacao(self):
        cliente = ClienteLlmFalso([resposta_falsa()])
        registro = self.executar(cliente)

        self.assertEqual(registro["status"], "sucesso")
        self.assertTrue(registro["simulacao"])
        self.assertEqual(registro["architecture"], ArquiteturaRag.A1_NAIVE.value)
        self.assertEqual(registro["consulta_recuperacao"], self.consulta)
        self.assertEqual(registro["texto_efetivo_busca"], self.consulta)
        self.assertIsNone(registro["hipotese_hyde"])
        self.modelo.modelo.encode.assert_called_once()
        self.assertEqual(self.modelo.modelo.encode.call_args.args[0], [self.consulta])
        self.assertEqual([prompt.finalidade for prompt, _ in cliente.chamadas], ["orientacao"])
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(registro["retrieval_calls"], 1)
        self.assertEqual(registro["generated_response"], "Orientação de teste.")
        self.assertEqual(registro["tokens_consulta_bge"], len(self.consulta.split()) + 2)
        self.verificar_origem(registro)

    def test_hyde_embeda_somente_hipotese_e_nao_a_entrega_como_evidencia(self):
        hipotese = "  HIPOTESE_EXCLUSIVA: síntese normativa fictícia para busca.  "
        cliente = ClienteLlmFalso([resposta_falsa(hipotese), resposta_falsa()])
        registro = self.executar(cliente, ArquiteturaRag.A2_HYDE)

        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(registro["hipotese_hyde"], hipotese)
        self.assertEqual(registro["consulta_recuperacao"], self.consulta)
        self.assertEqual(registro["texto_efetivo_busca"], hipotese)
        self.modelo.modelo.encode.assert_called_once()
        self.assertEqual(self.modelo.modelo.encode.call_args.args[0], [hipotese])
        self.assertEqual(
            [prompt.finalidade for prompt, _ in cliente.chamadas],
            ["hipotese_hyde", "orientacao"],
        )
        self.assertNotIn("HIPOTESE_EXCLUSIVA", cliente.chamadas[1][0].entrada)
        self.assertEqual(registro["llm_calls"], 2)
        self.assertEqual(registro["retrieval_calls"], 1)
        self.assertEqual(registro["tokens_consulta_bge"], len(hipotese.split()) + 2)
        self.verificar_origem(registro)

    def test_prompt_final_e_identico_entre_arquiteturas_com_mesmo_contexto(self):
        naive = ClienteLlmFalso([resposta_falsa()])
        hyde = ClienteLlmFalso([resposta_falsa("Hipótese usada somente na busca."), resposta_falsa()])
        self.executar(naive)
        self.executar(hyde, ArquiteturaRag.A2_HYDE)
        self.assertEqual(naive.chamadas[0][0], hyde.chamadas[1][0])

    def test_hyde_gera_uma_hipotese_nova_em_cada_execucao(self):
        primeira = "Hipótese exclusiva da primeira execução."
        segunda = "Hipótese exclusiva da segunda execução."
        cliente = ClienteLlmFalso([
            resposta_falsa(primeira), resposta_falsa(),
            resposta_falsa(segunda), resposta_falsa(),
        ])
        registros = [self.executar(cliente, ArquiteturaRag.A2_HYDE) for _ in range(2)]
        self.assertEqual([registro["hipotese_hyde"] for registro in registros], [primeira, segunda])
        self.assertEqual(
            [chamada.args[0] for chamada in self.modelo.modelo.encode.call_args_list],
            [[primeira], [segunda]],
        )
        self.assertEqual(len(cliente.chamadas), 4)

    def test_mesmos_parametros_chegam_as_duas_chamadas_hyde(self):
        parametros = ParametrosGeracao(temperatura=0.2, limite_tokens_saida=256)
        cliente = ClienteLlmFalso([resposta_falsa("Hipótese."), resposta_falsa()])
        self.executar(cliente, ArquiteturaRag.A2_HYDE, parametros=parametros)
        self.assertEqual([opcoes for _, opcoes in cliente.chamadas], [parametros, parametros])

    def test_top_k_controla_contexto_sem_filtro_por_requisito(self):
        cliente = ClienteLlmFalso([resposta_falsa()])
        registro = self.executar(cliente, top_k=1)
        self.assertEqual(registro["retrieved_context_ids"], ["chunk_c"])
        self.assertEqual(registro["final_context_ids"], ["chunk_c"])
        self.assertEqual(len(registro["resultados"]), 1)
        self.assertNotIn("reference_context_ids", registro)
        self.assertNotIn("context_precision", registro)
        self.assertNotIn("faithfulness", registro)

    def test_tokens_somam_hipotese_e_orientacao_sem_confundir_bge(self):
        cliente = ClienteLlmFalso([
            resposta_falsa("Hipótese curta.", entrada=23, saida=5),
            resposta_falsa(entrada=41, saida=13),
        ])
        registro = self.executar(cliente, ArquiteturaRag.A2_HYDE)
        self.assertEqual(registro["input_tokens"], 64)
        self.assertEqual(registro["output_tokens"], 18)
        self.assertEqual(registro["total_tokens"], 82)
        self.assertEqual(registro["tokens_consulta_bge"], 4)
        self.assertEqual(
            [chamada["tokens_entrada"] for chamada in registro["chamadas_llm"]], [23, 41],
        )
        self.assertEqual(
            [chamada["tokens_saida"] for chamada in registro["chamadas_llm"]], [5, 13],
        )
        self.assertGreaterEqual(registro["total_latency_ms"], 0)
        for chamada in registro["chamadas_llm"]:
            self.assertGreaterEqual(chamada["latencia_ms"], 0)
            self.assertEqual(chamada["status"], "sucesso")

    def test_usage_incompleto_permanece_indefinido_sem_estimar_tokens(self):
        for entrada, saida in ((None, 7), (19, None), (None, None)):
            with self.subTest(entrada=entrada, saida=saida):
                cliente = ClienteLlmFalso([
                    resposta_falsa("Hipótese.", entrada=3, saida=2),
                    resposta_falsa(entrada=entrada, saida=saida),
                ])
                registro = self.executar(cliente, ArquiteturaRag.A2_HYDE)
                self.assertEqual(registro["input_tokens"], None if entrada is None else 3 + entrada)
                self.assertEqual(registro["output_tokens"], None if saida is None else 2 + saida)
                self.assertIsNone(registro["total_tokens"])

    def test_falha_da_hipotese_impede_busca_e_orientacao_sem_retry(self):
        cliente = ClienteLlmFalso([RuntimeError("Falha controlada na hipótese.")])
        registro = self.executar(cliente, ArquiteturaRag.A2_HYDE)
        self.assertEqual(registro["status"], "erro")
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(registro["retrieval_calls"], 0)
        self.assertEqual(len(cliente.chamadas), 1)
        self.assertTrue(registro["errors"])
        self.assertIsNone(registro["generated_response"])
        self.modelo.modelo.encode.assert_not_called()

    def test_retorno_llm_sem_contrato_registra_falha_sem_inventar_usage(self):
        cliente = ClienteLlmFalso([{"texto": "Resposta sem contrato de usage."}])
        registro = self.executar(cliente, ArquiteturaRag.A2_HYDE)
        self.assertEqual(registro["status"], "erro")
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(registro["retrieval_calls"], 0)
        self.assertEqual(registro["chamadas_llm"][0]["status"], "erro")
        self.assertIsNone(registro["total_tokens"])
        self.assertEqual(len(cliente.chamadas), 1)
        self.modelo.modelo.encode.assert_not_called()

    def test_modelo_registrado_e_o_informado_pela_resposta_llm(self):
        resposta = replace(resposta_falsa(), modelo="modelo-efetivamente-usado")
        registro = self.executar(ClienteLlmFalso([resposta]))
        self.assertEqual(registro["generation_model"], "modelo-efetivamente-usado")
        self.assertEqual(registro["chamadas_llm"][0]["modelo"], "modelo-efetivamente-usado")

    def test_falha_do_embedding_preserva_chamada_de_hipotese_sem_orientacao(self):
        self.modelo.modelo.encode.side_effect = RuntimeError("Falha controlada no encoder.")
        cliente = ClienteLlmFalso([resposta_falsa("Hipótese.", entrada=23, saida=5)])
        registro = self.executar(cliente, ArquiteturaRag.A2_HYDE)
        self.assertEqual(registro["status"], "erro")
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(registro["retrieval_calls"], 1)
        self.assertEqual(len(cliente.chamadas), 1)
        self.modelo.modelo.encode.assert_called_once()
        self.assertEqual(registro["total_tokens"], 28)
        self.assertEqual(registro["chamadas_llm"][0]["tokens_entrada"], 23)
        self.assertEqual(registro["final_context_ids"], [])

    def test_falha_da_orientacao_preserva_contexto_e_usage_da_hipotese(self):
        cliente = ClienteLlmFalso([
            resposta_falsa("Hipótese.", entrada=23, saida=5),
            RuntimeError("Falha controlada na orientação."),
        ])
        registro = self.executar(cliente, ArquiteturaRag.A2_HYDE)
        self.assertEqual(registro["status"], "erro")
        self.assertEqual(registro["llm_calls"], 2)
        self.assertEqual(registro["retrieval_calls"], 1)
        self.assertEqual(len(cliente.chamadas), 2)
        self.assertEqual(registro["chamadas_llm"][0]["tokens_entrada"], 23)
        self.assertEqual(registro["chamadas_llm"][0]["tokens_saida"], 5)
        self.assertEqual(registro["chamadas_llm"][1]["status"], "erro")
        self.assertIsNone(registro["total_tokens"])
        self.assertIsNone(registro["generated_response"])
        self.verificar_origem(registro)

    def test_hipotese_acima_do_limite_nao_e_truncada_ou_embedded(self):
        hipotese = "palavra " * (self.modelo.limite_tokens + 1)
        cliente = ClienteLlmFalso([resposta_falsa(hipotese, entrada=23, saida=5)])
        registro = self.executar(cliente, ArquiteturaRag.A2_HYDE)
        self.assertEqual(registro["status"], "erro")
        self.assertEqual(registro["hipotese_hyde"], hipotese)
        self.assertEqual(registro["texto_efetivo_busca"], hipotese)
        self.assertEqual(registro["llm_calls"], 1)
        self.assertEqual(registro["retrieval_calls"], 0)
        self.assertEqual(registro["total_tokens"], 28)
        self.assertEqual(len(cliente.chamadas), 1)
        self.modelo.modelo.encode.assert_not_called()

    def test_consulta_naive_acima_do_limite_impede_encoder_e_llm(self):
        dados = dados_solicitacao()
        dados["secao"]["conteudo"] = "texto original " * self.modelo.limite_tokens
        self.solicitacao = solicitacao_de_dados(dados)
        cliente = ClienteLlmFalso([])
        registro = self.executar(cliente)
        self.assertEqual(registro["status"], "erro")
        self.assertEqual(registro["solicitacao"]["secao"]["conteudo"], dados["secao"]["conteudo"])
        self.assertEqual(registro["llm_calls"], 0)
        self.assertEqual(registro["retrieval_calls"], 0)
        self.assertFalse(cliente.chamadas)
        self.modelo.modelo.encode.assert_not_called()

    def test_top_k_invalido_e_rejeitado_antes_de_qualquer_llm(self):
        for top_k in (0, -1, True, 1.5, "5"):
            cliente = ClienteLlmFalso([])
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                self.executar(cliente, ArquiteturaRag.A2_HYDE, top_k=top_k)
            self.assertFalse(cliente.chamadas)
        self.modelo.modelo.encode.assert_not_called()

    def test_modelo_divergente_do_indice_impede_pagamento_da_hipotese(self):
        for campo, valor in (
            ("modelo_embeddings", "outro-modelo"),
            ("revisao_modelo", "outra-revisao"),
            ("limite_tokens", self.modelo.limite_tokens + 1),
        ):
            with self.subTest(campo=campo):
                indice = replace(self.indice, metadados={**self.indice.metadados, campo: valor})
                cliente = ClienteLlmFalso([])
                with self.assertRaises(ValueError):
                    executar_arquitetura(
                        self.solicitacao, self.modelo, indice, cliente,
                        arquitetura=ArquiteturaRag.A2_HYDE,
                    )
                self.assertFalse(cliente.chamadas)
        self.modelo.modelo.encode.assert_not_called()

    def test_registro_pode_ser_serializado_sem_ground_truth_ou_metricas_fabricadas(self):
        registro = self.executar(ClienteLlmFalso([resposta_falsa()]))
        serializado = json.loads(json.dumps(registro, ensure_ascii=False, allow_nan=False))
        self.assertEqual(serializado["solicitacao"]["secao"]["conteudo"], self.solicitacao.secao.conteudo)
        self.assertNotIn("reference_context_ids", serializado)
        self.assertNotIn("context_precision", serializado)
        self.assertNotIn("context_recall", serializado)
        self.assertNotIn("faithfulness", serializado)

    def test_trace_naive_preserva_prompt_parametros_e_resposta_literais(self):
        texto = '  Orientação com "citação".\nEspaços preservados.  '
        parametros = ParametrosGeracao(temperatura=0.2, limite_tokens_saida=256)
        cliente = ClienteLlmFalso([resposta_falsa(texto)])
        registro = self.executar(cliente, parametros=parametros)
        self.assertEqual(len(registro["chamadas_llm"]), 1)
        chamada = registro["chamadas_llm"][0]
        self.assertEqual(chamada["finalidade"], "orientacao")
        self.assertEqual(chamada["prompt"], asdict(cliente.chamadas[0][0]))
        self.assertEqual(chamada["parametros_geracao"], asdict(parametros))
        self.assertEqual(chamada["resposta"], texto)
        self.assertEqual(chamada["resposta"], registro["generated_response"])
        self.assertNotIn("chave_api", chamada["parametros_geracao"])

    def test_trace_hyde_registra_hipotese_antes_da_orientacao_sem_usa_la_como_evidencia(self):
        hipotese = "  HIPOTESE_EXCLUSIVA_DO_TRACE.  "
        texto_final = "  Orientação fundamentada nos chunks.  "
        cliente = ClienteLlmFalso([resposta_falsa(hipotese), resposta_falsa(texto_final)])
        registro = self.executar(cliente, ArquiteturaRag.A2_HYDE)
        chamadas = registro["chamadas_llm"]
        self.assertEqual([chamada["finalidade"] for chamada in chamadas], ["hipotese_hyde", "orientacao"])
        self.assertEqual([chamada["resposta"] for chamada in chamadas], [hipotese, texto_final])
        self.assertEqual(chamadas[0]["prompt"]["entrada"], self.consulta)
        self.assertEqual(chamadas[0]["resposta"], registro["hipotese_hyde"])
        self.assertEqual(chamadas[1]["resposta"], registro["generated_response"])
        self.assertNotIn("HIPOTESE_EXCLUSIVA_DO_TRACE", chamadas[1]["prompt"]["entrada"])
        for chamada, (prompt, parametros) in zip(chamadas, cliente.chamadas, strict=True):
            self.assertEqual(chamada["prompt"], asdict(prompt))
            self.assertEqual(chamada["parametros_geracao"], asdict(parametros))

    def test_trace_falha_da_hipotese_preserva_prompt_sem_resposta_inventada(self):
        cliente = ClienteLlmFalso([RuntimeError("Falha controlada na hipótese.")])
        registro = self.executar(cliente, ArquiteturaRag.A2_HYDE)
        self.assertEqual(registro["status"], "erro")
        self.assertEqual(len(registro["chamadas_llm"]), 1)
        chamada = registro["chamadas_llm"][0]
        self.assertEqual(chamada["prompt"], asdict(cliente.chamadas[0][0]))
        self.assertEqual(chamada["parametros_geracao"], asdict(cliente.chamadas[0][1]))
        self.assertIsNone(chamada["resposta"])
        self.assertEqual(chamada["status"], "erro")
        self.assertIsNone(registro["hipotese_hyde"])
        self.modelo.modelo.encode.assert_not_called()

    def test_trace_falha_final_mantem_hipotese_e_prompt_com_contexto(self):
        hipotese = "HIPOTESE_APENAS_PARA_BUSCA"
        cliente = ClienteLlmFalso([resposta_falsa(hipotese), RuntimeError("Falha controlada na orientação.")])
        registro = self.executar(cliente, ArquiteturaRag.A2_HYDE)
        self.assertEqual(registro["status"], "erro")
        self.assertEqual(len(registro["chamadas_llm"]), 2)
        primeira, segunda = registro["chamadas_llm"]
        self.assertEqual(primeira["resposta"], hipotese)
        self.assertEqual(segunda["prompt"], asdict(cliente.chamadas[1][0]))
        self.assertEqual(segunda["parametros_geracao"], asdict(cliente.chamadas[1][1]))
        self.assertIsNone(segunda["resposta"])
        self.assertIsNone(registro["generated_response"])
        self.assertNotIn(hipotese, segunda["prompt"]["entrada"])
        self.assertEqual(registro["final_context_ids"], self.ids_ordenados)


if __name__ == "__main__":
    unittest.main()
