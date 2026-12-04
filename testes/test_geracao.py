import json
import unittest
from dataclasses import FrozenInstanceError, asdict, replace

from iguia_ai.catalogo_requisitos import obter_requisito
from iguia_ai.geracao.cliente import ErroGeracaoLlm, ParametrosGeracao, PromptLlm, RespostaLlm
from iguia_ai.geracao.contexto import construir_contexto
from iguia_ai.geracao.prompts import construir_prompt_hyde, construir_prompt_orientacao
from iguia_ai.ingestao.modelos import FragmentoPagina
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.recuperacao.recuperador import ResultadoRecuperacao
from iguia_ai.solicitacoes import solicitacao_de_dados
from testes.test_consulta_contextualizada import dados_solicitacao
from testes.test_recuperacao import criar_chunk


SEPARADOR_EVIDENCIAS = "\n\nEvidências normativas recuperadas (JSON):\n"


class TestesContextoNormativo(unittest.TestCase):
    def test_contexto_preserva_ordem_texto_e_chunks_originais_com_fragmentos(self):
        primeiro = criar_chunk("Art.16.V.a")
        segundo = replace(
            criar_chunk("7.1.1.f"),
            fonte="Manual de teste",
            caminho_estrutural="7 > 7.1 > 7.1.1 > f",
            fragmentos_contexto=(
                FragmentoPagina(2, "Primeiro contexto."),
                FragmentoPagina(5, "Outro contexto."),
                FragmentoPagina(2, "Continuação do primeiro contexto."),
            ),
        )
        resultados = [ResultadoRecuperacao(segundo, 0.9), ResultadoRecuperacao(primeiro, 0.8)]
        contexto = construir_contexto(resultados)
        evidencias = json.loads(contexto.texto)

        self.assertEqual([item["id_chunk"] for item in evidencias], [segundo.id_chunk, primeiro.id_chunk])
        self.assertEqual(contexto.chunks, (segundo, primeiro))
        self.assertIs(contexto.chunks[0], segundo)
        self.assertIs(contexto.chunks[1], primeiro)
        self.assertEqual(contexto.chunks[0].fragmentos_contexto, segundo.fragmentos_contexto)
        self.assertEqual(contexto.chunks[0].fragmentos, segundo.fragmentos)
        self.assertEqual(evidencias[0]["paginas_contexto"], [2, 5])
        for evidencia, chunk in zip(evidencias, contexto.chunks):
            self.assertEqual(evidencia["texto"], chunk.texto_recuperacao)
            self.assertEqual(evidencia["texto"].count(chunk.conteudo), 1)
            self.assertEqual(evidencia["fonte"], chunk.fonte)
            self.assertEqual(evidencia["caminho_estrutural"], chunk.caminho_estrutural)
            self.assertEqual(evidencia["pagina_inicio"], chunk.pagina_inicio)
            self.assertEqual(evidencia["pagina_fim"], chunk.pagina_fim)
            self.assertNotIn("conteudo", evidencia)

    def test_contexto_vazio_permanece_vazio_sem_evidencias_fabricadas(self):
        contexto = construir_contexto([])
        self.assertEqual(contexto.chunks, ())
        self.assertEqual(json.loads(contexto.texto), [])

    def test_contexto_rejeita_entradas_que_nao_sao_resultados_de_recuperacao(self):
        for resultados in ([criar_chunk("chunk_a")], [None], "texto", "", b"", None, set()):
            with self.subTest(resultados=resultados), self.assertRaises(ValueError):
                construir_contexto(resultados)


class TestesPromptsGeracao(unittest.TestCase):
    def setUp(self):
        dados = dados_solicitacao()
        dados["secao"]["conteudo"] = '  Conteúdo "literal", sem correção.\n\nEspaços preservados.  '
        self.solicitacao = solicitacao_de_dados(dados)
        self.chunk = criar_chunk("chunk_documental")
        self.contexto = construir_contexto([ResultadoRecuperacao(self.chunk, 0.75)])

    def separar_dados(self, prompt):
        entrada, evidencias = prompt.entrada.split(SEPARADOR_EVIDENCIAS)
        dados = json.loads(entrada.split("\n", 1)[1])
        return dados, json.loads(evidencias)

    def test_prompt_final_preserva_solicitacao_e_separa_catalogo_das_evidencias(self):
        prompt = construir_prompt_orientacao(self.solicitacao, self.contexto)
        dados, evidencias = self.separar_dados(prompt)
        descricoes = [obter_requisito(requisito).descricao_semantica for requisito in self.solicitacao.secao.requisitos_normativos]

        self.assertEqual(prompt.finalidade, "orientacao")
        self.assertEqual(prompt.versao, "1")
        self.assertEqual(dados["solicitacao"], json.loads(json.dumps(asdict(self.solicitacao))))
        self.assertEqual(dados["descricoes_requisitos"], descricoes)
        self.assertEqual(evidencias, json.loads(self.contexto.texto))
        self.assertEqual([evidencia["id_chunk"] for evidencia in evidencias], ["chunk_documental"])
        self.assertNotIn("descricoes_requisitos", evidencias[0])
        self.assertNotIn("reference_context_ids", dados)
        self.assertNotIn("hipotese_hyde", dados)

    def test_prompt_hyde_recebe_consulta_integral_sem_alterar_original(self):
        consulta = construir_consulta(self.solicitacao)
        prompt = construir_prompt_hyde(consulta)
        self.assertEqual(prompt.finalidade, "hipotese_hyde")
        self.assertEqual(prompt.versao, "1")
        self.assertEqual(prompt.entrada, consulta)
        self.assertTrue(prompt.entrada.endswith(self.solicitacao.secao.conteudo))

    def test_secao_editorial_nao_recebe_requisitos_ou_evidencias_por_inferencia(self):
        dados = dados_solicitacao()
        dados["secao"]["requisitos_normativos"] = []
        solicitacao = solicitacao_de_dados(dados)
        prompt = construir_prompt_orientacao(solicitacao, construir_contexto([]))
        entrada, evidencias = self.separar_dados(prompt)
        self.assertEqual(entrada["descricoes_requisitos"], [])
        self.assertEqual(entrada["solicitacao"]["secao"]["requisitos_normativos"], [])
        self.assertEqual(evidencias, [])

    def test_prompts_rejeitam_dados_nao_validados_e_consulta_vazia(self):
        with self.assertRaises(ValueError):
            construir_prompt_orientacao(dados_solicitacao(), self.contexto)
        with self.assertRaises(ValueError):
            construir_prompt_orientacao(self.solicitacao, [])
        for consulta in ("", " \n ", None, 17):
            with self.subTest(consulta=consulta), self.assertRaises(ValueError):
                construir_prompt_hyde(consulta)


class TestesContratosGeracao(unittest.TestCase):
    def test_erro_geracao_preserva_metadados_numericos_para_politica_explicita(self):
        erro = ErroGeracaoLlm(
            "Limite temporário.", modelo="Modelo.", codigo_http=429,
            espera_recomendada_segundos=0,
        )
        self.assertEqual(erro.codigo_http, 429)
        self.assertEqual(erro.espera_recomendada_segundos, 0.0)
        sem_metadados = ErroGeracaoLlm("Erro.", modelo="Modelo.")
        self.assertIsNone(sem_metadados.codigo_http)
        self.assertIsNone(sem_metadados.espera_recomendada_segundos)

    def test_erro_geracao_rejeita_codigo_ou_espera_invalidos(self):
        for codigo in (True, "429", 429.0, 99, 600):
            with self.subTest(codigo=codigo), self.assertRaises(ValueError):
                ErroGeracaoLlm("Erro.", modelo="Modelo.", codigo_http=codigo)
        for espera in (True, "30", -1, float("nan"), float("inf"), 10 ** 1000):
            with self.subTest(espera=espera), self.assertRaises(ValueError):
                ErroGeracaoLlm("Erro.", modelo="Modelo.", espera_recomendada_segundos=espera)

    def test_resposta_preserva_texto_literal_e_usage_desconhecido(self):
        resposta = RespostaLlm(texto="  Orientação literal.\n ", modelo="modelo-de-teste")
        self.assertEqual(resposta.texto, "  Orientação literal.\n ")
        self.assertIsNone(resposta.tokens_entrada)
        self.assertIsNone(resposta.tokens_saida)
        zeros = RespostaLlm(texto="Resposta.", modelo="modelo-de-teste", tokens_entrada=0, tokens_saida=0)
        self.assertEqual(zeros.tokens_entrada, 0)
        self.assertEqual(zeros.tokens_saida, 0)

    def test_usage_invalido_nao_passa_por_medicao_de_tokens(self):
        for campo in ("tokens_entrada", "tokens_saida"):
            for quantidade in (-1, True, 1.5, "12", float("nan")):
                with self.subTest(campo=campo, quantidade=quantidade), self.assertRaises(ValueError):
                    RespostaLlm(texto="Resposta.", modelo="modelo", **{campo: quantidade})

    def test_parametros_rejeitam_valores_que_impossibilitam_controle_de_geracao(self):
        for temperatura in (-0.1, True, "0", float("nan"), float("inf")):
            with self.subTest(temperatura=temperatura), self.assertRaises(ValueError):
                ParametrosGeracao(temperatura=temperatura)
        for limite in (0, -1, True, 1.5, "1024", None):
            with self.subTest(limite=limite), self.assertRaises(ValueError):
                ParametrosGeracao(limite_tokens_saida=limite)

    def test_prompt_e_resposta_rejeitam_textos_vazios_sem_normalizar_dados(self):
        dados_prompt = dict(finalidade="orientacao", versao="1", instrucoes="Instruções.", entrada="Entrada.")
        for campo in dados_prompt:
            for valor in (" \n ", None, 7):
                with self.subTest(campo=campo, valor=valor), self.assertRaises(ValueError):
                    PromptLlm(**{**dados_prompt, campo: valor})
        for campo in ("texto", "modelo"):
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                RespostaLlm(**{**dict(texto="Resposta.", modelo="Modelo."), campo: " "})

    def test_contratos_congelados_preservam_dados_entre_chamadas(self):
        contratos = (
            (PromptLlm("orientacao", "1", "Instruções.", "Entrada."), "entrada", "Alterada."),
            (ParametrosGeracao(), "limite_tokens_saida", 1),
            (RespostaLlm("Resposta.", "Modelo."), "tokens_entrada", 12),
        )
        for contrato, campo, valor in contratos:
            with self.subTest(contrato=contrato), self.assertRaises(FrozenInstanceError):
                setattr(contrato, campo, valor)


if __name__ == "__main__":
    unittest.main()
