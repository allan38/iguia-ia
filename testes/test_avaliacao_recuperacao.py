import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from iguia_ai.catalogo_requisitos import VERSAO_CATALOGO, obter_requisito
from iguia_ai.experimentos.avaliar_recuperacao import avaliar_casos, principal
from iguia_ai.experimentos.dataset import OrigemCaso, carregar_casos, carregar_referencias, validar_dataset
from iguia_ai.experimentos.metricas import avaliar_contextos
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.recuperacao.indice import IndiceVetorial, calcular_hash
from testes.test_consulta_contextualizada import dados_solicitacao
from testes.test_recuperacao import criar_chunk, criar_modelo_falso, gravar_chunks, metadados_modelo


HASH_CORPUS_TESTE = "a" * 64
IDS_CORPUS_TESTE = ("chunk_a", "chunk_b", "chunk_c")


def dados_caso(identificador="caso_1"):
    return {
        "case_id": identificador,
        "solicitacao": dados_solicitacao(),
        "origem": {
            "documento": "Caderno fictício usado somente em testes",
            "referencia": "https://exemplo.invalid/caderno-ficticio.pdf",
            "localizacao": "Seção Nome geográfico, página 3",
            "caderno_aprovado": True,
        },
    }


def dados_referencias(identificador="caso_1", ids=None):
    return {
        "case_id": identificador,
        "reference_context_ids": ["chunk_a", "chunk_b"] if ids is None else ids,
        "justificativa": "Referências fictícias selecionadas para validar o teste.",
        "hash_corpus_sha256": HASH_CORPUS_TESTE,
    }


def gravar_registros(caminho, registros, codificacao="utf-8"):
    caminho.write_text(
        "".join(json.dumps(registro, ensure_ascii=False) + "\n" for registro in registros),
        encoding=codificacao,
    )


class TestesMetricasContexto(unittest.TestCase):
    def test_precision_e_recall_usam_conjuntos_sem_inflar_duplicados(self):
        metricas = avaliar_contextos(
            ("chunk_a", "chunk_a", "chunk_b", "chunk_c"),
            ("chunk_b", "chunk_b", "chunk_d"),
        )
        self.assertAlmostEqual(metricas.context_precision, 1 / 3)
        self.assertAlmostEqual(metricas.context_recall, 1 / 2)
        self.assertEqual(metricas.quantidade_recuperados, 3)
        self.assertEqual(metricas.quantidade_referencias, 2)
        self.assertEqual(metricas.quantidade_relevantes, 1)
        self.assertEqual(metricas.estado_precision, "calculada")
        self.assertEqual(metricas.estado_recall, "calculada")

    def test_resultado_perfeito_e_ausencia_de_intersecao(self):
        perfeito = avaliar_contextos(("chunk_a", "chunk_b"), ("chunk_b", "chunk_a"))
        self.assertEqual(perfeito.context_precision, 1)
        self.assertEqual(perfeito.context_recall, 1)
        sem_intersecao = avaliar_contextos(("chunk_a",), ("chunk_b",))
        self.assertEqual(sem_intersecao.context_precision, 0)
        self.assertEqual(sem_intersecao.context_recall, 0)
        self.assertEqual(sem_intersecao.quantidade_relevantes, 0)

    def test_conjuntos_vazios_registram_indefinicao_sem_inventar_nota(self):
        cenarios = (
            ((), ("chunk_a",), None, 0, "sem_contextos_recuperados", "calculada"),
            (("chunk_a",), (), None, None, "sem_referencias_anotadas", "sem_referencias_anotadas"),
            ((), (), None, None, "sem_referencias_anotadas", "sem_referencias_anotadas"),
        )
        for recuperados, referencias, precision, recall, estado_precision, estado_recall in cenarios:
            with self.subTest(recuperados=recuperados, referencias=referencias):
                metricas = avaliar_contextos(recuperados, referencias)
                self.assertEqual(metricas.context_precision, precision)
                self.assertEqual(metricas.context_recall, recall)
                self.assertEqual(metricas.estado_precision, estado_precision)
                self.assertEqual(metricas.estado_recall, estado_recall)
                self.assertEqual(metricas.quantidade_relevantes, 0)

    def test_ordem_dos_ids_nao_altera_metricas_por_conjuntos(self):
        primeira = avaliar_contextos(("chunk_a", "chunk_b", "chunk_c"), ("chunk_b", "chunk_d"))
        segunda = avaliar_contextos(("chunk_c", "chunk_b", "chunk_a", "chunk_a"), ("chunk_d", "chunk_b"))
        self.assertEqual(primeira, segunda)


class TestesDatasetRecuperacao(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.caminho_casos = self.raiz / "casos.jsonl"
        self.caminho_referencias = self.raiz / "referencias.jsonl"

    def preparar(self, casos=None, referencias=None):
        gravar_registros(self.caminho_casos, [dados_caso()] if casos is None else casos)
        gravar_registros(self.caminho_referencias, [dados_referencias()] if referencias is None else referencias)

    def carregar_e_validar(self):
        casos = carregar_casos(self.caminho_casos)
        referencias = carregar_referencias(self.caminho_referencias)
        validar_dataset(casos, referencias, IDS_CORPUS_TESTE, HASH_CORPUS_TESTE)
        return casos, referencias

    def test_carregamento_utf8_com_bom_preserva_solicitacao_e_origem(self):
        dados = dados_caso()
        gravar_registros(self.caminho_casos, [dados], codificacao="utf-8-sig")
        gravar_registros(self.caminho_referencias, [dados_referencias()], codificacao="utf-8-sig")
        casos, referencias = self.carregar_e_validar()
        self.assertIsInstance(casos, tuple)
        self.assertEqual(casos[0].identificador, "caso_1")
        self.assertEqual(casos[0].solicitacao.secao.conteudo, dados["solicitacao"]["secao"]["conteudo"])
        self.assertEqual(casos[0].origem.documento, dados["origem"]["documento"])
        self.assertEqual(casos[0].origem.referencia, dados["origem"]["referencia"])
        self.assertEqual(casos[0].origem.localizacao, dados["origem"]["localizacao"])
        self.assertIs(casos[0].origem.caderno_aprovado, True)
        for campo in ("arquivo", "tipo_extracao", "necessita_conferencia_transcricao"):
            self.assertIsNone(getattr(casos[0].origem, campo))
        self.assertEqual(referencias[0].ids_contexto, ("chunk_a", "chunk_b"))
        self.assertEqual(referencias[0].hash_corpus_sha256, HASH_CORPUS_TESTE)

    def test_metadados_opcionais_da_origem_preservam_texto_e_estado_da_conferencia(self):
        variantes = [
            {
                "arquivo": "  documentos/Caderno fictício.pdf  ",
                "tipo_extracao": "  OCR declarado pelo anotador  ",
                "necessita_conferencia_transcricao": flag,
            }
            for flag in (True, False, None)
        ]
        variantes.append({"arquivo": None, "tipo_extracao": None, "necessita_conferencia_transcricao": None})
        for metadados in variantes:
            dados = dados_caso()
            dados["origem"].update(metadados)
            self.preparar(casos=[dados])
            with self.subTest(metadados=metadados):
                casos, _ = self.carregar_e_validar()
                self.assertEqual(asdict(casos[0].origem), dados["origem"])
                self.assertIs(casos[0].origem.necessita_conferencia_transcricao, metadados["necessita_conferencia_transcricao"])

    def test_tipos_invalidos_dos_opcionais_falham_no_json_e_no_construtor(self):
        invalidos = {
            "arquivo": ("", " \n ", 7, True, [], {}),
            "tipo_extracao": ("", " \n ", 7, False, [], {}),
            "necessita_conferencia_transcricao": (0, 1, "true", "false", "", [], {}),
        }
        for campo, valores in invalidos.items():
            for valor in valores:
                dados = dados_caso()
                dados["origem"][campo] = valor
                gravar_registros(self.caminho_casos, [dados])
                with self.subTest(campo=campo, valor=valor):
                    with self.assertRaises(ValueError):
                        carregar_casos(self.caminho_casos)
                    with self.assertRaises(ValueError):
                        OrigemCaso(**dados["origem"])

    def test_metadados_opcionais_nao_substituem_os_quatro_campos_obrigatorios(self):
        for campo in ("documento", "referencia", "localizacao", "caderno_aprovado"):
            dados = dados_caso()
            dados["origem"].update(arquivo="caderno-ficticio.pdf", tipo_extracao="OCR", necessita_conferencia_transcricao=True)
            del dados["origem"][campo]
            gravar_registros(self.caminho_casos, [dados])
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                carregar_casos(self.caminho_casos)

    def test_referencias_repetidas_sao_permitidas_sem_inflar_metricas(self):
        self.preparar(referencias=[dados_referencias(ids=["chunk_a", "chunk_a"])])
        _, referencias = self.carregar_e_validar()
        metricas = avaliar_contextos(("chunk_a",), referencias[0].ids_contexto)
        self.assertEqual(metricas.quantidade_referencias, 1)
        self.assertEqual(metricas.context_precision, 1)
        self.assertEqual(metricas.context_recall, 1)

    def test_referencias_vazias_exigem_justificativa_e_mantem_recall_indefinido(self):
        self.preparar(referencias=[dados_referencias(ids=[])])
        _, referencias = self.carregar_e_validar()
        metricas = avaliar_contextos(("chunk_a",), referencias[0].ids_contexto)
        self.assertIsNone(metricas.context_precision)
        self.assertIsNone(metricas.context_recall)
        dados = dados_referencias(ids=[])
        dados["justificativa"] = " \n "
        gravar_registros(self.caminho_referencias, [dados])
        with self.assertRaises(ValueError):
            carregar_referencias(self.caminho_referencias)

    def test_ids_de_casos_duplicados_falham_nos_dois_arquivos(self):
        for caminho, registros, carregar in (
            (self.caminho_casos, [dados_caso(), dados_caso()], carregar_casos),
            (self.caminho_referencias, [dados_referencias(), dados_referencias()], carregar_referencias),
        ):
            gravar_registros(caminho, registros)
            with self.subTest(caminho=caminho), self.assertRaises(ValueError):
                carregar(caminho)

    def test_ground_truth_nao_pode_ser_injetado_na_solicitacao(self):
        dados = dados_caso()
        dados["solicitacao"]["reference_context_ids"] = ["chunk_a"]
        gravar_registros(self.caminho_casos, [dados])
        with self.assertRaises(ValueError):
            carregar_casos(self.caminho_casos)

    def test_objetos_malformados_e_campos_extras_sao_rejeitados(self):
        caso_extra = dados_caso()
        caso_extra["reference_context_ids"] = ["chunk_a"]
        origem_extra = dados_caso()
        origem_extra["origem"].update(arquivo="caderno-ficticio.pdf", tipo_extracao="OCR", necessita_conferencia_transcricao=True)
        origem_extra["origem"]["campo_desconhecido"] = "valor"
        referencia_extra = dados_referencias()
        referencia_extra["solicitacao"] = dados_solicitacao()
        for caminho, registros, carregar in (
            (self.caminho_casos, [None, [], "texto", {}, caso_extra, origem_extra], carregar_casos),
            (self.caminho_referencias, [None, [], "texto", {}, referencia_extra], carregar_referencias),
        ):
            for registro in registros:
                gravar_registros(caminho, [registro])
                with self.subTest(caminho=caminho, registro=registro), self.assertRaises(ValueError):
                    carregar(caminho)
            caminho.write_text("{\n", encoding="utf-8")
            with self.subTest(caminho=caminho, json_invalido=True), self.assertRaises(ValueError):
                carregar(caminho)

    def test_origem_pendente_ou_incompleta_nao_passa_por_caso_anotado(self):
        origens_invalidas = (
            {"caderno_aprovado": False}, {"caderno_aprovado": None},
            {"caderno_aprovado": "true"}, {"caderno_aprovado": 1},
            {"documento": " "}, {"referencia": ""}, {"localizacao": []},
        )
        for alteracoes in origens_invalidas:
            dados = dados_caso()
            dados["origem"].update(alteracoes)
            gravar_registros(self.caminho_casos, [dados])
            with self.subTest(alteracoes=alteracoes), self.assertRaises(ValueError):
                carregar_casos(self.caminho_casos)

    def test_conjunto_de_casos_deve_corresponder_exatamente_as_referencias(self):
        cenarios = (
            ([dados_caso("caso_1"), dados_caso("caso_2")], [dados_referencias("caso_1")]),
            ([dados_caso("caso_1")], [dados_referencias("caso_1"), dados_referencias("caso_2")]),
        )
        for casos, referencias in cenarios:
            self.preparar(casos, referencias)
            with self.subTest(casos=casos, referencias=referencias), self.assertRaises(ValueError):
                self.carregar_e_validar()

    def test_hash_alterado_ou_ids_fora_do_corpus_bloqueiam_avaliacao(self):
        alteracoes = (
            {"hash_corpus_sha256": "b" * 64},
            {"reference_context_ids": ["chunk_desconhecido"]},
        )
        for alteracao in alteracoes:
            referencias = dados_referencias()
            referencias.update(alteracao)
            self.preparar(referencias=[referencias])
            with self.subTest(alteracao=alteracao), self.assertRaises(ValueError):
                self.carregar_e_validar()

    def test_hash_invalido_e_ids_de_referencia_invalidos_falham(self):
        alteracoes = (
            {"hash_corpus_sha256": "a" * 63}, {"hash_corpus_sha256": "g" * 64},
            {"hash_corpus_sha256": None}, {"reference_context_ids": "chunk_a"},
            {"reference_context_ids": None},
            {"reference_context_ids": [""]}, {"reference_context_ids": [1]},
            {"reference_context_ids": [["chunk_a"]]},
        )
        for alteracao in alteracoes:
            referencias = dados_referencias()
            referencias.update(alteracao)
            self.preparar(referencias=[referencias])
            with self.subTest(alteracao=alteracao), self.assertRaises(ValueError):
                self.carregar_e_validar()

    def test_dataset_sem_casos_nao_produz_resultado_de_experimento(self):
        with self.assertRaises(ValueError):
            validar_dataset((), (), IDS_CORPUS_TESTE, HASH_CORPUS_TESTE)


class TestesExecucaoAvaliacaoRecuperacao(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.caminho_casos = self.raiz / "casos.jsonl"
        self.caminho_referencias = self.raiz / "referencias.jsonl"
        self.caminho_corpus = self.raiz / "chunks.jsonl"
        self.caminho_configuracao = self.raiz / "configuracao.json"
        self.caminho_saida = self.raiz / "resultados.jsonl"
        self.chunks = (criar_chunk("chunk_a"), criar_chunk("chunk_b"))
        gravar_chunks(self.caminho_corpus, self.chunks)
        self.hash_corpus = calcular_hash(self.caminho_corpus)
        self.modelo = criar_modelo_falso(limite_tokens=2048)
        self.indice = IndiceVetorial(
            self.chunks, np.array([[0.6, 0.8], [0.0, 1.0]], dtype=np.float32),
            {**metadados_modelo(self.modelo), "hash_corpus_sha256": self.hash_corpus},
        )
        diretorio_indice = self.raiz / "indice"
        diretorio_indice.mkdir()
        np.save(diretorio_indice / "embeddings.npy", self.indice.matriz, allow_pickle=False)
        (diretorio_indice / "metadados.json").write_text(
            json.dumps(self.indice.metadados), encoding="utf-8",
        )
        self.configuracao = {
            "modelo_embeddings": self.modelo.nome_modelo,
            "arquivo_chunks": str(self.caminho_corpus),
            "diretorio_indice": str(diretorio_indice),
            "diretorio_modelos": str(self.raiz / "modelos"),
            "revisao_modelo": self.modelo.revisao,
            "dispositivo": "cpu", "tamanho_lote": 2, "top_k": 5,
        }
        self.caminho_configuracao.write_text(json.dumps(self.configuracao), encoding="utf-8")
        self.preparar()

    def preparar(self, casos=None, referencias=None):
        casos = [dados_caso()] if casos is None else casos
        referencias = [dados_referencias(ids=["chunk_a"])] if referencias is None else referencias
        for referencia in referencias:
            referencia["hash_corpus_sha256"] = self.hash_corpus
        gravar_registros(self.caminho_casos, casos)
        gravar_registros(self.caminho_referencias, referencias)
        return carregar_casos(self.caminho_casos), carregar_referencias(self.caminho_referencias)

    def argumentos_cli(self, *modo):
        return [
            "avaliar_recuperacao", "--casos", str(self.caminho_casos),
            "--referencias", str(self.caminho_referencias),
            "--configuracao", str(self.caminho_configuracao), *modo,
        ]

    def test_avaliacao_usa_consulta_de_dominio_e_preserva_origem_dos_chunks(self):
        casos, referencias = self.preparar()
        consulta = construir_consulta(casos[0].solicitacao)
        registros = avaliar_casos(casos, referencias, self.modelo, self.indice)
        self.assertEqual(len(registros), 1)
        registro = registros[0]
        self.assertEqual(registro["case_id"], "caso_1")
        self.assertEqual(registro["etapa"], "recuperacao_contextualizada")
        self.assertEqual(registro["consulta_recuperacao"], consulta)
        self.assertEqual(registro["texto_efetivo_busca"], consulta)
        self.assertEqual(self.modelo.modelo.encode.call_args.args[0], [consulta])
        for requisito in casos[0].solicitacao.secao.requisitos_normativos:
            self.assertIn(obter_requisito(requisito).descricao_semantica, consulta)
        self.modelo.modelo.encode.assert_called_once()
        self.assertNotIn("chunk_a", consulta)
        self.assertEqual(registro["llm_calls"], 0)
        self.assertEqual(registro["versao_catalogo_requisitos"], VERSAO_CATALOGO)
        self.assertEqual(registro["retrieval_calls"], 1)
        self.assertEqual(registro["status"], "sucesso")
        self.assertEqual(registro["retrieved_context_ids"], ["chunk_a", "chunk_b"])
        self.assertEqual(registro["reference_context_ids"], ["chunk_a"])
        self.assertEqual(registro["metricas"]["context_precision"], 0.5)
        self.assertEqual(registro["metricas"]["context_recall"], 1)
        self.assertEqual(registro["solicitacao"]["secao"]["conteudo"], casos[0].solicitacao.secao.conteudo)
        self.assertEqual(set(registro["solicitacao"]["secao"]), {"titulo", "conteudo", "requisitos_normativos"})
        self.assertEqual(registro["origem"], asdict(casos[0].origem))
        for resultado, chunk in zip(registro["resultados"], self.chunks, strict=True):
            self.assertEqual({campo: resultado[campo] for campo in asdict(chunk)}, asdict(chunk))

    def test_mudar_ground_truth_nao_muda_consulta_nem_resultados_da_busca(self):
        casos, referencias = self.preparar()
        primeira = avaliar_casos(casos, referencias, self.modelo, self.indice)[0]
        casos, referencias = self.preparar(referencias=[dados_referencias(ids=["chunk_a", "chunk_b"])])
        segunda = avaliar_casos(casos, referencias, self.modelo, self.indice)[0]
        self.assertEqual(primeira["consulta_recuperacao"], segunda["consulta_recuperacao"])
        self.assertEqual(primeira["retrieved_context_ids"], segunda["retrieved_context_ids"])
        self.assertEqual(primeira["resultados"], segunda["resultados"])
        self.assertEqual(primeira["metricas"]["context_precision"], 0.5)
        self.assertEqual(segunda["metricas"]["context_precision"], 1)
        consultas_encoder = [chamada.args[0] for chamada in self.modelo.modelo.encode.call_args_list]
        self.assertEqual(consultas_encoder, [[primeira["consulta_recuperacao"]]] * 2)

    def test_origem_com_transcricao_pendente_e_preservada_sem_entrar_na_consulta(self):
        dados = dados_caso()
        dados["origem"].update(
            arquivo="ARQUIVO_EXCLUSIVO_DA_ORIGEM.pdf", tipo_extracao="EXTRACAO_EXCLUSIVA_DA_ORIGEM",
            necessita_conferencia_transcricao=True,
        )
        casos, referencias = self.preparar(casos=[dados])
        registro = avaliar_casos(casos, referencias, self.modelo, self.indice)[0]
        consulta = construir_consulta(casos[0].solicitacao)
        self.assertEqual(registro["origem"], dados["origem"])
        self.assertIs(registro["origem"]["necessita_conferencia_transcricao"], True)
        self.assertEqual(registro["consulta_recuperacao"], consulta)
        self.assertEqual(self.modelo.modelo.encode.call_args.args[0], [consulta])
        for valor in ("ARQUIVO_EXCLUSIVO_DA_ORIGEM.pdf", "EXTRACAO_EXCLUSIVA_DA_ORIGEM", "necessita_conferencia_transcricao"):
            self.assertNotIn(valor, consulta)

    def test_preflight_de_todos_casos_bloqueia_pesos_se_uma_consulta_exceder(self):
        segundo = dados_caso("caso_2")
        segundo["solicitacao"]["secao"]["conteudo"] = "conteúdo " * 500
        casos, referencias = self.preparar(
            casos=[dados_caso(), segundo],
            referencias=[dados_referencias("caso_1"), dados_referencias("caso_2")],
        )
        limite = len(construir_consulta(casos[0].solicitacao).split()) + 3
        self.modelo.limite_tokens = limite
        indice = IndiceVetorial(
            self.chunks, self.indice.matriz, {**self.indice.metadados, "limite_tokens": limite},
        )
        encoder = self.modelo.modelo
        self.modelo.modelo = None
        with patch.object(self.modelo, "carregar_modelo") as carregar:
            with self.assertRaisesRegex(ValueError, "excedem o limite"):
                avaliar_casos(casos, referencias, self.modelo, indice)
        carregar.assert_not_called()
        encoder.encode.assert_not_called()

    def test_falha_em_um_caso_e_registrada_sem_perder_os_demais(self):
        casos, referencias = self.preparar(
            casos=[dados_caso("caso_1"), dados_caso("caso_2")],
            referencias=[dados_referencias("caso_1"), dados_referencias("caso_2")],
        )
        self.modelo.modelo.encode.side_effect = [
            RuntimeError("Falha simulada no encoder"), np.array([[0.6, 0.8]], dtype=np.float32),
        ]
        registros = avaliar_casos(casos, referencias, self.modelo, self.indice)
        self.assertEqual([registro["case_id"] for registro in registros], ["caso_1", "caso_2"])
        self.assertEqual(registros[0]["status"], "erro")
        self.assertIsNone(registros[0]["metricas"])
        self.assertTrue(any("Falha simulada" in erro for erro in registros[0]["errors"]))
        self.assertEqual(registros[0]["retrieved_context_ids"], [])
        self.assertEqual(registros[1]["status"], "sucesso")
        self.assertEqual(registros[1]["retrieved_context_ids"], ["chunk_a", "chunk_b"])
        self.assertEqual(self.modelo.modelo.encode.call_count, 2)

    def test_caso_sem_referencias_e_preservado_sem_notas_de_qualidade(self):
        casos, referencias = self.preparar(referencias=[dados_referencias(ids=[])])
        registro = avaliar_casos(casos, referencias, self.modelo, self.indice)[0]
        self.assertEqual(registro["status"], "sem_referencias_anotadas")
        self.assertIsNone(registro["metricas"]["context_precision"])
        self.assertIsNone(registro["metricas"]["context_recall"])
        self.assertEqual(registro["retrieved_context_ids"], ["chunk_a", "chunk_b"])

    def test_cli_somente_validar_nao_carrega_indice_ou_modelo(self):
        saida = io.StringIO()
        corpus_original = self.caminho_corpus.read_bytes()
        with (
            patch("sys.argv", self.argumentos_cli("--somente-validar")),
            patch("iguia_ai.experimentos.avaliar_recuperacao.carregar_indice") as carregar_indice,
            patch("iguia_ai.experimentos.avaliar_recuperacao.EmbeddingsBge") as criar_modelo,
            redirect_stdout(saida),
        ):
            principal()
        registro = json.loads(saida.getvalue())
        self.assertEqual(registro["status"], "dataset_validado")
        self.assertEqual(registro["quantidade_casos"], 1)
        self.assertEqual(registro["quantidade_conferencia_transcricao_pendente"], 0)
        self.assertEqual(registro["casos_com_conferencia_transcricao_pendente"], [])
        self.assertEqual(registro["llm_calls"], 0)
        self.assertEqual(registro["hashes_entrada_sha256"]["corpus"], self.hash_corpus)
        carregar_indice.assert_not_called()
        criar_modelo.assert_not_called()
        self.assertFalse(self.caminho_saida.exists())
        self.assertEqual(self.caminho_corpus.read_bytes(), corpus_original)

    def test_cli_conta_apenas_flags_verdadeiros_como_transcricao_pendente(self):
        casos = []
        referencias = []
        for identificador, flag in (("caso_sem_pendencia", False), ("caso_desconhecido", None), ("caso_pendente", True), ("caso_sem_flag", None)):
            dados = dados_caso(identificador)
            if identificador != "caso_sem_flag":
                dados["origem"]["necessita_conferencia_transcricao"] = flag
            casos.append(dados)
            referencias.append(dados_referencias(identificador))
        self.preparar(casos=casos, referencias=referencias)
        saida = io.StringIO()
        with (
            patch("sys.argv", self.argumentos_cli("--somente-validar")),
            patch("iguia_ai.experimentos.avaliar_recuperacao.carregar_indice") as carregar_indice,
            patch("iguia_ai.experimentos.avaliar_recuperacao.EmbeddingsBge") as criar_modelo,
            redirect_stdout(saida),
        ):
            principal()
        registro = json.loads(saida.getvalue())
        self.assertEqual(registro["quantidade_casos"], 4)
        self.assertEqual(registro["quantidade_conferencia_transcricao_pendente"], 1)
        self.assertEqual(registro["casos_com_conferencia_transcricao_pendente"], ["caso_pendente"])
        carregar_indice.assert_not_called()
        criar_modelo.assert_not_called()
        self.assertFalse(self.caminho_saida.exists())

    def test_cli_salva_jsonl_com_metricas_proveniencia_e_fragmentos(self):
        saida = io.StringIO()
        corpus_original = self.caminho_corpus.read_bytes()
        with (
            patch("sys.argv", self.argumentos_cli("--saida", str(self.caminho_saida))),
            patch("iguia_ai.experimentos.avaliar_recuperacao.carregar_indice", return_value=self.indice),
            patch("iguia_ai.experimentos.avaliar_recuperacao.EmbeddingsBge", return_value=self.modelo),
            redirect_stdout(saida),
        ):
            principal()
        resumo = json.loads(saida.getvalue())
        self.assertEqual(resumo["quantidade_casos"], 1)
        self.assertEqual(resumo["sucessos"], 1)
        self.assertEqual(resumo["llm_calls"], 0)
        registros = [json.loads(linha) for linha in self.caminho_saida.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(registros), 1)
        registro = registros[0]
        self.assertEqual(registro["llm_calls"], 0)
        self.assertEqual(registro["metricas"]["context_precision"], 0.5)
        self.assertEqual(set(registro["solicitacao"]["secao"]), {"titulo", "conteudo", "requisitos_normativos"})
        self.assertEqual(registro["versao_catalogo_requisitos"], VERSAO_CATALOGO)
        self.assertEqual(registro["proveniencia"]["versao_registro"], 2)
        self.assertEqual(registro["proveniencia"]["versao_catalogo_requisitos"], VERSAO_CATALOGO)
        self.assertIn("catalogo_requisitos.py", registro["proveniencia"]["hashes_codigo_sha256"])
        hashes = registro["proveniencia"]["hashes_entrada_sha256"]
        self.assertEqual(hashes["corpus"], self.hash_corpus)
        self.assertEqual(hashes["casos"], calcular_hash(self.caminho_casos))
        self.assertEqual(hashes["referencias"], calcular_hash(self.caminho_referencias))
        esperado = json.loads(json.dumps(asdict(self.chunks[0])))
        resultado = registro["resultados"][0]
        self.assertEqual({campo: resultado[campo] for campo in esperado}, esperado)
        self.assertEqual(self.caminho_corpus.read_bytes(), corpus_original)

    def test_cli_dataset_invalido_falha_antes_do_indice_e_encoder(self):
        for ancestrais in (None, [], ["Sistema de Controle", "Organização do Controle"]):
            referencias = [dados_referencias(ids=["chunk_desconhecido"])] if ancestrais is None else None
            self.preparar(referencias=referencias)
            if ancestrais is not None:
                dados = dados_caso()
                dados["solicitacao"]["secao"]["secoes_ancestrais"] = ancestrais
                gravar_registros(self.caminho_casos, [dados])
            erros = io.StringIO()
            with (
                self.subTest(ancestrais=ancestrais),
                patch("sys.argv", self.argumentos_cli("--saida", str(self.caminho_saida))),
                patch("iguia_ai.experimentos.avaliar_recuperacao.carregar_indice") as carregar_indice,
                patch("iguia_ai.experimentos.avaliar_recuperacao.EmbeddingsBge") as criar_modelo,
                patch("iguia_ai.experimentos.avaliar_recuperacao.recuperar") as buscar,
                redirect_stderr(erros),
                self.assertRaises(SystemExit) as encerramento,
            ):
                principal()
            self.assertEqual(encerramento.exception.code, 2)
            if ancestrais is not None:
                self.assertIn("secoes_ancestrais", erros.getvalue())
            carregar_indice.assert_not_called()
            criar_modelo.assert_not_called()
            buscar.assert_not_called()
            self.assertFalse(self.caminho_saida.exists())

    def test_cli_nao_sobrescreve_resultados_existentes(self):
        self.caminho_saida.write_text("registro anterior\n", encoding="utf-8")
        with (
            patch("sys.argv", self.argumentos_cli("--saida", str(self.caminho_saida))),
            patch("iguia_ai.experimentos.avaliar_recuperacao.EmbeddingsBge") as criar_modelo,
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as encerramento,
        ):
            principal()
        self.assertEqual(encerramento.exception.code, 2)
        criar_modelo.assert_not_called()
        self.assertEqual(self.caminho_saida.read_text(encoding="utf-8"), "registro anterior\n")

    def test_cli_insumo_alterado_durante_busca_impede_persistencia(self):
        def gerar_e_alterar(textos, **opcoes):
            self.caminho_casos.write_text("alterado durante a execução\n", encoding="utf-8")
            return np.array([[0.6, 0.8]], dtype=np.float32)

        self.modelo.modelo.encode.side_effect = gerar_e_alterar
        with (
            patch("sys.argv", self.argumentos_cli("--saida", str(self.caminho_saida))),
            patch("iguia_ai.experimentos.avaliar_recuperacao.carregar_indice", return_value=self.indice),
            patch("iguia_ai.experimentos.avaliar_recuperacao.EmbeddingsBge", return_value=self.modelo),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as encerramento,
        ):
            principal()
        self.assertEqual(encerramento.exception.code, 2)
        self.assertFalse(self.caminho_saida.exists())


if __name__ == "__main__":
    unittest.main()
