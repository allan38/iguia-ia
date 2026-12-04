import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from iguia_ai.embeddings.bge import MODELO_BGE, REVISAO_BGE, EmbeddingsBge
from iguia_ai.experimentos.preparar_indice import preparar_indice
from iguia_ai.ingestao.modelos import Chunk, FragmentoPagina, TipoBloco
from iguia_ai.recuperacao.indice import (
    IndiceVetorial,
    calcular_hash,
    carregar_chunks,
    carregar_indice,
    normalizar_vetores,
    salvar_indice,
)
from iguia_ai.recuperacao.recuperador import buscar_por_vetor, recuperar


def criar_chunk(identificador):
    return Chunk(
        id_chunk=identificador,
        fonte="Portaria de teste",
        caminho_estrutural=f"Art.16 > {identificador}",
        tipo_bloco=TipoBloco.INCISO,
        pagina_inicio=3,
        pagina_fim=4,
        conteudo="Primeiro trecho.\nContinuação da regra.",
        texto_recuperacao="Art.16: orientação.\nPrimeiro trecho.\nContinuação da regra.",
        fragmentos=(
            FragmentoPagina(3, "Primeiro trecho."),
            FragmentoPagina(4, "Continuação da regra."),
        ),
        fragmentos_contexto=(FragmentoPagina(2, "Art.16: orientação."),),
    )


def gravar_chunks(caminho, chunks):
    caminho.write_text(
        "".join(json.dumps(asdict(chunk), ensure_ascii=False) + "\n" for chunk in chunks),
        encoding="utf-8",
    )


class TokenizerFalso:
    def __init__(self):
        self.chamadas = []

    def __call__(self, textos, **opcoes):
        self.chamadas.append((list(textos), opcoes))
        # Dois tokens especiais, além dos tokens simplificados de cada palavra.
        return {"input_ids": [list(range(len(texto.split()) + 2)) for texto in textos]}


def criar_modelo_falso(limite_tokens=30):
    modelo = EmbeddingsBge.__new__(EmbeddingsBge)
    modelo.nome_modelo = MODELO_BGE
    modelo.revisao = REVISAO_BGE
    modelo.limite_tokens = limite_tokens
    modelo.tamanho_lote = 2
    modelo.dispositivo = "cpu"
    modelo.modelo = Mock()
    modelo.modelo.tokenizer = TokenizerFalso()
    modelo.tokenizer = modelo.modelo.tokenizer
    modelo.modelo.max_seq_length = limite_tokens
    modelo.modelo.encode.side_effect = lambda textos, **opcoes: np.tile(
        np.array([0.6, 0.8], dtype=np.float32), (len(textos), 1),
    )
    return modelo


def metadados_modelo(modelo):
    return {
        "modelo_embeddings": modelo.nome_modelo,
        "revisao_modelo": modelo.revisao,
        "limite_tokens": modelo.limite_tokens,
    }


class TestesIndiceVetorial(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.caminho_chunks = self.raiz / "chunks.jsonl"
        self.diretorio_indice = self.raiz / "indice"
        self.chunks = (criar_chunk("Art.16.I"), criar_chunk("Art.16.II"))
        self.matriz = np.array([[3.0, 4.0], [0.0, 2.0]])
        gravar_chunks(self.caminho_chunks, self.chunks)

    def salvar(self):
        return salvar_indice(
            self.diretorio_indice, self.chunks, self.matriz,
            {"hash_corpus_sha256": calcular_hash(self.caminho_chunks)},
        )

    def alterar_metadados(self, **alteracoes):
        caminho = self.diretorio_indice / "metadados.json"
        metadados = json.loads(caminho.read_text(encoding="utf-8"))
        metadados.update(alteracoes)
        caminho.write_text(json.dumps(metadados), encoding="utf-8")

    def test_salvar_carregar_preserva_chunks_fragmentos_contexto_e_ordem(self):
        salvo = self.salvar()
        carregado = carregar_indice(self.diretorio_indice, self.caminho_chunks)
        self.assertEqual(carregado.chunks, self.chunks)
        self.assertEqual(carregado.metadados, salvo.metadados)
        np.testing.assert_allclose(carregado.matriz, [[0.6, 0.8], [0.0, 1.0]])
        self.assertEqual(carregado.matriz.dtype, np.float32)
        self.assertEqual(
            carregado.metadados["ids_chunks"], [chunk.id_chunk for chunk in self.chunks],
        )

    def test_normalizacao_nao_modifica_matriz_original(self):
        original = self.matriz.copy()
        normalizada = normalizar_vetores(self.matriz)
        np.testing.assert_array_equal(self.matriz, original)
        np.testing.assert_allclose(np.linalg.norm(normalizada, axis=1), [1.0, 1.0])

    def test_matrizes_invalidas_falham(self):
        invalidas = (
            np.array([]), np.empty((0, 2)), np.empty((2, 0)),
            np.array([1.0, 2.0]), np.array([[0.0, 0.0]]),
            np.array([[np.nan, 1.0]]), np.array([[np.inf, 1.0]]),
        )
        for matriz in invalidas:
            with self.subTest(matriz=matriz), self.assertRaises(ValueError):
                normalizar_vetores(matriz)

    def test_quantidade_de_vetores_inconsistente_nao_cria_indice(self):
        with self.assertRaisesRegex(ValueError, "quantidade de embeddings"):
            salvar_indice(self.diretorio_indice, self.chunks, self.matriz[:1], {})
        self.assertFalse(self.diretorio_indice.exists())

    def test_corpus_alterado_mesmo_com_ids_estaveis_falha(self):
        self.salvar()
        alterados = (replace(self.chunks[0], conteudo="Texto alterado."), self.chunks[1])
        gravar_chunks(self.caminho_chunks, alterados)
        with self.assertRaisesRegex(ValueError, "corpus mudou"):
            carregar_indice(self.diretorio_indice, self.caminho_chunks)

    def test_matriz_alterada_falha_por_hash(self):
        self.salvar()
        np.save(self.diretorio_indice / "embeddings.npy", [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "matriz de embeddings foi alterada"):
            carregar_indice(self.diretorio_indice, self.caminho_chunks)

    def test_ordem_de_ids_inconsistente_falha(self):
        self.salvar()
        self.alterar_metadados(ids_chunks=[chunk.id_chunk for chunk in reversed(self.chunks)])
        with self.assertRaisesRegex(ValueError, "ordem dos IDs"):
            carregar_indice(self.diretorio_indice, self.caminho_chunks)

    def test_dimensao_e_quantidade_inconsistentes_falham(self):
        for alteracoes in ({"dimensao": 3}, {"quantidade_chunks": 3}):
            with self.subTest(alteracoes=alteracoes):
                self.salvar()
                self.alterar_metadados(**alteracoes)
                with self.assertRaises(ValueError):
                    carregar_indice(self.diretorio_indice, self.caminho_chunks)

    def test_chunks_vazios_duplicados_ou_sem_texto_falham(self):
        invalidos = (
            (), (self.chunks[0], self.chunks[0]),
            (replace(self.chunks[0], id_chunk=" "),),
            (replace(self.chunks[0], texto_recuperacao=" "),),
        )
        for chunks in invalidos:
            with self.subTest(chunks=chunks):
                gravar_chunks(self.caminho_chunks, chunks)
                with self.assertRaises(ValueError):
                    carregar_chunks(self.caminho_chunks)

    def test_json_invalido_informa_linha(self):
        self.caminho_chunks.write_text("\n{\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "linha 2"):
            carregar_chunks(self.caminho_chunks)


class TestesRecuperacaoCosseno(unittest.TestCase):
    def setUp(self):
        self.chunks = tuple(criar_chunk(f"chunk_{numero}") for numero in range(4))
        self.indice = IndiceVetorial(
            self.chunks,
            normalizar_vetores(np.array([[3, 4], [0, 5], [6, 8], [-3, -4]])),
            {},
        )

    def test_cosseno_normaliza_consulta_e_preserva_ordem_em_empates(self):
        resultados = buscar_por_vetor(self.indice, np.array([30, 40]))
        self.assertEqual(
            [item.chunk.id_chunk for item in resultados],
            ["chunk_0", "chunk_2", "chunk_1", "chunk_3"],
        )
        np.testing.assert_allclose(
            [item.similaridade for item in resultados], [1.0, 1.0, 0.8, -1.0], atol=1e-6,
        )

    def test_top_k_limita_resultados_sem_exigir_mais_chunks(self):
        resultados = buscar_por_vetor(self.indice, np.array([0, 100]), top_k=2)
        self.assertEqual([item.chunk.id_chunk for item in resultados], ["chunk_1", "chunk_0"])
        self.assertEqual(len(buscar_por_vetor(self.indice, np.array([0, 1]), top_k=20)), 4)

    def test_top_k_invalido_falha(self):
        for top_k in (0, -1, True, 2.5, "5"):
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                buscar_por_vetor(self.indice, np.array([1, 0]), top_k)

    def test_consulta_nula_nao_finita_ou_com_dimensao_invalida_falha(self):
        for vetor in ([0, 0], [np.nan, 1], [np.inf, 1], [1], [[1, 0]]):
            with self.subTest(vetor=vetor), self.assertRaises(ValueError):
                buscar_por_vetor(self.indice, np.array(vetor))

    def test_consulta_usa_mesmo_modelo_revisao_e_limite_do_indice(self):
        modelo = criar_modelo_falso()
        for campo, valor in (
            ("modelo_embeddings", "outro-modelo"),
            ("revisao_modelo", "outra-revisao"),
            ("limite_tokens", 1),
        ):
            with self.subTest(campo=campo):
                metadados = {**metadados_modelo(modelo), campo: valor}
                indice = replace(self.indice, metadados=metadados)
                with self.assertRaisesRegex(ValueError, "modelo da consulta difere"):
                    recuperar("Uma consulta", modelo, indice)
        modelo.modelo.encode.assert_not_called()


class TestesEmbeddingsBge(unittest.TestCase):
    def test_construtor_carrega_tokenizer_sem_carregar_pesos(self):
        with tempfile.TemporaryDirectory() as temporario:
            caminho = Path(temporario) / "sentence_bert_config.json"
            caminho.write_text(json.dumps({"max_seq_length": 5}), encoding="utf-8")
            tokenizer = TokenizerFalso()
            carregar_tokenizer = Mock(return_value=tokenizer)
            baixar_configuracao = Mock(return_value=str(caminho))
            construtor = Mock()
            with patch.dict("sys.modules", {
                "transformers": SimpleNamespace(
                    AutoTokenizer=SimpleNamespace(from_pretrained=carregar_tokenizer),
                ),
                "huggingface_hub": SimpleNamespace(hf_hub_download=baixar_configuracao),
                "sentence_transformers": SimpleNamespace(SentenceTransformer=construtor),
            }):
                modelo = EmbeddingsBge(somente_local=True)
                self.assertEqual(modelo.validar_textos(["um dois três"]), [5])
            self.assertIs(modelo.tokenizer, tokenizer)
            self.assertIsNone(modelo.modelo)
            self.assertEqual(modelo.limite_tokens, 5)
            carregar_tokenizer.assert_called_once_with(
                MODELO_BGE, trust_remote_code=False, revision=REVISAO_BGE,
                cache_dir=None, local_files_only=True,
            )
            construtor.assert_not_called()

    def test_encoder_e_carregado_uma_vez_somente_ao_gerar(self):
        modelo = criar_modelo_falso(limite_tokens=5)
        encoder = modelo.modelo
        modelo.modelo = None
        modelo.opcoes_modelo = {"local_files_only": True}
        construtor = Mock(return_value=encoder)
        with patch.dict("sys.modules", {
            "sentence_transformers": SimpleNamespace(SentenceTransformer=construtor),
        }):
            modelo.validar_textos(["um dois"])
            construtor.assert_not_called()
            modelo.gerar(["um dois"])
            modelo.gerar(["um"])
        construtor.assert_called_once_with(MODELO_BGE, local_files_only=True)
        self.assertEqual(encoder.encode.call_count, 2)

    def test_excesso_impede_carregamento_do_encoder(self):
        modelo = criar_modelo_falso(limite_tokens=5)
        modelo.modelo = None
        modelo.opcoes_modelo = {}
        construtor = Mock()
        with patch.dict("sys.modules", {
            "sentence_transformers": SimpleNamespace(SentenceTransformer=construtor),
        }):
            with self.assertRaisesRegex(ValueError, "excedem o limite"):
                modelo.gerar(["um dois três quatro"])
        construtor.assert_not_called()
        self.assertIsNone(modelo.modelo)

    def test_limite_do_encoder_divergente_bloqueia_encode(self):
        modelo = criar_modelo_falso(limite_tokens=5)
        encoder = modelo.modelo
        encoder.max_seq_length = 4
        modelo.modelo = None
        modelo.opcoes_modelo = {}
        construtor = Mock(return_value=encoder)
        with patch.dict("sys.modules", {
            "sentence_transformers": SimpleNamespace(SentenceTransformer=construtor),
        }):
            with self.assertRaisesRegex(ValueError, "limite efetivo do encoder difere"):
                modelo.gerar(["um dois três"])
        encoder.encode.assert_not_called()

    def test_contagem_inclui_especiais_e_desativa_truncamento(self):
        modelo = criar_modelo_falso(limite_tokens=5)
        self.assertEqual(modelo.validar_textos(["um dois três", "um"]), [5, 3])
        textos, opcoes = modelo.modelo.tokenizer.chamadas[0]
        self.assertEqual(textos, ["um dois três", "um"])
        self.assertEqual(
            opcoes, {"add_special_tokens": True, "truncation": False, "padding": False},
        )
        modelo.modelo.encode.assert_not_called()

    def test_geracao_preserva_textos_e_solicita_dense_numpy_normalizado(self):
        modelo = criar_modelo_falso(limite_tokens=5)
        textos = ["um dois três", "um"]
        matriz = modelo.gerar(textos)
        self.assertEqual(matriz.shape, (2, 2))
        modelo.modelo.encode.assert_called_once_with(
            textos, batch_size=2, normalize_embeddings=True, convert_to_numpy=True,
            precision="float32", prompt="", show_progress_bar=False,
        )
        self.assertEqual(textos, ["um dois três", "um"])

    def test_indexacao_excedente_bloqueia_encode_de_todo_lote(self):
        modelo = criar_modelo_falso(limite_tokens=5)
        with self.assertRaisesRegex(ValueError, "posição 1: 6 tokens"):
            modelo.gerar(["um", "um dois três quatro"])
        modelo.modelo.encode.assert_not_called()

    def test_consulta_excedente_bloqueia_encode_e_recuperacao(self):
        modelo = criar_modelo_falso(limite_tokens=5)
        indice = IndiceVetorial(
            (criar_chunk("chunk_0"),), np.array([[0.6, 0.8]], dtype=np.float32),
            metadados_modelo(modelo),
        )
        with self.assertRaisesRegex(ValueError, "Nenhum texto foi truncado"):
            recuperar("um dois três quatro", modelo, indice)
        modelo.modelo.encode.assert_not_called()

    def test_textos_vazios_ou_invalidos_falham_antes_do_tokenizer(self):
        modelo = criar_modelo_falso()
        for textos in ([], [""], [" "], [None], ["válido", 1]):
            with self.subTest(textos=textos), self.assertRaises(ValueError):
                modelo.gerar(textos)
        self.assertEqual(modelo.modelo.tokenizer.chamadas, [])
        modelo.modelo.encode.assert_not_called()


class TestesPreparacaoIndice(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.caminho_chunks = self.raiz / "chunks.jsonl"
        self.chunks = (criar_chunk("Art.16.I"), criar_chunk("Art.16.II"))
        gravar_chunks(self.caminho_chunks, self.chunks)
        self.modelo = criar_modelo_falso()
        self.configuracao = {
            "arquivo_chunks": self.caminho_chunks,
            "diretorio_indice": self.raiz / "indice",
            "diretorio_modelos": self.raiz / "modelos",
            "modelo_embeddings": MODELO_BGE,
            "revisao_modelo": REVISAO_BGE,
            "dispositivo": "cpu",
            "tamanho_lote": 2,
            "top_k": 5,
        }

    def executar(self, validar_tokens=False):
        with (
            patch("iguia_ai.experimentos.preparar_indice.EmbeddingsBge", return_value=self.modelo),
            patch("iguia_ai.experimentos.preparar_indice.version", return_value="teste"),
            redirect_stdout(io.StringIO()),
        ):
            preparar_indice(self.configuracao, somente_local=True, validar_tokens=validar_tokens)

    def test_validacao_de_tokens_nao_gera_embeddings_nem_cria_indice(self):
        hash_original = calcular_hash(self.caminho_chunks)
        encoder = self.modelo.modelo
        self.modelo.modelo = None
        self.executar(validar_tokens=True)
        encoder.encode.assert_not_called()
        self.assertIsNone(self.modelo.modelo)
        self.assertFalse(self.configuracao["diretorio_indice"].exists())
        self.assertEqual(calcular_hash(self.caminho_chunks), hash_original)

    def test_preparacao_preserva_corpus_e_registra_tokens_por_chunk(self):
        hash_original = calcular_hash(self.caminho_chunks)
        self.executar()
        indice = carregar_indice(self.configuracao["diretorio_indice"], self.caminho_chunks)
        self.assertEqual(calcular_hash(self.caminho_chunks), hash_original)
        self.assertEqual(indice.chunks, self.chunks)
        esperado = {
            chunk.id_chunk: len(chunk.texto_recuperacao.split()) + 2 for chunk in self.chunks
        }
        self.assertEqual(indice.metadados["tokens_por_chunk"], esperado)
        self.assertEqual(indice.metadados["total_tokens_corpus"], sum(esperado.values()))
        self.assertEqual(indice.metadados["hash_corpus_sha256"], hash_original)

    def test_indice_existente_e_reutilizado_sem_carregar_modelo(self):
        self.executar()
        with (
            patch("iguia_ai.experimentos.preparar_indice.EmbeddingsBge") as construtor,
            redirect_stdout(io.StringIO()),
        ):
            preparar_indice(self.configuracao, somente_local=True)
        construtor.assert_not_called()

    def test_alteracao_do_corpus_durante_encode_impede_persistencia(self):
        def gerar_e_alterar(textos, **opcoes):
            self.caminho_chunks.write_text("\n", encoding="utf-8")
            return np.ones((len(textos), 2), dtype=np.float32)

        self.modelo.modelo.encode.side_effect = gerar_e_alterar
        with self.assertRaisesRegex(ValueError, "corpus mudou durante"):
            self.executar()
        self.assertFalse(self.configuracao["diretorio_indice"].exists())

    def test_corpus_excedente_nao_cria_indice_nem_chama_encode(self):
        self.modelo.limite_tokens = 3
        with self.assertRaisesRegex(ValueError, "excedem o limite"):
            self.executar()
        self.modelo.modelo.encode.assert_not_called()
        self.assertFalse(self.configuracao["diretorio_indice"].exists())


if __name__ == "__main__":
    unittest.main()
