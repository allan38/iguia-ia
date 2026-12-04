import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from iguia_ai.embeddings.bge import MODELO_BGE, REVISAO_BGE
from iguia_ai.experimentos.curadoria_corpus import preparar_versao, principal, validar_versao_curada
from iguia_ai.experimentos.preparar_indice import carregar_configuracao
from iguia_ai.recuperacao.indice import calcular_hash, carregar_indice, salvar_indice
from iguia_ai.recuperacao.pgvector import calcular_identificador_indice
from testes.test_recuperacao import criar_chunk


def gravar_json(caminho, dados):
    caminho.write_text(json.dumps(dados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def gravar_jsonl(caminho, registros):
    caminho.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in registros), encoding="utf-8",
    )


def hash_chunk(chunk):
    texto = json.dumps(asdict(chunk), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


class TestesCuradoriaCorpus(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.corpus = self.raiz / "chunks_originais.jsonl"
        self.chunks = tuple(criar_chunk(f"Regra::{i}") for i in range(8))
        # A versão curada deve preservar a serialização original, inclusive CRLF e espaços.
        self.corpus.write_bytes(b"".join(
            (json.dumps(asdict(chunk), ensure_ascii=False) + "  \r\n").encode("utf-8")
            for chunk in self.chunks
        ))
        self.indice = salvar_indice(
            self.raiz / "indice_original", self.chunks,
            np.array([[i + 1, 10 - i] for i in range(8)], dtype=np.float32),
            {
                "arquivo_chunks": str(self.corpus), "hash_corpus_sha256": calcular_hash(self.corpus),
                "modelo_embeddings": MODELO_BGE, "revisao_modelo": REVISAO_BGE,
                "limite_tokens": 8192, "criado_em": "2026-10-01T00:00:00+00:00",
                "tokens_por_chunk": {chunk.id_chunk: i + 10 for i, chunk in enumerate(self.chunks)},
                "total_tokens_corpus": 108, "maior_chunk_tokens": 17,
            },
        )
        self.caminho_configuracao = self.raiz / "configuracao_original.json"
        self.configuracao = {
            "arquivo_chunks": str(self.corpus), "diretorio_indice": str(self.raiz / "indice_original"),
            "diretorio_modelos": str(self.raiz / "modelos"), "modelo_embeddings": MODELO_BGE,
            "revisao_modelo": REVISAO_BGE, "dispositivo": "cpu", "tamanho_lote": 2, "top_k": 5,
        }
        gravar_json(self.caminho_configuracao, self.configuracao)
        self.configuracao = carregar_configuracao(self.caminho_configuracao)
        self.referencias = []
        for sufixo in ("", "_selecionados"):
            arquivo_referencias = self.raiz / f"referencias{sufixo}.jsonl"
            arquivo_casos = self.raiz / f"casos{sufixo}.jsonl"
            caso = {
                "case_id": "caso_teste",
                "solicitacao": {
                    "caderno": {"titulo": "Caderno de teste", "especie_ig": "IP", "produto_servico": "Vinhos"},
                    "secao": {"titulo": "Área", "conteudo": "Território original.", "requisitos_normativos": ["DELIMITACAO_AREA"]},
                },
                "origem": {"documento": "Caderno", "referencia": "fonte", "localizacao": "p. 1", "caderno_aprovado": True},
            }
            gravar_jsonl(arquivo_casos, [caso])
            gravar_jsonl(arquivo_referencias, [{
                "case_id": "caso_teste", "reference_context_ids": [self.chunks[0].id_chunk, self.chunks[4].id_chunk],
                "justificativa": "Referências anotadas.", "hash_corpus_sha256": calcular_hash(self.corpus),
            }])
            self.referencias.append(arquivo_referencias)
        self.registros = []
        for i, chunk in enumerate(self.chunks):
            self.registros.append({
                "id_chunk": chunk.id_chunk, "hash_chunk_sha256": hash_chunk(chunk),
                "hash_corpus_origem_sha256": calcular_hash(self.corpus), "versao_manifesto": "2",
                "categoria_curadoria": "APOIO_DIRETO" if i < 5 else "APOIO_INDIRETO" if i < 7 else "RUIDO_ESTRUTURAL",
                "estado": "ATIVO" if i < 5 else "RESERVADO" if i < 7 else "INATIVO",
                "justificativa": "Revisão documental de teste.", "papel_documental": "Regra de conteúdo",
                "requisitos_normativos": ["DELIMITACAO_AREA"] if i < 7 else [],
                "especies_aplicaveis": ["IP", "DO"] if i < 7 else [],
                "protegido_por_referencia": i in (0, 4), "ambiguidade": None,
                "precisa_validacao_humana": True, "classificacao_anterior": "Apoio direto", "estado_anterior": "ATIVO",
            })
        self.manifesto = self.raiz / "manifesto_revisado.jsonl"
        gravar_jsonl(self.manifesto, self.registros)
        self.saida = self.raiz / "versao_curada"

    def preparar(self, perfil="estrito"):
        return preparar_versao(
            self.configuracao, self.caminho_configuracao, self.manifesto, self.saida,
            perfil=perfil, referencias_paths=self.referencias,
        )

    def configuracao_curada(self):
        # Leitura direta: o loader público também pode chamar o validador.
        return json.loads((self.saida / "configuracao_recuperacao.json").read_text(encoding="utf-8"))

    def carregar_registro(self):
        return json.loads((self.saida / "registro_versao.json").read_text(encoding="utf-8"))

    def atualizar_hashes_artefatos(self):
        registro = self.carregar_registro()
        for item in registro["artefatos"].values():
            item["sha256"] = calcular_hash(Path(item["caminho"]))
        metadados = json.loads((self.saida / "indice/metadados.json").read_text(encoding="utf-8"))
        registro["identificador_indice"] = calcular_identificador_indice(metadados)
        gravar_json(self.saida / "registro_versao.json", registro)

    def test_estrito_preserva_vetores_bytes_chunks_hierarquia_paginas_e_origem(self):
        insumos = [self.corpus, self.caminho_configuracao, self.manifesto, *self.referencias,
                   self.raiz / "indice_original/embeddings.npy", self.raiz / "indice_original/metadados.json"]
        hashes = {str(caminho): calcular_hash(caminho) for caminho in insumos}
        with patch("iguia_ai.embeddings.bge.EmbeddingsBge.__init__", side_effect=AssertionError("BGE indevido")), \
             patch("iguia_ai.configuracao.postgres.conectar_postgres", side_effect=AssertionError("Banco indevido")):
            resultado = self.preparar()
        self.assertEqual(resultado["quantidade_chunks_selecionados"], 5)
        self.assertEqual(resultado["llm_calls"], 0)
        self.assertEqual(resultado["ids_inativos"], [self.chunks[7].id_chunk])
        indice = carregar_indice(self.saida / "indice", self.saida / "chunks.jsonl")
        self.assertEqual(indice.chunks, self.chunks[:5])
        self.assertEqual(indice.matriz.tobytes(), self.indice.matriz[:5].tobytes())
        self.assertEqual((self.saida / "chunks.jsonl").read_bytes(), b"".join(self.corpus.read_bytes().splitlines(keepends=True)[:5]))
        self.assertEqual(indice.metadados["indices_linhas_origem"], [0, 1, 2, 3, 4])
        self.assertEqual(indice.metadados["total_tokens_corpus"], 60)
        self.assertNotEqual(resultado["identificador_indice"], resultado["identificador_indice_origem"])
        self.assertEqual(hashes, {str(caminho): calcular_hash(caminho) for caminho in insumos})
        self.assertEqual(validar_versao_curada(self.configuracao_curada())["status"], "versao_curada_validada")
        self.assertEqual(
            carregar_configuracao(self.saida / "configuracao_recuperacao.json")["arquivo_chunks"],
            self.saida / "chunks.jsonl",
        )

    def test_ampliado_inclui_reservados_sem_ativar_inativos(self):
        resultado = self.preparar("ampliado")
        self.assertEqual(resultado["quantidade_chunks_selecionados"], 7)
        self.assertEqual(resultado["ids_selecionados"], [chunk.id_chunk for chunk in self.chunks[:7]])
        self.assertEqual(np.load(self.saida / "indice/embeddings.npy").tobytes(), self.indice.matriz[:7].tobytes())

    def test_recusa_saida_existente_mesmo_vazia_sem_sobrescrever(self):
        self.saida.mkdir()
        with self.assertRaisesRegex(ValueError, "já existe"):
            self.preparar()
        self.assertEqual(list(self.saida.iterdir()), [])

    def test_recusa_novo_diretorio_dentro_do_indice_original(self):
        self.saida = self.raiz / "indice_original" / "subindice"
        with self.assertRaisesRegex(ValueError, "independente"):
            self.preparar()
        self.assertFalse(self.saida.exists())

    def test_recusa_manifesto_incompleto_duplicado_ou_fora_de_ordem(self):
        variantes = [self.registros[:-1], [self.registros[0], *self.registros[:-1]], list(reversed(self.registros))]
        for registros in variantes:
            with self.subTest(ids=[item["id_chunk"] for item in registros]):
                gravar_jsonl(self.manifesto, registros)
                with self.assertRaises(ValueError):
                    self.preparar()
                self.assertFalse(self.saida.exists())

    def test_recusa_hash_de_chunk_pagina_ou_contexto_alterado(self):
        self.registros[0]["hash_chunk_sha256"] = "0" * 64
        gravar_jsonl(self.manifesto, self.registros)
        with self.assertRaisesRegex(ValueError, "rastreabilidade"):
            self.preparar()
        self.assertFalse(self.saida.exists())

    def test_recusa_referencia_desativada_ou_protecao_declarada_incorretamente(self):
        for campo, valor in (("estado", "RESERVADO"), ("protegido_por_referencia", False)):
            with self.subTest(campo=campo):
                registros = deepcopy(self.registros)
                registros[0][campo] = valor
                gravar_jsonl(self.manifesto, registros)
                with self.assertRaisesRegex(ValueError, "protegida|Proteção"):
                    self.preparar()
                self.assertFalse(self.saida.exists())

    def test_referencia_de_apoio_indireto_pode_ser_protegida_e_ativa(self):
        self.registros[0]["categoria_curadoria"] = "APOIO_INDIRETO"
        gravar_jsonl(self.manifesto, self.registros)
        self.assertEqual(self.preparar()["quantidade_chunks_selecionados"], 5)

    def test_recusa_categoria_estado_enum_e_tipo_invalidos(self):
        variantes = [
            ("categoria_curadoria", "DESCONHECIDA"), ("estado", "DESCONHECIDO"),
            ("requisitos_normativos", ["OUTRO"]), ("especies_aplicaveis", ["IP", "IP"]),
            ("protegido_por_referencia", 1), ("precisa_validacao_humana", False),
            ("ambiguidade", ""), ("estado", "INATIVO"),
        ]
        for campo, valor in variantes:
            with self.subTest(campo=campo, valor=valor):
                registros = deepcopy(self.registros)
                registros[1][campo] = valor
                gravar_jsonl(self.manifesto, registros)
                with self.assertRaises(ValueError):
                    self.preparar()
                self.assertFalse(self.saida.exists())

    def test_recusa_menos_de_cinco_chunks_sem_escrever(self):
        for i in (1, 2, 3):
            self.registros[i]["estado"] = "RESERVADO"
            self.registros[i]["categoria_curadoria"] = "APOIO_INDIRETO"
        gravar_jsonl(self.manifesto, self.registros)
        with self.assertRaisesRegex(ValueError, "pelo menos cinco"):
            self.preparar()
        self.assertFalse(self.saida.exists())

    def test_recusa_gabarito_com_hash_original_ou_id_incorreto(self):
        caminho = self.referencias[1]
        referencia = json.loads(caminho.read_text(encoding="utf-8"))
        for campo, valor in (("hash_corpus_sha256", "0" * 64), ("reference_context_ids", ["inexistente"])):
            with self.subTest(campo=campo):
                variante = {**referencia, campo: valor}
                gravar_jsonl(caminho, [variante])
                with self.assertRaises(ValueError):
                    self.preparar()
                self.assertFalse(self.saida.exists())

    def test_validador_recusa_mutacao_posterior_de_qualquer_insumo(self):
        self.preparar()
        caminhos = [self.manifesto, self.referencias[0], self.corpus, self.raiz / "casos_selecionados.jsonl", self.caminho_configuracao]
        for caminho in caminhos:
            with self.subTest(caminho=caminho.name):
                original = caminho.read_bytes()
                caminho.write_bytes(original + b"\n")
                try:
                    with self.assertRaises(ValueError):
                        validar_versao_curada(self.configuracao_curada())
                finally:
                    caminho.write_bytes(original)

    def test_validador_detecta_vetor_renormalizado_mesmo_com_hashes_recalculados(self):
        self.preparar()
        caminho = self.saida / "indice/embeddings.npy"
        matriz = np.load(caminho, allow_pickle=False)
        matriz[0, 0] = np.nextafter(matriz[0, 0], np.float32(1))
        np.save(caminho, matriz, allow_pickle=False)
        caminho_metadados = self.saida / "indice/metadados.json"
        metadados = json.loads(caminho_metadados.read_text(encoding="utf-8"))
        metadados["hash_matriz_sha256"] = calcular_hash(caminho)
        gravar_json(caminho_metadados, metadados)
        self.atualizar_hashes_artefatos()
        with self.assertRaisesRegex(ValueError, "exatamente às linhas originais"):
            validar_versao_curada(self.configuracao_curada())

    def test_validador_detecta_fragmento_alterado_mesmo_com_hashes_recalculados(self):
        self.preparar()
        caminho = self.saida / "chunks.jsonl"
        registros = [json.loads(linha) for linha in caminho.read_text(encoding="utf-8").splitlines()]
        registros[0]["fragmentos_contexto"][0]["texto"] = "Contexto adulterado"
        gravar_jsonl(caminho, registros)
        caminho_metadados = self.saida / "indice/metadados.json"
        metadados = json.loads(caminho_metadados.read_text(encoding="utf-8"))
        metadados["hash_corpus_sha256"] = calcular_hash(caminho)
        gravar_json(caminho_metadados, metadados)
        self.atualizar_hashes_artefatos()
        with self.assertRaisesRegex(ValueError, "linhas originais"):
            validar_versao_curada(self.configuracao_curada())

    def test_validador_recusa_configuracao_com_outro_top_k_ou_outra_versao(self):
        self.preparar()
        for campo, valor in (("top_k", 10), ("modelo_embeddings", "outro")):
            with self.subTest(campo=campo):
                configuracao = self.configuracao_curada()
                configuracao[campo] = valor
                with self.assertRaises(ValueError):
                    validar_versao_curada(configuracao)
        configuracao = self.configuracao_curada()
        configuracao["curadoria"]["perfil"] = "ampliado"
        with self.assertRaisesRegex(ValueError, "versão do corpus"):
            validar_versao_curada(configuracao)

    def test_cli_somente_validar_nao_cria_artefatos(self):
        saida = io.StringIO()
        with patch("sys.argv", ["curadoria_corpus", "--configuracao", str(self.caminho_configuracao), "--manifesto", str(self.manifesto), "--somente-validar"]), \
             patch("iguia_ai.experimentos.curadoria_corpus._referencias_padrao", return_value=self.referencias), \
             redirect_stdout(saida):
            principal()
        self.assertEqual(json.loads(saida.getvalue())["status"], "fontes_validadas")
        self.assertFalse(self.saida.exists())

    def test_nao_le_arquivo_env_nem_mesmo_como_configuracao(self):
        caminho_env = self.raiz / ".env"
        caminho_env.write_text("SEGREDO=nao-ler", encoding="utf-8")
        with patch.object(Path, "open", side_effect=AssertionError("Leitura indevida")):
            with self.assertRaisesRegex(ValueError, ".env"):
                preparar_versao(self.configuracao, caminho_env, self.manifesto, self.saida, referencias_paths=self.referencias)


if __name__ == "__main__":
    unittest.main()
