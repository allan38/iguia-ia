"""Matriz local e associação explícita entre cada vetor e seu chunk original."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from iguia_ai.ingestao.modelos import Chunk, FragmentoPagina, TipoBloco


@dataclass(frozen=True)
class IndiceVetorial:
    chunks: tuple[Chunk, ...]
    matriz: np.ndarray
    metadados: dict


def calcular_hash(caminho: Path) -> str:
    with caminho.open("rb") as arquivo:
        return hashlib.file_digest(arquivo, "sha256").hexdigest()


def carregar_chunks(caminho: Path) -> tuple[Chunk, ...]:
    chunks = []
    with caminho.open(encoding="utf-8") as arquivo:
        for numero_linha, linha in enumerate(arquivo, start=1):
            if not linha.strip():
                continue
            try:
                dados = json.loads(linha)
                dados["tipo_bloco"] = TipoBloco(dados["tipo_bloco"])
                for campo in ("fragmentos", "fragmentos_contexto"):
                    dados[campo] = tuple(FragmentoPagina(**item) for item in dados.get(campo, []))
                chunks.append(Chunk(**dados))
            except (KeyError, TypeError, ValueError) as erro:
                raise ValueError(f"Chunk inválido na linha {numero_linha}: {erro}") from erro
    validar_chunks(tuple(chunks))
    return tuple(chunks)


def validar_chunks(chunks: tuple[Chunk, ...]) -> None:
    if not chunks:
        raise ValueError("O corpus não contém chunks.")
    ids = [chunk.id_chunk for chunk in chunks]
    if any(not isinstance(identificador, str) or not identificador.strip() for identificador in ids):
        raise ValueError("Todos os chunks devem ter IDs não vazios.")
    if len(set(ids)) != len(ids):
        raise ValueError("O corpus contém IDs de chunks repetidos.")
    if any(not isinstance(chunk.texto_recuperacao, str) or not chunk.texto_recuperacao.strip() for chunk in chunks):
        raise ValueError("Todos os chunks devem ter texto_recuperacao não vazio.")


def normalizar_vetores(vetores: np.ndarray) -> np.ndarray:
    matriz = np.asarray(vetores, dtype=np.float32)
    if matriz.ndim != 2 or not all(matriz.shape) or not np.isfinite(matriz).all():
        raise ValueError("Os embeddings devem formar uma matriz finita e não vazia.")
    normas = np.linalg.norm(matriz, axis=1, keepdims=True)
    if not np.isfinite(normas).all() or (normas == 0).any():
        raise ValueError("Embeddings nulos ou com norma inválida não permitem calcular cosseno.")
    return matriz / normas


def salvar_indice(
    diretorio: Path,
    chunks: tuple[Chunk, ...],
    matriz: np.ndarray,
    metadados: dict,
) -> IndiceVetorial:
    validar_chunks(chunks)
    normalizada = normalizar_vetores(matriz)
    if len(normalizada) != len(chunks):
        raise ValueError("A quantidade de embeddings difere da quantidade de chunks.")
    diretorio.mkdir(parents=True, exist_ok=True)
    caminho_matriz = diretorio / "embeddings.npy"
    np.save(caminho_matriz, normalizada, allow_pickle=False)
    registro = {
        **metadados,
        "versao_indice": 1,
        "campo_texto": "texto_recuperacao",
        "similaridade": "cosseno",
        "normalizados": True,
        "dimensao": normalizada.shape[1],
        "quantidade_chunks": len(chunks),
        "ids_chunks": [chunk.id_chunk for chunk in chunks],
        "hash_matriz_sha256": calcular_hash(caminho_matriz),
    }
    # Metadados são gravados por último: um índice incompleto falha na carga.
    (diretorio / "metadados.json").write_text(
        json.dumps(registro, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return IndiceVetorial(chunks, normalizada, registro)


def carregar_indice(diretorio: Path, caminho_chunks: Path) -> IndiceVetorial:
    metadados = json.loads((diretorio / "metadados.json").read_text(encoding="utf-8"))
    if metadados.get("versao_indice") != 1:
        raise ValueError("Versão de índice não suportada.")
    if calcular_hash(caminho_chunks) != metadados.get("hash_corpus_sha256"):
        raise ValueError("O corpus mudou desde a indexação. Prepare um novo índice explicitamente.")
    caminho_matriz = diretorio / "embeddings.npy"
    if calcular_hash(caminho_matriz) != metadados.get("hash_matriz_sha256"):
        raise ValueError("A matriz de embeddings foi alterada ou está corrompida.")
    chunks = carregar_chunks(caminho_chunks)
    if [chunk.id_chunk for chunk in chunks] != metadados.get("ids_chunks"):
        raise ValueError("A ordem dos IDs não corresponde às linhas do índice.")
    matriz = np.load(caminho_matriz, allow_pickle=False)
    if matriz.shape != (len(chunks), metadados.get("dimensao")):
        raise ValueError("A dimensão da matriz não corresponde aos metadados.")
    if metadados.get("quantidade_chunks") != len(chunks):
        raise ValueError("A quantidade de chunks não corresponde aos metadados.")
    if metadados.get("campo_texto") != "texto_recuperacao" or metadados.get("similaridade") != "cosseno":
        raise ValueError("Configuração de texto ou similaridade não suportada.")
    normalizada = normalizar_vetores(matriz)
    if metadados.get("normalizados") is not True or not np.allclose(matriz, normalizada, atol=1e-6):
        raise ValueError("O índice deve conter vetores normalizados.")
    return IndiceVetorial(chunks, matriz, metadados)
