"""Índices versionados em pgvector, importados sem regenerar ou modificar embeddings."""

import hashlib
import io
import json
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import numpy as np

from iguia_ai.ingestao.modelos import Chunk, FragmentoPagina, TipoBloco
from iguia_ai.recuperacao.indice import IndiceVetorial, normalizar_vetores, validar_chunks


@dataclass(frozen=True)
class IndicePgvector:
    conexao: object
    identificador: str
    metadados: dict
    chunks: tuple[Chunk, ...]

    def buscar_por_vetor(self, vetor_consulta: np.ndarray, top_k: int = 5):
        return buscar_por_vetor_pgvector(self, vetor_consulta, top_k)


def _json_canonico(dados: object) -> str:
    try:
        return json.dumps(dados, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as erro:
        raise ValueError("Os dados do índice devem ser representáveis em JSON finito.") from erro


def calcular_identificador_indice(metadados: dict) -> str:
    if not isinstance(metadados, dict) or any(not isinstance(chave, str) for chave in metadados):
        raise ValueError("Os metadados do índice devem formar um objeto com chaves textuais.")
    return hashlib.sha256(_json_canonico(metadados).encode("utf-8")).hexdigest()


def _hash_chunks(dados: list[dict]) -> str:
    return hashlib.sha256(_json_canonico(dados).encode("utf-8")).hexdigest()


def _hash_vetores(matriz: np.ndarray) -> str:
    return hashlib.sha256(matriz.astype("<f4", copy=False).tobytes(order="C")).hexdigest()


def _validar_hash(valor: object, nome: str) -> None:
    if not isinstance(valor, str) or not re.fullmatch(r"[0-9a-f]{64}", valor):
        raise ValueError(f"{nome} deve ser um SHA256 completo.")


def _validar_metadados(metadados: dict) -> None:
    calcular_identificador_indice(metadados)
    if type(metadados.get("versao_indice")) is not int or metadados["versao_indice"] != 1:
        raise ValueError("Versão de índice não suportada para importação.")
    for campo in ("hash_corpus_sha256", "hash_matriz_sha256"):
        _validar_hash(metadados.get(campo), campo)
    for campo in ("modelo_embeddings", "revisao_modelo"):
        valor = metadados.get(campo)
        if not isinstance(valor, str) or not valor.strip():
            raise ValueError(f"Os metadados devem informar {campo}.")
    for campo in ("dimensao", "quantidade_chunks", "limite_tokens"):
        valor = metadados.get(campo)
        if not isinstance(valor, int) or isinstance(valor, bool) or valor < 1:
            raise ValueError(f"{campo} deve ser um inteiro positivo nos metadados.")
    if (
        metadados.get("normalizados") is not True
        or metadados.get("campo_texto") != "texto_recuperacao"
        or metadados.get("similaridade") != "cosseno"
    ):
        raise ValueError("O índice deve usar vetores normalizados e cosseno sobre texto_recuperacao.")
    ids = metadados.get("ids_chunks")
    if (
        not isinstance(ids, list)
        or len(ids) != metadados["quantidade_chunks"]
        or any(not isinstance(identificador, str) or not identificador.strip() for identificador in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Os metadados devem registrar todos os IDs únicos na ordem do corpus.")


def _validar_matriz(matriz: np.ndarray, metadados: dict) -> None:
    if not isinstance(matriz, np.ndarray) or matriz.dtype != np.float32:
        raise ValueError("A matriz importada deve conter os embeddings float32 originais.")
    if matriz.shape != (metadados["quantidade_chunks"], metadados["dimensao"]):
        raise ValueError("A dimensão da matriz não corresponde aos metadados.")
    normalizada = normalizar_vetores(matriz)
    if not np.allclose(matriz, normalizada, atol=1e-6):
        raise ValueError("Os embeddings armazenados devem estar normalizados.")


def _validar_indice_local(indice: IndiceVetorial) -> None:
    if not isinstance(indice, IndiceVetorial):
        raise ValueError("É necessário fornecer um IndiceVetorial local validado.")
    _validar_metadados(indice.metadados)
    validar_chunks(indice.chunks)
    if [chunk.id_chunk for chunk in indice.chunks] != indice.metadados["ids_chunks"]:
        raise ValueError("A ordem dos chunks não corresponde aos metadados.")
    _validar_matriz(indice.matriz, indice.metadados)
    # O formato .npy foi produzido por salvar_indice; nenhuma renormalização é aplicada.
    arquivo = io.BytesIO()
    np.save(arquivo, indice.matriz, allow_pickle=False)
    if hashlib.sha256(arquivo.getvalue()).hexdigest() != indice.metadados["hash_matriz_sha256"]:
        raise ValueError("A matriz local não corresponde ao hash da indexação.")


@contextmanager
def _transacao(conexao):
    try:
        with conexao.transaction():
            with conexao.cursor() as cursor:
                yield cursor
    except Exception as erro:
        if type(erro).__module__.startswith("psycopg"):
            raise OSError("Falha na operação PostgreSQL/pgvector.") from None
        raise


def _preparar_esquema(cursor) -> None:
    cursor.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    if cursor.fetchone() is None:
        raise ValueError("A extensão vector deve estar habilitada previamente no banco PostgreSQL.")
    cursor.execute("CREATE SCHEMA IF NOT EXISTS iguia_rag")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS iguia_rag.indices (
            identificador text PRIMARY KEY,
            metadados jsonb NOT NULL CHECK (jsonb_typeof(metadados) = 'object'),
            dimensao integer NOT NULL CHECK (dimensao > 0),
            quantidade_chunks integer NOT NULL CHECK (quantidade_chunks > 0),
            hash_chunks_sha256 text NOT NULL,
            hash_vetores_sha256 text NOT NULL,
            criado_em timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS iguia_rag.chunks (
            indice_id text NOT NULL REFERENCES iguia_rag.indices (identificador),
            posicao integer NOT NULL CHECK (posicao >= 0),
            id_chunk text NOT NULL CHECK (length(id_chunk) > 0),
            dados jsonb NOT NULL CHECK (jsonb_typeof(dados) = 'object'),
            embedding vector NOT NULL,
            PRIMARY KEY (indice_id, posicao),
            UNIQUE (indice_id, id_chunk)
        )
    """)


def preparar_esquema(conexao) -> None:
    """Cria somente as tabelas da aplicação; não instala extensão ou índices ANN."""
    with _transacao(conexao) as cursor:
        _preparar_esquema(cursor)


def _chunk_de_dados(dados: dict) -> Chunk:
    if not isinstance(dados, dict):
        raise ValueError("O payload de um chunk deve ser um objeto JSON.")
    try:
        campos = dict(dados)
        campos["tipo_bloco"] = TipoBloco(campos["tipo_bloco"])
        for nome in ("fragmentos", "fragmentos_contexto"):
            if not isinstance(campos[nome], list):
                raise ValueError("Os fragmentos persistidos devem formar listas.")
            campos[nome] = tuple(FragmentoPagina(**fragmento) for fragmento in campos[nome])
        return Chunk(**campos)
    except (KeyError, TypeError, ValueError) as erro:
        raise ValueError("O chunk persistido possui um payload inválido.") from erro


def _carregar_indice(cursor, conexao, identificador: str):
    cursor.execute("""
        SELECT metadados, dimensao, quantidade_chunks, hash_chunks_sha256, hash_vetores_sha256
        FROM iguia_rag.indices WHERE identificador = %s
    """, (identificador,))
    linha_indice = cursor.fetchone()
    if linha_indice is None:
        raise ValueError("O índice solicitado não está importado no PostgreSQL.")
    metadados, dimensao, quantidade, hash_chunks, hash_vetores = linha_indice
    _validar_metadados(metadados)
    if calcular_identificador_indice(metadados) != identificador:
        raise ValueError("Os metadados persistidos não correspondem ao identificador do índice.")
    if dimensao != metadados["dimensao"] or quantidade != metadados["quantidade_chunks"]:
        raise ValueError("A versão persistida possui dimensão ou quantidade inconsistente.")
    _validar_hash(hash_chunks, "hash_chunks_sha256")
    _validar_hash(hash_vetores, "hash_vetores_sha256")
    cursor.execute("""
        SELECT posicao, id_chunk, dados, embedding::text
        FROM iguia_rag.chunks WHERE indice_id = %s ORDER BY posicao
    """, (identificador,))
    linhas = cursor.fetchall()
    if len(linhas) != quantidade or [linha[0] for linha in linhas] != list(range(quantidade)):
        raise ValueError("O índice persistido está incompleto ou suas posições foram alteradas.")
    dados_chunks = [linha[2] for linha in linhas]
    if _hash_chunks(dados_chunks) != hash_chunks:
        raise ValueError("O conteúdo dos chunks persistidos foi alterado.")
    chunks = tuple(_chunk_de_dados(dados) for dados in dados_chunks)
    validar_chunks(chunks)
    ids = [chunk.id_chunk for chunk in chunks]
    if ids != metadados["ids_chunks"] or ids != [linha[1] for linha in linhas]:
        raise ValueError("Os IDs persistidos não correspondem à ordem e aos chunks da versão.")
    try:
        matriz = np.array([json.loads(linha[3]) for linha in linhas], dtype=np.float32)
    except (TypeError, ValueError) as erro:
        raise ValueError("Os vetores persistidos possuem uma representação inválida.") from erro
    _validar_matriz(matriz, metadados)
    if _hash_vetores(matriz) != hash_vetores:
        raise ValueError("Os embeddings persistidos foram alterados.")
    return IndicePgvector(conexao, identificador, metadados, chunks), matriz


def carregar_indice_pgvector(conexao, identificador: str) -> IndicePgvector:
    _validar_hash(identificador, "identificador")
    with _transacao(conexao) as cursor:
        indice, _ = _carregar_indice(cursor, conexao, identificador)
    return indice


def importar_indice_pgvector(conexao, indice_local: IndiceVetorial) -> IndicePgvector:
    """Uma importação atômica; repetir a versão só aceita chunks e vetores idênticos."""
    _validar_indice_local(indice_local)
    identificador = calcular_identificador_indice(indice_local.metadados)
    dados_chunks = [asdict(chunk) for chunk in indice_local.chunks]
    with _transacao(conexao) as cursor:
        # Serializa importações, incluindo a primeira criação das tabelas.
        cursor.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", ("iguia_rag.esquema",))
        _preparar_esquema(cursor)
        cursor.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (identificador,))
        cursor.execute("SELECT identificador FROM iguia_rag.indices WHERE identificador = %s", (identificador,))
        if cursor.fetchone() is not None:
            existente, matriz = _carregar_indice(cursor, conexao, identificador)
            if existente.chunks != indice_local.chunks or not np.array_equal(matriz, indice_local.matriz):
                raise ValueError("A versão já importada possui conteúdo ou embeddings divergentes.")
            return existente
        cursor.execute("""
            INSERT INTO iguia_rag.indices
            (identificador, metadados, dimensao, quantidade_chunks, hash_chunks_sha256, hash_vetores_sha256)
            VALUES (%s, %s::jsonb, %s, %s, %s, %s)
        """, (
            identificador, _json_canonico(indice_local.metadados),
            indice_local.metadados["dimensao"], len(indice_local.chunks),
            _hash_chunks(dados_chunks), _hash_vetores(indice_local.matriz),
        ))
        cursor.executemany("""
            INSERT INTO iguia_rag.chunks (indice_id, posicao, id_chunk, dados, embedding)
            VALUES (%s, %s, %s, %s::jsonb, %s::vector)
        """, [
            (
                identificador, posicao, chunk.id_chunk, _json_canonico(dados),
                _json_canonico(vetor.tolist()),
            )
            for posicao, (chunk, dados, vetor) in enumerate(
                zip(indice_local.chunks, dados_chunks, indice_local.matriz, strict=True)
            )
        ])
        persistido, matriz = _carregar_indice(cursor, conexao, identificador)
        if persistido.chunks != indice_local.chunks or not np.array_equal(matriz, indice_local.matriz):
            raise ValueError("A importação não preservou integralmente os chunks e embeddings.")
        return persistido


def buscar_por_vetor_pgvector(
    indice: IndicePgvector, vetor_consulta: np.ndarray, top_k: int = 5,
):
    # Importação local evita um ciclo quando o recuperador despacha os dois backends.
    from iguia_ai.recuperacao.recuperador import ResultadoRecuperacao

    if not isinstance(indice, IndicePgvector):
        raise ValueError("É necessário fornecer um IndicePgvector carregado.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k deve ser um inteiro positivo.")
    _validar_metadados(indice.metadados)
    if calcular_identificador_indice(indice.metadados) != indice.identificador:
        raise ValueError("Os metadados do índice carregado foram alterados.")
    vetor = np.asarray(vetor_consulta, dtype=np.float32)
    if vetor.ndim != 1 or vetor.shape[0] != indice.metadados["dimensao"]:
        raise ValueError("A dimensão da consulta difere da dimensão do índice.")
    normalizado = normalizar_vetores(vetor[np.newaxis, :])[0]
    with _transacao(indice.conexao) as cursor:
        cursor.execute("""
            SELECT posicao, id_chunk, dados,
                   1 - (embedding <=> %s::vector) AS similaridade
            FROM iguia_rag.chunks WHERE indice_id = %s
            ORDER BY (embedding <=> %s::vector), posicao LIMIT %s
        """, (_json_canonico(normalizado.tolist()), indice.identificador,
              _json_canonico(normalizado.tolist()), top_k))
        linhas = cursor.fetchall()
    if len(linhas) != min(top_k, len(indice.chunks)):
        raise ValueError("A recuperação encontrou uma quantidade inconsistente de chunks.")
    resultados = []
    posicoes = set()
    for posicao, identificador, dados, similaridade in linhas:
        if (
            not isinstance(posicao, int) or isinstance(posicao, bool)
            or not 0 <= posicao < len(indice.chunks) or posicao in posicoes
        ):
            raise ValueError("A recuperação encontrou posições inconsistentes na versão.")
        chunk = indice.chunks[posicao]
        if identificador != chunk.id_chunk or _json_canonico(dados) != _json_canonico(asdict(chunk)):
            raise ValueError("O chunk recuperado não corresponde à versão carregada.")
        if not isinstance(similaridade, (int, float)) or not np.isfinite(similaridade):
            raise ValueError("A recuperação retornou uma similaridade inválida.")
        posicoes.add(posicao)
        resultados.append(ResultadoRecuperacao(chunk, float(np.clip(similaridade, -1.0, 1.0))))
    return resultados
