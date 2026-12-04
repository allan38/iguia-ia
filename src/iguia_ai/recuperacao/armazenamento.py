"""Carrega a versão PostgreSQL do índice congelado, sem ler a matriz NumPy."""

import json

from iguia_ai.configuracao.postgres import carregar_configuracao_postgres, conectar_postgres
from iguia_ai.recuperacao.indice import calcular_hash
from iguia_ai.recuperacao.pgvector import (
    IndicePgvector, calcular_identificador_indice, carregar_indice_pgvector,
)


def carregar_pgvector_configurado(configuracao: dict) -> IndicePgvector:
    """Usa os metadados locais para selecionar a mesma versão importada no banco."""
    caminho = configuracao["diretorio_indice"] / "metadados.json"
    metadados = json.loads(caminho.read_text(encoding="utf-8"))
    if (
        metadados.get("modelo_embeddings") != configuracao["modelo_embeddings"]
        or metadados.get("revisao_modelo") != configuracao["revisao_modelo"]
    ):
        raise ValueError("O índice existente usa outro modelo/revisão.")
    if calcular_hash(configuracao["arquivo_chunks"]) != metadados.get("hash_corpus_sha256"):
        raise ValueError("O corpus mudou desde a indexação. Importe outro índice explicitamente.")
    identificador = calcular_identificador_indice(metadados)
    conexao = conectar_postgres(carregar_configuracao_postgres())
    try:
        indice = carregar_indice_pgvector(conexao, identificador)
        if indice.metadados != metadados:
            raise ValueError("Os metadados do banco diferem do índice configurado.")
        return indice
    except Exception:
        conexao.close()
        raise
