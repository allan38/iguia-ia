"""Importa embeddings existentes no pgvector e valida a busca sem carregar BGE ou LLM."""

import argparse
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from iguia_ai.configuracao.postgres import carregar_configuracao_postgres, conectar_postgres
from iguia_ai.experimentos.preparar_indice import CONFIGURACAO_PADRAO, carregar_configuracao
from iguia_ai.recuperacao.indice import IndiceVetorial, carregar_indice
from iguia_ai.recuperacao.pgvector import IndicePgvector, importar_indice_pgvector
from iguia_ai.recuperacao.recuperador import buscar_por_vetor


def validar_recuperacao_pgvector(
    local: IndiceVetorial, postgres: IndicePgvector, top_k: int = 5,
) -> list[dict]:
    """Compara três consultas com vetores já existentes, sem medir relevância normativa."""
    if local.chunks != postgres.chunks or local.metadados != postgres.metadados:
        raise ValueError("Os chunks ou metadados não foram preservados na importação.")
    comparacoes = []
    for posicao in range(min(3, len(local.chunks))):
        vetor = local.matriz[posicao]
        esperado = buscar_por_vetor(local, vetor, top_k)
        obtido = buscar_por_vetor(postgres, vetor, top_k)
        ids_local = [item.chunk.id_chunk for item in esperado]
        ids_postgres = [item.chunk.id_chunk for item in obtido]
        scores_local = [item.similaridade for item in esperado]
        scores_postgres = [item.similaridade for item in obtido]
        ids_iguais = ids_local == ids_postgres
        scores_equivalentes = len(scores_local) == len(scores_postgres) and np.allclose(
            scores_local, scores_postgres, rtol=1e-5, atol=1e-6,
        )
        if not ids_iguais or not scores_equivalentes:
            raise ValueError("A recuperação pgvector divergiu do índice local na validação.")
        if any(item.chunk != local.chunks[local.metadados["ids_chunks"].index(item.chunk.id_chunk)] for item in obtido):
            raise ValueError("Um chunk recuperado perdeu seus campos ou fragmentos originais.")
        comparacoes.append({
            "id_chunk_consulta": local.chunks[posicao].id_chunk,
            "ids_numpy": ids_local,
            "ids_pgvector": ids_postgres,
            "similaridades_numpy": scores_local,
            "similaridades_pgvector": scores_postgres,
            "ids_e_ordem_iguais": ids_iguais,
            "scores_equivalentes": bool(scores_equivalentes),
            "tolerancia_absoluta": 1e-6,
            "tolerancia_relativa": 1e-5,
            "chunks_e_fragmentos_preservados": True,
        })
    return comparacoes


def migrar_pgvector(configuracao: dict, validar: bool = False) -> dict:
    if "curadoria" in configuracao:
        from iguia_ai.experimentos.curadoria_corpus import validar_versao_curada

        validar_versao_curada(configuracao)
    local = carregar_indice(configuracao["diretorio_indice"], configuracao["arquivo_chunks"])
    if (
        local.metadados.get("modelo_embeddings") != configuracao["modelo_embeddings"]
        or local.metadados.get("revisao_modelo") != configuracao["revisao_modelo"]
    ):
        raise ValueError("O índice existente usa outro modelo/revisão.")
    configuracao_postgres = carregar_configuracao_postgres()
    try:
        # As importações usam savepoints; falha na comparação desfaz toda a migração.
        with conectar_postgres(configuracao_postgres) as conexao, conexao.transaction():
            postgres = importar_indice_pgvector(conexao, local)
            comparacoes = []
            if validar:
                repetido = importar_indice_pgvector(conexao, local)
                if repetido.identificador != postgres.identificador or repetido.chunks != local.chunks:
                    raise ValueError("A reimportação não preservou a mesma versão do índice.")
                comparacoes = validar_recuperacao_pgvector(local, postgres, configuracao["top_k"])
            versao_postgres = conexao.execute("SHOW server_version").fetchone()[0]
            versao_pgvector = conexao.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
    except Exception as erro:
        if type(erro).__module__.startswith("psycopg"):
            raise OSError("Falha na migração PostgreSQL/pgvector.") from None
        raise
    return {
        "natureza": "Importação e validação técnica do armazenamento; não é avaliação de qualidade do RAG.",
        "executado_em_utc": datetime.now(timezone.utc).isoformat(),
        "status": "importado_e_validado" if validar else "importado",
        "armazenamento_vetorial": "pgvector",
        "identificador_indice_pgvector": postgres.identificador,
        "quantidade_chunks": len(local.chunks),
        "dimensao": local.matriz.shape[1],
        "modelo_embeddings": local.metadados["modelo_embeddings"],
        "revisao_modelo": local.metadados["revisao_modelo"],
        "hash_corpus_sha256": local.metadados["hash_corpus_sha256"],
        "hash_matriz_sha256": local.metadados["hash_matriz_sha256"],
        "versoes": {"postgresql": versao_postgres, "pgvector": versao_pgvector, "psycopg": version("psycopg")},
        "embeddings_recalculados": 0,
        "llm_calls": 0,
        "reimportacao_validada": validar,
        "comparacoes_recuperacao": comparacoes,
    }


def principal() -> None:
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--configuracao", type=Path, default=CONFIGURACAO_PADRAO)
    argumentos.add_argument("--validar", action="store_true", help="Reimportar e comparar três buscas com NumPy.")
    argumentos.add_argument("--saida", type=Path, help="Novo arquivo JSON de evidência; não sobrescreve.")
    opcoes = argumentos.parse_args()
    try:
        if opcoes.saida and opcoes.saida.exists():
            raise ValueError("O arquivo de saída já existe. Escolha outro caminho.")
        registro = migrar_pgvector(carregar_configuracao(opcoes.configuracao), opcoes.validar)
        texto = json.dumps(registro, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        if opcoes.saida:
            opcoes.saida.parent.mkdir(parents=True, exist_ok=True)
            with opcoes.saida.open("x", encoding="utf-8") as arquivo:
                arquivo.write(texto)
    except (OSError, ValueError, RuntimeError) as erro:
        argumentos.error(str(erro))
    print(texto, end="")


if __name__ == "__main__":
    principal()
