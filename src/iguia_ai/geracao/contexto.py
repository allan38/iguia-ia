"""Contexto normativo compartilhado, mantendo a ordem e os chunks recuperados."""

import json
from collections.abc import Sequence
from dataclasses import dataclass

from iguia_ai.ingestao.modelos import Chunk
from iguia_ai.recuperacao.recuperador import ResultadoRecuperacao


@dataclass(frozen=True)
class ContextoNormativo:
    chunks: tuple[Chunk, ...]
    texto: str


def construir_contexto(resultados: Sequence[ResultadoRecuperacao]) -> ContextoNormativo:
    """Inclui cada texto uma vez, sem reordenar, resumir ou eliminar evidências."""
    if isinstance(resultados, (str, bytes)) or not isinstance(resultados, Sequence) or any(
        not isinstance(resultado, ResultadoRecuperacao) for resultado in resultados
    ):
        raise ValueError("É necessário fornecer uma sequência de ResultadoRecuperacao.")
    chunks = tuple(resultado.chunk for resultado in resultados)
    evidencias = [
        {
            "id_chunk": chunk.id_chunk,
            "fonte": chunk.fonte,
            "caminho_estrutural": chunk.caminho_estrutural,
            "pagina_inicio": chunk.pagina_inicio,
            "pagina_fim": chunk.pagina_fim,
            "paginas_contexto": list(dict.fromkeys(
                fragmento.numero_pagina for fragmento in chunk.fragmentos_contexto
            )),
            "texto": chunk.texto_recuperacao,
        }
        for chunk in chunks
    ]
    # Fragmentos completos continuam nos objetos originais e no registro da execução.
    return ContextoNormativo(chunks, json.dumps(evidencias, ensure_ascii=False, indent=2))
