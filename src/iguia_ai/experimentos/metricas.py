"""Concordância por IDs de chunks, sem julgamento por LLM ou uso do ranking."""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class MetricasContexto:
    context_precision: float | None
    context_recall: float | None
    quantidade_recuperados: int
    quantidade_referencias: int
    quantidade_relevantes: int
    estado_precision: str
    estado_recall: str


def _conjunto_ids(identificadores: Iterable[str]) -> set[str]:
    if isinstance(identificadores, (str, bytes)) or not isinstance(identificadores, Iterable):
        raise ValueError("Os IDs de contexto devem formar uma coleção de textos.")
    conjunto = set()
    for identificador in identificadores:
        if not isinstance(identificador, str) or not identificador.strip():
            raise ValueError("Cada ID de contexto deve ser um texto não vazio.")
        conjunto.add(identificador)
    return conjunto


def avaliar_contextos(
    ids_recuperados: Iterable[str], ids_referencia: Iterable[str],
) -> MetricasContexto:
    """Deduplica IDs e explicita casos em que uma nota não pode ser calculada."""
    recuperados = _conjunto_ids(ids_recuperados)
    referencias = _conjunto_ids(ids_referencia)
    relevantes = recuperados & referencias
    if not referencias:
        # Uma anotação vazia não permite julgar a pertinência da recuperação.
        precision = recall = None
        estado_precision = estado_recall = "sem_referencias_anotadas"
    else:
        precision = len(relevantes) / len(recuperados) if recuperados else None
        recall = len(relevantes) / len(referencias)
        estado_precision = "calculada" if recuperados else "sem_contextos_recuperados"
        estado_recall = "calculada"
    return MetricasContexto(
        precision, recall, len(recuperados), len(referencias), len(relevantes),
        estado_precision, estado_recall,
    )
