"""Métricas por IDs ordenados; nDCG usa prioridade provisória, sem julgamento por LLM."""

from collections.abc import Iterable
from math import log2


METRICAS_RANKING = (
    "precision_5", "recall_5", "hit_5", "cobertura_completa_5", "mrr_5",
    "priority_1_1", "ndcg_5_provisorio",
)


def _ids_ordenados(identificadores: Iterable[str], campo: str) -> list[str]:
    if isinstance(identificadores, (str, bytes)) or not isinstance(identificadores, Iterable):
        raise ValueError(f"{campo} deve ser uma coleção ordenada de IDs textuais.")
    if isinstance(identificadores, (set, frozenset, dict)):
        raise ValueError(f"{campo} deve preservar a ordem dos IDs.")
    valores = list(identificadores)
    if any(not isinstance(valor, str) or not valor.strip() for valor in valores):
        raise ValueError(f"{campo} deve conter somente IDs não vazios.")
    if len(valores) != len(set(valores)):
        raise ValueError(f"{campo} contém IDs duplicados; suas posições seriam ambíguas.")
    return valores


def avaliar_ranking(
    ids_recuperados: Iterable[str], ids_referencia: Iterable[str], k: int = 5,
) -> dict:
    """Avalia os primeiros k resultados, preservando a prioridade declarada do gabarito.

    Precision divide por k mesmo se a busca retornar menos resultados. Sem referências,
    as notas são None; uma busca bem-sucedida vazia com referências recebe zero.
    O nDCG provisório atribui ganho linear n - prioridade + 1 às n referências.
    DCG = soma(ganho / log2(posição + 1)); IDCG usa as primeiras min(k, n)
    referências na ordem do gabarito. Esses ganhos NÃO são relevâncias graduadas
    anotadas por especialistas. Quando k difere de 5, os sufixos refletem esse corte.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k deve ser um inteiro positivo.")
    recuperados = _ids_ordenados(ids_recuperados, "ids_recuperados")[:k]
    referencias = _ids_ordenados(ids_referencia, "ids_referencia")
    posicoes = {identificador: posicao for posicao, identificador in enumerate(recuperados, 1)}
    relevantes = set(recuperados) & set(referencias)
    nomes = (
        f"precision_{k}", f"recall_{k}", f"hit_{k}", f"cobertura_completa_{k}",
        f"mrr_{k}", "priority_1_1", f"ndcg_{k}_provisorio",
    )
    notas = dict.fromkeys(nomes)
    if referencias:
        primeira_posicao = min((posicoes[identificador] for identificador in relevantes), default=None)
        ganhos = {identificador: len(referencias) - prioridade + 1
                  for prioridade, identificador in enumerate(referencias, 1)}
        dcg = sum(ganhos.get(identificador, 0) / log2(posicao + 1)
                  for posicao, identificador in enumerate(recuperados, 1))
        ideal = sum(ganhos[identificador] / log2(posicao + 1)
                    for posicao, identificador in enumerate(referencias[:k], 1))
        notas.update(zip(nomes, (
            len(relevantes) / k,
            len(relevantes) / len(referencias),
            float(bool(relevantes)),
            float(len(relevantes) == len(referencias)),
            1 / primeira_posicao if primeira_posicao else 0.0,
            float(bool(recuperados) and recuperados[0] == referencias[0]),
            dcg / ideal,
        ), strict=True))
    return {
        **notas,
        "top_k": k,
        "quantidade_recuperados": len(recuperados),
        "quantidade_referencias": len(referencias),
        "quantidade_relevantes": len(relevantes),
        "estado": "calculadas" if referencias else "sem_referencias_anotadas",
        "posicoes_referencias": [
            {"id_chunk": identificador, "prioridade": prioridade, "posicao": posicoes.get(identificador)}
            for prioridade, identificador in enumerate(referencias, 1)
        ],
    }
