"""Inspeciona a recuperacao e a orientacao da arquitetura A1 Naive."""

from iguia_ai.experimentos.executar_rag import principal as executar_comando
from iguia_ai.geracao.arquiteturas import ArquiteturaRag


def principal() -> None:
    executar_comando(arquitetura_fixa=ArquiteturaRag.A1_NAIVE)


if __name__ == "__main__":
    principal()
