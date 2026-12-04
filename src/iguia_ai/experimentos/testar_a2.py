"""Inspeciona hipotese HyDE, recuperacao e orientacao da arquitetura A2."""

from iguia_ai.experimentos.executar_rag import principal as executar_comando
from iguia_ai.geracao.arquiteturas import ArquiteturaRag


def principal() -> None:
    executar_comando(arquitetura_fixa=ArquiteturaRag.A2_HYDE)


if __name__ == "__main__":
    principal()
