"""Inspeciona o texto enviado ao BGE e os chunks recuperados, sem LLM."""

from iguia_ai.recuperacao.recuperador import principal as executar_comando


def principal() -> None:
    executar_comando(inspecao=True)


if __name__ == "__main__":
    principal()
