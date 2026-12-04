"""Prepara o cross-encoder fixado, sem recuperar casos ou chamar LLM."""

import argparse
import json
from pathlib import Path

from iguia_ai.configuracao.reranking import (
    CONFIGURACAO_RERANKING_PADRAO, RAIZ_PROJETO, carregar_configuracao_reranking,
)
from iguia_ai.reranking.bge import RerankerBge


def principal():
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--configuracao", type=Path, default=CONFIGURACAO_RERANKING_PADRAO)
    argumentos.add_argument("--diretorio-modelos", type=Path, default=RAIZ_PROJETO / "dados/modelos")
    argumentos.add_argument("--baixar-modelo", action="store_true", help="Autoriza baixar somente a revisao fixada no Hugging Face Hub.")
    opcoes = argumentos.parse_args()
    try:
        configuracao = carregar_configuracao_reranking(opcoes.configuracao)
        modelo = RerankerBge(configuracao, diretorio_modelos=opcoes.diretorio_modelos, somente_local=not opcoes.baixar_modelo)
        modelo.carregar_modelo()
    except (OSError, ValueError, RuntimeError, ImportError) as erro:
        argumentos.error(str(erro))
    print(json.dumps({"status": "reranker_preparado", "metadados": modelo.metadados_publicos(),
                      "llm_calls": 0, "consultas_avaliadas": 0}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    principal()
