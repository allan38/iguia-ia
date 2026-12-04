"""Entrada e arquivos de saida usados pelos comandos de inspecao do pipeline."""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


RAIZ_PROJETO = Path(__file__).resolve().parents[3]
SOLICITACAO_PADRAO = RAIZ_PROJETO / "dados/experimentos/exemplo_solicitacao.json"
DIRETORIO_SAIDAS = RAIZ_PROJETO / "dados/experimentos/saidas"


def novo_caminho_saida(cenario: str) -> Path:
    instante = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return DIRETORIO_SAIDAS / f"{cenario}_{instante}_{uuid4().hex[:8]}.json"


def salvar_registro(registro: dict, caminho: Path) -> str:
    """Grava um novo JSON e devolve o mesmo texto apresentado no terminal."""
    texto = json.dumps(registro, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("x", encoding="utf-8") as arquivo:
        arquivo.write(texto)
    return texto
