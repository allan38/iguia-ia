"""Carregamento explícito do .env da raiz, preservando o ambiente do processo."""

from pathlib import Path


CAMINHO_AMBIENTE = Path(__file__).resolve().parents[3] / ".env"


def carregar_ambiente(caminho: Path | None = None) -> bool:
    """Não procura outros arquivos nem expande referências a variáveis nos valores."""
    if caminho is not None and not isinstance(caminho, Path):
        raise ValueError("O caminho do arquivo de ambiente deve ser um Path.")
    caminho = CAMINHO_AMBIENTE if caminho is None else caminho
    if not caminho.exists():
        return False
    if not caminho.is_file():
        raise ValueError("O arquivo de ambiente deve ser um arquivo regular.")
    try:
        from dotenv import load_dotenv
    except ImportError:
        raise OSError("O carregamento de .env requer a dependência python-dotenv.") from None
    try:
        return load_dotenv(
            dotenv_path=caminho,
            override=False,
            interpolate=False,
            encoding="utf-8-sig",
        )
    except (OSError, UnicodeError):
        raise OSError("Não foi possível carregar o arquivo de ambiente.") from None
