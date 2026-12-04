"""Conexão PostgreSQL por variáveis padrão do libpq, com suporte ao .env local."""

import os
from dataclasses import dataclass, field

from iguia_ai.configuracao.ambiente import carregar_ambiente


@dataclass(frozen=True)
class ConfiguracaoPostgres:
    host: str
    porta: int
    banco: str
    usuario: str
    senha: str = field(repr=False)
    tempo_limite_conexao: int = 5

    def __post_init__(self):
        for campo in ("host", "banco", "usuario"):
            valor = getattr(self, campo)
            if not isinstance(valor, str) or not valor.strip():
                raise ValueError(f"{campo} deve ser um texto não vazio.")
        if not isinstance(self.senha, str) or not self.senha:
            raise ValueError("PGPASSWORD deve informar a senha da conexão PostgreSQL.")
        if (
            not isinstance(self.porta, int) or isinstance(self.porta, bool)
            or not 1 <= self.porta <= 65535
        ):
            raise ValueError("PGPORT deve ser uma porta válida entre 1 e 65535.")
        if (
            not isinstance(self.tempo_limite_conexao, int)
            or isinstance(self.tempo_limite_conexao, bool)
            or self.tempo_limite_conexao < 1
        ):
            raise ValueError("PGCONNECT_TIMEOUT deve ser um inteiro positivo.")


def _inteiro_do_ambiente(nome: str, padrao: int) -> int:
    try:
        return int(os.environ.get(nome, str(padrao)))
    except ValueError as erro:
        raise ValueError(f"{nome} deve ser um inteiro válido.") from None


def carregar_configuracao_postgres() -> ConfiguracaoPostgres:
    carregar_ambiente()
    return ConfiguracaoPostgres(
        host=os.environ.get("PGHOST", "localhost"),
        porta=_inteiro_do_ambiente("PGPORT", 5432),
        banco=os.environ.get("PGDATABASE", "iguia_rag"),
        usuario=os.environ.get("PGUSER", "postgres"),
        senha=os.environ.get("PGPASSWORD", ""),
        tempo_limite_conexao=_inteiro_do_ambiente("PGCONNECT_TIMEOUT", 5),
    )


def conectar_postgres(configuracao: ConfiguracaoPostgres | None = None):
    """O chamador controla a duração da conexão e suas transações."""
    configuracao = carregar_configuracao_postgres() if configuracao is None else configuracao
    if not isinstance(configuracao, ConfiguracaoPostgres):
        raise ValueError("É necessário fornecer uma ConfiguracaoPostgres validada.")
    try:
        import psycopg
    except ImportError:
        raise OSError("A conexão PostgreSQL requer a dependência opcional psycopg.") from None
    try:
        return psycopg.connect(
            host=configuracao.host,
            port=configuracao.porta,
            dbname=configuracao.banco,
            user=configuracao.usuario,
            password=configuracao.senha,
            connect_timeout=configuracao.tempo_limite_conexao,
        )
    except Exception:
        # Não inclui DSN, argumentos ou mensagens do driver na saída da aplicação.
        raise OSError("Não foi possível estabelecer a conexão PostgreSQL.") from None
