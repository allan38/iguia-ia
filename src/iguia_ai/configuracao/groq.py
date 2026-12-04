"""Configuracao explicita do Groq, com credenciais apenas no ambiente local."""

import os
from dataclasses import dataclass, field
from typing import ClassVar

from iguia_ai.configuracao.ambiente import carregar_ambiente
from iguia_ai.geracao.cliente import ParametrosGeracao


@dataclass(frozen=True)
class ConfiguracaoGroq:
    provedor: ClassVar[str] = "groq"
    chave_api: str = field(repr=False)
    modelo: str
    tempo_limite_ms: int = 30000
    limite_caracteres_entrada: int = 60000
    parametros: ParametrosGeracao = field(default_factory=ParametrosGeracao)
    esforco_raciocinio: str | None = None
    incluir_raciocinio: bool = False

    def __post_init__(self):
        if not isinstance(self.chave_api, str) or not self.chave_api.strip():
            raise ValueError("GROQ_API_KEY deve informar uma chave de API.")
        if not isinstance(self.modelo, str) or not self.modelo.strip():
            raise ValueError("GROQ_MODEL deve informar o modelo de geracao.")
        for campo in ("tempo_limite_ms", "limite_caracteres_entrada"):
            valor = getattr(self, campo)
            if not isinstance(valor, int) or isinstance(valor, bool) or valor < 1:
                raise ValueError(f"{campo} deve ser um inteiro positivo.")
        if not isinstance(self.parametros, ParametrosGeracao):
            raise ValueError("E necessario fornecer ParametrosGeracao validados.")
        if self.parametros.temperatura > 2:
            raise ValueError("A temperatura Groq deve estar entre zero e dois.")
        if self.esforco_raciocinio is not None and self.esforco_raciocinio not in ("low", "medium", "high"):
            raise ValueError("GROQ_REASONING_EFFORT deve ser low, medium, high ou vazio.")
        if not isinstance(self.incluir_raciocinio, bool):
            raise ValueError("incluir_raciocinio deve ser booleano.")


def _inteiro_do_ambiente(nome: str, padrao: int) -> int:
    try:
        return int(os.environ.get(nome, str(padrao)))
    except ValueError:
        raise ValueError(f"{nome} deve ser um inteiro valido.") from None


def carregar_configuracao_groq(modelo: str | None = None) -> ConfiguracaoGroq:
    carregar_ambiente()
    try:
        temperatura = float(os.environ.get("GROQ_TEMPERATURE", "0"))
    except ValueError:
        raise ValueError("GROQ_TEMPERATURE deve ser um numero valido.") from None
    return ConfiguracaoGroq(
        chave_api=os.environ.get("GROQ_API_KEY", ""),
        modelo=os.environ.get("GROQ_MODEL", "") if modelo is None else modelo,
        tempo_limite_ms=_inteiro_do_ambiente("GROQ_TIMEOUT_MS", 30000),
        limite_caracteres_entrada=_inteiro_do_ambiente("GROQ_MAX_INPUT_CHARS", 60000),
        parametros=ParametrosGeracao(
            temperatura=temperatura,
            limite_tokens_saida=_inteiro_do_ambiente("GROQ_MAX_OUTPUT_TOKENS", 1024),
        ),
        esforco_raciocinio=os.environ.get("GROQ_REASONING_EFFORT") or None,
    )
