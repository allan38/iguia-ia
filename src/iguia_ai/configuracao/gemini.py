"""Configuração explícita do Gemini, sem chave em registros ou fallback de provedor."""

import os
from dataclasses import dataclass, field
from typing import ClassVar

from iguia_ai.configuracao.ambiente import carregar_ambiente
from iguia_ai.geracao.cliente import ParametrosGeracao


@dataclass(frozen=True)
class ConfiguracaoGemini:
    provedor: ClassVar[str] = "gemini"
    chave_api: str = field(repr=False)
    modelo: str
    tempo_limite_ms: int = 30000
    limite_caracteres_entrada: int = 60000
    parametros: ParametrosGeracao = field(default_factory=ParametrosGeracao)

    def __post_init__(self):
        if not isinstance(self.chave_api, str) or not self.chave_api.strip():
            raise ValueError("GEMINI_API_KEY deve informar uma chave de API.")
        if not isinstance(self.modelo, str) or not self.modelo.strip():
            raise ValueError("GEMINI_MODEL deve informar o modelo de geração.")
        for campo in ("tempo_limite_ms", "limite_caracteres_entrada"):
            valor = getattr(self, campo)
            if not isinstance(valor, int) or isinstance(valor, bool) or valor < 1:
                raise ValueError(f"{campo} deve ser um inteiro positivo.")
        if not isinstance(self.parametros, ParametrosGeracao):
            raise ValueError("É necessário fornecer ParametrosGeracao validados.")


def _inteiro_do_ambiente(nome: str, padrao: int) -> int:
    try:
        return int(os.environ.get(nome, str(padrao)))
    except ValueError:
        raise ValueError(f"{nome} deve ser um inteiro válido.") from None


def verificar_gemini_habilitado() -> None:
    """Exige habilitação explícita antes de preparar ou chamar o provedor."""
    carregar_ambiente()
    valor = os.environ.get("GEMINI_HABILITADO", "false").strip().lower()
    if valor not in ("true", "1", "sim"):
        raise ValueError("Gemini está desabilitado. Utilize o provedor Groq enquanto o bloqueio estiver ativo.")


def carregar_configuracao_gemini(modelo: str | None = None) -> ConfiguracaoGemini:
    verificar_gemini_habilitado()
    try:
        temperatura = float(os.environ.get("GEMINI_TEMPERATURE", "0"))
    except ValueError:
        raise ValueError("GEMINI_TEMPERATURE deve ser um número válido.") from None
    return ConfiguracaoGemini(
        chave_api=os.environ.get("GEMINI_API_KEY", ""),
        modelo=os.environ.get("GEMINI_MODEL", "") if modelo is None else modelo,
        tempo_limite_ms=_inteiro_do_ambiente("GEMINI_TIMEOUT_MS", 30000),
        limite_caracteres_entrada=_inteiro_do_ambiente("GEMINI_MAX_INPUT_CHARS", 60000),
        parametros=ParametrosGeracao(
            temperatura=temperatura,
            limite_tokens_saida=_inteiro_do_ambiente("GEMINI_MAX_OUTPUT_TOKENS", 1024),
        ),
    )
