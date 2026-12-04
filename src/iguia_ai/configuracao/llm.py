"""Seleção explícita do provedor LLM, sem troca automática em caso de falha."""

import os

from iguia_ai.configuracao.ambiente import carregar_ambiente
from iguia_ai.configuracao.gemini import carregar_configuracao_gemini
from iguia_ai.configuracao.groq import carregar_configuracao_groq


def obter_provedor_llm(provedor: str | None = None) -> str:
    carregar_ambiente()
    valor = os.environ.get("PROVEDOR_LLM", "groq") if provedor is None else provedor
    if not isinstance(valor, str) or valor.strip().lower() not in ("groq", "gemini"):
        raise ValueError("PROVEDOR_LLM deve informar groq ou gemini.")
    return valor.strip().lower()


def carregar_configuracao_llm(provedor: str | None = None, modelo: str | None = None):
    """Carrega somente a configuração selecionada; Gemini requer habilitação."""
    selecionado = obter_provedor_llm(provedor)
    if selecionado == "groq":
        return carregar_configuracao_groq(modelo=modelo)
    return carregar_configuracao_gemini(modelo=modelo)
