"""Construção do cliente LLM do provedor configurado, sem fallback."""

from iguia_ai.configuracao.gemini import ConfiguracaoGemini, verificar_gemini_habilitado
from iguia_ai.configuracao.groq import ConfiguracaoGroq
from iguia_ai.geracao.gemini import ClienteGemini
from iguia_ai.geracao.groq import ClienteGroq


def criar_cliente_llm(configuracao):
    if isinstance(configuracao, ConfiguracaoGroq):
        return ClienteGroq(configuracao)
    if isinstance(configuracao, ConfiguracaoGemini):
        verificar_gemini_habilitado()
        return ClienteGemini(configuracao)
    raise ValueError("A configuração deve pertencer ao provedor Groq ou Gemini.")
