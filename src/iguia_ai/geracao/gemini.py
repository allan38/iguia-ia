"""Adaptador Gemini GenerateContent: uma chamada textual, sem ferramentas ou retentativas."""

import re
from collections.abc import Mapping
from math import isfinite

from iguia_ai.configuracao.gemini import ConfiguracaoGemini, verificar_gemini_habilitado
from iguia_ai.geracao.cliente import ErroGeracaoLlm, ParametrosGeracao, PromptLlm, RespostaLlm


def _quantidade_tokens(valor: object) -> int | None:
    if isinstance(valor, int) and not isinstance(valor, bool) and valor >= 0:
        return valor
    return None


def _segundos_validos(valor: object) -> float | None:
    if isinstance(valor, bool) or not isinstance(valor, (str, int, float)):
        return None
    try:
        segundos = float(valor)
    except (ValueError, OverflowError):
        return None
    return segundos if isfinite(segundos) and segundos >= 0 else None


def _extrair_espera_recomendada(erro) -> float | None:
    """Conserva apenas a duração pública; não registra headers ou detalhes do SDK."""
    esperas = []
    cabecalhos = getattr(getattr(erro, "response", None), "headers", None)
    if isinstance(cabecalhos, Mapping):
        espera = _segundos_validos(cabecalhos.get("Retry-After", cabecalhos.get("retry-after")))
        if espera is not None:
            esperas.append(espera)
    dados = getattr(erro, "details", None)
    if isinstance(dados, dict):
        dados = dados.get("error", dados)
        detalhes = dados.get("details") if isinstance(dados, dict) else None
        if isinstance(detalhes, list):
            for detalhe in detalhes:
                if not isinstance(detalhe, dict) or detalhe.get("@type") != "type.googleapis.com/google.rpc.RetryInfo":
                    continue
                duracao = detalhe.get("retryDelay")
                if isinstance(duracao, str) and len(duracao) <= 80:
                    correspondencia = re.fullmatch(r"(\d+(?:\.\d+)?)s", duracao)
                    espera = _segundos_validos(correspondencia.group(1)) if correspondencia else None
                    if espera is not None:
                        esperas.append(espera)
    return max(esperas) if esperas else None


def _extrair_uso(resposta) -> dict:
    uso = getattr(resposta, "usage_metadata", None)
    return {
        "tokens_entrada": _quantidade_tokens(getattr(uso, "prompt_token_count", None)),
        "tokens_saida": _quantidade_tokens(getattr(uso, "candidates_token_count", None)),
        "tokens_pensamento": _quantidade_tokens(getattr(uso, "thoughts_token_count", None)),
        "tokens_total": _quantidade_tokens(getattr(uso, "total_token_count", None)),
    }


def _codigo_enum(valor: object) -> str | None:
    if valor is None:
        return None
    codigo = getattr(valor, "value", valor)
    # Códigos de protocolo não podem virar mensagens arbitrárias do provedor.
    if isinstance(codigo, str) and 0 < len(codigo) <= 80 and all(
        caractere.isupper() or caractere.isdigit() or caractere == "_" for caractere in codigo
    ):
        return codigo
    return "DESCONHECIDO"


class ClienteGemini:
    provedor = "gemini"
    simulado = False

    def __init__(self, configuracao: ConfiguracaoGemini):
        if not isinstance(configuracao, ConfiguracaoGemini):
            raise ValueError("É necessário fornecer uma ConfiguracaoGemini validada.")
        self.nome_modelo = configuracao.modelo
        self.chamadas_api = 0
        self._configuracao = configuracao
        self._cliente = None
        self._tipos = None

    def _carregar_cliente(self) -> None:
        self._verificar_habilitacao()
        if self._cliente is not None:
            return
        try:
            from google import genai
            from google.genai import types

            opcoes = types.HttpOptions(
                api_version="v1beta",
                base_url="https://generativelanguage.googleapis.com",
                timeout=self._configuracao.tempo_limite_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
                client_args={"follow_redirects": False},
            )
            self._cliente = genai.Client(
                api_key=self._configuracao.chave_api,
                vertexai=False,
                http_options=opcoes,
            )
            self._tipos = types
        except ImportError:
            raise ErroGeracaoLlm(
                "A geração Gemini requer a dependência opcional google-genai.",
                modelo=self.nome_modelo,
            ) from None
        except Exception:
            raise ErroGeracaoLlm(
                "Não foi possível preparar o cliente Gemini.", modelo=self.nome_modelo,
            ) from None

    def _verificar_habilitacao(self) -> None:
        try:
            verificar_gemini_habilitado()
        except ValueError as erro:
            raise ErroGeracaoLlm(str(erro), modelo=self.nome_modelo, categoria="configuracao") from None

    def gerar(self, prompt: PromptLlm, parametros: ParametrosGeracao) -> RespostaLlm:
        if not isinstance(prompt, PromptLlm) or not isinstance(parametros, ParametrosGeracao):
            raise ValueError("É necessário fornecer PromptLlm e ParametrosGeracao validados.")
        self._verificar_habilitacao()
        quantidade_caracteres = len(prompt.instrucoes) + len(prompt.entrada)
        if quantidade_caracteres > self._configuracao.limite_caracteres_entrada:
            raise ErroGeracaoLlm(
                "O prompt excede o limite local de caracteres; nenhum texto foi truncado ou enviado.",
                modelo=self.nome_modelo,
            )
        self._carregar_cliente()
        try:
            configuracao = self._tipos.GenerateContentConfig(
                system_instruction=prompt.instrucoes,
                temperature=parametros.temperatura,
                max_output_tokens=parametros.limite_tokens_saida,
                candidate_count=1,
                response_mime_type="text/plain",
                automatic_function_calling=self._tipos.AutomaticFunctionCallingConfig(disable=True),
            )
            # Não usa count_tokens, estado, ferramentas, streaming ou reparo da resposta.
            self.chamadas_api += 1
            resposta = self._cliente.models.generate_content(
                model=self.nome_modelo,
                contents=prompt.entrada,
                config=configuracao,
            )
        except Exception as erro:
            codigo = getattr(erro, "code", None)
            codigo = codigo if isinstance(codigo, int) and not isinstance(codigo, bool) and 100 <= codigo <= 599 else None
            # Categoria de telemetria, sem expor a mensagem ou a URL do SDK.
            tipo = type(erro).__name__.lower()
            categoria = (
                "timeout" if isinstance(erro, TimeoutError) or "timeout" in tipo or codigo in (408, 504)
                else "conexao" if isinstance(erro, ConnectionError) or "connect" in tipo
                else "llm"
            )
            sufixo = f" (HTTP {codigo})" if codigo is not None else ""
            raise ErroGeracaoLlm(
                "A chamada Gemini falhou" + sufixo + ".", modelo=self.nome_modelo,
                categoria=categoria, codigo_http=codigo,
                espera_recomendada_segundos=_extrair_espera_recomendada(erro),
            ) from None

        uso = _extrair_uso(resposta)
        modelo = getattr(resposta, "model_version", None)
        modelo = modelo if isinstance(modelo, str) and modelo.strip() else self.nome_modelo
        candidatos = getattr(resposta, "candidates", None) or []
        motivo = _codigo_enum(getattr(candidatos[0], "finish_reason", None)) if len(candidatos) == 1 else None
        dados_erro = {"modelo": modelo, "motivo_finalizacao": motivo, **uso}
        feedback = getattr(resposta, "prompt_feedback", None)
        bloqueio = _codigo_enum(getattr(feedback, "block_reason", None))
        if bloqueio not in (None, "BLOCK_REASON_UNSPECIFIED"):
            raise ErroGeracaoLlm("O Gemini bloqueou a geração do conteúdo.", **dados_erro)
        if len(candidatos) != 1:
            raise ErroGeracaoLlm("O Gemini não retornou um único candidato textual.", **dados_erro)
        if motivo != "STOP":
            mensagem = (
                "A resposta Gemini atingiu o limite de tokens e foi rejeitada como incompleta."
                if motivo == "MAX_TOKENS" else "A resposta Gemini não terminou com sucesso."
            )
            raise ErroGeracaoLlm(mensagem, **dados_erro)
        if getattr(resposta, "automatic_function_calling_history", None):
            raise ErroGeracaoLlm("O Gemini retornou um histórico de ferramentas inesperado.", **dados_erro)
        partes = getattr(getattr(candidatos[0], "content", None), "parts", None) or []
        textos = []
        for parte in partes:
            if any(getattr(parte, campo, None) is not None for campo in (
                "function_call", "function_response", "executable_code", "code_execution_result",
                "inline_data", "file_data",
            )):
                raise ErroGeracaoLlm("O Gemini retornou conteúdo não textual ou ferramentas.", **dados_erro)
            texto = getattr(parte, "text", None)
            if texto is not None and not isinstance(texto, str):
                raise ErroGeracaoLlm("O Gemini retornou um formato de texto inválido.", **dados_erro)
            if texto is not None and not getattr(parte, "thought", False):
                textos.append(texto)
        texto = "".join(textos)
        if not texto.strip():
            raise ErroGeracaoLlm("O Gemini retornou uma resposta textual vazia.", **dados_erro)
        return RespostaLlm(texto=texto, modelo=modelo, motivo_finalizacao=motivo, **uso)

    def encerrar(self) -> None:
        if self._cliente is not None:
            try:
                self._cliente.close()
            except Exception:
                raise OSError("Não foi possível encerrar o cliente Gemini.") from None
            finally:
                self._cliente = None
                self._tipos = None
