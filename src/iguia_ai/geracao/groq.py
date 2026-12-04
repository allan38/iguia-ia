"""Adaptador Groq Chat Completions com uma tentativa textual por invocacao."""

from collections.abc import Mapping
from math import isfinite

from iguia_ai.configuracao.groq import ConfiguracaoGroq
from iguia_ai.geracao.cliente import ErroGeracaoLlm, ParametrosGeracao, PromptLlm, RespostaLlm


def _quantidade_tokens(valor: object) -> int | None:
    if isinstance(valor, int) and not isinstance(valor, bool) and valor >= 0:
        return valor
    return None


def _campo(objeto, nome):
    return objeto.get(nome) if isinstance(objeto, Mapping) else getattr(objeto, nome, None)


def _extrair_uso(resposta) -> dict:
    uso = getattr(resposta, "usage", None)
    conclusao = _quantidade_tokens(_campo(uso, "completion_tokens"))
    detalhes = _campo(uso, "completion_tokens_details")
    pensamento = _quantidade_tokens(_campo(detalhes, "reasoning_tokens"))
    # O detalhe de raciocinio e uma parcela da conclusao, nao uma parcela extra.
    saida = conclusao
    if conclusao is not None and pensamento is not None:
        if pensamento > conclusao:
            raise ErroGeracaoLlm(
                "O Groq retornou contagens de tokens inconsistentes.",
                modelo=getattr(resposta, "model", None) or "groq",
                tokens_entrada=_quantidade_tokens(_campo(uso, "prompt_tokens")),
                tokens_pensamento=pensamento,
                tokens_total=_quantidade_tokens(_campo(uso, "total_tokens")),
            )
        saida = conclusao - pensamento
    return {
        "tokens_entrada": _quantidade_tokens(_campo(uso, "prompt_tokens")),
        "tokens_saida": saida,
        # A ausencia de uma parcela de raciocinio nao comprova consumo zero.
        "tokens_pensamento": pensamento,
        "tokens_total": _quantidade_tokens(_campo(uso, "total_tokens")),
    }


def _espera_recomendada(erro) -> float | None:
    cabecalhos = getattr(getattr(erro, "response", None), "headers", None)
    if not isinstance(cabecalhos, Mapping):
        return None
    valor = cabecalhos.get("Retry-After", cabecalhos.get("retry-after"))
    if isinstance(valor, bool) or not isinstance(valor, (str, int, float)):
        return None
    try:
        segundos = float(valor)
    except (ValueError, OverflowError):
        return None
    return segundos if isfinite(segundos) and segundos >= 0 else None


def _motivo_finalizacao(valor: object) -> str | None:
    if not isinstance(valor, str):
        return None
    motivos = {
        "stop": "STOP", "length": "MAX_TOKENS", "tool_calls": "TOOL_CALLS",
        "function_call": "FUNCTION_CALL", "content_filter": "CONTENT_FILTER",
    }
    return motivos.get(valor, "DESCONHECIDO")


class ClienteGroq:
    provedor = "groq"
    simulado = False

    def __init__(self, configuracao: ConfiguracaoGroq):
        if not isinstance(configuracao, ConfiguracaoGroq):
            raise ValueError("E necessario fornecer uma ConfiguracaoGroq validada.")
        self.nome_modelo = configuracao.modelo
        self.chamadas_api = 0
        self._configuracao = configuracao
        self._cliente = None

    @property
    def parametros_publicos(self) -> dict:
        return {
            "incluir_raciocinio": self._configuracao.incluir_raciocinio,
            "esforco_raciocinio": self._configuracao.esforco_raciocinio,
        }

    def _carregar_cliente(self) -> None:
        if self._cliente is not None:
            return
        try:
            from groq import Groq

            self._cliente = Groq(
                api_key=self._configuracao.chave_api,
                base_url="https://api.groq.com",
                timeout=self._configuracao.tempo_limite_ms / 1000,
                max_retries=0,
            )
        except ImportError:
            raise ErroGeracaoLlm(
                "A geracao Groq requer a dependencia opcional groq.", modelo=self.nome_modelo,
            ) from None
        except Exception:
            raise ErroGeracaoLlm(
                "Nao foi possivel preparar o cliente Groq.", modelo=self.nome_modelo,
            ) from None

    def gerar(self, prompt: PromptLlm, parametros: ParametrosGeracao) -> RespostaLlm:
        if not isinstance(prompt, PromptLlm) or not isinstance(parametros, ParametrosGeracao):
            raise ValueError("E necessario fornecer PromptLlm e ParametrosGeracao validados.")
        if parametros.temperatura > 2:
            raise ValueError("A temperatura Groq deve estar entre zero e dois.")
        if len(prompt.instrucoes) + len(prompt.entrada) > self._configuracao.limite_caracteres_entrada:
            raise ErroGeracaoLlm(
                "O prompt excede o limite local de caracteres; nenhum texto foi truncado ou enviado.",
                modelo=self.nome_modelo,
            )
        self._carregar_cliente()
        opcoes_raciocinio = {}
        if self.nome_modelo.startswith("openai/gpt-oss-") or self._configuracao.esforco_raciocinio is not None:
            opcoes_raciocinio["include_reasoning"] = self._configuracao.incluir_raciocinio
            if self._configuracao.esforco_raciocinio is not None:
                opcoes_raciocinio["reasoning_effort"] = self._configuracao.esforco_raciocinio
        try:
            self.chamadas_api += 1
            resposta = self._cliente.chat.completions.create(
                model=self.nome_modelo,
                messages=[
                    {"role": "system", "content": prompt.instrucoes},
                    {"role": "user", "content": prompt.entrada},
                ],
                temperature=parametros.temperatura,
                max_completion_tokens=parametros.limite_tokens_saida,
                n=1,
                stream=False,
                response_format={"type": "text"},
                **opcoes_raciocinio,
            )
        except Exception as erro:
            codigo = getattr(erro, "status_code", None)
            codigo = codigo if isinstance(codigo, int) and not isinstance(codigo, bool) and 100 <= codigo <= 599 else None
            tipo = type(erro).__name__.lower()
            categoria = (
                "timeout" if isinstance(erro, TimeoutError) or "timeout" in tipo or codigo in (408, 504)
                else "conexao" if isinstance(erro, ConnectionError) or "connect" in tipo
                else "llm"
            )
            sufixo = f" (HTTP {codigo})" if codigo is not None else ""
            raise ErroGeracaoLlm(
                "A chamada Groq falhou" + sufixo + ".", modelo=self.nome_modelo,
                codigo_http=codigo, categoria=categoria,
                espera_recomendada_segundos=_espera_recomendada(erro),
            ) from None

        uso = _extrair_uso(resposta)
        modelo = getattr(resposta, "model", None)
        modelo = modelo if isinstance(modelo, str) and modelo.strip() else self.nome_modelo
        alternativas = getattr(resposta, "choices", None)
        if not isinstance(alternativas, list) or len(alternativas) != 1:
            raise ErroGeracaoLlm("O Groq nao retornou uma unica resposta textual.", modelo=modelo, **uso)
        alternativa = alternativas[0]
        motivo = _motivo_finalizacao(getattr(alternativa, "finish_reason", None))
        dados_erro = {"modelo": modelo, "motivo_finalizacao": motivo, **uso}
        if motivo != "STOP":
            mensagem = (
                "A resposta Groq atingiu o limite de tokens e foi rejeitada como incompleta."
                if motivo == "MAX_TOKENS" else "A resposta Groq nao terminou com sucesso."
            )
            raise ErroGeracaoLlm(mensagem, **dados_erro)
        mensagem = getattr(alternativa, "message", None)
        if getattr(mensagem, "tool_calls", None) or getattr(mensagem, "function_call", None):
            raise ErroGeracaoLlm("O Groq retornou ferramentas inesperadas.", **dados_erro)
        if getattr(mensagem, "refusal", None):
            raise ErroGeracaoLlm("O Groq recusou a geracao do conteudo.", **dados_erro)
        texto = getattr(mensagem, "content", None)
        if not isinstance(texto, str) or not texto.strip():
            raise ErroGeracaoLlm("O Groq nao retornou um texto nao vazio valido.", **dados_erro)
        return RespostaLlm(texto=texto, modelo=modelo, motivo_finalizacao=motivo, **uso)

    def encerrar(self) -> None:
        if self._cliente is not None:
            try:
                self._cliente.close()
            except Exception:
                raise OSError("Nao foi possivel encerrar o cliente Groq.") from None
            finally:
                self._cliente = None
