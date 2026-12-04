"""Contrato mínimo de geração, independente do provedor ou modelo de LLM."""

from dataclasses import dataclass
from math import isfinite
from typing import Protocol


def _validar_texto(texto: object, campo: str) -> None:
    if not isinstance(texto, str) or not texto.strip():
        raise ValueError(f"{campo} deve ser um texto não vazio.")


def _validar_tokens(quantidade: int | None, campo: str) -> None:
    if quantidade is not None and (
        not isinstance(quantidade, int) or isinstance(quantidade, bool) or quantidade < 0
    ):
        raise ValueError(f"{campo} deve ser um inteiro não negativo ou None.")


@dataclass(frozen=True)
class PromptLlm:
    finalidade: str
    versao: str
    instrucoes: str
    entrada: str

    def __post_init__(self):
        for campo in ("finalidade", "versao", "instrucoes", "entrada"):
            _validar_texto(getattr(self, campo), campo)


@dataclass(frozen=True)
class ParametrosGeracao:
    temperatura: float = 0.0
    limite_tokens_saida: int = 1024

    def __post_init__(self):
        if (
            not isinstance(self.temperatura, (int, float))
            or isinstance(self.temperatura, bool)
            or not isfinite(self.temperatura)
            or self.temperatura < 0
        ):
            raise ValueError("temperatura deve ser um número finito não negativo.")
        if (
            not isinstance(self.limite_tokens_saida, int)
            or isinstance(self.limite_tokens_saida, bool)
            or self.limite_tokens_saida < 1
        ):
            raise ValueError("limite_tokens_saida deve ser um inteiro positivo.")


@dataclass(frozen=True)
class RespostaLlm:
    texto: str
    modelo: str
    tokens_entrada: int | None = None
    tokens_saida: int | None = None
    tokens_pensamento: int | None = 0
    tokens_total: int | None = None
    motivo_finalizacao: str | None = None

    def __post_init__(self):
        _validar_texto(self.texto, "texto")
        _validar_texto(self.modelo, "modelo")
        for campo in ("tokens_entrada", "tokens_saida", "tokens_pensamento", "tokens_total"):
            _validar_tokens(getattr(self, campo), campo)
        if self.motivo_finalizacao is not None:
            _validar_texto(self.motivo_finalizacao, "motivo_finalizacao")


class ErroGeracaoLlm(RuntimeError):
    """Falha com consumo já informado, mesmo quando não há resposta utilizável."""

    def __init__(
        self, mensagem: str, *, modelo: str, tokens_entrada: int | None = None,
        tokens_saida: int | None = None, tokens_pensamento: int | None = None,
        tokens_total: int | None = None, motivo_finalizacao: str | None = None,
        categoria: str | None = None,
        codigo_http: int | None = None,
        espera_recomendada_segundos: float | None = None,
    ):
        _validar_texto(mensagem, "mensagem")
        _validar_texto(modelo, "modelo")
        for campo, quantidade in (
            ("tokens_entrada", tokens_entrada), ("tokens_saida", tokens_saida),
            ("tokens_pensamento", tokens_pensamento), ("tokens_total", tokens_total),
        ):
            _validar_tokens(quantidade, campo)
            setattr(self, campo, quantidade)
        if motivo_finalizacao is not None:
            _validar_texto(motivo_finalizacao, "motivo_finalizacao")
        if codigo_http is not None and (
            not isinstance(codigo_http, int) or isinstance(codigo_http, bool)
            or not 100 <= codigo_http <= 599
        ):
            raise ValueError("codigo_http deve ser um inteiro entre 100 e 599 ou None.")
        espera = None
        if espera_recomendada_segundos is not None:
            if not isinstance(espera_recomendada_segundos, (int, float)) or isinstance(espera_recomendada_segundos, bool):
                raise ValueError("espera_recomendada_segundos deve ser um número finito não negativo ou None.")
            try:
                espera = float(espera_recomendada_segundos)
            except OverflowError:
                raise ValueError("espera_recomendada_segundos deve ser um número finito não negativo ou None.") from None
            if not isfinite(espera) or espera < 0:
                raise ValueError("espera_recomendada_segundos deve ser um número finito não negativo ou None.")
        self.modelo = modelo
        self.motivo_finalizacao = motivo_finalizacao
        self.categoria = categoria
        self.codigo_http = codigo_http
        self.espera_recomendada_segundos = espera
        super().__init__(mensagem)


class ClienteLlm(Protocol):
    """Uma invocação por tentativa; adaptadores expõem consumo e evitam retentativas ocultas."""

    nome_modelo: str
    simulado: bool

    def gerar(self, prompt: PromptLlm, parametros: ParametrosGeracao) -> RespostaLlm:
        ...
