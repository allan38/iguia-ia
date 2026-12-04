"""Dados de caderno e seção recebidos do domínio, sem descrições normativas externas."""

import json
from dataclasses import dataclass
from pathlib import Path

from iguia_ai.catalogo_requisitos import EspecieIg, RequisitoNormativo, obter_requisito


def _validar_texto(valor: object, campo: str) -> None:
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(f"{campo} deve ser um texto não vazio.")


@dataclass(frozen=True)
class DadosCaderno:
    titulo: str
    especie_ig: EspecieIg
    produto_servico: str

    def __post_init__(self):
        _validar_texto(self.titulo, "caderno.titulo")
        _validar_texto(self.produto_servico, "caderno.produto_servico")
        if not isinstance(self.especie_ig, str) or self.especie_ig not in ("IP", "DO"):
            raise ValueError("caderno.especie_ig deve ser IP ou DO.")
        object.__setattr__(self, "especie_ig", EspecieIg(self.especie_ig))


@dataclass(frozen=True)
class DadosSecao:
    titulo: str
    conteudo: str
    requisitos_normativos: tuple[RequisitoNormativo, ...]

    def __post_init__(self):
        _validar_texto(self.titulo, "secao.titulo")
        _validar_texto(self.conteudo, "secao.conteudo")
        if not isinstance(self.requisitos_normativos, tuple):
            raise ValueError("secao.requisitos_normativos deve ser uma tupla de RequisitoNormativo.")
        requisitos = []
        for identificador in self.requisitos_normativos:
            if not isinstance(identificador, str):
                raise ValueError("Cada requisito deve ser um identificador textual do enum RequisitoNormativo.")
            try:
                requisitos.append(RequisitoNormativo(identificador))
            except ValueError as erro:
                permitidos = ", ".join(item.value for item in RequisitoNormativo)
                raise ValueError(
                    f"Requisito normativo desconhecido: {identificador}. Permitidos: {permitidos}."
                ) from erro
        if len(set(requisitos)) != len(requisitos):
            raise ValueError("Os requisitos normativos da seção não podem se repetir.")
        object.__setattr__(self, "requisitos_normativos", tuple(requisitos))


@dataclass(frozen=True)
class SolicitacaoOrientacao:
    caderno: DadosCaderno
    secao: DadosSecao

    def __post_init__(self):
        if not isinstance(self.caderno, DadosCaderno):
            raise ValueError("caderno deve conter DadosCaderno validados.")
        if not isinstance(self.secao, DadosSecao):
            raise ValueError("secao deve conter DadosSecao validados.")
        for requisito in self.secao.requisitos_normativos:
            entrada = obter_requisito(requisito)
            if self.caderno.especie_ig not in entrada.especies_aplicaveis:
                raise ValueError(
                    f"O requisito {requisito.value} não se aplica à espécie {self.caderno.especie_ig.value}."
                )


def _validar_campos(dados: object, campos: set[str], nome: str) -> None:
    if not isinstance(dados, dict) or any(not isinstance(chave, str) for chave in dados):
        raise ValueError(f"{nome} deve ser um objeto com nomes de campos textuais.")
    ausentes = campos - dados.keys()
    if ausentes:
        raise ValueError(f"Campos obrigatórios ausentes em {nome}: {', '.join(sorted(ausentes))}.")
    desconhecidos = dados.keys() - campos
    if desconhecidos:
        raise ValueError(f"Campos desconhecidos em {nome}: {', '.join(sorted(desconhecidos))}.")


def solicitacao_de_dados(dados: dict) -> SolicitacaoOrientacao:
    """Valida o DTO local; descrições vêm somente do catálogo interno."""
    _validar_campos(dados, {"caderno", "secao"}, "solicitação")
    _validar_campos(dados["caderno"], {"titulo", "especie_ig", "produto_servico"}, "caderno")
    _validar_campos(dados["secao"], {"titulo", "conteudo", "requisitos_normativos"}, "seção")
    requisitos = dados["secao"]["requisitos_normativos"]
    if not isinstance(requisitos, list):
        raise ValueError("secao.requisitos_normativos deve ser uma lista, inclusive quando vazia.")
    return SolicitacaoOrientacao(
        caderno=DadosCaderno(**dados["caderno"]),
        secao=DadosSecao(
            titulo=dados["secao"]["titulo"], conteudo=dados["secao"]["conteudo"],
            requisitos_normativos=tuple(requisitos),
        ),
    )


def carregar_solicitacao(caminho: Path) -> SolicitacaoOrientacao:
    """Lê JSON UTF-8, aceitando o BOM produzido por alguns editores no Windows."""
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as erro:
        raise ValueError(
            f"JSON inválido em {caminho}: linha {erro.lineno}, coluna {erro.colno}."
        ) from erro
    return solicitacao_de_dados(dados)
