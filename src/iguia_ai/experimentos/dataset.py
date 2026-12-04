"""Casos de Cadernos e referências de avaliação mantidos em arquivos distintos."""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from iguia_ai.solicitacoes import SolicitacaoOrientacao, solicitacao_de_dados


def _validar_texto(valor: object, campo: str) -> None:
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(f"{campo} deve ser um texto não vazio.")


def _validar_campos(
    dados: object, campos: set[str], nome: str, opcionais: set[str] | None = None,
) -> None:
    if not isinstance(dados, dict):
        raise ValueError(f"{nome} deve ser um objeto JSON.")
    ausentes = campos - dados.keys()
    extras = dados.keys() - campos - (opcionais or set())
    if ausentes or extras:
        raise ValueError(
            f"Campos inválidos em {nome}: ausentes={sorted(ausentes)}, "
            f"desconhecidos={sorted(extras)}."
        )


@dataclass(frozen=True)
class OrigemCaso:
    documento: str
    referencia: str
    localizacao: str
    caderno_aprovado: bool
    arquivo: str | None = None
    tipo_extracao: str | None = None
    necessita_conferencia_transcricao: bool | None = None

    def __post_init__(self):
        for campo in ("documento", "referencia", "localizacao"):
            _validar_texto(getattr(self, campo), f"origem.{campo}")
        if self.caderno_aprovado is not True:
            raise ValueError("origem.caderno_aprovado deve ser true para os casos deste experimento.")
        for campo in ("arquivo", "tipo_extracao"):
            valor = getattr(self, campo)
            if valor is not None:
                _validar_texto(valor, f"origem.{campo}")
        if self.necessita_conferencia_transcricao is not None and not isinstance(
            self.necessita_conferencia_transcricao, bool,
        ):
            raise ValueError("origem.necessita_conferencia_transcricao deve ser booleano ou null.")


@dataclass(frozen=True)
class CasoExperimento:
    identificador: str
    solicitacao: SolicitacaoOrientacao
    origem: OrigemCaso

    def __post_init__(self):
        _validar_texto(self.identificador, "case_id")
        if not isinstance(self.solicitacao, SolicitacaoOrientacao):
            raise ValueError("O caso deve conter uma SolicitacaoOrientacao validada.")
        if not isinstance(self.origem, OrigemCaso):
            raise ValueError("O caso deve conter uma OrigemCaso preenchida.")


@dataclass(frozen=True)
class ReferenciasCaso:
    identificador: str
    ids_contexto: tuple[str, ...]
    justificativa: str
    hash_corpus_sha256: str

    def __post_init__(self):
        _validar_texto(self.identificador, "case_id")
        _validar_texto(self.justificativa, "justificativa")
        if not isinstance(self.ids_contexto, tuple):
            raise ValueError("As referências devem formar uma tupla de IDs de chunks.")
        for identificador in self.ids_contexto:
            _validar_texto(identificador, "reference_context_ids")
        if not isinstance(self.hash_corpus_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.hash_corpus_sha256,
        ):
            raise ValueError("hash_corpus_sha256 deve ser um SHA-256 completo em minúsculas.")


def _ler_jsonl(caminho: Path) -> Iterator[tuple[int, object]]:
    with caminho.open(encoding="utf-8-sig") as arquivo:
        for numero_linha, linha in enumerate(arquivo, start=1):
            if not linha.strip():
                continue
            try:
                yield numero_linha, json.loads(linha)
            except json.JSONDecodeError as erro:
                raise ValueError(
                    f"JSON inválido em {caminho}, linha {numero_linha}, coluna {erro.colno}."
                ) from erro


def _validar_ids_casos(registros: tuple, nome: str) -> None:
    if not registros:
        raise ValueError(f"{nome} não contém registros.")
    ids = [registro.identificador for registro in registros]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{nome} contém case_id repetido.")


def carregar_casos(caminho: Path) -> tuple[CasoExperimento, ...]:
    casos = []
    for numero_linha, dados in _ler_jsonl(caminho):
        try:
            _validar_campos(dados, {"case_id", "solicitacao", "origem"}, "caso")
            _validar_campos(
                dados["origem"],
                {"documento", "referencia", "localizacao", "caderno_aprovado"}, "origem",
                opcionais={"arquivo", "tipo_extracao", "necessita_conferencia_transcricao"},
            )
            casos.append(CasoExperimento(
                dados["case_id"], solicitacao_de_dados(dados["solicitacao"]),
                OrigemCaso(**dados["origem"]),
            ))
        except ValueError as erro:
            raise ValueError(f"Caso inválido em {caminho}, linha {numero_linha}: {erro}") from erro
    registros = tuple(casos)
    _validar_ids_casos(registros, "O arquivo de casos")
    return registros


def carregar_referencias(caminho: Path) -> tuple[ReferenciasCaso, ...]:
    referencias = []
    for numero_linha, dados in _ler_jsonl(caminho):
        try:
            _validar_campos(
                dados, {"case_id", "reference_context_ids", "justificativa", "hash_corpus_sha256"},
                "referências",
            )
            if not isinstance(dados["reference_context_ids"], list):
                raise ValueError("reference_context_ids deve ser uma lista explícita de IDs de chunks.")
            referencias.append(ReferenciasCaso(
                dados["case_id"], tuple(dados["reference_context_ids"]),
                dados["justificativa"], dados["hash_corpus_sha256"],
            ))
        except ValueError as erro:
            raise ValueError(f"Referências inválidas em {caminho}, linha {numero_linha}: {erro}") from erro
    registros = tuple(referencias)
    _validar_ids_casos(registros, "O arquivo de referências")
    return registros


def validar_dataset(
    casos: tuple[CasoExperimento, ...], referencias: tuple[ReferenciasCaso, ...],
    ids_corpus: tuple[str, ...], hash_corpus: str,
) -> None:
    if any(not isinstance(caso, CasoExperimento) for caso in casos):
        raise ValueError("O dataset deve conter somente casos validados.")
    if any(not isinstance(item, ReferenciasCaso) for item in referencias):
        raise ValueError("O ground truth deve conter somente referências validadas.")
    _validar_ids_casos(casos, "O dataset")
    _validar_ids_casos(referencias, "O ground truth")
    ids_casos = {caso.identificador for caso in casos}
    ids_referencias = {item.identificador for item in referencias}
    if ids_casos != ids_referencias:
        raise ValueError(
            "Casos e referências não correspondem: "
            f"sem referências={sorted(ids_casos - ids_referencias)}, "
            f"sem caso={sorted(ids_referencias - ids_casos)}."
        )
    conhecidos = set(ids_corpus)
    if not conhecidos:
        raise ValueError("O corpus não contém IDs de chunks.")
    for item in referencias:
        if item.hash_corpus_sha256 != hash_corpus:
            raise ValueError(f"O hash do corpus nas referências do caso {item.identificador} diverge.")
        desconhecidos = set(item.ids_contexto) - conhecidos
        if desconhecidos:
            raise ValueError(
                f"IDs de referência desconhecidos no caso {item.identificador}: {sorted(desconhecidos)}."
            )
