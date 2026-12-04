"""Descrições breves dos requisitos do domínio; evidências vêm dos documentos recuperados."""

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Mapping


VERSAO_CATALOGO = "2"


class EspecieIg(StrEnum):
    IP = "IP"
    DO = "DO"


class RequisitoNormativo(StrEnum):
    NOME_GEOGRAFICO = "NOME_GEOGRAFICO"
    DESCRICAO_PRODUTO = "DESCRICAO_PRODUTO"
    DELIMITACAO_AREA = "DELIMITACAO_AREA"
    PROCESSO_IP = "PROCESSO_IP"
    CARACTERISTICAS_DO = "CARACTERISTICAS_DO"
    MECANISMO_CONTROLE = "MECANISMO_CONTROLE"
    CONDICOES_USO = "CONDICOES_USO"
    SANCOES = "SANCOES"


@dataclass(frozen=True)
class EntradaCatalogoRequisito:
    identificador: RequisitoNormativo
    descricao_semantica: str
    especies_aplicaveis: tuple[EspecieIg, ...]

    def __post_init__(self):
        if not isinstance(self.identificador, RequisitoNormativo):
            raise ValueError("O identificador do catálogo deve ser um RequisitoNormativo.")
        if not isinstance(self.descricao_semantica, str) or not self.descricao_semantica.strip():
            raise ValueError("A descrição semântica deve ser um texto não vazio.")
        if (
            not isinstance(self.especies_aplicaveis, tuple)
            or not self.especies_aplicaveis
            or any(not isinstance(especie, EspecieIg) for especie in self.especies_aplicaveis)
        ):
            raise ValueError("especies_aplicaveis deve ser uma tupla não vazia de EspecieIg.")


# Espécies aplicáveis validam compatibilidade; somente a descrição enriquece a consulta.
CATALOGO_REQUISITOS: Mapping[RequisitoNormativo, EntradaCatalogoRequisito] = MappingProxyType({
    RequisitoNormativo.NOME_GEOGRAFICO: EntradaCatalogoRequisito(
        identificador=RequisitoNormativo.NOME_GEOGRAFICO,
        descricao_semantica=(
            "Identificação do nome geográfico ou gentílico que designa a região e será objeto "
            "da proteção da Indicação Geográfica."
        ),
        especies_aplicaveis=(EspecieIg.IP, EspecieIg.DO),
    ),
    RequisitoNormativo.DESCRICAO_PRODUTO: EntradaCatalogoRequisito(
        identificador=RequisitoNormativo.DESCRICAO_PRODUTO,
        descricao_semantica=(
            "Descrição do produto ou serviço associado à IG, incluindo sua natureza, "
            "características e particularidades."
        ),
        especies_aplicaveis=(EspecieIg.IP, EspecieIg.DO),
    ),
    RequisitoNormativo.DELIMITACAO_AREA: EntradaCatalogoRequisito(
        identificador=RequisitoNormativo.DELIMITACAO_AREA,
        descricao_semantica=(
            "Descrição da área geográfica abrangida pela IG, seus limites territoriais e "
            "sua correspondência com a delimitação oficial."
        ),
        especies_aplicaveis=(EspecieIg.IP, EspecieIg.DO),
    ),
    RequisitoNormativo.PROCESSO_IP: EntradaCatalogoRequisito(
        identificador=RequisitoNormativo.PROCESSO_IP,
        descricao_semantica=(
            "Descrição do processo de extração, produção, fabricação ou prestação do serviço "
            "pelo qual o nome geográfico se tornou conhecido."
        ),
        especies_aplicaveis=(EspecieIg.IP,),
    ),
    RequisitoNormativo.CARACTERISTICAS_DO: EntradaCatalogoRequisito(
        identificador=RequisitoNormativo.CARACTERISTICAS_DO,
        descricao_semantica=(
            "Descrição das qualidades ou características do produto ou serviço decorrentes "
            "do meio geográfico, incluindo fatores naturais e humanos e o processo de "
            "obtenção ou prestação."
        ),
        especies_aplicaveis=(EspecieIg.DO,),
    ),
    RequisitoNormativo.MECANISMO_CONTROLE: EntradaCatalogoRequisito(
        identificador=RequisitoNormativo.MECANISMO_CONTROLE,
        descricao_semantica=(
            "Descrição dos mecanismos utilizados para verificar o cumprimento das "
            "especificações pelos produtores ou prestadores de serviços e pelos produtos "
            "ou serviços."
        ),
        especies_aplicaveis=(EspecieIg.IP, EspecieIg.DO),
    ),
    RequisitoNormativo.CONDICOES_USO: EntradaCatalogoRequisito(
        identificador=RequisitoNormativo.CONDICOES_USO,
        descricao_semantica=(
            "Definição das condições, obrigações e proibições relacionadas ao direito de "
            "utilização da Indicação Geográfica."
        ),
        especies_aplicaveis=(EspecieIg.IP, EspecieIg.DO),
    ),
    RequisitoNormativo.SANCOES: EntradaCatalogoRequisito(
        identificador=RequisitoNormativo.SANCOES,
        descricao_semantica=(
            "Descrição das eventuais sanções aplicáveis ao descumprimento das condições "
            "e proibições de uso da Indicação Geográfica."
        ),
        especies_aplicaveis=(EspecieIg.IP, EspecieIg.DO),
    ),
})


def obter_requisito(requisito: RequisitoNormativo) -> EntradaCatalogoRequisito:
    """Obtém a descrição e a compatibilidade de um identificador validado pelo domínio."""
    if not isinstance(requisito, RequisitoNormativo):
        raise ValueError("É necessário fornecer um valor do enum RequisitoNormativo.")
    return CATALOGO_REQUISITOS[requisito]
