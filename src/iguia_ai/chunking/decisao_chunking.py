from dataclasses import dataclass
from enum import StrEnum

from iguia_ai.ingestao.modelos import BlocoEstrutural


class AcaoChunking(StrEnum):
    DIRETO = "DIRETO"
    PRECISA_SUBDIVISAO = "PRECISA_SUBDIVISAO"


@dataclass(frozen=True)
class DecisaoChunking:
    bloco: BlocoEstrutural
    quantidade_palavras: int
    acao: AcaoChunking