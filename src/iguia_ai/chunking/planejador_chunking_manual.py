from iguia_ai.chunking.decisao_chunking import (
    AcaoChunking,
    DecisaoChunking,
)
from iguia_ai.ingestao.modelos import BlocoEstrutural


class PlanejadorChunkingManual:

    def __init__(
        self,
        max_palavras: int = 350
    ):
        self.max_palavras = max_palavras

    def planejar(
        self,
        blocos: list[BlocoEstrutural]
    ) -> list[DecisaoChunking]:

        decisoes: list[DecisaoChunking] = []

        for bloco in blocos:

            quantidade_palavras = self._contar_palavras(
                bloco.texto
            )

            if quantidade_palavras <= self.max_palavras:
                acao = AcaoChunking.DIRETO
            else:
                acao = AcaoChunking.PRECISA_SUBDIVISAO

            decisoes.append(
                DecisaoChunking(
                    bloco=bloco,
                    quantidade_palavras=quantidade_palavras,
                    acao=acao
                )
            )

        return decisoes

    @staticmethod
    def _contar_palavras(
        texto: str
    ) -> int:

        return len(
            texto.split()
        )