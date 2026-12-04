import re
from dataclasses import dataclass, field

from iguia_ai.ingestao.modelos import (
    TipoBloco,
    SecaoDocumento,
    FragmentoPagina,
    BlocoEstrutural,
)


PADRAO_INCISO = re.compile(
    r"^[ \t]*(?P<rotulo>[IVXLCDM]+)\s*[–—-]\s*(?P<conteudo>.*)$"
)

PADRAO_ALINEA = re.compile(
    r"^[ \t]*(?P<rotulo>[a-z])\)\s*(?P<conteudo>.*)$"
)

PADRAO_ITEM = re.compile(
    r"^[ \t]*(?P<rotulo>\d+)\.\s+(?P<conteudo>.*)$"
)

PADRAO_PARAGRAFO = re.compile(
    r"^[ \t]*§\s*(?P<rotulo>\d+)º?\s*(?P<conteudo>.*)$"
)

PADRAO_PARAGRAFO_UNICO = re.compile(
    r"^[ \t]*Parágrafo único\.\s*(?P<conteudo>.*)$"
)


@dataclass
class _ConstrutorBloco:
    fonte: str
    tipo_bloco: TipoBloco
    identificador: str
    identificador_pai: str
    pagina_inicio: int
    pagina_fim: int
    fragmentos: list[FragmentoPagina] = field(default_factory=list)

    def adicionar(
        self,
        texto: str,
        numero_pagina: int
    ) -> None:

        texto_limpo = texto.strip()

        if texto_limpo:
            if self.fragmentos and self.fragmentos[-1].numero_pagina == numero_pagina:
                anterior = self.fragmentos[-1]
                self.fragmentos[-1] = FragmentoPagina(
                    numero_pagina, f"{anterior.texto}\n{texto_limpo}"
                )
            else:
                self.fragmentos.append(FragmentoPagina(numero_pagina, texto_limpo))

        self.pagina_fim = numero_pagina

    def construir(self) -> BlocoEstrutural:

        return BlocoEstrutural(
            fonte=self.fonte,
            tipo_bloco=self.tipo_bloco,
            identificador=self.identificador,
            identificador_pai=self.identificador_pai,
            pagina_inicio=self.pagina_inicio,
            pagina_fim=self.pagina_fim,
            texto=" ".join(
                linha.strip()
                for fragmento in self.fragmentos
                for linha in fragmento.texto.splitlines()
            ).strip(),
            fragmentos=tuple(self.fragmentos),
        )


class ParserEstruturalPortaria:

    def parse(
        self,
        secao: SecaoDocumento
    ) -> list[BlocoEstrutural]:

        blocos: list[BlocoEstrutural] = []

        id_artigo = self._normalizar_id_artigo(
            secao.id_secao
        )

        inciso_atual: str | None = None
        alinea_atual: str | None = None
        paragrafo_atual: str | None = None

        bloco_atual: _ConstrutorBloco | None = None

        for fragmento in secao.fragmentos:

            for linha_original in fragmento.texto.splitlines():

                linha = linha_original.rstrip()

                if not linha.strip():
                    continue

                # A própria linha do artigo não vira
                # BlocoEstrutural aqui.
                if linha.lstrip().startswith("Art."):
                    continue

                correspondencia_inciso = PADRAO_INCISO.match(linha)

                if correspondencia_inciso:

                    bloco_atual = self._fechar_bloco_atual(
                        bloco_atual,
                        blocos
                    )

                    inciso = correspondencia_inciso.group("rotulo")

                    alinea_atual = None

                    identificador_pai = paragrafo_atual or id_artigo
                    identificador = (
                        f"{identificador_pai}.{inciso}"
                    )
                    inciso_atual = identificador

                    bloco_atual = _ConstrutorBloco(
                        fonte=secao.fonte,
                        tipo_bloco=TipoBloco.INCISO,
                        identificador=identificador,
                        identificador_pai=identificador_pai,
                        pagina_inicio=fragmento.numero_pagina,
                        pagina_fim=fragmento.numero_pagina,
                    )

                    bloco_atual.adicionar(
                        correspondencia_inciso.group("conteudo"),
                        fragmento.numero_pagina
                    )

                    continue

                correspondencia_alinea = PADRAO_ALINEA.match(linha)

                if correspondencia_alinea:

                    bloco_atual = self._fechar_bloco_atual(
                        bloco_atual,
                        blocos
                    )

                    alinea = correspondencia_alinea.group("rotulo")

                    identificador_pai = inciso_atual or paragrafo_atual or id_artigo

                    identificador = (
                        f"{identificador_pai}.{alinea}"
                    )
                    alinea_atual = identificador

                    bloco_atual = _ConstrutorBloco(
                        fonte=secao.fonte,
                        tipo_bloco=TipoBloco.ALINEA,
                        identificador=identificador,
                        identificador_pai=identificador_pai,
                        pagina_inicio=fragmento.numero_pagina,
                        pagina_fim=fragmento.numero_pagina,
                    )

                    bloco_atual.adicionar(
                        correspondencia_alinea.group("conteudo"),
                        fragmento.numero_pagina
                    )

                    continue

                correspondencia_item = PADRAO_ITEM.match(linha)

                if correspondencia_item:

                    bloco_atual = self._fechar_bloco_atual(
                        bloco_atual,
                        blocos
                    )

                    item = correspondencia_item.group("rotulo")

                    identificador_pai = (
                        alinea_atual or inciso_atual or paragrafo_atual or id_artigo
                    )

                    identificador = (
                        f"{identificador_pai}.{item}"
                    )

                    bloco_atual = _ConstrutorBloco(
                        fonte=secao.fonte,
                        tipo_bloco=TipoBloco.ITEM,
                        identificador=identificador,
                        identificador_pai=identificador_pai,
                        pagina_inicio=fragmento.numero_pagina,
                        pagina_fim=fragmento.numero_pagina,
                    )

                    bloco_atual.adicionar(
                        correspondencia_item.group("conteudo"),
                        fragmento.numero_pagina
                    )

                    continue

                correspondencia_paragrafo = PADRAO_PARAGRAFO.match(
                    linha
                )
                correspondencia_unico = PADRAO_PARAGRAFO_UNICO.match(linha)

                if correspondencia_paragrafo or correspondencia_unico:

                    bloco_atual = self._fechar_bloco_atual(
                        bloco_atual,
                        blocos
                    )

                    paragrafo = (
                        correspondencia_paragrafo.group("rotulo")
                        if correspondencia_paragrafo else "unico"
                    )

                    # Parágrafos são filhos diretamente
                    # do artigo.
                    inciso_atual = None
                    alinea_atual = None

                    identificador = (
                        f"{id_artigo}.§{paragrafo}"
                    )
                    paragrafo_atual = identificador

                    bloco_atual = _ConstrutorBloco(
                        fonte=secao.fonte,
                        tipo_bloco=TipoBloco.PARAGRAFO,
                        identificador=identificador,
                        identificador_pai=id_artigo,
                        pagina_inicio=fragmento.numero_pagina,
                        pagina_fim=fragmento.numero_pagina,
                    )

                    bloco_atual.adicionar(
                        (correspondencia_paragrafo or correspondencia_unico).group("conteudo"),
                        fragmento.numero_pagina
                    )

                    continue

                # Se não encontramos um novo marcador,
                # é continuação do bloco atual.
                if bloco_atual is not None:

                    bloco_atual.adicionar(
                        linha,
                        fragmento.numero_pagina
                    )

        self._fechar_bloco_atual(
            bloco_atual,
            blocos
        )

        if len({bloco.identificador for bloco in blocos}) != len(blocos):
            raise ValueError(f"Identificadores estruturais repetidos em {secao.id_secao}.")
        return blocos

    @staticmethod
    def _fechar_bloco_atual(
        bloco_atual: _ConstrutorBloco | None,
        blocos: list[BlocoEstrutural]
    ) -> None:

        if bloco_atual is not None:
            blocos.append(
                bloco_atual.construir()
            )

        return None

    @staticmethod
    def _normalizar_id_artigo(
        id_secao: str
    ) -> str:

        return (
            id_secao
            .rstrip(".")
            .replace(" ", "")
        )
