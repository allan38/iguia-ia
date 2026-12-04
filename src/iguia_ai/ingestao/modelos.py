from dataclasses import dataclass
from enum import StrEnum


class TipoBloco(StrEnum):
    SECAO = "SECAO"
    ARTIGO = "ARTIGO"
    INCISO = "INCISO"
    ALINEA = "ALINEA"
    ITEM = "ITEM"
    PARAGRAFO = "PARAGRAFO"
    INTRODUCAO = "INTRODUCAO"
    TOPICO = "TOPICO"


@dataclass(frozen=True)
class ConteudoPagina:
    fonte: str
    numero_pagina: int
    texto: str


@dataclass(frozen=True)
class FragmentoPagina:
    numero_pagina: int
    texto: str


@dataclass(frozen=True)
class SecaoDocumento:
    fonte: str
    id_secao: str
    fragmentos: tuple[FragmentoPagina, ...]
    titulo: str | None = None

    @property
    def pagina_inicio(self) -> int:
        return self.fragmentos[0].numero_pagina

    @property
    def pagina_fim(self) -> int:
        return self.fragmentos[-1].numero_pagina

    @property
    def texto(self) -> str:
        return "\n".join(
            fragmento.texto
            for fragmento in self.fragmentos
        )


@dataclass(frozen=True)
class BlocoEstrutural:
    fonte: str
    tipo_bloco: TipoBloco
    identificador: str
    identificador_pai: str
    pagina_inicio: int
    pagina_fim: int
    texto: str
    fragmentos: tuple[FragmentoPagina, ...] = ()


@dataclass(frozen=True)
class Chunk:
    id_chunk: str
    fonte: str
    caminho_estrutural: str
    tipo_bloco: TipoBloco
    pagina_inicio: int
    pagina_fim: int
    conteudo: str
    texto_recuperacao: str
    fragmentos: tuple[FragmentoPagina, ...] = ()
    fragmentos_contexto: tuple[FragmentoPagina, ...] = ()
