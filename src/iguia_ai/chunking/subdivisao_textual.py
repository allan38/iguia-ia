"""Divisão determinística; não calcula embeddings nem similaridade semântica."""
import re
from dataclasses import replace

from iguia_ai.ingestao.fragmentos import recortar_fragmentos
from iguia_ai.ingestao.modelos import BlocoEstrutural


# Marcadores editoriais reutilizáveis. Linhas comuns do PDF não são cortes.
PADRAO_ITEM = re.compile(
    r"^[ \t]*(?:[a-z]\)|[ivxlcdm]+\)|[IVXLCDM]+\s*[–—-]|"
    r"\d+[.)]\s+|[•●▪–—-]\s+)", re.MULTILINE,
)
PADRAO_PARAGRAFO = re.compile(r"\n[ \t]*\n+")
PADRAO_FIM_SENTENCA = re.compile(r"[.!?][\"”’')\]]*\s+")
PADRAO_ABREVIACAO = re.compile(
    r"\b(?:arts?|n|no|nos|p|pp|ex|etc|fig|dr|dra|sr|sra|inc|incs)\.$",
    re.IGNORECASE,
)


class SubdivisorTextual:
    def __init__(self, max_palavras: int = 350):
        if max_palavras < 1:
            raise ValueError("O limite de palavras deve ser positivo.")
        self.max_palavras = max_palavras

    def subdividir(self, bloco: BlocoEstrutural) -> list[BlocoEstrutural]:
        if len(bloco.texto.split()) <= self.max_palavras:
            return [bloco]
        if not bloco.fragmentos:
            raise ValueError(f"{bloco.identificador}: fragmentos de página ausentes.")
        texto = "\n".join(fragmento.texto for fragmento in bloco.fragmentos)
        if texto.split() != bloco.texto.split():
            raise ValueError(f"{bloco.identificador}: texto e fragmentos inconsistentes.")

        # Primeiro parágrafos e marcadores de itens; depois sentenças somente
        # nos trechos de prosa grandes. Um item grande fica como pendência.
        inicios = {0}
        inicios.update(c.start() for c in PADRAO_ITEM.finditer(texto))
        inicios.update(c.end() for c in PADRAO_PARAGRAFO.finditer(texto))
        limites = sorted(inicios) + [len(texto)]
        unidades = []
        for inicio, fim in zip(limites, limites[1:]):
            trecho = texto[inicio:fim]
            if not trecho.strip():
                continue
            if len(trecho.split()) > self.max_palavras and not PADRAO_ITEM.match(trecho):
                cortes = [inicio] + self._fins_sentencas(texto, inicio, fim) + [fim]
                unidades.extend(zip(cortes, cortes[1:]))
            else:
                unidades.append((inicio, fim))

        # Agrupa unidades vizinhas sem sobreposição. Não mistura seções.
        grupos = []
        inicio_grupo = None
        fim_grupo = 0
        palavras_grupo = 0
        for inicio, fim in unidades:
            palavras = len(texto[inicio:fim].split())
            if not palavras:
                continue
            if inicio_grupo is not None and palavras_grupo + palavras > self.max_palavras:
                grupos.append((inicio_grupo, fim_grupo))
                inicio_grupo = None
                palavras_grupo = 0
            if inicio_grupo is None:
                inicio_grupo = inicio
            fim_grupo = fim
            palavras_grupo += palavras
        if inicio_grupo is not None:
            grupos.append((inicio_grupo, fim_grupo))
        if len(grupos) <= 1:
            return [bloco]

        filhos = []
        for numero, (inicio, fim) in enumerate(grupos, start=1):
            fragmentos = recortar_fragmentos(bloco.fragmentos, inicio, fim)
            filhos.append(replace(
                bloco,
                identificador=f"{bloco.identificador}.parte_{numero:02d}",
                identificador_pai=bloco.identificador,
                texto=" ".join(texto[inicio:fim].split()),
                fragmentos=fragmentos,
                pagina_inicio=fragmentos[0].numero_pagina,
                pagina_fim=fragmentos[-1].numero_pagina,
            ))
        if " ".join(filho.texto for filho in filhos).split() != bloco.texto.split():
            raise ValueError(f"{bloco.identificador}: subdivisão perdeu conteúdo.")
        return filhos

    @staticmethod
    def _fins_sentencas(texto: str, inicio: int, fim: int) -> list[int]:
        cortes = []
        for correspondencia in PADRAO_FIM_SENTENCA.finditer(texto, inicio, fim):
            antes = texto[inicio:correspondencia.start() + 1]
            # Evita separar "Art. 16", abreviações e números de enumeração.
            if PADRAO_ABREVIACAO.search(antes) or re.search(r"\b\d+\.$", antes):
                continue
            cortes.append(correspondencia.end())
        return cortes
