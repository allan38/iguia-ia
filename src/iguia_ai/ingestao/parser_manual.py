import re

from iguia_ai.ingestao.modelos import (
    SecaoDocumento,
    ConteudoPagina,
    FragmentoPagina,
)


PADRAO_SECAO = re.compile(
    r"^[ \t]*"
    r"(?P<secao>[1-9](?:\.\d+){0,2})"
    r"[ \t]+"
    r"(?P<titulo>.+?)"
    r"[ \t]*$"
)


PADRAO_CONTINUACAO_TITULO = re.compile(
    r"^[ \t]{4,}\S"
)


TEXTO_CABECALHO = (
    "ESTE TEXTO NÃO SUBSTITUI "
    "O PUBLICADO NO PORTAL DO INPI"
)


class ParserManual:

    def parse(
        self,
        paginas: list[ConteudoPagina],
        incluir_introducao: bool = False,
    ) -> list[SecaoDocumento]:

        secoes: list[SecaoDocumento] = []

        id_secao_atual: str | None = None
        titulo_atual: str | None = None
        fonte_atual: str | None = None

        fragmentos_atuais: list[FragmentoPagina] = []

        for pagina in paginas:

            # No Manual atual, as quatro primeiras
            # páginas correspondem à capa e sumário.
            if pagina.numero_pagina <= 4:
                continue

            linhas = self._limpar_pagina(
                pagina
            )

            partes_texto_pagina: list[str] = []

            indice = 0

            while indice < len(linhas):

                linha = linhas[indice]

                correspondencia_secao = (
                    PADRAO_SECAO.match(linha)
                )

                if correspondencia_secao:

                    # O texto acumulado até aqui pertence
                    # à seção anterior.
                    if (
                        id_secao_atual is not None
                        and partes_texto_pagina
                    ):

                        fragmentos_atuais.append(
                            FragmentoPagina(
                                numero_pagina=pagina.numero_pagina,
                                texto="\n".join(
                                    partes_texto_pagina
                                ).strip()
                            )
                        )

                        partes_texto_pagina = []

                    # Se já havia uma seção aberta,
                    # um novo título significa que ela
                    # terminou.
                    if id_secao_atual is not None:

                        secoes.append(
                            SecaoDocumento(
                                fonte=fonte_atual,
                                id_secao=id_secao_atual,
                                titulo=titulo_atual,
                                fragmentos=tuple(
                                    fragmentos_atuais
                                )
                            )
                        )

                    id_secao = (
                        correspondencia_secao.group(
                            "secao"
                        )
                    )

                    titulo = (
                        correspondencia_secao.group(
                            "titulo"
                        ).strip()
                    )

                    # Verifica se o título continua
                    # na linha seguinte.
                    if indice + 1 < len(linhas):

                        proxima_linha = linhas[
                            indice + 1
                        ]

                        if (
                            PADRAO_CONTINUACAO_TITULO
                            .match(proxima_linha)
                            and not PADRAO_SECAO.match(
                                proxima_linha
                            )
                        ):

                            titulo = (
                                f"{titulo} "
                                f"{proxima_linha.strip()}"
                            )

                            indice += 1

                    id_secao_atual = id_secao
                    titulo_atual = titulo
                    fonte_atual = pagina.fonte

                    fragmentos_atuais = []

                    # Reconstruímos o cabeçalho com
                    # o título completo.
                    partes_texto_pagina.append(
                        f"{id_secao} {titulo}"
                    )

                elif id_secao_atual is not None:

                    partes_texto_pagina.append(
                        linha.strip()
                    )
                elif incluir_introducao:
                    # Conteúdo antes da primeira seção numerada também é corpus.
                    id_secao_atual = "introducao"
                    titulo_atual = "Introdução"
                    fonte_atual = pagina.fonte
                    partes_texto_pagina.append(linha.strip())

                indice += 1

            # Ao terminar a página, preservamos
            # exatamente a fronteira da página.
            if (
                id_secao_atual is not None
                and partes_texto_pagina
            ):

                fragmentos_atuais.append(
                    FragmentoPagina(
                        numero_pagina=pagina.numero_pagina,
                        texto="\n".join(
                            partes_texto_pagina
                        ).strip()
                    )
                )

        # Fecha a última seção do documento.
        if id_secao_atual is not None:

            secoes.append(
                SecaoDocumento(
                    fonte=fonte_atual,
                    id_secao=id_secao_atual,
                    titulo=titulo_atual,
                    fragmentos=tuple(
                        fragmentos_atuais
                    )
                )
            )

        return secoes

    def _limpar_pagina(
        self,
        pagina: ConteudoPagina
    ) -> list[str]:

        linhas_limpas: list[str] = []

        for linha_original in pagina.texto.splitlines():

            linha_sem_espacos = linha_original.strip()

            if not linha_sem_espacos:
                continue

            # Remove o cabeçalho repetido.
            if linha_sem_espacos == TEXTO_CABECALHO:
                continue

            # O número impresso do Manual é uma
            # unidade menor que a página física
            # do PDF por causa da capa.
            pagina_impressa = (
                pagina.numero_pagina - 1
            )

            if linha_sem_espacos == str(pagina_impressa):
                continue

            # Mantemos os espaços à esquerda porque
            # eles ajudam a identificar continuações
            # de títulos.
            linhas_limpas.append(
                linha_original.rstrip()
            )

        return linhas_limpas
