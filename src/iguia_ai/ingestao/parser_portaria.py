import re

from iguia_ai.ingestao.modelos import (
    SecaoDocumento,
    ConteudoPagina,
    FragmentoPagina,
)


PADRAO_ARTIGO = re.compile(
    r"^[ \t]*(Art\.\s*\d+(?:º|\.)?)",
    re.MULTILINE
)


class ParserPortaria:

    def parse(
        self,
        paginas: list[ConteudoPagina],
        incluir_preambulo: bool = False,
    ) -> list[SecaoDocumento]:

        secoes: list[SecaoDocumento] = []

        id_secao_atual: str | None = None
        fonte_atual: str | None = None
        fragmentos_atuais: list[FragmentoPagina] = []
        fragmentos_preambulo: list[FragmentoPagina] = []

        for pagina in paginas:

            correspondencias = list(
                PADRAO_ARTIGO.finditer(pagina.texto)
            )

            # Página sem início de novo artigo:
            # todo o conteúdo pertence ao artigo atual.
            if not correspondencias:

                if id_secao_atual is not None:

                    texto = pagina.texto.strip()

                    if texto:
                        fragmentos_atuais.append(
                            FragmentoPagina(
                                numero_pagina=pagina.numero_pagina,
                                texto=texto
                            )
                        )

                elif incluir_preambulo and pagina.texto.strip():
                    fragmentos_preambulo.append(
                        FragmentoPagina(pagina.numero_pagina, pagina.texto.strip())
                    )

                continue

            # Pode existir uma continuação do artigo anterior
            # antes do primeiro novo artigo desta página.
            prefixo = pagina.texto[
                :correspondencias[0].start()
            ].strip()

            if prefixo and id_secao_atual is not None:

                fragmentos_atuais.append(
                    FragmentoPagina(
                        numero_pagina=pagina.numero_pagina,
                        texto=prefixo
                    )
                )
            elif prefixo and incluir_preambulo:
                fragmentos_preambulo.append(FragmentoPagina(pagina.numero_pagina, prefixo))

            for indice, correspondencia in enumerate(correspondencias):

                # Antes de iniciar um novo artigo,
                # fechamos o artigo anterior.
                if id_secao_atual is not None:

                    secoes.append(
                        SecaoDocumento(
                            fonte=fonte_atual,
                            id_secao=id_secao_atual,
                            fragmentos=tuple(
                                fragmentos_atuais
                            )
                        )
                    )

                inicio_artigo = correspondencia.start()

                if indice + 1 < len(correspondencias):
                    fim_artigo = (
                        correspondencias[indice + 1].start()
                    )
                else:
                    fim_artigo = len(pagina.texto)

                texto_artigo = pagina.texto[
                    inicio_artigo:fim_artigo
                ].strip()

                id_secao_atual = (
                    correspondencia.group(1).strip()
                )

                fonte_atual = pagina.fonte

                fragmentos_atuais = [
                    FragmentoPagina(
                        numero_pagina=pagina.numero_pagina,
                        texto=texto_artigo
                    )
                ]

        # Fecha o último artigo.
        if id_secao_atual is not None:

            secoes.append(
                SecaoDocumento(
                    fonte=fonte_atual,
                    id_secao=id_secao_atual,
                    fragmentos=tuple(
                        fragmentos_atuais
                    )
                )
            )

        if fragmentos_preambulo:
            secoes.insert(0, SecaoDocumento(
                fonte=paginas[0].fonte,
                id_secao="preambulo",
                titulo="Preâmbulo",
                fragmentos=tuple(fragmentos_preambulo),
            ))
        return secoes
