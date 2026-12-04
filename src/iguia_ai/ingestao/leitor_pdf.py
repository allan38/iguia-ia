from pathlib import Path

import pymupdf

from iguia_ai.ingestao.modelos import ConteudoPagina


class LeitorPdf:

    def ler(
        self,
        caminho_pdf: Path,
        nome_fonte: str
    ) -> list[ConteudoPagina]:

        paginas = []

        with pymupdf.open(caminho_pdf) as documento:

            for indice_pagina, pagina in enumerate(documento):

                texto = pagina.get_text(
                    "text",
                    sort=True
                ).strip()

                conteudo_pagina = ConteudoPagina(
                    fonte=nome_fonte,
                    numero_pagina=indice_pagina + 1,
                    texto=texto
                )

                paginas.append(conteudo_pagina)

        return paginas