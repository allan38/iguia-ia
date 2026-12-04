from iguia_ai.ingestao.modelos import FragmentoPagina


def recortar_fragmentos(
    fragmentos: tuple[FragmentoPagina, ...], inicio: int, fim: int,
) -> tuple[FragmentoPagina, ...]:
    """Mapeia um intervalo no texto unido por '\n' para as páginas originais."""
    selecionados = []
    deslocamento = 0
    for fragmento in fragmentos:
        fim_fragmento = deslocamento + len(fragmento.texto)
        inicio_intersecao = max(inicio, deslocamento)
        fim_intersecao = min(fim, fim_fragmento)
        if inicio_intersecao < fim_intersecao:
            trecho = fragmento.texto[
                inicio_intersecao - deslocamento:fim_intersecao - deslocamento
            ].strip()
            if trecho:
                selecionados.append(FragmentoPagina(fragmento.numero_pagina, trecho))
        deslocamento = fim_fragmento + 1
    return tuple(selecionados)
