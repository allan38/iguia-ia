"""Mede texto; cenários por caracteres não substituem o tokenizer do modelo."""
from math import ceil
from statistics import median

from iguia_ai.ingestao.modelos import Chunk, SecaoDocumento


def resumir_tamanhos(chunks: list[Chunk], max_palavras: int) -> dict:
    resultado = {"quantidade_chunks": len(chunks), "max_palavras": max_palavras}
    for campo in ("conteudo", "texto_recuperacao"):
        palavras = sorted(len(getattr(chunk, campo).split()) for chunk in chunks)
        caracteres = sum(len(getattr(chunk, campo)) for chunk in chunks)
        resultado[campo] = {
            "total_palavras": sum(palavras), "total_caracteres": caracteres,
            "minimo_palavras": min(palavras, default=0),
            "mediana_palavras": median(palavras) if palavras else 0,
            "p95_palavras": palavras[ceil(len(palavras) * .95) - 1] if palavras else 0,
            "maximo_palavras": max(palavras, default=0),
            "quantidade_acima_limite": sum(p > max_palavras for p in palavras),
            "cenarios_tokens_por_caracteres": {
                str(razao): sum(ceil(len(getattr(c, campo)) / razao) for c in chunks)
                for razao in (3, 4, 5)
            },
        }
    resultado["caracteres_adicionados_pelo_contexto"] = (
        resultado["texto_recuperacao"]["total_caracteres"]
        - resultado["conteudo"]["total_caracteres"]
    )
    resultado["pendencias"] = [
        {"id_chunk": chunk.id_chunk, "palavras": len(chunk.conteudo.split()),
         "motivo": "Sem corte interno aplicado a item ou sentença grande; pode incluir prosa após a lista. Revisar estrutura."}
        for chunk in chunks if len(chunk.conteudo.split()) > max_palavras
    ]
    return resultado


def inventariar_unidades(secoes: list[SecaoDocumento], chunks: list[Chunk], limite: int) -> list[dict]:
    inventario = []
    for secao in secoes:
        identificador = secao.id_secao.rstrip(".").replace(" ", "")
        relacionados = [
            chunk for chunk in chunks if chunk.fonte == secao.fonte
            and (chunk.caminho_estrutural == identificador
                 or chunk.caminho_estrutural.startswith(identificador + "."))
        ]
        if secao.titulo is not None and secao.id_secao != "preambulo":
            # Uma seção introdutória cobre somente seu corpo, não os filhos.
            relacionados = [
                chunk for chunk in relacionados
                if not any(
                    outra.id_secao.startswith(secao.id_secao + ".")
                    and (chunk.caminho_estrutural == outra.id_secao
                         or chunk.caminho_estrutural.startswith(outra.id_secao + "."))
                    for outra in secoes
                )
            ]
        inventario.append({
            "fonte": secao.fonte, "identificador": secao.id_secao, "titulo": secao.titulo,
            "paginas": [secao.pagina_inicio, secao.pagina_fim],
            "palavras_na_secao": len(secao.texto.split()),
            "ids_chunks": [chunk.id_chunk for chunk in relacionados],
            "situacao": "PROCESSADA" if relacionados else "SEM_CHUNK",
            "quantidade_acima_limite": sum(len(c.conteudo.split()) > limite for c in relacionados),
        })
    return inventario
