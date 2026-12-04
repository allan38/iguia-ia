"""Orquestra somente ingestão e chunking; nenhuma chamada a modelo ou provedor."""
from dataclasses import replace
from pathlib import Path

from iguia_ai.chunking.chunker_estrutural import ChunkerEstrutural
from iguia_ai.chunking.chunker_manual import ChunkerManual
from iguia_ai.chunking.subdivisao_textual import SubdivisorTextual
from iguia_ai.ingestao.leitor_pdf import LeitorPdf
from iguia_ai.ingestao.modelos import BlocoEstrutural, Chunk, SecaoDocumento
from iguia_ai.ingestao.parser_estrutural_portaria import ParserEstruturalPortaria
from iguia_ai.ingestao.parser_manual import ParserManual, TEXTO_CABECALHO
from iguia_ai.ingestao.parser_portaria import ParserPortaria


def carregar_corpus(raiz: Path) -> tuple[list[SecaoDocumento], list[SecaoDocumento], dict]:
    leitor = LeitorPdf()
    paginas_manual = leitor.ler(
        raiz / "dados/brutos/Manual_de_IG_2026_02_03.pdf",
        "Manual de Indicações Geográficas",
    )
    paginas_portaria = leitor.ler(
        raiz / "dados/brutos/portaria_IG_04.2022.pdf", "Portaria INPI/PR nº 04/2022",
    )
    manual = ParserManual().parse(paginas_manual, incluir_introducao=True)
    portaria = ParserPortaria().parse(paginas_portaria, incluir_preambulo=True)
    # Compara o texto extraído com o texto das seções antes do chunking.
    # Espaços e quebras podem mudar; palavras não podem desaparecer.
    original_manual = " ".join(
        linha.strip()
        for pagina in paginas_manual if pagina.numero_pagina > 4
        for linha in pagina.texto.splitlines()
        if linha.strip() not in (TEXTO_CABECALHO, str(pagina.numero_pagina - 1))
    ).split()
    original_portaria = " ".join(p.texto for p in paginas_portaria).split()
    cobertura_textual = {}
    for nome, original, secoes in (
        ("manual", original_manual, manual),
        ("portaria", original_portaria, portaria),
    ):
        representado = " ".join(s.texto for s in secoes).split()
        if original != representado:
            raise ValueError(f"O parsing de {nome} perdeu ou alterou texto extraído.")
        cobertura_textual[nome] = {
            "palavras_extraidas_apos_exclusoes": len(original),
            "palavras_nas_secoes": len(representado),
            "conservacao_ordenada": True,
        }
    exclusoes = []
    for pagina in paginas_manual:
        if pagina.numero_pagina <= 4:
            exclusoes.append({
                "fonte": pagina.fonte, "pagina": pagina.numero_pagina,
                "motivo": "Capa e sumário do Manual atual; índice duplicado do corpo.",
                "quantidade_palavras": len(pagina.texto.split()),
            })
            continue
        for linha in pagina.texto.splitlines():
            if linha.strip() in (TEXTO_CABECALHO, str(pagina.numero_pagina - 1)):
                exclusoes.append({
                    "fonte": pagina.fonte, "pagina": pagina.numero_pagina,
                    "motivo": "Cabeçalho editorial repetido ou número impresso da página.",
                    "texto": linha.strip(),
                })
    return manual, portaria, {
        "paginas_manual": len(paginas_manual),
        "paginas_portaria": len(paginas_portaria),
        "exclusoes_editoriais": exclusoes,
        "cobertura_textual": cobertura_textual,
    }


def gerar_chunks_corpus(
    manual: list[SecaoDocumento], portaria: list[SecaoDocumento], max_palavras: int = 350,
) -> list[Chunk]:
    chunks = ChunkerManual(max_palavras).gerar_chunks(manual)
    parser = ParserEstruturalPortaria()
    chunker = ChunkerEstrutural()
    subdivisor = SubdivisorTextual(max_palavras)
    for secao in portaria:
        blocos = parser.parse(secao) if secao.id_secao != "preambulo" else []
        for chunk in chunker.gerar_chunks(secao, blocos):
            bloco = BlocoEstrutural(
                fonte=chunk.fonte, tipo_bloco=chunk.tipo_bloco,
                identificador=chunk.caminho_estrutural, identificador_pai=secao.id_secao,
                pagina_inicio=chunk.pagina_inicio, pagina_fim=chunk.pagina_fim,
                texto=chunk.conteudo, fragmentos=chunk.fragmentos,
            )
            # O contexto legal já composto é mantido ao subdividir o conteúdo.
            for unidade in subdivisor.subdividir(bloco):
                if unidade is bloco:
                    chunks.append(chunk)
                else:
                    posicao = chunk.texto_recuperacao.rfind(chunk.conteudo)
                    if posicao < 0:
                        raise ValueError(f"Conteúdo ausente do texto de recuperação: {chunk.id_chunk}")
                    chunks.append(replace(
                        chunk, id_chunk=f"{chunk.fonte}::{unidade.identificador}",
                        caminho_estrutural=unidade.identificador,
                        pagina_inicio=unidade.pagina_inicio, pagina_fim=unidade.pagina_fim,
                        conteudo=unidade.texto, fragmentos=unidade.fragmentos,
                        texto_recuperacao=chunk.texto_recuperacao[:posicao] + unidade.texto,
                    ))
    if len({chunk.id_chunk for chunk in chunks}) != len(chunks):
        raise ValueError("O corpus contém IDs de chunks repetidos.")
    for chunk in chunks:
        if not chunk.fragmentos or not chunk.conteudo.strip():
            raise ValueError(f"Chunk vazio ou sem origem: {chunk.id_chunk}")
        if " ".join(f.texto for f in chunk.fragmentos).split() != chunk.conteudo.split():
            raise ValueError(f"Fragmentos inconsistentes: {chunk.id_chunk}")
    return chunks
