from iguia_ai.chunking.subdivisao_textual import SubdivisorTextual
from iguia_ai.ingestao.modelos import Chunk, SecaoDocumento
from iguia_ai.ingestao.parser_estrutural_manual import ParserEstruturalManual


class ChunkerManual:
    def __init__(self, max_palavras: int = 350):
        self.parser = ParserEstruturalManual()
        self.subdivisor = SubdivisorTextual(max_palavras)
        self.max_palavras = max_palavras

    def gerar_chunks(self, secoes: list[SecaoDocumento]) -> list[Chunk]:
        secoes_por_id = {secao.id_secao: secao for secao in secoes}
        if len(secoes_por_id) != len(secoes):
            raise ValueError("Identificadores de seção repetidos no Manual.")
        chunks = []
        for secao in secoes:
            # Os títulos dos ancestrais contextualizam sem repetir seus corpos.
            partes_id = secao.id_secao.split(".")
            contexto = [secao.fonte]
            for profundidade in range(1, len(partes_id) + 1):
                identificador = ".".join(partes_id[:profundidade])
                ancestral = secoes_por_id.get(identificador)
                if ancestral:
                    contexto.append(f"{identificador} {ancestral.titulo or ''}".strip())
            for bloco in self.parser.parse(secao):
                candidatos = (
                    self.parser.subdividir(bloco)
                    if len(bloco.texto.split()) > self.max_palavras else [bloco]
                )
                for candidato in candidatos:
                    for unidade in self.subdivisor.subdividir(candidato):
                        chunks.append(Chunk(
                            id_chunk=f"{unidade.fonte}::{unidade.identificador}",
                            fonte=unidade.fonte,
                            caminho_estrutural=unidade.identificador,
                            tipo_bloco=unidade.tipo_bloco,
                            pagina_inicio=unidade.pagina_inicio,
                            pagina_fim=unidade.pagina_fim,
                            conteudo=unidade.texto,
                            texto_recuperacao="\n".join([
                                *contexto, unidade.identificador, unidade.texto,
                            ]),
                            fragmentos=unidade.fragmentos,
                        ))
        return chunks
