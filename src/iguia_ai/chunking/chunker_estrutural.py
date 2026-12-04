import re
from iguia_ai.ingestao.fragmentos import recortar_fragmentos

from iguia_ai.ingestao.modelos import (
    TipoBloco,
    Chunk,
    FragmentoPagina,
    SecaoDocumento,
    BlocoEstrutural,
)


class ChunkerEstrutural:

    # Reconhece o início de alguma estrutura interna
    # do artigo:
    #
    # I – ...
    # a) ...
    # 1. ...
    # §1º ...
    PADRAO_ESTRUTURA = re.compile(
        r"^[ \t]*(?:"
        r"[IVXLCDM]+\s*[–—-]|"
        r"[a-z]\)|"
        r"\d+\.\s+|"
        r"§\s*\d+º?|Parágrafo único\."
        r")",
        re.MULTILINE
    )

    # Reconhece e remove o cabeçalho do artigo:
    #
    # Art. 16.
    # Art. 1º
    # Art. 8º
    PADRAO_CABECALHO_ARTIGO = re.compile(
        r"^[ \t]*Art\.\s*\d+(?:º|\.)?\s*"
    )

    def gerar_chunks(
        self,
        secao: SecaoDocumento,
        blocos: list[BlocoEstrutural]
    ) -> list[Chunk]:

        id_artigo = self._normalizar_id_artigo(
            secao.id_secao
        )

        introducao_artigo = self._extrair_introducao_artigo(
            secao
        )

        # Caso o artigo não possua estruturas internas
        # como inciso, alínea, item ou parágrafo,
        # o próprio artigo inteiro vira um chunk.
        if not blocos:

            return [
                Chunk(
                    id_chunk=(
                        f"{secao.fonte}::"
                        f"{id_artigo}"
                    ),
                    fonte=secao.fonte,
                    caminho_estrutural=id_artigo,
                    tipo_bloco=(
                        TipoBloco.INTRODUCAO if secao.id_secao == "preambulo"
                        else TipoBloco.ARTIGO
                    ),
                    pagina_inicio=secao.pagina_inicio,
                    pagina_fim=secao.pagina_fim,
                    conteudo=secao.texto,
                    texto_recuperacao=self._normalizar_texto(
                        secao.texto
                    ),
                    fragmentos=secao.fragmentos,
                )
            ]

        # Cria um mapa para localizar rapidamente
        # qualquer bloco pelo identificador.
        #
        # Exemplo:
        #
        # {
        #     "Art.16.II": BlocoEstrutural(...),
        #     "Art.16.II.a": BlocoEstrutural(...),
        #     ...
        # }
        blocos_por_id = {
            bloco.identificador: bloco
            for bloco in blocos
        }
        if len(blocos_por_id) != len(blocos):
            raise ValueError(f"Identificadores repetidos em {secao.id_secao}.")

        # Identifica todos os blocos que aparecem
        # como pai de algum outro bloco.
        #
        # Exemplo:
        #
        # Art.16.II
        # Art.16.V
        # Art.16.V.a
        identificadores_pais = {
            bloco.identificador_pai
            for bloco in blocos
        }

        # Um bloco folha é aquele que não possui filhos.
        #
        # Exemplo:
        #
        # Art.16.II.f  -> folha
        #
        # Art.16.II    -> não é folha,
        #                 pois possui alíneas.
        blocos_folha = [
            bloco
            for bloco in blocos
            if bloco.identificador not in identificadores_pais
        ]

        chunks = [
            self._criar_chunk(
                secao=secao,
                bloco=bloco,
                blocos_por_id=blocos_por_id,
                introducao_artigo=introducao_artigo
            )
            for bloco in blocos_folha
        ]

        return chunks

    def _criar_chunk(
        self,
        secao: SecaoDocumento,
        bloco: BlocoEstrutural,
        blocos_por_id: dict[str, BlocoEstrutural],
        introducao_artigo: str
    ) -> Chunk:

        # Recupera todos os ancestrais do bloco.
        #
        # Exemplo para:
        #
        # Art.16.V.a.1
        #
        # teremos:
        #
        # Art.16.V
        # Art.16.V.a
        ancestrais = self._encontrar_ancestrais(
            bloco=bloco,
            blocos_por_id=blocos_por_id
        )

        # O texto utilizado futuramente para embeddings
        # começa com a identificação do artigo.
        partes_texto = [
            secao.id_secao
        ]

        # Adiciona a introdução do artigo.
        #
        # Exemplo:
        #
        # "O pedido de registro de Indicação
        # Geográfica deverá..."
        if introducao_artigo:

            partes_texto.append(
                introducao_artigo
            )

        # Adiciona o conteúdo de cada ancestral.
        for ancestral in ancestrais:

            partes_texto.append(
                self._formatar_bloco(
                    ancestral
                )
            )

        # Finalmente adiciona o próprio bloco folha.
        partes_texto.append(
            self._formatar_bloco(
                bloco
            )
        )

        texto_recuperacao = "\n".join(
            partes_texto
        )

        return Chunk(
            id_chunk=(
                f"{secao.fonte}::"
                f"{bloco.identificador}"
            ),
            fonte=secao.fonte,
            caminho_estrutural=bloco.identificador,
            tipo_bloco=bloco.tipo_bloco,
            pagina_inicio=bloco.pagina_inicio,
            pagina_fim=bloco.pagina_fim,
            conteudo=bloco.texto,
            texto_recuperacao=texto_recuperacao,
            fragmentos=bloco.fragmentos,
            fragmentos_contexto=(
                self._fragmentos_introducao(secao)
                + tuple(fragmento for ancestral in ancestrais for fragmento in ancestral.fragmentos)
            ),
        )

    def _fragmentos_introducao(self, secao: SecaoDocumento) -> tuple[FragmentoPagina, ...]:
        texto = secao.texto
        cabecalho = self.PADRAO_CABECALHO_ARTIGO.match(texto)
        inicio = cabecalho.end() if cabecalho else 0
        estrutura = self.PADRAO_ESTRUTURA.search(texto, inicio)
        fim = estrutura.start() if estrutura else len(texto)
        return recortar_fragmentos(secao.fragmentos, inicio, fim)

    def _encontrar_ancestrais(
        self,
        bloco: BlocoEstrutural,
        blocos_por_id: dict[str, BlocoEstrutural]
    ) -> list[BlocoEstrutural]:

        ancestrais: list[BlocoEstrutural] = []

        id_pai = bloco.identificador_pai

        # Vai subindo pela hierarquia enquanto
        # o pai existir entre os blocos estruturais.
        while id_pai in blocos_por_id:

            pai = blocos_por_id[
                id_pai
            ]

            ancestrais.append(
                pai
            )

            id_pai = (
                pai.identificador_pai
            )

        # Durante a busca encontramos primeiro:
        #
        # filho -> pai -> avô
        #
        # Precisamos inverter para produzir:
        #
        # avô -> pai -> filho
        ancestrais.reverse()

        return ancestrais

    def _extrair_introducao_artigo(
        self,
        secao: SecaoDocumento
    ) -> str:

        texto = secao.texto

        # Remove o marcador:
        #
        # Art. 16.
        #
        # deixando apenas o conteúdo.
        texto = self.PADRAO_CABECALHO_ARTIGO.sub(
            "",
            texto,
            count=1
        )

        # Procura onde começa a primeira estrutura
        # interna do artigo.
        #
        # Exemplo:
        #
        # Art. 16. O pedido deverá...
        #
        # I – requerimento...
        #
        # Queremos somente:
        #
        # "O pedido deverá..."
        primeira_estrutura = (
            self.PADRAO_ESTRUTURA.search(
                texto
            )
        )

        if primeira_estrutura:

            texto = texto[
                :primeira_estrutura.start()
            ]

        return self._normalizar_texto(
            texto
        )

    @staticmethod
    def _formatar_bloco(
        bloco: BlocoEstrutural
    ) -> str:

        # Pega apenas o último elemento
        # do identificador.
        #
        # Art.16.II.f -> f
        #
        # Art.16.V.a.1 -> 1
        #
        # Art.16.§1 -> §1
        rotulo = (
            bloco.identificador
            .split(".")[-1]
        )

        rotulos = {
            TipoBloco.INCISO: "INCISO",
            TipoBloco.ALINEA: "ALÍNEA",
            TipoBloco.ITEM: "ITEM",
            TipoBloco.PARAGRAFO: "PARÁGRAFO",
        }

        nome_bloco = rotulos[
            bloco.tipo_bloco
        ]

        return (
            f"{nome_bloco} {rotulo}: "
            f"{bloco.texto}"
        )

    @staticmethod
    def _normalizar_id_artigo(
        id_secao: str
    ) -> str:

        # "Art. 16." -> "Art.16"
        #
        # "Art. 1º" -> "Art.1º"
        return (
            id_secao
            .rstrip(".")
            .replace(" ", "")
        )

    @staticmethod
    def _normalizar_texto(
        texto: str
    ) -> str:

        # Transforma múltiplos espaços e
        # quebras de linha em espaços simples.
        #
        # Exemplo:
        #
        # "O pedido de registro\n
        #  de Indicação Geográfica"
        #
        # vira:
        #
        # "O pedido de registro de
        # Indicação Geográfica"
        return " ".join(
            texto.split()
        ).strip()
