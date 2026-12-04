import re
import warnings
from dataclasses import dataclass, field
from iguia_ai.ingestao.fragmentos import recortar_fragmentos

from iguia_ai.ingestao.modelos import (
    TipoBloco,
    SecaoDocumento,
    FragmentoPagina,
    BlocoEstrutural,
)


PADRAO_TOPICO = re.compile(
    r"^[ \t]*"
    r"(?P<rotulo>[a-h])\)"
    r"\s*"
    r"(?P<conteudo>.*)$"
)


@dataclass
class _ConstrutorBloco:
    fonte: str
    tipo_bloco: TipoBloco
    identificador: str
    identificador_pai: str
    pagina_inicio: int
    pagina_fim: int
    fragmentos: list[FragmentoPagina] = field(
        default_factory=list
    )

    def adicionar(
        self,
        texto: str,
        numero_pagina: int
    ) -> None:

        texto_limpo = texto.strip()

        if not texto_limpo:
            return

        # Se o último fragmento já pertence
        # à mesma página, acrescentamos o texto
        # nesse fragmento.
        if (
            self.fragmentos
            and self.fragmentos[-1].numero_pagina == numero_pagina
        ):

            fragmento_anterior = self.fragmentos[-1]

            self.fragmentos[-1] = FragmentoPagina(
                numero_pagina=numero_pagina,
                texto=(
                    f"{fragmento_anterior.texto}\n"
                    f"{texto_limpo}"
                )
            )

        # Se mudou de página, criamos
        # um novo FragmentoPagina.
        else:

            self.fragmentos.append(
                FragmentoPagina(
                    numero_pagina=numero_pagina,
                    texto=texto_limpo
                )
            )

        # Atualiza a última página ocupada
        # pelo bloco.
        self.pagina_fim = numero_pagina

    def construir(
        self
    ) -> BlocoEstrutural:

        # Mantém o texto usado pelo planejador como antes, mas preserva
        # as linhas extraídas do PDF dentro dos fragmentos de página.
        texto = " ".join(
            linha.strip()
            for fragmento in self.fragmentos
            for linha in fragmento.texto.splitlines()
            if linha.strip()
        ).strip()

        return BlocoEstrutural(
            fonte=self.fonte,
            tipo_bloco=self.tipo_bloco,
            identificador=self.identificador,
            identificador_pai=self.identificador_pai,
            pagina_inicio=self.pagina_inicio,
            pagina_fim=self.pagina_fim,
            texto=texto,
            fragmentos=tuple(
                self.fragmentos
            )
        )


class ParserEstruturalManual:

    ID_SECAO_ALVO = "7.1.1"

    SEQUENCIA_RESUMO = list(
        "abcdefgh"
    )

    # Perfil editorial da seção atual. Os nomes são rótulos internos,
    # não títulos que necessariamente existem no Manual.
    # As âncoras exigem início de linha; \s+ tolera uma frase quebrada
    # entre linhas ou páginas. Linhas não representam parágrafos.
    INICIOS_SUBDIVISAO = {
        "7.1.1.intro": (
            ("contexto", None),
            (
                "requisitos",
                r"^Os\s+requisitos\s+mínimos\s+que\s+devem\s+constar\b",
            ),
            (
                "orientacoes",
                r"^Devido\s+à\s+variedade\s+de\s+produtos\s+e\s+serviços\b",
            ),
        ),
        "7.1.1.f": (
            ("finalidade_condicoes", None),
            (
                "tipos",
                r"^Os\s+tipos\s+de\s+mecanismo\s+de\s+controle\s+podem\s+variar\b",
            ),
            (
                "configuracao_custos",
                r"^O\s+mecanismo\s+de\s+controle\s+adotado\s+pode\s+especificar:",
            ),
            ("estrutura_controle", r"^Estrutura de Controle[ \t]*$"),
        ),
    }

    def parse(
        self,
        secao: SecaoDocumento
    ) -> list[BlocoEstrutural]:

        if (
            secao.id_secao
            != self.ID_SECAO_ALVO
        ):
            # Mantém a seção inteira quando não há um perfil detalhado.
            # A subdivisão textual reutilizável pertence à etapa de chunking.
            return [BlocoEstrutural(
                fonte=secao.fonte,
                tipo_bloco=(TipoBloco.INTRODUCAO if secao.id_secao == "introducao" else TipoBloco.SECAO),
                identificador=secao.id_secao,
                identificador_pai=secao.id_secao.rpartition(".")[0],
                pagina_inicio=secao.pagina_inicio,
                pagina_fim=secao.pagina_fim,
                texto=" ".join(secao.texto.split()),
                fragmentos=secao.fragmentos,
            )]

        blocos: list[BlocoEstrutural] = []

        construtor_introducao = _ConstrutorBloco(
            fonte=secao.fonte,
            tipo_bloco=TipoBloco.INTRODUCAO,
            identificador=(
                f"{secao.id_secao}.intro"
            ),
            identificador_pai=secao.id_secao,
            pagina_inicio=secao.pagina_inicio,
            pagina_fim=secao.pagina_inicio
        )

        topico_atual: (
            _ConstrutorBloco | None
        ) = None

        rotulos_resumo: list[str] = []

        resumo_completo = False
        topicos_detalhados_iniciados = False

        for fragmento in secao.fragmentos:

            for linha_original in fragmento.texto.splitlines():

                linha = linha_original.strip()

                if not linha:
                    continue

                # Ignora o próprio título:
                #
                # 7.1.1 Caderno de
                # especificações técnicas
                if self._eh_cabecalho_secao(
                    linha=linha,
                    secao=secao
                ):
                    continue

                correspondencia_topico = (
                    PADRAO_TOPICO.match(
                        linha
                    )
                )

                # --------------------------------
                # FASE 1:
                # introdução + lista-resumo
                # --------------------------------
                if not topicos_detalhados_iniciados:

                    # Depois de termos encontrado
                    # a primeira sequência completa:
                    #
                    # a b c d e f g h
                    #
                    # a próxima ocorrência de "a)"
                    # inicia a parte detalhada.
                    if (
                        correspondencia_topico
                        and resumo_completo
                        and correspondencia_topico.group(
                            "rotulo"
                        ) == "a"
                    ):

                        topicos_detalhados_iniciados = True

                        if construtor_introducao.fragmentos:
                            blocos.append(
                                construtor_introducao.construir()
                            )

                        topico_atual = (
                            self._criar_topico(
                                secao=secao,
                                correspondencia=correspondencia_topico,
                                numero_pagina=(
                                    fragmento.numero_pagina
                                )
                            )
                        )

                        continue

                    # Enquanto a parte detalhada
                    # não começa, tudo pertence
                    # à introdução.
                    construtor_introducao.adicionar(
                        texto=linha,
                        numero_pagina=(
                            fragmento.numero_pagina
                        )
                    )

                    if correspondencia_topico:

                        rotulo = correspondencia_topico.group(
                            "rotulo"
                        )

                        self._registrar_rotulo_resumo(
                            rotulo=rotulo,
                            rotulos=rotulos_resumo
                        )

                        if (
                            rotulos_resumo
                            == self.SEQUENCIA_RESUMO
                        ):
                            resumo_completo = True

                    continue

                # --------------------------------
                # FASE 2:
                # tópicos detalhados a)-h)
                # --------------------------------
                if correspondencia_topico:

                    if topico_atual is not None:

                        blocos.append(
                            topico_atual.construir()
                        )

                    topico_atual = (
                        self._criar_topico(
                            secao=secao,
                            correspondencia=correspondencia_topico,
                            numero_pagina=(
                                fragmento.numero_pagina
                            )
                        )
                    )

                    continue

                # Qualquer outra coisa pertence
                # ao tópico atualmente aberto.
                #
                # Isso inclui:
                #
                # Exemplo
                # Atenção!
                # Estrutura de Controle
                # i)
                # ii)
                # iii)
                # ...
                if topico_atual is not None:

                    topico_atual.adicionar(
                        texto=linha,
                        numero_pagina=(
                            fragmento.numero_pagina
                        )
                    )

        # Fecha o último tópico.
        if topico_atual is not None:

            blocos.append(
                topico_atual.construir()
            )

        # Segurança:
        # se não encontrarmos a segunda sequência,
        # ainda preservamos a introdução.
        elif construtor_introducao.fragmentos:

            blocos.append(
                construtor_introducao.construir()
            )

        return blocos

    def subdividir(
        self,
        bloco: BlocoEstrutural,
    ) -> list[BlocoEstrutural]:
        """Produz filhos; conserva o bloco se não houver corte confiável.

        O reconhecimento usa o texto com linhas dos fragmentos. As páginas
        servem somente para mapear cada intervalo de volta à sua origem.
        """
        perfil = self.INICIOS_SUBDIVISAO.get(bloco.identificador)
        if perfil is None:
            return [bloco]

        if not bloco.fragmentos:
            return self._manter_sem_subdivisao(bloco, "fragmentos de página ausentes")

        texto = "\n".join(fragmento.texto for fragmento in bloco.fragmentos)
        inicios = [0]

        for sufixo, padrao in perfil[1:]:
            correspondencias = list(re.finditer(padrao, texto, re.MULTILINE))
            if len(correspondencias) != 1:
                return self._manter_sem_subdivisao(
                    bloco,
                    f"âncora de {sufixo}: {len(correspondencias)} ocorrências",
                )
            inicio = correspondencias[0].start()
            if inicio <= inicios[-1]:
                return self._manter_sem_subdivisao(bloco, "âncoras fora de ordem")
            inicios.append(inicio)

        fins = inicios[1:] + [len(texto)]
        filhos: list[BlocoEstrutural] = []

        for (sufixo, _), inicio, fim in zip(perfil, inicios, fins):
            fragmentos = self._recortar_fragmentos(bloco.fragmentos, inicio, fim)
            if not fragmentos:
                return self._manter_sem_subdivisao(bloco, f"grupo {sufixo} vazio")

            construtor = _ConstrutorBloco(
                fonte=bloco.fonte,
                tipo_bloco=TipoBloco.TOPICO,
                identificador=f"{bloco.identificador}.{sufixo}",
                identificador_pai=bloco.identificador,
                pagina_inicio=fragmentos[0].numero_pagina,
                pagina_fim=fragmentos[-1].numero_pagina,
            )
            for fragmento in fragmentos:
                for linha in fragmento.texto.splitlines():
                    construtor.adicionar(linha, fragmento.numero_pagina)
            filhos.append(construtor.construir())

        # Falha conservadora se os fragmentos não representarem o texto
        # do pai. Ignorar espaços permite preservar linhas sem perder texto.
        if (
            " ".join(filho.texto for filho in filhos).split()
            != bloco.texto.split()
        ):
            return self._manter_sem_subdivisao(bloco, "texto e fragmentos inconsistentes")

        return filhos

    _recortar_fragmentos = staticmethod(recortar_fragmentos)

    @staticmethod
    def _manter_sem_subdivisao(
        bloco: BlocoEstrutural,
        motivo: str,
    ) -> list[BlocoEstrutural]:
        warnings.warn(
            f"{bloco.identificador}: subdivisão não aplicada ({motivo}). "
            "Bloco original preservado.",
            RuntimeWarning,
            stacklevel=3,
        )
        return [bloco]

    @staticmethod
    def _criar_topico(
        secao: SecaoDocumento,
        correspondencia: re.Match,
        numero_pagina: int
    ) -> _ConstrutorBloco:

        rotulo = correspondencia.group(
            "rotulo"
        )

        conteudo = correspondencia.group(
            "conteudo"
        ).strip()

        construtor = _ConstrutorBloco(
            fonte=secao.fonte,
            tipo_bloco=TipoBloco.TOPICO,
            identificador=(
                f"{secao.id_secao}.{rotulo}"
            ),
            identificador_pai=(
                secao.id_secao
            ),
            pagina_inicio=numero_pagina,
            pagina_fim=numero_pagina
        )

        construtor.adicionar(
            texto=conteudo,
            numero_pagina=numero_pagina
        )

        return construtor

    @staticmethod
    def _registrar_rotulo_resumo(
        rotulo: str,
        rotulos: list[str]
    ) -> None:

        # Só registra o próximo elemento
        # esperado da sequência.
        #
        # Isso evita interpretar ocorrências
        # aleatórias como parte da lista-resumo.
        indice_esperado = len(rotulos)

        if indice_esperado >= 8:
            return

        rotulo_esperado = (
            "abcdefgh"[indice_esperado]
        )

        if rotulo == rotulo_esperado:

            rotulos.append(
                rotulo
            )

    @staticmethod
    def _eh_cabecalho_secao(
        linha: str,
        secao: SecaoDocumento
    ) -> bool:

        return linha.startswith(
            f"{secao.id_secao} "
        )
