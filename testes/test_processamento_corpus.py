import unittest
from dataclasses import replace
from pathlib import Path

from iguia_ai.chunking.avaliacao_tamanhos import inventariar_unidades, resumir_tamanhos
from iguia_ai.chunking.chunker_estrutural import ChunkerEstrutural
from iguia_ai.chunking.subdivisao_textual import SubdivisorTextual
from iguia_ai.ingestao.leitor_pdf import LeitorPdf
from iguia_ai.ingestao.modelos import BlocoEstrutural, FragmentoPagina, TipoBloco
from iguia_ai.ingestao.parser_estrutural_portaria import ParserEstruturalPortaria
from iguia_ai.ingestao.parser_manual import TEXTO_CABECALHO
from iguia_ai.ingestao.parser_portaria import ParserPortaria
from iguia_ai.processamento_corpus import carregar_corpus, gerar_chunks_corpus


def criar_bloco(texto, fragmentos=None):
    fragmentos = fragmentos or (FragmentoPagina(1, texto),)
    return BlocoEstrutural(
        fonte="teste", tipo_bloco=TipoBloco.SECAO, identificador="1.1",
        identificador_pai="1", pagina_inicio=fragmentos[0].numero_pagina,
        pagina_fim=fragmentos[-1].numero_pagina,
        texto=" ".join(texto.split()), fragmentos=fragmentos,
    )


class TestesSubdivisaoTextual(unittest.TestCase):
    def verificar_conservacao(self, pai, filhos):
        self.assertEqual(" ".join(f.texto for f in filhos).split(), pai.texto.split())
        for original in pai.fragmentos:
            trechos = [
                f.texto for filho in filhos for f in filho.fragmentos
                if f.numero_pagina == original.numero_pagina
            ]
            self.assertEqual(" ".join(trechos).split(), original.texto.split())

    def test_sentencas_independem_das_paginas(self):
        texto = "Primeira sentença completa. Segunda sentença completa. Terceira sentença completa."
        divisor = SubdivisorTextual(6)
        pai = criar_bloco(texto)
        esperado = divisor.subdividir(pai)
        self.assertEqual(len(esperado), 2)
        # Desloca a fronteira para dentro da segunda sentença.
        inicio = texto.index("sentença", texto.index("Segunda"))
        repaginado = criar_bloco(texto, (
            FragmentoPagina(10, texto[:inicio].rstrip()),
            FragmentoPagina(11, texto[inicio:]),
        ))
        obtido = divisor.subdividir(repaginado)
        self.assertEqual([f.texto for f in obtido], [f.texto for f in esperado])
        self.assertEqual((obtido[0].pagina_inicio, obtido[0].pagina_fim), (10, 11))
        self.verificar_conservacao(repaginado, obtido)

    def test_quebras_de_linha_nao_sao_cortes(self):
        bloco = criar_bloco("Uma sentença\nlonga que\ncontinua até\no final.")
        self.assertIs(SubdivisorTextual(3).subdividir(bloco)[0], bloco)

    def test_abreviacoes_preservadas(self):
        texto = "Consultar o art. 16 e o inc. II. A regra continua aplicável."
        filhos = SubdivisorTextual(5).subdividir(criar_bloco(texto))
        self.assertEqual(filhos[0].texto, "Consultar o art. 16 e o inc. II.")
        self.assertEqual(filhos[1].texto, "A regra continua aplicável.")

    def test_itens_preservados_e_grandes_sinalizados(self):
        texto = "Requisitos:\na) Um requisito curto;\nb) Outro requisito longo que deve permanecer inteiro;\nc) Último requisito."
        bloco = criar_bloco(texto)
        filhos = SubdivisorTextual(5).subdividir(bloco)
        self.assertTrue(any(f.texto == "b) Outro requisito longo que deve permanecer inteiro;" for f in filhos))
        self.verificar_conservacao(bloco, filhos)

    def test_paragrafos_antes_de_sentencas(self):
        texto = "Primeiro parágrafo.\n\nSegundo parágrafo.\n\nTerceiro parágrafo."
        filhos = SubdivisorTextual(4).subdividir(criar_bloco(texto))
        self.assertEqual([f.texto for f in filhos], [
            "Primeiro parágrafo. Segundo parágrafo.", "Terceiro parágrafo.",
        ])

    def test_sublista_com_travessao_oferece_cortes_estruturais(self):
        texto = "a) Documentos necessários:\n- Primeiro documento obrigatório;\n- Segundo documento obrigatório;\n- Terceiro documento obrigatório."
        pai = criar_bloco(texto)
        filhos = SubdivisorTextual(7).subdividir(pai)
        self.assertTrue(all(len(f.texto.split()) <= 7 for f in filhos))
        self.verificar_conservacao(pai, filhos)

    def test_dados_inconsistentes_e_limite_invalido_falham(self):
        with self.assertRaises(ValueError):
            SubdivisorTextual(0)
        bloco = criar_bloco("Um texto maior que o limite.")
        for invalido in (replace(bloco, fragmentos=()), replace(bloco, texto=bloco.texto + " Extra.")):
            with self.assertRaises(ValueError):
                SubdivisorTextual(2).subdividir(invalido)


class TestesProcessamentoCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raiz = Path(__file__).resolve().parents[1]
        cls.manual, cls.portaria, cls.cobertura = carregar_corpus(cls.raiz)
        cls.chunks = gerar_chunks_corpus(cls.manual, cls.portaria)

    def test_texto_extraido_completo_apos_exclusoes_editoriais(self):
        # Fonte independente: PDFs, antes dos parsers e do relatório.
        manual = LeitorPdf().ler(self.raiz / "dados/brutos/Manual_de_IG_2026_02_03.pdf", "manual")
        palavras_manual = " ".join(
            linha for pagina in manual if pagina.numero_pagina > 4
            for linha in pagina.texto.splitlines()
            if linha.strip() not in (TEXTO_CABECALHO, str(pagina.numero_pagina - 1))
        ).split()
        self.assertEqual(palavras_manual, " ".join(s.texto for s in self.manual).split())
        portaria = LeitorPdf().ler(self.raiz / "dados/brutos/portaria_IG_04.2022.pdf", "portaria")
        self.assertEqual(
            " ".join(p.texto for p in portaria).split(),
            " ".join(s.texto for s in self.portaria).split(),
        )
        self.assertEqual(len(ParserPortaria().parse(portaria)), 39)
        self.assertEqual(self.manual[0].id_secao, "introducao")
        self.assertEqual(self.portaria[0].id_secao, "preambulo")

    def test_todas_unidades_com_chunks_ids_unicos_e_fragmentos(self):
        self.assertEqual(len(self.manual), 85)
        self.assertEqual(len(self.portaria), 40)
        inventario = inventariar_unidades(self.manual + self.portaria, self.chunks, 350)
        self.assertTrue(all(u["ids_chunks"] for u in inventario))
        self.assertEqual(sum(len(u["ids_chunks"]) for u in inventario), len(self.chunks))
        self.assertEqual(len({c.id_chunk for c in self.chunks}), len(self.chunks))
        for chunk in self.chunks:
            self.assertEqual(" ".join(f.texto for f in chunk.fragmentos).split(), chunk.conteudo.split())
            self.assertEqual(chunk.pagina_inicio, chunk.fragmentos[0].numero_pagina)
            self.assertEqual(chunk.pagina_fim, chunk.fragmentos[-1].numero_pagina)

    def test_conservacao_conteudo_e_pagina_manual(self):
        inventario = inventariar_unidades(self.manual, self.chunks, 350)
        por_id = {c.id_chunk: c for c in self.chunks}
        for secao, unidade in zip(self.manual, inventario):
            if secao.id_secao == "7.1.1":
                continue  # Cobertura especial: testes de regressão das listas a)-h).
            chunks = [por_id[i] for i in unidade["ids_chunks"]]
            self.assertEqual(" ".join(c.conteudo for c in chunks).split(), secao.texto.split())
            for fragmento in secao.fragmentos:
                recuperado = " ".join(
                    f.texto for c in chunks for f in c.fragmentos
                    if f.numero_pagina == fragmento.numero_pagina
                )
                self.assertEqual(recuperado.split(), fragmento.texto.split())

    def test_conservacao_estrutura_portaria_e_contexto(self):
        parser = ParserEstruturalPortaria()
        chunker = ChunkerEstrutural()
        for secao in self.portaria[1:]:
            blocos = parser.parse(secao)
            chunks = chunker.gerar_chunks(secao, blocos)
            if not blocos:
                self.assertEqual(chunks[0].conteudo, secao.texto)
                continue
            original = chunker.PADRAO_CABECALHO_ARTIGO.sub("", secao.texto, count=1)
            original = chunker.PADRAO_ESTRUTURA.sub("", original)
            representado = " ".join(f.texto for f in chunker._fragmentos_introducao(secao))
            representado += " " + " ".join(b.texto for b in blocos)
            self.assertEqual(original.split(), representado.split())
            for bloco in blocos:
                self.assertTrue(bloco.fragmentos)
                self.assertTrue(any(bloco.texto in c.texto_recuperacao for c in chunks))
            for chunk in chunks:
                self.assertTrue(chunk.fragmentos_contexto)

    def test_hierarquia_inciso_dentro_paragrafo_e_art16(self):
        parser = ParserEstruturalPortaria()
        for numero, paragrafo in ((24, 3), (25, 1)):
            secao = next(s for s in self.portaria if s.id_secao == f"Art. {numero}.")
            por_id = {b.identificador: b for b in parser.parse(secao)}
            for inciso in ("I", "II"):
                identificador_pai = f"Art.{numero}.§{paragrafo}"
                self.assertEqual(por_id[f"{identificador_pai}.{inciso}"].identificador_pai, identificador_pai)
                self.assertIn(f"Art.{numero}.{inciso}", por_id)
        secao = next(s for s in self.portaria if s.id_secao == "Art. 16.")
        blocos = parser.parse(secao)
        self.assertEqual(len(blocos), 36)
        self.assertEqual(len(ChunkerEstrutural().gerar_chunks(secao, blocos)), 31)
        secao = next(s for s in self.portaria if s.id_secao == "Art. 1º")
        self.assertIn("Art.1º.§unico", [b.identificador for b in parser.parse(secao)])

    def test_limites_nao_perdem_conteudo_e_relatorio_nao_oculta_pendencias(self):
        referencias = None
        for limite in (250, 350, 500):
            chunks = gerar_chunks_corpus(self.manual, self.portaria, limite)
            inventario = inventariar_unidades(self.manual + self.portaria, chunks, limite)
            por_id = {c.id_chunk: c for c in chunks}
            representado = [" ".join(por_id[i].conteudo for i in u["ids_chunks"]).split() for u in inventario]
            if referencias is None:
                referencias = representado
            self.assertEqual(representado, referencias)
            resumo = resumir_tamanhos(chunks, limite)
            self.assertEqual(len(resumo["pendencias"]), sum(len(c.conteudo.split()) > limite for c in chunks))
            self.assertGreater(resumo["caracteres_adicionados_pelo_contexto"], 0)
        caderno = [c for c in self.chunks if c.caminho_estrutural.startswith("7.1.1.")]
        self.assertEqual(len(caderno), 14)
        self.assertEqual(sum(len(c.conteudo.split()) for c in caderno), 2581)


if __name__ == "__main__":
    unittest.main()
