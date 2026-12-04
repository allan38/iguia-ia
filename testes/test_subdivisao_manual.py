import re
import unittest
import warnings
from dataclasses import replace
from pathlib import Path

from iguia_ai.chunking.decisao_chunking import AcaoChunking
from iguia_ai.chunking.planejador_chunking_manual import PlanejadorChunkingManual
from iguia_ai.ingestao.parser_manual import ParserManual
from iguia_ai.ingestao.parser_estrutural_manual import ParserEstruturalManual
from iguia_ai.ingestao.modelos import FragmentoPagina
from iguia_ai.ingestao.leitor_pdf import LeitorPdf


class TestesSubdivisaoManual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raiz = Path(__file__).resolve().parents[1]
        paginas = LeitorPdf().ler(
            raiz / "dados/brutos/Manual_de_IG_2026_02_03.pdf", "manual"
        )
        cls.secoes = ParserManual().parse(paginas)
        secao = next(secao for secao in cls.secoes if secao.id_secao == "7.1.1")
        cls.parser = ParserEstruturalManual()
        cls.blocos = cls.parser.parse(secao)
        cls.por_id = {bloco.identificador: bloco for bloco in cls.blocos}

    def verificar_particao(self, pai, filhos):
        self.assertEqual(
            " ".join(filho.texto for filho in filhos).split(), pai.texto.split()
        )
        self.assertEqual(len({filho.identificador for filho in filhos}), len(filhos))
        for filho in filhos:
            self.assertEqual(filho.fonte, pai.fonte)
            self.assertEqual(filho.identificador_pai, pai.identificador)
            self.assertEqual(filho.pagina_inicio, filho.fragmentos[0].numero_pagina)
            self.assertEqual(filho.pagina_fim, filho.fragmentos[-1].numero_pagina)

        # A igualdade por página detecta perda, duplicação e atribuição
        # indevida de conteúdo, além da igualdade global acima.
        for original in pai.fragmentos:
            trechos = [
                fragmento.texto
                for filho in filhos
                for fragmento in filho.fragmentos
                if fragmento.numero_pagina == original.numero_pagina
            ]
            self.assertEqual(" ".join(trechos).split(), original.texto.split())

    def test_resultados_originais_pdf_preservados(self):
        self.assertEqual(len(self.secoes), 84)
        esperado = [
            ("intro", 604, 3920, 63, 65, 3),
            ("a", 86, 532, 65, 65, 1),
            ("b", 58, 352, 65, 65, 1),
            ("c", 66, 450, 65, 65, 1),
            ("d", 228, 1424, 65, 66, 2),
            ("e", 343, 2286, 66, 67, 2),
            ("f", 915, 5992, 67, 70, 4),
            ("g", 157, 997, 70, 70, 1),
            ("h", 124, 833, 71, 71, 1),
        ]
        obtido = [
            (
                bloco.identificador.removeprefix("7.1.1."), len(bloco.texto.split()),
                len(bloco.texto), bloco.pagina_inicio, bloco.pagina_fim, len(bloco.fragmentos),
            )
            for bloco in self.blocos
        ]
        self.assertEqual(obtido, esperado)
        self.assertTrue(all("\n" in bloco.fragmentos[0].texto for bloco in self.blocos))
        precisam_subdivisao = [
            decisao.bloco.identificador
            for decisao in PlanejadorChunkingManual().planejar(self.blocos)
            if decisao.acao == AcaoChunking.PRECISA_SUBDIVISAO
        ]
        self.assertEqual(precisam_subdivisao, ["7.1.1.intro", "7.1.1.f"])

    def test_grupos_introducao_preservam_resumo_e_origem(self):
        pai = self.por_id["7.1.1.intro"]
        filhos = self.parser.subdividir(pai)
        self.assertEqual(
            [filho.identificador for filho in filhos],
            [
                f"7.1.1.intro.{sufixo}"
                for sufixo in ("contexto", "requisitos", "orientacoes")
            ],
        )
        self.assertEqual([len(filho.texto.split()) for filho in filhos], [249, 130, 225])
        self.assertEqual(
            [(filho.pagina_inicio, filho.pagina_fim) for filho in filhos],
            [(63, 64), (64, 64), (64, 65)],
        )
        resumo = "\n".join(fragmento.texto for fragmento in filhos[1].fragmentos)
        self.assertEqual(re.findall(r"^([a-h])\)", resumo, re.M), list("abcdefgh"))
        self.verificar_particao(pai, filhos)

    def test_cortes_introducao_independem_paginas_e_ancora_quebrada(self):
        pai = self.por_id["7.1.1.intro"]
        esperado = self.parser.subdividir(pai)
        texto = "\n".join(fragmento.texto for fragmento in pai.fragmentos).replace(
            "Os requisitos mínimos", "Os requisitos\nmínimos"
        )
        # Cada linha passa a ocupar uma página, incluindo a âncora quebrada.
        fragmentos = tuple(
            FragmentoPagina(100 + indice, linha)
            for indice, linha in enumerate(texto.splitlines())
        )
        repaginado = replace(
            pai, fragmentos=fragmentos,
            pagina_inicio=fragmentos[0].numero_pagina,
            pagina_fim=fragmentos[-1].numero_pagina,
        )
        obtido = self.parser.subdividir(repaginado)
        self.assertEqual(
            [(filho.identificador, filho.texto) for filho in obtido],
            [(filho.identificador, filho.texto) for filho in esperado],
        )
        self.verificar_particao(repaginado, obtido)

    def test_introducao_incerta_preserva_original_e_informa_motivo(self):
        pai = self.por_id["7.1.1.intro"]
        original = "\n".join(fragmento.texto for fragmento in pai.fragmentos)
        casos = {
            "ausente": original.replace("Os requisitos mínimos", "Requisitos mínimos"),
            "duplicada": original + "\nOs requisitos mínimos que devem constar...",
            "fora_de_ordem": (
                "Contexto\nDevido à variedade de produtos e serviços...\n"
                "Os requisitos mínimos que devem constar..."
            ),
            "primeiro_grupo_vazio": original[original.index("Os requisitos mínimos"):],
        }
        for caso, texto in casos.items():
            with self.subTest(caso=caso):
                bloco = replace(pai, fragmentos=(FragmentoPagina(63, texto),))
                with self.assertWarns(RuntimeWarning):
                    resultado = self.parser.subdividir(bloco)
                self.assertIs(resultado[0], bloco)
                self.assertEqual(len(resultado), 1)

        for bloco in (
            replace(pai, fragmentos=()),
            replace(pai, texto=pai.texto + " Conteúdo sem origem."),
        ):
            with self.assertWarns(RuntimeWarning):
                self.assertIs(self.parser.subdividir(bloco)[0], bloco)

    def test_bloco_sem_perfil_preservado_sem_aviso(self):
        bloco = self.por_id["7.1.1.a"]
        with warnings.catch_warnings(record=True) as avisos:
            warnings.simplefilter("always")
            self.assertIs(self.parser.subdividir(bloco)[0], bloco)
        self.assertEqual(avisos, [])

    def test_grupos_controle_preservam_listas_avisos_e_origem(self):
        pai = self.por_id["7.1.1.f"]
        filhos = self.parser.subdividir(pai)
        self.assertEqual(
            [filho.identificador for filho in filhos],
            [
                f"7.1.1.f.{sufixo}"
                for sufixo in (
                    "finalidade_condicoes", "tipos",
                    "configuracao_custos", "estrutura_controle",
                )
            ],
        )
        self.assertEqual([len(filho.texto.split()) for filho in filhos], [147, 187, 319, 262])
        self.assertEqual(
            [(filho.pagina_inicio, filho.pagina_fim) for filho in filhos],
            [(67, 68), (68, 68), (68, 69), (69, 70)],
        )
        listas_esperadas = [
            ["i", "ii"],
            ["i", "ii", "iii"],
            ["i", "ii", "iii", "iv", "v"],
        ]
        for filho, rotulos in zip(filhos[:3], listas_esperadas):
            texto = "\n".join(fragmento.texto for fragmento in filho.fragmentos)
            self.assertEqual(re.findall(r"^(i|ii|iii|iv|v)\)", texto, re.M), rotulos)
        self.assertIn("O custo correspondente", filhos[2].texto)
        self.assertIn("Atenção!", filhos[2].texto)
        self.assertIn("Atenção!", filhos[3].texto)
        self.verificar_particao(pai, filhos)

    def test_cortes_controle_independem_paginas_e_mencoes_cabecalho(self):
        pai = self.por_id["7.1.1.f"]
        esperado = self.parser.subdividir(pai)
        linhas = [
            linha
            for fragmento in pai.fragmentos
            for linha in fragmento.texto.splitlines()
        ]
        # Todas as linhas numa página: o cabeçalho deve continuar distinto
        # das diversas menções à Estrutura de Controle no corpo do texto.
        pagina_unica = replace(
            pai, fragmentos=(FragmentoPagina(10, "\n".join(linhas)),),
            pagina_inicio=10, pagina_fim=10,
        )
        # Também desloca fronteiras para o interior das listas.
        varias_paginas = replace(
            pai,
            fragmentos=tuple(
                FragmentoPagina(100 + indice, linha)
                for indice, linha in enumerate(linhas)
            ),
            pagina_inicio=100, pagina_fim=100 + len(linhas) - 1,
        )
        for repaginado in (pagina_unica, varias_paginas):
            obtido = self.parser.subdividir(repaginado)
            self.assertEqual(
                [(filho.identificador, filho.texto) for filho in obtido],
                [(filho.identificador, filho.texto) for filho in esperado],
            )
            self.verificar_particao(repaginado, obtido)

    def test_cabecalho_controle_ausente_ou_duplicado_preserva_original(self):
        pai = self.por_id["7.1.1.f"]
        original = "\n".join(fragmento.texto for fragmento in pai.fragmentos)
        for texto in (
            original.replace("\nEstrutura de Controle\n", "\nEstrutura\n"),
            original + "\nEstrutura de Controle\nOutro conteúdo.",
        ):
            bloco = replace(pai, fragmentos=(FragmentoPagina(67, texto),))
            with self.assertWarns(RuntimeWarning):
                self.assertIs(self.parser.subdividir(bloco)[0], bloco)

    def test_planejador_avalia_filhos_sem_duplicar_pais(self):
        planejador = PlanejadorChunkingManual()
        candidatos = []
        for decisao in planejador.planejar(self.blocos):
            if decisao.acao == AcaoChunking.PRECISA_SUBDIVISAO:
                candidatos.extend(self.parser.subdividir(decisao.bloco))
            else:
                candidatos.append(decisao.bloco)
        decisoes = planejador.planejar(candidatos)
        self.assertEqual(len(candidatos), 14)
        self.assertEqual(len({bloco.identificador for bloco in candidatos}), 14)
        self.assertTrue(all(decisao.acao == AcaoChunking.DIRETO for decisao in decisoes))
        self.assertEqual(sum(decisao.quantidade_palavras for decisao in decisoes), 2581)
        self.assertNotIn("7.1.1.intro", [bloco.identificador for bloco in candidatos])
        self.assertNotIn("7.1.1.f", [bloco.identificador for bloco in candidatos])


if __name__ == "__main__":
    unittest.main()
