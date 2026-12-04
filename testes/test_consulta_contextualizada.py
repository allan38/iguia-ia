import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, asdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from iguia_ai.catalogo_requisitos import VERSAO_CATALOGO, obter_requisito
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.recuperacao.indice import IndiceVetorial
from iguia_ai.recuperacao.recuperador import principal, recuperar_solicitacao
from iguia_ai.solicitacoes import (
    DadosCaderno,
    DadosSecao,
    EspecieIg,
    RequisitoNormativo,
    SolicitacaoOrientacao,
    carregar_solicitacao,
    solicitacao_de_dados,
)
from testes.test_recuperacao import criar_chunk, criar_modelo_falso, metadados_modelo


def dados_solicitacao():
    return {
        "caderno": {
            "titulo": "  Caderno demonstrativo do Vale do São Francisco  ",
            "especie_ig": "IP",
            "produto_servico": "  Vinhos  ",
        },
        "secao": {
            "titulo": "Controle e Condições de Uso",
            "conteudo": "  Os produtores devem cumprir as especificações.\n\nHá verificações periódicas.  ",
            "requisitos_normativos": ["MECANISMO_CONTROLE", "CONDICOES_USO"],
        },
    }


class TestesSolicitacaoOrientacao(unittest.TestCase):
    def test_conversao_preserva_textos_e_representa_requisitos_com_enums(self):
        dados = dados_solicitacao()
        solicitacao = solicitacao_de_dados(dados)
        self.assertIs(solicitacao.caderno.especie_ig, EspecieIg.IP)
        self.assertEqual(solicitacao.caderno.titulo, dados["caderno"]["titulo"])
        self.assertEqual(solicitacao.caderno.produto_servico, dados["caderno"]["produto_servico"])
        self.assertEqual(solicitacao.secao.titulo, dados["secao"]["titulo"])
        self.assertEqual(solicitacao.secao.conteudo, dados["secao"]["conteudo"])
        self.assertEqual(
            solicitacao.secao.requisitos_normativos,
            (RequisitoNormativo.MECANISMO_CONTROLE, RequisitoNormativo.CONDICOES_USO),
        )
        with self.assertRaises(FrozenInstanceError):
            solicitacao.secao.conteudo = "Texto substituído."

    def test_construtor_direto_canonicaliza_especie_e_identificadores(self):
        caderno = DadosCaderno(titulo="Caderno de teste", especie_ig="DO", produto_servico="Vinho")
        secao = DadosSecao(
            titulo="Características", conteudo="Texto original.",
            requisitos_normativos=("CARACTERISTICAS_DO",),
        )
        solicitacao = SolicitacaoOrientacao(caderno=caderno, secao=secao)
        self.assertIs(solicitacao.caderno.especie_ig, EspecieIg.DO)
        self.assertIs(solicitacao.secao.requisitos_normativos[0], RequisitoNormativo.CARACTERISTICAS_DO)

    def test_construtores_diretos_nao_permitem_ignorar_validacao_do_dominio(self):
        caderno = DadosCaderno("Caderno de teste", EspecieIg.IP, "Vinhos")
        secao = DadosSecao("Controle", "Texto original.", ())
        invalidos = (
            lambda: DadosCaderno(None, "IP", "Vinhos"),
            lambda: DadosCaderno("Caderno", "IG", "Vinhos"),
            lambda: DadosCaderno("Caderno", "IP", None),
            lambda: DadosSecao("Controle", False, ()),
            lambda: DadosSecao("Controle", "Texto.", []),
            lambda: DadosSecao("Controle", "Texto.", ("REQUISITO_NOVO",)),
            lambda: DadosSecao("Controle", "Texto.", ("SANCOES", "SANCOES")),
            lambda: SolicitacaoOrientacao(caderno={}, secao=secao),
            lambda: SolicitacaoOrientacao(caderno=caderno, secao={}),
        )
        for construir in invalidos:
            with self.subTest(construir=construir), self.assertRaises(ValueError):
                construir()

    def test_secao_complementar_pode_ter_lista_explicita_vazia(self):
        dados = dados_solicitacao()
        dados["secao"]["requisitos_normativos"] = []
        solicitacao = solicitacao_de_dados(dados)
        self.assertEqual(solicitacao.secao.requisitos_normativos, ())
        consulta = construir_consulta(solicitacao)
        self.assertIn(dados["secao"]["titulo"], consulta)
        self.assertIn(dados["secao"]["conteudo"], consulta)
        self.assertNotIn(obter_requisito(RequisitoNormativo.MECANISMO_CONTROLE).descricao_semantica, consulta)

    def test_titulo_livre_nao_determina_quais_requisitos_estao_associados(self):
        dados = dados_solicitacao()
        dados["secao"]["titulo"] = "Seção criada livremente pelo usuário"
        dados["secao"]["requisitos_normativos"] = ["DELIMITACAO_AREA"]
        solicitacao = solicitacao_de_dados(dados)
        self.assertEqual(solicitacao.secao.requisitos_normativos, (RequisitoNormativo.DELIMITACAO_AREA,))
        self.assertIn(dados["secao"]["titulo"], construir_consulta(solicitacao))

    def test_todos_campos_do_contrato_aninhado_sao_obrigatorios(self):
        for bloco, campos in (
            (None, ("caderno", "secao")),
            ("caderno", ("titulo", "especie_ig", "produto_servico")),
            ("secao", ("titulo", "conteudo", "requisitos_normativos")),
        ):
            for campo in campos:
                dados = dados_solicitacao()
                alvo = dados if bloco is None else dados[bloco]
                del alvo[campo]
                with self.subTest(bloco=bloco, campo=campo), self.assertRaises(ValueError):
                    solicitacao_de_dados(dados)

    def test_campos_textuais_invalidos_e_especie_desconhecida_falham(self):
        for bloco, campo in (
            ("caderno", "titulo"), ("caderno", "produto_servico"),
            ("secao", "titulo"), ("secao", "conteudo"),
        ):
            for valor in ("", " \n ", None, 1, True, [], {}):
                dados = dados_solicitacao()
                dados[bloco][campo] = valor
                with self.subTest(bloco=bloco, campo=campo, valor=valor), self.assertRaises(ValueError):
                    solicitacao_de_dados(dados)
        for especie in ("IG", "ip", "", None, [], 1):
            dados = dados_solicitacao()
            dados["caderno"]["especie_ig"] = especie
            with self.subTest(especie=especie), self.assertRaises(ValueError):
                solicitacao_de_dados(dados)

    def test_requisitos_desconhecidos_descritivos_ou_repetidos_falham(self):
        requisitos_invalidos = (
            None, "MECANISMO_CONTROLE", {}, [None], [1], [[]],
            ["nome_geografico"], ["REQUISITO_NOVO"], ["INSTRUMENTO_DELIMITACAO"],
            ["orientacoes_nome_geografico"],
            [{"identificador": "NOME_GEOGRAFICO", "descricao": "Descrição enviada pelo cliente."}],
            ["MECANISMO_CONTROLE", "CONDICOES_USO", "MECANISMO_CONTROLE"],
        )
        for requisitos in requisitos_invalidos:
            dados = dados_solicitacao()
            dados["secao"]["requisitos_normativos"] = requisitos
            with self.subTest(requisitos=requisitos), self.assertRaises(ValueError):
                solicitacao_de_dados(dados)

    def test_requisitos_incompativeis_com_especie_sao_rejeitados(self):
        for especie, requisito in (("IP", "CARACTERISTICAS_DO"), ("DO", "PROCESSO_IP")):
            dados = dados_solicitacao()
            dados["caderno"]["especie_ig"] = especie
            dados["secao"]["requisitos_normativos"] = [requisito]
            with self.subTest(especie=especie, requisito=requisito), self.assertRaises(ValueError):
                solicitacao_de_dados(dados)

    def test_ground_truth_e_descricoes_do_cliente_nao_sao_entrada_de_dominio(self):
        for bloco, campo in (
            (None, "reference_context_ids"),
            (None, "orientacoes_normativas"),
            ("caderno", "contexto_caderno"),
            ("secao", "reference_context_ids"),
            ("secao", "descricao_semantica"),
            ("secao", "orientacoes_normativas"),
        ):
            dados = dados_solicitacao()
            alvo = dados if bloco is None else dados[bloco]
            alvo[campo] = ["Dado desconhecido enviado pelo cliente"]
            with self.subTest(bloco=bloco, campo=campo), self.assertRaises(ValueError):
                solicitacao_de_dados(dados)
        for ancestrais in ([], ["Controle"]):
            dados = dados_solicitacao()
            dados["secao"]["secoes_ancestrais"] = ancestrais
            with self.subTest(ancestrais=ancestrais), self.assertRaisesRegex(ValueError, "desconhecidos"):
                solicitacao_de_dados(dados)

    def test_contrato_plano_antigo_nao_e_aceito_silenciosamente(self):
        antigo = {
            "titulo_secao": "Controle",
            "conteudo_secao": "Texto original.",
            "especie_ig": "IP",
            "requisitos_normativos": [{"identificador": "nome", "descricao": "Descrição livre."}],
        }
        with self.assertRaises(ValueError):
            solicitacao_de_dados(antigo)

    def test_carregamento_aceita_bom_e_rejeita_json_sem_objeto(self):
        with tempfile.TemporaryDirectory() as diretorio:
            caminho = Path(diretorio) / "solicitacao.json"
            dados = dados_solicitacao()
            caminho.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8-sig")
            self.assertEqual(carregar_solicitacao(caminho), solicitacao_de_dados(dados))
            for texto in ("{", "[]", "null"):
                caminho.write_text(texto, encoding="utf-8")
                with self.subTest(texto=texto), self.assertRaises(ValueError):
                    carregar_solicitacao(caminho)


class TestesConsultaContextualizada(unittest.TestCase):
    def setUp(self):
        self.dados = dados_solicitacao()
        self.solicitacao = solicitacao_de_dados(self.dados)
        self.modelo = criar_modelo_falso(limite_tokens=2048)
        # O índice não tem metadados de requisito: f e g são evidências distintas.
        self.chunks = (criar_chunk("Art.16.II.f"), criar_chunk("Art.16.II.g"))
        self.indice = IndiceVetorial(
            self.chunks, np.array([[0.6, 0.8], [0.0, 1.0]], dtype=np.float32),
            metadados_modelo(self.modelo),
        )

    def test_consulta_inclui_dominio_e_descricoes_de_todos_requisitos(self):
        consulta = construir_consulta(self.solicitacao)
        self.assertIn(f"Título da seção: {self.solicitacao.secao.titulo}", consulta.splitlines())
        # Preserva a consulta da fixture com catálogo versão 2, anterior à hierarquia.
        self.assertEqual(
            sha256(consulta.encode("utf-8")).hexdigest(),
            "546cf47d8e57096b8f2fdd0820e2243701bb20d4f5f37e001bc6def7844f220e",
        )
        for texto in (
            "Caderno de Especificações Técnicas", "INPI", "Indicação de Procedência",
            self.dados["caderno"]["titulo"], self.dados["caderno"]["produto_servico"],
            self.dados["secao"]["titulo"], self.dados["secao"]["conteudo"],
        ):
            with self.subTest(texto=texto):
                self.assertIn(texto, consulta)
        entradas = [obter_requisito(requisito) for requisito in self.solicitacao.secao.requisitos_normativos]
        for entrada in entradas:
            self.assertIn(f"- {entrada.descricao_semantica}", consulta.splitlines())
        self.assertLess(
            consulta.index(entradas[0].descricao_semantica),
            consulta.index(entradas[1].descricao_semantica),
        )
        dados_do = dados_solicitacao()
        dados_do["caderno"]["especie_ig"] = "DO"
        self.assertIn("Denominação de Origem", construir_consulta(solicitacao_de_dados(dados_do)))

    def test_embedding_recebe_todas_descricoes_e_preserva_evidencias_distintas(self):
        resultados = recuperar_solicitacao(self.solicitacao, self.modelo, self.indice, top_k=5)
        self.modelo.modelo.encode.assert_called_once()
        textos_encoder = self.modelo.modelo.encode.call_args.args[0]
        self.assertEqual(len(textos_encoder), 1)
        consulta_encoder = textos_encoder[0]
        self.assertEqual(consulta_encoder, construir_consulta(self.solicitacao))
        self.assertIn(self.solicitacao.secao.conteudo, consulta_encoder)
        for requisito in self.solicitacao.secao.requisitos_normativos:
            entrada = obter_requisito(requisito)
            self.assertIn(entrada.descricao_semantica, consulta_encoder)
        self.assertNotEqual(consulta_encoder, self.solicitacao.secao.conteudo)
        self.assertEqual(tuple(item.chunk for item in resultados), self.chunks)
        for resultado, original in zip(resultados, self.chunks):
            self.assertIs(resultado.chunk, original)
            self.assertEqual(resultado.chunk.fragmentos, original.fragmentos)
            self.assertEqual(resultado.chunk.fragmentos_contexto, original.fragmentos_contexto)
        self.assertEqual(self.solicitacao.secao.conteudo, self.dados["secao"]["conteudo"])

    def test_consulta_nao_injeta_enriquecimento_antigo_ou_identificadores(self):
        consulta = construir_consulta(self.solicitacao)
        for texto_antigo in (
            "Descrição semântica:", "Temas relacionados:",
            "Referências normativas relacionadas", "Observações:",
            "Portaria INPI/PR nº 04/2022", "Manual de Indicações Geográficas",
            "7.1.1", "art. 15", "art. 16",
            "MECANISMO_CONTROLE", "CONDICOES_USO",
        ):
            with self.subTest(texto_antigo=texto_antigo):
                self.assertNotIn(texto_antigo, consulta)

    def test_conteudo_com_citacoes_e_identificadores_e_preservado_no_embedding(self):
        dados = dados_solicitacao()
        conteudo = (
            '  Conforme art. 16, inciso II, alínea "f" da Portaria INPI/PR nº 04/2022,\n'
            'o controle segue o Manual de Indicações Geográficas, item 7.1.1.\n\n'
            'MECANISMO_CONTROLE é o identificador citado no texto original.\n'
            'Observações: preservar esta redação e suas citações.\t  '
        )
        dados["secao"]["conteudo"] = conteudo
        solicitacao = solicitacao_de_dados(dados)
        recuperar_solicitacao(solicitacao, self.modelo, self.indice)
        consulta_encoder = self.modelo.modelo.encode.call_args.args[0][0]
        self.assertIn(conteudo, consulta_encoder)
        self.assertTrue(consulta_encoder.endswith(conteudo))
        self.assertEqual(consulta_encoder.count(conteudo), 1)
        self.assertEqual(solicitacao.secao.conteudo, conteudo)
        self.assertEqual(dados["secao"]["conteudo"], conteudo)

    def test_consulta_contextualizada_excedente_falha_antes_de_carregar_pesos(self):
        modelo = criar_modelo_falso(limite_tokens=5)
        encoder = modelo.modelo
        modelo.modelo = None
        indice = IndiceVetorial(self.chunks, self.indice.matriz, metadados_modelo(modelo))
        with patch.object(modelo, "carregar_modelo") as carregar:
            with self.assertRaisesRegex(ValueError, "excedem o limite"):
                recuperar_solicitacao(self.solicitacao, modelo, indice)
        carregar.assert_not_called()
        encoder.encode.assert_not_called()

    def test_construtor_da_consulta_rejeita_dados_nao_validados(self):
        for invalido in (None, {}, "Texto isolado"):
            with self.subTest(invalido=invalido), self.assertRaises(ValueError):
                construir_consulta(invalido)


class TestesCliConsultaContextualizada(unittest.TestCase):
    def setUp(self):
        temporario = tempfile.TemporaryDirectory()
        self.addCleanup(temporario.cleanup)
        self.raiz = Path(temporario.name)
        self.caminho = self.raiz / "solicitacao.json"
        self.dados = dados_solicitacao()
        self.caminho.write_text(json.dumps(self.dados, ensure_ascii=False), encoding="utf-8")
        self.modelo = criar_modelo_falso(limite_tokens=2048)
        self.chunks = (criar_chunk("chunk_sem_metadata_de_requisito"),)
        self.indice = IndiceVetorial(
            self.chunks, np.array([[0.6, 0.8]], dtype=np.float32), metadados_modelo(self.modelo),
        )
        self.configuracao = {
            "diretorio_indice": self.raiz / "indice",
            "arquivo_chunks": self.raiz / "chunks.jsonl",
            "diretorio_modelos": self.raiz / "modelos",
            "revisao_modelo": self.modelo.revisao,
            "dispositivo": "cpu", "tamanho_lote": 2, "top_k": 5,
        }

    def executar(self, argumentos):
        saida = io.StringIO()
        with (
            patch("sys.argv", ["recuperador", *argumentos]),
            patch("iguia_ai.experimentos.preparar_indice.carregar_configuracao", return_value=self.configuracao),
            patch("iguia_ai.recuperacao.recuperador.carregar_indice", return_value=self.indice),
            patch("iguia_ai.recuperacao.recuperador.EmbeddingsBge", return_value=self.modelo),
            redirect_stdout(saida),
        ):
            principal()
        return json.loads(saida.getvalue())

    def test_json_da_cli_alimenta_embedding_e_preserva_entrada_e_origem(self):
        bytes_originais = self.caminho.read_bytes()
        registro = self.executar(["--solicitacao", str(self.caminho)])
        self.assertEqual(registro["texto_entrada"], self.dados["secao"]["conteudo"])
        self.assertEqual(registro["solicitacao"], self.dados)
        self.assertEqual(registro["top_k"], 5)
        self.assertEqual(registro["versao_catalogo_requisitos"], VERSAO_CATALOGO)
        self.assertGreaterEqual(registro["latencia_recuperacao_ms"], 0)
        consulta_encoder = self.modelo.modelo.encode.call_args.args[0][0]
        self.assertEqual(consulta_encoder, registro["consulta_recuperacao"])
        for requisito in self.dados["secao"]["requisitos_normativos"]:
            self.assertIn(obter_requisito(RequisitoNormativo(requisito)).descricao_semantica, consulta_encoder)
        self.modelo.modelo.encode.assert_called_once()
        chunk_serializado = json.loads(json.dumps(asdict(self.chunks[0]), ensure_ascii=False))
        resultado = registro["resultados"][0]
        self.assertEqual({campo: resultado[campo] for campo in chunk_serializado}, chunk_serializado)
        self.assertEqual(self.caminho.read_bytes(), bytes_originais)

    def test_texto_legado_preserva_interface_e_embedding_original(self):
        texto = "Texto curto para recuperação direta."
        registro = self.executar(["--texto", texto])
        self.assertEqual(registro["texto_entrada"], texto)
        self.assertEqual(self.modelo.modelo.encode.call_args.args[0], [texto])
        self.assertNotIn("solicitacao", registro)

    def test_somente_consulta_exibe_entrada_efetiva_sem_configuracao_indice_ou_modelo(self):
        for argumentos, consulta in (
            (
                ["--solicitacao", str(self.caminho), "--somente-consulta"],
                construir_consulta(solicitacao_de_dados(self.dados)),
            ),
            (["--texto", "Texto de busca direta.", "--somente-consulta"], "Texto de busca direta."),
        ):
            saida = io.StringIO()
            with (
                self.subTest(argumentos=argumentos),
                patch("sys.argv", ["recuperador", *argumentos]),
                patch("iguia_ai.experimentos.preparar_indice.carregar_configuracao") as carregar_configuracao,
                patch("iguia_ai.recuperacao.recuperador.carregar_indice") as carregar_indice,
                patch("iguia_ai.recuperacao.recuperador.EmbeddingsBge") as criar_modelo,
                redirect_stdout(saida),
            ):
                principal()
            registro = json.loads(saida.getvalue())
            self.assertEqual(registro["consulta_recuperacao"], consulta)
            self.assertIs(registro["recuperacao_executada"], False)
            self.assertNotIn("resultados", registro)
            self.assertNotIn("tokens_consulta_bge", registro)
            carregar_configuracao.assert_not_called()
            carregar_indice.assert_not_called()
            criar_modelo.assert_not_called()
            if "--solicitacao" in argumentos:
                self.assertEqual(registro["solicitacao"], self.dados)
                self.assertEqual(registro["versao_catalogo_requisitos"], VERSAO_CATALOGO)
            else:
                self.assertNotIn("solicitacao", registro)

    def test_json_ou_requisito_invalido_falham_antes_do_indice_e_encoder(self):
        especie_invalida = dados_solicitacao()
        especie_invalida["caderno"]["especie_ig"] = "IG"
        requisito_incompativel = dados_solicitacao()
        requisito_incompativel["secao"]["requisitos_normativos"] = ["CARACTERISTICAS_DO"]
        requisito_desconhecido = dados_solicitacao()
        requisito_desconhecido["secao"]["requisitos_normativos"] = ["ORIENTACOES_LIVRES"]
        ancestrais_vazios = dados_solicitacao()
        ancestrais_vazios["secao"]["secoes_ancestrais"] = []
        ancestrais_informados = dados_solicitacao()
        ancestrais_informados["secao"]["secoes_ancestrais"] = ["Controle"]
        entradas_invalidas = (
            "{", json.dumps(especie_invalida), json.dumps(requisito_incompativel),
            json.dumps(requisito_desconhecido), json.dumps(ancestrais_vazios),
            json.dumps(ancestrais_informados),
        )
        for texto, modo in (
            (texto, modo)
            for texto in entradas_invalidas
            for modo in ([], ["--somente-consulta"])
        ):
            self.caminho.write_text(texto, encoding="utf-8")
            erros = io.StringIO()
            with (
                self.subTest(texto=texto, modo=modo),
                patch("sys.argv", ["recuperador", "--solicitacao", str(self.caminho), *modo]),
                patch("iguia_ai.experimentos.preparar_indice.carregar_configuracao", return_value=self.configuracao),
                patch("iguia_ai.recuperacao.recuperador.carregar_indice") as carregar_indice,
                patch("iguia_ai.recuperacao.recuperador.EmbeddingsBge") as criar_modelo,
                redirect_stderr(erros),
                self.assertRaises(SystemExit) as encerramento,
            ):
                principal()
            self.assertEqual(encerramento.exception.code, 2)
            self.assertTrue(erros.getvalue())
            carregar_indice.assert_not_called()
            criar_modelo.assert_not_called()

    def test_cli_exige_uma_unica_forma_de_entrada(self):
        for argumentos in ([], ["--texto", "texto", "--solicitacao", str(self.caminho)]):
            with (
                self.subTest(argumentos=argumentos),
                patch("sys.argv", ["recuperador", *argumentos]),
                patch("iguia_ai.recuperacao.recuperador.carregar_indice") as carregar_indice,
                patch("iguia_ai.recuperacao.recuperador.EmbeddingsBge") as criar_modelo,
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as encerramento,
            ):
                principal()
            self.assertEqual(encerramento.exception.code, 2)
            carregar_indice.assert_not_called()
            criar_modelo.assert_not_called()


if __name__ == "__main__":
    unittest.main()
