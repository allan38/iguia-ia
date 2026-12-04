"""Composicao completa e normativa sem geracao ou servicos externos."""

import json
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import call, patch

from iguia_ai.catalogo_requisitos import RequisitoNormativo, obter_requisito
from iguia_ai.geracao.consulta_hyde import (
    COMPOSICOES_CONSULTA_HYDE,
    VARIANTES_HYDE,
    construir_consulta_hyde,
    validar_composicao_hyde,
)
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.solicitacoes import solicitacao_de_dados


def dados_solicitacao_hyde(especie="IP", requisitos=None):
    return {
        "caderno": {
            "titulo": "CADERNO_CANARIO_NAO_ENVIAR",
            "especie_ig": especie,
            "produto_servico": "CAMPO_PRODUTO_CANARIO_NAO_ENVIAR",
        },
        "secao": {
            "titulo": "  Viticultura na produção de uvas\nEtapas locais  ",
            "conteudo": "CONTEUDO_CANARIO_NAO_ENVIAR: tecnica exclusiva da IG.",
            "requisitos_normativos": ["PROCESSO_IP"] if requisitos is None else requisitos,
        },
    }


class TestesConsultaHyde(unittest.TestCase):
    def test_completa_padrao_e_explicitamente_igual_a_consulta_atual(self):
        solicitacao = solicitacao_de_dados(dados_solicitacao_hyde())
        original = asdict(solicitacao)
        self.assertEqual(construir_consulta_hyde(solicitacao), construir_consulta(solicitacao))
        self.assertEqual(construir_consulta_hyde(solicitacao, "completa"), construir_consulta(solicitacao))
        self.assertEqual(asdict(solicitacao), original)

    def test_completa_delega_construcao_existente_sem_manter_copia_da_regra(self):
        solicitacao = solicitacao_de_dados(dados_solicitacao_hyde())
        with patch("iguia_ai.geracao.consulta_hyde.construir_consulta", return_value="Consulta delegada.") as construir:
            self.assertEqual(construir_consulta_hyde(solicitacao, "completa"), "Consulta delegada.")
        construir.assert_called_once_with(solicitacao)

    def test_normativa_contem_somente_especie_titulo_literal_e_descricao_do_catalogo(self):
        dados = dados_solicitacao_hyde()
        solicitacao = solicitacao_de_dados(dados)
        descricao = obter_requisito(RequisitoNormativo.PROCESSO_IP).descricao_semantica
        esperado = (
            "Espécie de IG: Indicação de Procedência (IP).\n\n"
            f"Título da seção: {dados['secao']['titulo']}\n\n"
            "Requisitos normativos associados à seção:\n"
            f"- {descricao}"
        )
        consulta = construir_consulta_hyde(solicitacao, "normativa")
        self.assertEqual(consulta, esperado)
        for valor in (dados["caderno"]["titulo"], dados["caderno"]["produto_servico"], dados["secao"]["conteudo"]):
            self.assertNotIn(valor, consulta)
        self.assertNotIn("Contexto:", consulta)
        self.assertNotIn("PROCESSO_IP", consulta)

    def test_normativa_nao_usa_construtor_da_consulta_completa(self):
        solicitacao = solicitacao_de_dados(dados_solicitacao_hyde())
        with patch("iguia_ai.geracao.consulta_hyde.construir_consulta", side_effect=AssertionError("Consulta completa nao deve ser construida.")):
            consulta = construir_consulta_hyde(solicitacao, "normativa")
        self.assertIn("Indicação de Procedência (IP)", consulta)

    def test_varios_requisitos_usam_todas_descricoes_do_catalogo_na_ordem_recebida(self):
        requisitos = ["SANCOES", "MECANISMO_CONTROLE", "CONDICOES_USO"]
        solicitacao = solicitacao_de_dados(dados_solicitacao_hyde(requisitos=requisitos))
        with patch("iguia_ai.geracao.consulta_hyde.obter_requisito", wraps=obter_requisito) as obter:
            consulta = construir_consulta_hyde(solicitacao, "normativa")
        self.assertEqual(obter.call_args_list, [call(RequisitoNormativo(requisito)) for requisito in requisitos])
        descricoes = [obter_requisito(RequisitoNormativo(requisito)).descricao_semantica for requisito in requisitos]
        self.assertEqual([consulta.index(descricao) for descricao in descricoes], sorted(consulta.index(descricao) for descricao in descricoes))
        for descricao in descricoes:
            self.assertEqual(consulta.count(descricao), 1)

    def test_denominacao_origem_preserva_descricao_especifica_da_especie(self):
        solicitacao = solicitacao_de_dados(dados_solicitacao_hyde("DO", ["CARACTERISTICAS_DO"]))
        consulta = construir_consulta_hyde(solicitacao, "normativa")
        self.assertIn("Espécie de IG: Denominação de Origem (DO).", consulta)
        self.assertIn(obter_requisito(RequisitoNormativo.CARACTERISTICAS_DO).descricao_semantica, consulta)
        self.assertNotIn("Indicação de Procedência (IP)", consulta)

    def test_secao_sem_requisitos_nao_inventa_associacoes_pelo_titulo(self):
        solicitacao = solicitacao_de_dados(dados_solicitacao_hyde(requisitos=[]))
        consulta = construir_consulta_hyde(solicitacao, "normativa")
        self.assertIn(solicitacao.secao.titulo, consulta)
        self.assertIn("Nenhum requisito associado informado pelo domínio.", consulta)
        self.assertNotIn(obter_requisito(RequisitoNormativo.PROCESSO_IP).descricao_semantica, consulta)

    def test_produto_presente_no_titulo_nao_e_apagado_ou_normalizado(self):
        dados = dados_solicitacao_hyde()
        dados["caderno"]["produto_servico"] = "uvas"
        solicitacao = solicitacao_de_dados(dados)
        consulta = construir_consulta_hyde(solicitacao, "normativa")
        self.assertIn(f"Título da seção: {dados['secao']['titulo']}", consulta)
        self.assertEqual(consulta.count("uvas"), 1)

    def test_tipos_e_composicoes_invalidos_sao_rejeitados(self):
        solicitacao = solicitacao_de_dados(dados_solicitacao_hyde())
        self.assertEqual(COMPOSICOES_CONSULTA_HYDE, ("completa", "normativa"))
        self.assertEqual(dict(VARIANTES_HYDE), {"completa": "A2.1", "normativa": "A2.2"})
        for composicao in COMPOSICOES_CONSULTA_HYDE:
            self.assertEqual(validar_composicao_hyde(composicao), composicao)
        for invalido in (None, "", "A2.2", "Normativa", " normativa ", 2, True, [], {}):
            with self.subTest(composicao=invalido), self.assertRaises(ValueError):
                construir_consulta_hyde(solicitacao, invalido)
        for invalida in (None, {}, "consulta pronta", True):
            with self.subTest(solicitacao=invalida), self.assertRaises(ValueError):
                construir_consulta_hyde(invalida, "normativa")

    def test_36_casos_preservam_completa_e_normativa_independe_dos_campos_excluidos(self):
        caminho = Path(__file__).resolve().parents[1] / "dados/experimentos/avaliacao/casos_36_selecionados.jsonl"
        casos = [json.loads(linha) for linha in caminho.read_text(encoding="utf-8-sig").splitlines() if linha.strip()]
        self.assertEqual(len(casos), 36)
        for caso in casos:
            with self.subTest(case_id=caso["case_id"]):
                dados = caso["solicitacao"]
                solicitacao = solicitacao_de_dados(dados)
                self.assertEqual(construir_consulta_hyde(solicitacao, "completa"), construir_consulta(solicitacao))
                normativa = construir_consulta_hyde(solicitacao, "normativa")
                alterados = deepcopy(dados)
                canarios = (
                    f"CADERNO_PRIVADO_CANARIO_{caso['case_id']}",
                    f"PRODUTO_PRIVADO_CANARIO_{caso['case_id']}",
                    f"CONTEUDO_PRIVADO_CANARIO_{caso['case_id']}",
                )
                alterados["caderno"]["titulo"], alterados["caderno"]["produto_servico"], alterados["secao"]["conteudo"] = canarios
                self.assertEqual(construir_consulta_hyde(solicitacao_de_dados(alterados), "normativa"), normativa)
                for canario in canarios:
                    self.assertNotIn(canario, normativa)
                for requisito in solicitacao.secao.requisitos_normativos:
                    self.assertIn(obter_requisito(requisito).descricao_semantica, normativa)


if __name__ == "__main__":
    unittest.main()
