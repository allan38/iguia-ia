import unittest
from dataclasses import FrozenInstanceError, asdict, fields, replace
from types import MappingProxyType

from iguia_ai.catalogo_requisitos import (
    CATALOGO_REQUISITOS,
    VERSAO_CATALOGO,
    EntradaCatalogoRequisito,
    EspecieIg,
    RequisitoNormativo,
    obter_requisito,
)


# Descrições breves definidas pelo usuário para o contrato do catálogo versão 2.
DESCRICOES_ESPERADAS = {
    "NOME_GEOGRAFICO": (
        "Identificação do nome geográfico ou gentílico que designa a região e será objeto "
        "da proteção da Indicação Geográfica."
    ),
    "DESCRICAO_PRODUTO": (
        "Descrição do produto ou serviço associado à IG, incluindo sua natureza, "
        "características e particularidades."
    ),
    "DELIMITACAO_AREA": (
        "Descrição da área geográfica abrangida pela IG, seus limites territoriais "
        "e sua correspondência com a delimitação oficial."
    ),
    "PROCESSO_IP": (
        "Descrição do processo de extração, produção, fabricação ou prestação do "
        "serviço pelo qual o nome geográfico se tornou conhecido."
    ),
    "CARACTERISTICAS_DO": (
        "Descrição das qualidades ou características do produto ou serviço decorrentes "
        "do meio geográfico, incluindo fatores naturais e humanos e o processo "
        "de obtenção ou prestação."
    ),
    "MECANISMO_CONTROLE": (
        "Descrição dos mecanismos utilizados para verificar o cumprimento das "
        "especificações pelos produtores ou prestadores de serviços e pelos "
        "produtos ou serviços."
    ),
    "CONDICOES_USO": (
        "Definição das condições, obrigações e proibições relacionadas ao direito "
        "de utilização da Indicação Geográfica."
    ),
    "SANCOES": (
        "Descrição das eventuais sanções aplicáveis ao descumprimento das condições "
        "e proibições de uso da Indicação Geográfica."
    ),
}


class TestesCatalogoRequisitos(unittest.TestCase):
    def test_catalogo_cobre_exatamente_os_oito_identificadores_do_dominio(self):
        self.assertEqual(VERSAO_CATALOGO, "2")
        self.assertEqual({item.value for item in RequisitoNormativo}, set(DESCRICOES_ESPERADAS))
        self.assertEqual(set(CATALOGO_REQUISITOS), set(RequisitoNormativo))
        self.assertEqual(len(CATALOGO_REQUISITOS), 8)
        for identificador, entrada in CATALOGO_REQUISITOS.items():
            with self.subTest(identificador=identificador):
                self.assertIsInstance(identificador, RequisitoNormativo)
                self.assertIsInstance(entrada, EntradaCatalogoRequisito)
                self.assertIs(entrada.identificador, identificador)
                self.assertIs(obter_requisito(identificador), entrada)

    def test_descricoes_breves_preservam_exatamente_os_textos_do_pedido(self):
        for identificador, descricao in DESCRICOES_ESPERADAS.items():
            with self.subTest(identificador=identificador):
                entrada = obter_requisito(RequisitoNormativo(identificador))
                self.assertEqual(entrada.descricao_semantica, descricao)

    def test_entradas_contem_somente_descricao_identificador_e_aplicabilidade_interna(self):
        campos_permitidos = {"identificador", "descricao_semantica", "especies_aplicaveis"}
        self.assertEqual({campo.name for campo in fields(EntradaCatalogoRequisito)}, campos_permitidos)
        for entrada in CATALOGO_REQUISITOS.values():
            with self.subTest(identificador=entrada.identificador):
                self.assertEqual(set(asdict(entrada)), campos_permitidos)

    def test_aplicabilidade_exclusiva_ip_do_e_comum(self):
        self.assertEqual(
            obter_requisito(RequisitoNormativo.PROCESSO_IP).especies_aplicaveis,
            (EspecieIg.IP,),
        )
        self.assertEqual(
            obter_requisito(RequisitoNormativo.CARACTERISTICAS_DO).especies_aplicaveis,
            (EspecieIg.DO,),
        )
        exclusivos = {RequisitoNormativo.PROCESSO_IP, RequisitoNormativo.CARACTERISTICAS_DO}
        for identificador in set(RequisitoNormativo) - exclusivos:
            with self.subTest(identificador=identificador):
                entrada = obter_requisito(identificador)
                self.assertEqual(entrada.especies_aplicaveis, (EspecieIg.IP, EspecieIg.DO))
        self.assertEqual({item.value for item in EspecieIg}, {"IP", "DO"})

    def test_catalogo_e_entradas_nao_podem_ser_modificados(self):
        identificador = RequisitoNormativo.DELIMITACAO_AREA
        entrada = obter_requisito(identificador)
        self.assertIsInstance(CATALOGO_REQUISITOS, MappingProxyType)
        with self.assertRaises(TypeError):
            CATALOGO_REQUISITOS[identificador] = entrada
        with self.assertRaises(TypeError):
            del CATALOGO_REQUISITOS[identificador]
        with self.assertRaises(FrozenInstanceError):
            entrada.descricao_semantica = "Descrição substituída."
        self.assertIsInstance(entrada.especies_aplicaveis, tuple)
        with self.assertRaises(FrozenInstanceError):
            entrada.especies_aplicaveis = (EspecieIg.DO,)

    def test_obtencao_rejeita_identificadores_livres_ou_nao_validados(self):
        for identificador in ("DELIMITACAO_AREA", "orientacoes_delimitacao_geografica", "", None, 1, []):
            with self.subTest(identificador=identificador), self.assertRaises(ValueError):
                obter_requisito(identificador)
        with self.assertRaises(ValueError):
            RequisitoNormativo("orientacoes_delimitacao_geografica")

    def test_entrada_rejeita_dados_mutaveis_vazios_ou_com_tipos_invalidos(self):
        entrada = obter_requisito(RequisitoNormativo.DELIMITACAO_AREA)
        alteracoes = (
            {"identificador": "DELIMITACAO_AREA"},
            {"identificador": None},
            {"descricao_semantica": " "},
            {"descricao_semantica": ""},
            {"descricao_semantica": None},
            {"descricao_semantica": ["Descrição"]},
            {"especies_aplicaveis": [EspecieIg.IP]},
            {"especies_aplicaveis": ("IP",)},
            {"especies_aplicaveis": ()},
            {"especies_aplicaveis": (None,)},
        )
        for alteracao in alteracoes:
            with self.subTest(alteracao=alteracao), self.assertRaises(ValueError):
                replace(entrada, **alteracao)


if __name__ == "__main__":
    unittest.main()
