"""Composicao compartilhada das consultas e identidade das condicoes experimentais."""

from types import MappingProxyType

from iguia_ai.catalogo_requisitos import EspecieIg, obter_requisito
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.solicitacoes import SolicitacaoOrientacao


COMPOSICOES_CONSULTA_HYDE = ("completa", "normativa")
VERSOES_PROMPT_HYDE = ("1", "2")
VARIANTES_HYDE = MappingProxyType({"completa": "A2.1", "normativa": "A2.2"})


def validar_composicao_hyde(valor: str) -> str:
    """Mantem identificadores canonicos para configuracao e rastreabilidade."""
    if not isinstance(valor, str) or valor not in COMPOSICOES_CONSULTA_HYDE:
        raise ValueError("A composicao da consulta HyDE deve ser completa ou normativa.")
    return valor


def validar_versao_prompt_hyde(valor: str) -> str:
    """Distingue as instrucoes historicas das instrucoes recalibradas."""
    if not isinstance(valor, str) or valor not in VERSOES_PROMPT_HYDE:
        raise ValueError("A versao do prompt HyDE deve ser 1 ou 2.")
    return valor


def selecionar_composicao_consulta(
    composicao_consulta_hyde: str = "completa", composicao_consulta: str | None = None,
) -> str:
    """Aceita o nome generico e conserva o argumento historico da A2."""
    anterior = validar_composicao_hyde(composicao_consulta_hyde)
    if composicao_consulta is None:
        return anterior
    atual = validar_composicao_hyde(composicao_consulta)
    # Completa e o default historico; o argumento generico pode seleciona-lo ou substitui-lo.
    if anterior != "completa" and anterior != atual:
        raise ValueError("Os argumentos de composicao da consulta sao contraditorios.")
    return atual


def identificar_configuracao_experimental(
    arquitetura: str, composicao: str = "completa", versao_prompt_hyde: str = "1",
    *, reranking_habilitado: bool = False,
) -> str:
    """Identifica a condicao base e sua variante opcional com reranking."""
    if not isinstance(reranking_habilitado, bool):
        raise ValueError("reranking_habilitado deve ser booleano.")
    sufixo = "-R" if reranking_habilitado else ""
    validar_composicao_hyde(composicao)
    validar_versao_prompt_hyde(versao_prompt_hyde)
    if arquitetura == "A1":
        if versao_prompt_hyde != "1":
            raise ValueError("A A1 nao utiliza prompt HyDE; mantenha a versao padrao 1.")
        return ("A1" if composicao == "completa" else "A1.2") + sufixo
    if arquitetura != "A2":
        raise ValueError("A arquitetura experimental deve ser A1 ou A2.")
    if versao_prompt_hyde == "2":
        if composicao != "normativa":
            raise ValueError("O prompt HyDE recalibrado requer a consulta normativa (A2.3).")
        return "A2.3" + sufixo
    return VARIANTES_HYDE[composicao] + sufixo


def construir_consulta_hyde(
    solicitacao: SolicitacaoOrientacao, composicao: str = "completa",
) -> str:
    """Reutiliza a consulta completa ou seleciona somente os tres elementos normativos."""
    if not isinstance(solicitacao, SolicitacaoOrientacao):
        raise ValueError("E necessario fornecer uma SolicitacaoOrientacao validada.")
    validar_composicao_hyde(composicao)
    if composicao == "completa":
        return construir_consulta(solicitacao)

    especies = {
        EspecieIg.IP: "Indicação de Procedência (IP)",
        EspecieIg.DO: "Denominação de Origem (DO)",
    }
    descricoes = [
        f"- {obter_requisito(requisito).descricao_semantica}"
        for requisito in solicitacao.secao.requisitos_normativos
    ]
    return "\n\n".join((
        f"Espécie de IG: {especies[solicitacao.caderno.especie_ig]}.",
        f"Título da seção: {solicitacao.secao.titulo}",
        "Requisitos normativos associados à seção:\n"
        + ("\n\n".join(descricoes) or "Nenhum requisito associado informado pelo domínio."),
    ))
