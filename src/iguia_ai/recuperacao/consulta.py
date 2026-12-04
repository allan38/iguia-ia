"""Consulta contextualizada com dados do domínio e catálogo semântico interno."""

from iguia_ai.catalogo_requisitos import EspecieIg, obter_requisito
from iguia_ai.solicitacoes import SolicitacaoOrientacao


def construir_consulta(solicitacao: SolicitacaoOrientacao) -> str:
    """Acrescenta descrições breves dos requisitos e preserva o conteúdo original."""
    if not isinstance(solicitacao, SolicitacaoOrientacao):
        raise ValueError("É necessário fornecer uma SolicitacaoOrientacao validada.")
    especies = {
        EspecieIg.IP: "Indicação de Procedência (IP)",
        EspecieIg.DO: "Denominação de Origem (DO)",
    }
    caderno, secao = solicitacao.caderno, solicitacao.secao
    partes = [
        "Contexto: Avaliação orientativa de uma seção de um Caderno de Especificações "
        "Técnicas para pedido de registro de Indicação Geográfica no INPI.",
        f"Título do caderno: {caderno.titulo}",
        f"Espécie de IG: {especies[caderno.especie_ig]}.",
        f"Produto ou serviço: {caderno.produto_servico}",
        f"Título da seção: {secao.titulo}",
    ]
    requisitos = []
    for identificador in secao.requisitos_normativos:
        entrada = obter_requisito(identificador)
        requisitos.append(f"- {entrada.descricao_semantica}")
    partes.append(
        "Requisitos normativos associados à seção:\n"
        + ("\n\n".join(requisitos) or "Nenhum requisito associado informado pelo domínio.")
    )
    partes.append(f"Conteúdo original da seção:\n{secao.conteudo}")
    return "\n\n".join(partes)
