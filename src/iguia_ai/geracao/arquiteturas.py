"""Interface compatível para selecionar as implementações explícitas de A1 e A2."""

from enum import StrEnum

from iguia_ai.embeddings.bge import EmbeddingsBge
from iguia_ai.geracao.a1_naive import executar_a1
from iguia_ai.geracao.a2_hyde import executar_a2
from iguia_ai.geracao.cliente import ClienteLlm, ParametrosGeracao
from iguia_ai.geracao.consulta_hyde import identificar_configuracao_experimental, selecionar_composicao_consulta
from iguia_ai.geracao.execucao import validar_argumentos
from iguia_ai.recuperacao.indice import IndiceVetorial
from iguia_ai.recuperacao.pgvector import IndicePgvector
from iguia_ai.solicitacoes import SolicitacaoOrientacao


class ArquiteturaRag(StrEnum):
    A1_NAIVE = "A1_NAIVE"
    A2_HYDE = "A2_HYDE"


def executar_arquitetura(
    solicitacao: SolicitacaoOrientacao,
    modelo: EmbeddingsBge,
    indice: IndiceVetorial | IndicePgvector,
    cliente: ClienteLlm,
    arquitetura: ArquiteturaRag = ArquiteturaRag.A1_NAIVE,
    top_k: int = 5,
    parametros: ParametrosGeracao = ParametrosGeracao(),
    *, composicao_consulta_hyde: str = "completa",
    composicao_consulta: str | None = None,
    versao_prompt_hyde: str = "1",
) -> dict:
    """Seleciona a arquitetura preservando a interface dos comandos existentes."""
    validar_argumentos(solicitacao, top_k, parametros)
    try:
        arquitetura = ArquiteturaRag(arquitetura)
    except (TypeError, ValueError) as erro:
        raise ValueError("A arquitetura deve ser A1_NAIVE ou A2_HYDE.") from erro
    composicao = selecionar_composicao_consulta(composicao_consulta_hyde, composicao_consulta)
    identificar_configuracao_experimental(
        "A1" if arquitetura is ArquiteturaRag.A1_NAIVE else "A2", composicao, versao_prompt_hyde,
    )
    if arquitetura is ArquiteturaRag.A1_NAIVE:
        return executar_a1(solicitacao, modelo, indice, cliente, top_k, parametros,
                           composicao_consulta=composicao)
    return executar_a2(solicitacao, modelo, indice, cliente, top_k, parametros,
                       composicao_consulta_hyde=composicao, versao_prompt_hyde=versao_prompt_hyde)
