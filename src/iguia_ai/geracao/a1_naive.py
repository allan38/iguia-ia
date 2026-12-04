"""A1: busca pela consulta contextualizada e geração da orientação."""

from functools import partial

from iguia_ai.embeddings.bge import EmbeddingsBge
from iguia_ai.geracao.cliente import ClienteLlm, ParametrosGeracao
from iguia_ai.geracao.consulta_hyde import (
    construir_consulta_hyde, identificar_configuracao_experimental,
)
from iguia_ai.geracao.execucao import (
    construir_consulta_base,
    executar_fluxo,
    gerar_orientacao,
    recuperar_contexto,
)
from iguia_ai.recuperacao.indice import IndiceVetorial
from iguia_ai.recuperacao.pgvector import IndicePgvector
from iguia_ai.solicitacoes import SolicitacaoOrientacao


def _executar_etapas(
    solicitacao: SolicitacaoOrientacao,
    modelo: EmbeddingsBge,
    indice: IndiceVetorial | IndicePgvector,
    cliente: ClienteLlm,
    top_k: int,
    parametros: ParametrosGeracao,
    registro: dict,
    *, composicao_consulta: str = "completa",
) -> None:
    consulta = construir_consulta_base(solicitacao, registro)
    consulta_direta = (
        consulta if composicao_consulta == "completa"
        else construir_consulta_hyde(solicitacao, composicao_consulta)
    )
    registro.update(
        composicao_consulta=composicao_consulta,
        configuracao_experimental=identificar_configuracao_experimental("A1", composicao_consulta),
        consulta_direta=consulta_direta,
    )
    contexto = recuperar_contexto(consulta_direta, modelo, indice, top_k, registro)
    gerar_orientacao(solicitacao, contexto, cliente, parametros, registro)


def executar_a1(
    solicitacao: SolicitacaoOrientacao,
    modelo: EmbeddingsBge,
    indice: IndiceVetorial | IndicePgvector,
    cliente: ClienteLlm,
    top_k: int = 5,
    parametros: ParametrosGeracao = ParametrosGeracao(),
    *, composicao_consulta: str = "completa",
) -> dict:
    """Executa Naive RAG com uma busca e uma chamada de orientação."""
    identificar_configuracao_experimental("A1", composicao_consulta)
    executar_etapas = partial(_executar_etapas, composicao_consulta=composicao_consulta)
    return executar_fluxo(
        solicitacao, modelo, indice, cliente, "A1_NAIVE", executar_etapas, top_k, parametros,
    )
