"""A2: hipótese normativa para a busca e orientação com evidências reais."""

from functools import partial

from iguia_ai.embeddings.bge import EmbeddingsBge
from iguia_ai.geracao.cliente import ClienteLlm, ParametrosGeracao
from iguia_ai.geracao.consulta_hyde import (
    construir_consulta_hyde, identificar_configuracao_experimental, selecionar_composicao_consulta,
)
from iguia_ai.geracao.execucao import (
    construir_consulta_base,
    executar_fluxo,
    gerar_hipotese,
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
    *, composicao_consulta_hyde: str = "completa",
    versao_prompt_hyde: str = "1",
) -> None:
    consulta = construir_consulta_base(solicitacao, registro)
    consulta_hyde = (
        consulta if composicao_consulta_hyde == "completa"
        else construir_consulta_hyde(solicitacao, composicao_consulta_hyde)
    )
    registro.update(
        consulta_hyde=consulta_hyde, composicao_consulta_hyde=composicao_consulta_hyde,
        composicao_consulta=composicao_consulta_hyde,
        versao_prompt_hyde=versao_prompt_hyde,
        variante_hyde=identificar_configuracao_experimental("A2", composicao_consulta_hyde, versao_prompt_hyde),
    )
    registro["configuracao_experimental"] = registro["variante_hyde"]
    registro["versoes_prompts"]["hipotese_hyde"] = versao_prompt_hyde
    hipotese = gerar_hipotese(
        consulta_hyde, cliente, parametros, registro, versao_prompt_hyde=versao_prompt_hyde,
    )
    contexto = recuperar_contexto(hipotese, modelo, indice, top_k, registro)
    gerar_orientacao(solicitacao, contexto, cliente, parametros, registro)


def executar_a2(
    solicitacao: SolicitacaoOrientacao,
    modelo: EmbeddingsBge,
    indice: IndiceVetorial | IndicePgvector,
    cliente: ClienteLlm,
    top_k: int = 5,
    parametros: ParametrosGeracao = ParametrosGeracao(),
    *, composicao_consulta_hyde: str = "completa",
    composicao_consulta: str | None = None,
    versao_prompt_hyde: str = "1",
) -> dict:
    """Executa HyDE com hipótese nova, uma busca e orientação da entrada original."""
    composicao = selecionar_composicao_consulta(composicao_consulta_hyde, composicao_consulta)
    identificar_configuracao_experimental("A2", composicao, versao_prompt_hyde)
    executar_etapas = partial(
        _executar_etapas, composicao_consulta_hyde=composicao, versao_prompt_hyde=versao_prompt_hyde,
    )
    return executar_fluxo(
        solicitacao, modelo, indice, cliente, "A2_HYDE", executar_etapas, top_k, parametros,
    )
