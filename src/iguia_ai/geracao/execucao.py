"""Etapas compartilhadas e registro da execução explícita das arquiteturas RAG."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from time import perf_counter

from iguia_ai.catalogo_requisitos import VERSAO_CATALOGO
from iguia_ai.embeddings.bge import EmbeddingsBge
from iguia_ai.geracao.cliente import (
    ClienteLlm,
    ErroGeracaoLlm,
    ParametrosGeracao,
    PromptLlm,
    RespostaLlm,
)
from iguia_ai.geracao.contexto import ContextoNormativo, construir_contexto
from iguia_ai.geracao.prompts import (
    VERSAO_PROMPT_HYDE,
    VERSAO_PROMPT_ORIENTACAO,
    construir_prompt_hyde,
    construir_prompt_orientacao,
)
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.recuperacao.indice import IndiceVetorial
from iguia_ai.recuperacao.pgvector import IndicePgvector
from iguia_ai.recuperacao.recuperador import recuperar
from iguia_ai.solicitacoes import SolicitacaoOrientacao


def validar_argumentos(
    solicitacao: SolicitacaoOrientacao,
    top_k: int,
    parametros: ParametrosGeracao,
) -> None:
    if not isinstance(solicitacao, SolicitacaoOrientacao):
        raise ValueError("É necessário fornecer uma SolicitacaoOrientacao validada.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k deve ser um inteiro positivo.")
    if not isinstance(parametros, ParametrosGeracao):
        raise ValueError("É necessário fornecer ParametrosGeracao validados.")


def preparar_recuperacao(
    modelo: EmbeddingsBge,
    indice: IndiceVetorial | IndicePgvector,
    cliente: ClienteLlm,
) -> None:
    if (
        not isinstance(getattr(cliente, "nome_modelo", None), str)
        or not cliente.nome_modelo.strip()
        or not isinstance(getattr(cliente, "simulado", None), bool)
        or not callable(getattr(cliente, "gerar", None))
    ):
        raise ValueError("O cliente da LLM deve informar nome_modelo, simulado e o método gerar.")
    if not isinstance(modelo, EmbeddingsBge) or not isinstance(indice, (IndiceVetorial, IndicePgvector)):
        raise ValueError("É necessário fornecer EmbeddingsBge e um índice vetorial preparado.")
    if (
        modelo.nome_modelo != indice.metadados.get("modelo_embeddings")
        or modelo.revisao != indice.metadados.get("revisao_modelo")
        or modelo.limite_tokens != indice.metadados.get("limite_tokens")
    ):
        raise ValueError("O modelo da consulta difere do modelo usado na indexação.")
    # A carga inicial dos pesos é preparação e não integra a latência do fluxo.
    try:
        modelo.carregar_modelo()
    except RuntimeError as erro:
        raise ValueError(f"Falha na preparação do modelo de embeddings: {erro}") from erro


@contextmanager
def _etapa(nome: str) -> Iterator[None]:
    """Identifica a etapa que falhou sem executar recuperação ou novas tentativas."""
    try:
        yield
    except (OSError, ValueError, RuntimeError) as erro:
        raise RuntimeError(f"{nome}: {erro}") from erro


def _registrar_uso(chamada: dict, registro: dict, resposta: RespostaLlm | ErroGeracaoLlm) -> None:
    chamada.update(
        modelo=resposta.modelo, tokens_entrada=resposta.tokens_entrada,
        tokens_saida=resposta.tokens_saida, tokens_pensamento=resposta.tokens_pensamento,
        tokens_total=resposta.tokens_total, motivo_finalizacao=resposta.motivo_finalizacao,
        codigo_http=getattr(resposta, "codigo_http", None),
        espera_recomendada_segundos=getattr(resposta, "espera_recomendada_segundos", None),
    )
    registro["generation_model"] = resposta.modelo


def _total_chamada(chamada: dict) -> int | None:
    if chamada["tokens_total"] is not None:
        return chamada["tokens_total"]
    parcelas = [chamada[campo] for campo in ("tokens_entrada", "tokens_saida", "tokens_pensamento")]
    return None if any(valor is None for valor in parcelas) else sum(parcelas)


def chamar_llm(
    cliente: ClienteLlm,
    prompt: PromptLlm,
    parametros: ParametrosGeracao,
    registro: dict,
) -> RespostaLlm:
    chamada = {
        "finalidade": prompt.finalidade,
        "versao_prompt": prompt.versao,
        "prompt": asdict(prompt),
        "parametros_geracao": asdict(parametros),
        "resposta": None,
        "modelo": cliente.nome_modelo,
        "provedor": getattr(cliente, "provedor", None),
        "parametros_provedor": getattr(cliente, "parametros_publicos", {}),
        "tokens_entrada": None,
        "tokens_saida": None,
        "tokens_pensamento": None,
        "tokens_total": None,
        "motivo_finalizacao": None,
        "codigo_http": None,
        "espera_recomendada_segundos": None,
        "latencia_ms": None,
        "status": "sucesso",
        "errors": [],
    }
    registro["chamadas_llm"].append(chamada)
    registro["llm_calls"] += 1
    inicio = perf_counter()
    try:
        resposta = cliente.gerar(prompt, parametros)
        if not isinstance(resposta, RespostaLlm):
            raise ValueError("O cliente da LLM deve retornar uma RespostaLlm validada.")
        _registrar_uso(chamada, registro, resposta)
        chamada["resposta"] = resposta.texto
        return resposta
    except (OSError, ValueError, RuntimeError) as erro:
        if isinstance(erro, ErroGeracaoLlm):
            _registrar_uso(chamada, registro, erro)
        chamada["status"] = "erro"
        chamada["errors"] = [str(erro)]
        raise
    finally:
        chamada["latencia_ms"] = (perf_counter() - inicio) * 1000


def construir_consulta_base(solicitacao: SolicitacaoOrientacao, registro: dict) -> str:
    with _etapa("Construção da consulta"):
        consulta = construir_consulta(solicitacao)
        registro["consulta_recuperacao"] = consulta
        return consulta


def gerar_hipotese(
    consulta: str,
    cliente: ClienteLlm,
    parametros: ParametrosGeracao,
    registro: dict,
    *, versao_prompt_hyde: str = "1",
) -> str:
    with _etapa("Geração da hipótese HyDE"):
        prompt = construir_prompt_hyde(consulta, versao_prompt_hyde=versao_prompt_hyde)
        if "versoes_prompts" in registro:
            registro["versoes_prompts"]["hipotese_hyde"] = prompt.versao
        resposta = chamar_llm(cliente, prompt, parametros, registro)
        registro["hipotese_hyde"] = resposta.texto
        return resposta.texto


def recuperar_contexto(
    texto_busca: str,
    modelo: EmbeddingsBge,
    indice: IndiceVetorial | IndicePgvector,
    top_k: int,
    registro: dict,
) -> ContextoNormativo:
    registro["texto_efetivo_busca"] = texto_busca
    with _etapa("Validação do texto de busca"):
        registro["tokens_consulta_bge"] = modelo.validar_textos([texto_busca])[0]
    with _etapa("Recuperação"):
        registro["retrieval_calls"] += 1
        inicio_recuperacao = perf_counter()
        try:
            resultados = recuperar(texto_busca, modelo, indice, top_k)
        finally:
            registro["latencia_recuperacao_ms"] = (perf_counter() - inicio_recuperacao) * 1000
        registro["retrieved_context_ids"] = [item.chunk.id_chunk for item in resultados]
        registro["resultados"] = [
            {"similaridade": item.similaridade, **asdict(item.chunk)} for item in resultados
        ]
    with _etapa("Construção do contexto normativo"):
        contexto = construir_contexto(resultados)
        registro["final_context_ids"] = [chunk.id_chunk for chunk in contexto.chunks]
        return contexto


def gerar_orientacao(
    solicitacao: SolicitacaoOrientacao,
    contexto: ContextoNormativo,
    cliente: ClienteLlm,
    parametros: ParametrosGeracao,
    registro: dict,
) -> None:
    with _etapa("Geração da orientação"):
        # O prompt final usa a entrada original e evidências reais, sem a hipótese HyDE.
        prompt = construir_prompt_orientacao(solicitacao, contexto)
        resposta = chamar_llm(cliente, prompt, parametros, registro)
        registro["generated_response"] = resposta.texto


def _criar_registro(
    solicitacao: SolicitacaoOrientacao,
    modelo: EmbeddingsBge,
    cliente: ClienteLlm,
    arquitetura: str,
    top_k: int,
    parametros: ParametrosGeracao,
) -> dict:
    versoes_prompts = {"orientacao": VERSAO_PROMPT_ORIENTACAO}
    if arquitetura == "A2_HYDE":
        versoes_prompts["hipotese_hyde"] = VERSAO_PROMPT_HYDE
    return {
        "architecture": arquitetura,
        "solicitacao": asdict(solicitacao),
        "consulta_recuperacao": None,
        "hipotese_hyde": None,
        "texto_efetivo_busca": None,
        "embedding_model": modelo.nome_modelo,
        "revisao_modelo_embeddings": modelo.revisao,
        "generation_model": cliente.nome_modelo,
        "provedor_llm": getattr(cliente, "provedor", None),
        "top_k": top_k,
        "versao_catalogo_requisitos": VERSAO_CATALOGO,
        "versoes_prompts": versoes_prompts,
        "parametros_geracao": asdict(parametros),
        "simulacao": cliente.simulado,
        "retrieved_context_ids": [],
        "final_context_ids": [],
        "resultados": [],
        "generated_response": None,
        "llm_calls": 0,
        "retrieval_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thought_tokens": 0,
        "total_tokens": 0,
        "tokens_consulta_bge": None,
        "latencia_recuperacao_ms": None,
        "total_latency_ms": None,
        "status": "sucesso",
        "errors": [],
        "chamadas_llm": [],
    }


def _finalizar_registro(registro: dict, inicio_total: float) -> None:
    registro["total_latency_ms"] = (perf_counter() - inicio_total) * 1000
    for campo_total, campo_chamada in (
        ("input_tokens", "tokens_entrada"), ("output_tokens", "tokens_saida"),
        ("thought_tokens", "tokens_pensamento"),
    ):
        valores = [chamada[campo_chamada] for chamada in registro["chamadas_llm"]]
        registro[campo_total] = None if any(valor is None for valor in valores) else sum(valores)
    totais = [_total_chamada(chamada) for chamada in registro["chamadas_llm"]]
    registro["total_tokens"] = None if any(valor is None for valor in totais) else sum(totais)


def executar_fluxo(
    solicitacao: SolicitacaoOrientacao,
    modelo: EmbeddingsBge,
    indice: IndiceVetorial | IndicePgvector,
    cliente: ClienteLlm,
    arquitetura: str,
    executar_etapas: Callable[..., None],
    top_k: int,
    parametros: ParametrosGeracao,
) -> dict:
    """Coordena preparação, etapas e telemetria sem escolher o algoritmo da arquitetura."""
    validar_argumentos(solicitacao, top_k, parametros)
    preparar_recuperacao(modelo, indice, cliente)
    registro = _criar_registro(solicitacao, modelo, cliente, arquitetura, top_k, parametros)
    inicio_total = perf_counter()
    if isinstance(indice, IndicePgvector):
        registro.update(armazenamento_vetorial="pgvector", identificador_indice_pgvector=indice.identificador)
    try:
        executar_etapas(solicitacao, modelo, indice, cliente, top_k, parametros, registro)
    except (OSError, ValueError, RuntimeError) as erro:
        registro["status"] = "erro"
        registro["errors"] = [str(erro)]
    finally:
        _finalizar_registro(registro, inicio_total)
    return registro
