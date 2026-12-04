"""Execução experimental por caso; encerra após a busca, sem orientação final."""

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from iguia_ai.experimentos.metricas_ranking import avaliar_ranking
from iguia_ai.experimentos.retentativas import executar_etapa_com_retentativas
from iguia_ai.geracao.cliente import ParametrosGeracao
from iguia_ai.geracao.consulta_hyde import (
    construir_consulta_hyde, identificar_configuracao_experimental,
    validar_composicao_hyde, validar_versao_prompt_hyde,
)
from iguia_ai.geracao.execucao import gerar_hipotese
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.recuperacao.recuperador import buscar_por_vetor


def criar_registro(caso, referencia, arquitetura, proveniencia, rodada_id):
    if arquitetura not in ("A1", "A2"):
        raise ValueError("A arquitetura experimental deve ser A1 ou A2.")
    registro = {
        "versao_registro": 3,
        "case_id": caso.identificador,
        "run_id": str(uuid4()),
        "rodada_id": rodada_id,
        "executado_em_utc": datetime.now(timezone.utc).isoformat(),
        "arquitetura": arquitetura,
        "provedor_llm": proveniencia.get("provedor_llm"),
        "etapa": "avaliacao_exclusiva_recuperacao",
        "solicitacao": asdict(caso.solicitacao),
        "origem": asdict(caso.origem),
        "consulta_recuperacao": construir_consulta(caso.solicitacao),
        "texto_efetivo_busca": None,
        "hipotese_hyde": None,
        "hipotese_reutilizada": False,
        "registro_reutilizado": False,
        "top_k": 5,
        "versao_corpus": proveniencia.get("versao_corpus", "corpus_original_v1"),
        "embedding_model": proveniencia["configuracao_recuperacao"]["modelo_embeddings"],
        "revisao_modelo_embeddings": proveniencia["configuracao_recuperacao"]["revisao_modelo"],
        "armazenamento_vetorial": "pgvector",
        "identificador_indice_pgvector": proveniencia["identificador_indice_pgvector"],
        "reference_context_ids": list(referencia.ids_contexto),
        "justificativa_referencias": referencia.justificativa,
        "retrieved_context_ids": [],
        "resultados": [],
        "metricas": None,
        "latencias": {"hyde_ms": None, "embeddings_ms": None, "busca_vetorial_ms": None, "total_ms": None},
        "llm_calls": 0,
        "retrieval_calls": 0,
        "chamadas_llm": [],
        "input_tokens": 0,
        "output_tokens": 0,
        "thought_tokens": 0,
        "total_tokens": 0,
        "estimativa_custo": None,
        "motivo_custo_indisponivel": "Tarifas verificadas e regras de faturamento nao foram informadas.",
        "tokens_consulta_bge": None,
        "status": "sucesso",
        "errors": [],
        "etapa_erro": None,
        "categoria_erro": None,
        "proveniencia": proveniencia,
    }
    configuracao_hyde = proveniencia.get("configuracao_hyde") or {}
    composicao = validar_composicao_hyde(proveniencia.get(
        "composicao_consulta", configuracao_hyde.get("composicao_consulta_hyde", "completa"),
    ))
    versao_prompt = validar_versao_prompt_hyde(configuracao_hyde.get("versao_prompt_hyde", "1"))
    identidade = identificar_configuracao_experimental(arquitetura, composicao, versao_prompt)
    registro.update(composicao_consulta=composicao, configuracao_experimental=identidade)
    consulta_selecionada = (
        registro["consulta_recuperacao"] if composicao == "completa"
        else construir_consulta_hyde(caso.solicitacao, composicao)
    )
    if arquitetura == "A1":
        registro["consulta_direta"] = consulta_selecionada
    else:
        if configuracao_hyde.get("composicao_consulta_hyde", "completa") != composicao:
            raise ValueError("A composicao da consulta diverge da configuracao HyDE.")
        registro.update(
            composicao_consulta_hyde=composicao, variante_hyde=identidade,
            versao_prompt_hyde=versao_prompt, consulta_hyde=consulta_selecionada,
        )
    configuracao_reranking = proveniencia.get("configuracao_reranking")
    if configuracao_reranking and configuracao_reranking.get("habilitado"):
        registro.update(
            configuracao_base=identidade, configuracao_experimental=identidade + "-R",
            configuracao_reranking=deepcopy(configuracao_reranking),
            assinatura_pipeline=proveniencia.get("assinatura_pipeline"),
            retrieved_context_ids_antes_reranking=[], metricas_antes_reranking=None,
            reranking={
                "consulta": consulta_selecionada, "candidatos": [],
                "quantidade_candidatos_recuperados": None,
                "quantidade_candidatos_avaliados": 0, "quantidade_selecionados": 0,
                "tokens_pares": [],
            },
        )
        registro["latencias"]["reranking_ms"] = None
    return registro


def registrar_erro(registro, etapa, erro):
    registro["status"] = "erro"
    registro["metricas"] = None
    registro["etapa_erro"] = etapa
    categoria = getattr(erro, "categoria", None)
    causa = erro
    while causa is not None:
        if categoria is None:
            categoria = getattr(causa, "categoria", None)
        if isinstance(causa, TimeoutError) or getattr(causa, "categoria", None) == "timeout":
            categoria = "timeout"
            break
        causa = causa.__cause__
    if categoria is None:
        categoria = (
            "llm" if etapa in ("geracao_hyde", "preparacao_llm") else
            "conexao" if etapa == "preparacao_indice" or (etapa == "busca_vetorial" and isinstance(erro, OSError)) else
            "integridade" if etapa == "integridade_insumos" else
            "reranking" if etapa in ("reranking", "preparacao_reranker") else "recuperacao"
        )
    registro["categoria_erro"] = categoria
    registro["errors"].append(str(erro))


def _registrar_consumo(registro):
    chamadas = registro["chamadas_llm"]
    for destino, origem in (
        ("input_tokens", "tokens_entrada"), ("output_tokens", "tokens_saida"),
        ("thought_tokens", "tokens_pensamento"),
    ):
        valores = [chamada[origem] for chamada in chamadas]
        registro[destino] = None if any(valor is None for valor in valores) else sum(valores)
    totais = []
    for chamada in chamadas:
        total = chamada["tokens_total"]
        if total is None:
            parcelas = [chamada[campo] for campo in ("tokens_entrada", "tokens_saida", "tokens_pensamento")]
            total = None if any(valor is None for valor in parcelas) else sum(parcelas)
        totais.append(total)
    registro["total_tokens"] = None if any(valor is None for valor in totais) else sum(totais)


def executar_caso(
    caso, referencia, modelo, indice, arquitetura, proveniencia, *, cliente=None,
    parametros=ParametrosGeracao(), hipotese_anterior=None, rodada_id=None,
    politica_retentativas=None, registrar_tentativa=None, verificar_insumos=None,
    obter_indice=None, reranker=None,
):
    """O gabarito participa somente da pontuação posterior à busca."""
    inicio_total = perf_counter()
    registro = criar_registro(caso, referencia, arquitetura, proveniencia, rodada_id or str(uuid4()))
    etapa = "validacao_configuracao"
    try:
        if politica_retentativas is not None and arquitetura != "A2":
            raise ValueError("A politica de retentativas e exclusiva da A2.")
        configuracao_reranking = registro.get("configuracao_reranking")
        if configuracao_reranking is not None:
            if reranker is None:
                raise ValueError("A configuracao com reranking exige um modelo local preparado.")
            registro["preparacao_reranker"] = {
                **reranker.metadados_publicos(), "compartilhado_no_processo": True,
            }
        if any(
            getattr(modelo, atributo) != indice.metadados.get(campo)
            for atributo, campo in (
                ("nome_modelo", "modelo_embeddings"), ("revisao", "revisao_modelo"),
                ("limite_tokens", "limite_tokens"),
            )
        ):
            raise ValueError("O modelo da consulta difere do modelo usado na indexacao.")
        texto = registro.get("consulta_direta", registro["consulta_recuperacao"])
        if arquitetura == "A2":
            etapa = "geracao_hyde"
            inicio = perf_counter()
            try:
                if hipotese_anterior is None:
                    if cliente is None:
                        raise ValueError("A2 requer um cliente LLM ou uma hipotese previamente validada.")
                    texto = executar_etapa_com_retentativas(
                        lambda: gerar_hipotese(
                            registro["consulta_hyde"], cliente, parametros, registro,
                            versao_prompt_hyde=registro["versao_prompt_hyde"],
                        ),
                        etapa=etapa, registro=registro, politica=politica_retentativas,
                        ao_registrar=registrar_tentativa, verificar_insumos=verificar_insumos,
                    )
                else:
                    configuracao_origem = (hipotese_anterior.get("proveniencia") or {}).get("configuracao_hyde") or {}
                    composicao_origem = validar_composicao_hyde(
                        configuracao_origem.get("composicao_consulta_hyde", "completa")
                    )
                    versao_origem = validar_versao_prompt_hyde(
                        configuracao_origem.get("versao_prompt_hyde", "1")
                    )
                    identidade_origem = identificar_configuracao_experimental("A2", composicao_origem, versao_origem)
                    if (
                        composicao_origem != registro["composicao_consulta_hyde"]
                        or versao_origem != registro["versao_prompt_hyde"]
                        or hipotese_anterior.get("versao_prompt_hyde", versao_origem) != versao_origem
                        or hipotese_anterior.get("composicao_consulta_hyde", composicao_origem) != composicao_origem
                        or hipotese_anterior.get("variante_hyde", identidade_origem) != identidade_origem
                        or str(hipotese_anterior.get("configuracao_base", hipotese_anterior.get("configuracao_experimental", identidade_origem))).removesuffix("-R") != identidade_origem
                    ):
                        raise ValueError("A hipotese pertence a outra composicao ou versao do prompt HyDE.")
                    consulta_origem = hipotese_anterior.get("consulta_hyde")
                    if consulta_origem is None and composicao_origem == "completa":
                        consulta_origem = hipotese_anterior.get("consulta_recuperacao")
                    if consulta_origem != registro["consulta_hyde"]:
                        raise ValueError("A entrada da hipotese reutilizada difere da consulta HyDE atual.")
                    texto = hipotese_anterior["hipotese_hyde"]
                    if not isinstance(texto, str) or not texto.strip():
                        raise ValueError("A hipotese reutilizada deve ser um texto nao vazio.")
                    registro["hipotese_hyde"] = texto
                    registro["hipotese_reutilizada"] = True
                    registro["hyde_origem"] = deepcopy(hipotese_anterior.get("hyde_origem") or {
                        "run_id": hipotese_anterior["run_id"],
                        "hipotese_hyde": texto,
                        "assinatura_recuperacao": hipotese_anterior["proveniencia"]["assinatura_recuperacao"],
                        "chamadas_llm": hipotese_anterior["chamadas_llm"],
                        "configuracao_hyde": hipotese_anterior["proveniencia"]["configuracao_hyde"],
                        "latencia_hyde_ms": hipotese_anterior["latencias"]["hyde_ms"],
                        "retentativas": deepcopy(hipotese_anterior.get("retentativas")),
                    })
                    origem = registro["hyde_origem"]
                    origem.setdefault("proveniencia_geracao", deepcopy(hipotese_anterior["proveniencia"]))
                    origem.setdefault("assinatura_recuperacao_geracao", origem["proveniencia_geracao"]["assinatura_recuperacao"])
                    # A chamada original permanece documentada; a assinatura externa e
                    # somente o controle de compatibilidade desta reutilizacao.
                    origem["assinatura_recuperacao"] = proveniencia["assinatura_recuperacao"]
            finally:
                registro["latencias"]["hyde_ms"] = (
                    0.0 if registro["hipotese_reutilizada"] else (perf_counter() - inicio) * 1000
                )
        registro["texto_efetivo_busca"] = texto
        etapa = "embeddings"
        inicio = perf_counter()
        try:
            def gerar_vetor():
                registro["tokens_consulta_bge"] = modelo.validar_textos([texto])[0]
                return modelo.gerar([texto])[0]

            vetor = executar_etapa_com_retentativas(
                gerar_vetor, etapa=etapa, registro=registro, politica=politica_retentativas,
                ao_registrar=registrar_tentativa, verificar_insumos=verificar_insumos,
            )
        finally:
            registro["latencias"]["embeddings_ms"] = (perf_counter() - inicio) * 1000
        etapa = "busca_vetorial"
        inicio = perf_counter()
        try:
            def buscar():
                registro["retrieval_calls"] += 1
                indice_atual = obter_indice() if obter_indice is not None else indice
                quantidade = configuracao_reranking["quantidade_candidatos"] if configuracao_reranking else 5
                return buscar_por_vetor(indice_atual, vetor, quantidade)

            resultados = executar_etapa_com_retentativas(
                buscar, etapa=etapa, registro=registro, politica=politica_retentativas,
                ao_registrar=registrar_tentativa, verificar_insumos=verificar_insumos,
            )
        finally:
            registro["latencias"]["busca_vetorial_ms"] = (perf_counter() - inicio) * 1000
        if configuracao_reranking:
            registro["retrieved_context_ids_antes_reranking"] = [item.chunk.id_chunk for item in resultados[:5]]
            registro["reranking"]["quantidade_candidatos_recuperados"] = len(resultados)
            registro["reranking"]["candidatos"] = [
                {**asdict(item.chunk), "rank_vetorial": posicao, "similaridade": item.similaridade,
                 "score_reranker": None, "rank_reranking": None, "selecionado": False}
                for posicao, item in enumerate(resultados, 1)
            ]
            etapa = "reranking"
            inicio = perf_counter()
            try:
                reordenacao = executar_etapa_com_retentativas(
                    lambda: reranker.reordenar(registro["reranking"]["consulta"], resultados),
                    etapa=etapa, registro=registro, politica=politica_retentativas,
                    ao_registrar=registrar_tentativa, verificar_insumos=verificar_insumos,
                )
                registro["reranking"].update(
                    candidatos=sorted(deepcopy(reordenacao.candidatos), key=lambda item: item["rank_vetorial"]),
                    quantidade_candidatos_avaliados=len(reordenacao.candidatos),
                    quantidade_selecionados=len(reordenacao.selecionados),
                    tokens_pares=deepcopy(reordenacao.tokens_pares),
                )
                resultados = reordenacao.selecionados
            finally:
                registro["latencias"]["reranking_ms"] = (perf_counter() - inicio) * 1000
        registro["retrieved_context_ids"] = [item.chunk.id_chunk for item in resultados]
        registro["resultados"] = [
            {"rank": posicao, "similaridade": item.similaridade, **asdict(item.chunk)}
            for posicao, item in enumerate(resultados, start=1)
        ]
        if configuracao_reranking:
            auditoria = {item["id_chunk"]: item for item in registro["reranking"]["candidatos"]}
            for item in registro["resultados"]:
                item.update({campo: auditoria[item["id_chunk"]][campo]
                             for campo in ("rank_vetorial", "rank_reranking", "score_reranker", "selecionado")})
    except (OSError, ValueError, RuntimeError) as erro:
        registrar_erro(registro, etapa, erro)
    finally:
        # Exclui pontuação, serialização, preparação e escrita de resultados.
        registro["latencias"]["total_ms"] = (perf_counter() - inicio_total) * 1000
        _registrar_consumo(registro)
    if registro["status"] == "sucesso":
        registro["metricas"] = avaliar_ranking(registro["retrieved_context_ids"], referencia.ids_contexto)
    if registro.get("reranking", {}).get("quantidade_candidatos_recuperados") is not None:
        registro["metricas_antes_reranking"] = avaliar_ranking(
            registro["retrieved_context_ids_antes_reranking"], referencia.ids_contexto,
        )
    return registro


def reutilizar_sucesso(anterior, rodada_id):
    """Mantém resultados anteriores e separa uso histórico de novas operações."""
    registro = deepcopy(anterior)
    registro["uso_origem"] = deepcopy(anterior.get("uso_origem") or {
        campo: anterior.get(campo) for campo in (
            "run_id", "rodada_id", "executado_em_utc", "latencias", "chamadas_llm",
            "llm_calls", "retrieval_calls", "input_tokens", "output_tokens", "thought_tokens", "total_tokens",
        )
    })
    if anterior["arquitetura"] == "A2":
        registro["uso_origem"].setdefault(
            "configuracao_hyde", deepcopy(anterior["proveniencia"]["configuracao_hyde"]),
        )
    if anterior["arquitetura"] == "A2" and not anterior.get("hyde_origem"):
        registro["hyde_origem"] = {
            "run_id": anterior["run_id"], "chamadas_llm": deepcopy(anterior["chamadas_llm"]),
            "hipotese_hyde": anterior["hipotese_hyde"],
            "assinatura_recuperacao": anterior["proveniencia"]["assinatura_recuperacao"],
            "configuracao_hyde": anterior["proveniencia"]["configuracao_hyde"],
            "latencia_hyde_ms": anterior["latencias"]["hyde_ms"],
            "retentativas": deepcopy(anterior.get("retentativas")),
        }
    registro.update(
        run_id=str(uuid4()), rodada_id=rodada_id, registro_reutilizado=True,
        executado_em_utc=datetime.now(timezone.utc).isoformat(), chamadas_llm=[], llm_calls=0,
        retrieval_calls=0, input_tokens=0, output_tokens=0, thought_tokens=0, total_tokens=0,
        latencias={"hyde_ms": None, "embeddings_ms": None, "busca_vetorial_ms": None, "total_ms": None},
    )
    if registro.get("configuracao_reranking"):
        registro["latencias"]["reranking_ms"] = None
    registro["metricas"] = avaliar_ranking(registro["retrieved_context_ids"], registro["reference_context_ids"])
    return registro
