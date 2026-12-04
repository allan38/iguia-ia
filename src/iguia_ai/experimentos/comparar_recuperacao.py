"""Compara registros A1/A2 exclusivamente em disco, sem embeddings, banco ou LLM."""

import argparse
import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

from iguia_ai.catalogo_requisitos import RequisitoNormativo
from iguia_ai.experimentos.estado_experimento import (
    configuracoes_hyde_compativeis, obter_composicao_consulta, obter_composicao_hyde,
    obter_configuracao_experimental, obter_provedor_hyde, obter_versao_prompt_hyde,
    obter_configuracao_reranking, validar_registro_reranking,
    validar_chamadas_hyde, validar_consulta_direta_registrada,
    validar_consulta_hyde_registrada, validar_documentacao_retentativas,
)
from iguia_ai.experimentos.metricas_ranking import METRICAS_RANKING, avaliar_ranking
from iguia_ai.solicitacoes import solicitacao_de_dados


FASES_LATENCIA = ("hyde_ms", "embeddings_ms", "busca_vetorial_ms", "reranking_ms", "total_ms")
CAMPOS_TOKENS = ("input_tokens", "output_tokens", "thought_tokens", "total_tokens")
HASHES_OBRIGATORIOS = ("casos", "referencias", "corpus", "configuracao")


def _texto(valor: object, campo: str) -> str:
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(f"{campo} deve ser um texto não vazio.")
    return valor


def _hash_valido(valor: object, campo: str) -> str:
    if not isinstance(valor, str) or len(valor) != 64 or any(letra not in "0123456789abcdef" for letra in valor):
        raise ValueError(f"{campo} deve ser um SHA-256 hexadecimal minúsculo.")
    return valor


def _numero_nao_negativo(valor: object, campo: str, *, inteiro: bool = False) -> None:
    tipo = int if inteiro else (int, float)
    if isinstance(valor, bool) or not isinstance(valor, tipo) or not isfinite(valor) or valor < 0:
        raise ValueError(f"{campo} deve ser um número não negativo e finito.")


def _validar_registro(registro: object, arquitetura: str) -> dict:
    if not isinstance(registro, dict):
        raise ValueError("Cada registro deve ser um objeto JSON.")
    obrigatorios = {
        "versao_registro", "case_id", "run_id", "rodada_id", "arquitetura", "solicitacao", "origem",
        "consulta_recuperacao", "texto_efetivo_busca", "hipotese_hyde", "top_k",
        "reference_context_ids", "retrieved_context_ids", "resultados", "latencias", "status", "errors",
        "llm_calls", *CAMPOS_TOKENS, "hipotese_reutilizada", "registro_reutilizado", "proveniencia",
    }
    if ausentes := obrigatorios - registro.keys():
        raise ValueError(f"Campos obrigatórios ausentes: {', '.join(sorted(ausentes))}.")
    if registro["versao_registro"] != 3 or isinstance(registro["versao_registro"], bool):
        raise ValueError("A comparação requer registros experimentais versão 3; arquivos antigos exigem conversão validada.")
    if registro["arquitetura"] != arquitetura:
        raise ValueError(f"O arquivo {arquitetura} contém outra arquitetura.")
    for campo in ("case_id", "run_id", "rodada_id", "consulta_recuperacao"):
        _texto(registro[campo], campo)
    solicitacao_de_dados(registro["solicitacao"])
    if not isinstance(registro["origem"], dict):
        raise ValueError("origem deve preservar os metadados do caso.")
    if registro["top_k"] != 5 or isinstance(registro["top_k"], bool):
        raise ValueError("Esta comparação exige top_k=5 nas duas estratégias.")
    for campo in ("reference_context_ids", "retrieved_context_ids", "resultados"):
        if not isinstance(registro[campo], list):
            raise ValueError(f"{campo} deve ser uma lista ordenada.")
    if len(registro["retrieved_context_ids"]) > 5:
        raise ValueError("Uma busca top-5 não pode registrar mais de cinco resultados.")
    metricas = avaliar_ranking(registro["retrieved_context_ids"], registro["reference_context_ids"])
    resultados = registro["resultados"]
    if len(resultados) != len(registro["retrieved_context_ids"]):
        raise ValueError("resultados e retrieved_context_ids têm tamanhos diferentes.")
    for posicao, (resultado, identificador) in enumerate(zip(resultados, registro["retrieved_context_ids"], strict=True), 1):
        if not isinstance(resultado, dict) or resultado.get("id_chunk") != identificador:
            raise ValueError("A ordem/identificação dos resultados difere de retrieved_context_ids.")
        if resultado.get("rank") != posicao or isinstance(resultado.get("rank"), bool):
            raise ValueError("Os ranks devem começar em 1 e seguir a ordem recuperada.")
    if registro["status"] not in ("sucesso", "erro"):
        raise ValueError("status deve ser sucesso ou erro.")
    if not isinstance(registro["errors"], list) or any(not isinstance(erro, str) for erro in registro["errors"]):
        raise ValueError("errors deve ser uma lista de textos.")
    if registro["status"] == "sucesso":
        if registro["errors"]:
            raise ValueError("Um caso bem-sucedido não deve conter erros técnicos.")
        _texto(registro["texto_efetivo_busca"], "texto_efetivo_busca")
        if arquitetura == "A2":
            _texto(registro["hipotese_hyde"], "hipotese_hyde")
            if registro["texto_efetivo_busca"] != registro["hipotese_hyde"]:
                raise ValueError("Na A2, o embedding deve usar somente o texto hipotético.")
    if not isinstance(registro["latencias"], dict):
        raise ValueError("latencias deve ser um objeto com tempos em milissegundos.")
    for fase in FASES_LATENCIA:
        if fase not in registro["latencias"]:
            if fase == "reranking_ms" and obter_configuracao_reranking(registro) is None:
                continue
            raise ValueError(f"Latência ausente: {fase}.")
        if registro["latencias"][fase] is not None:
            _numero_nao_negativo(registro["latencias"][fase], f"latencias.{fase}")
    _numero_nao_negativo(registro["llm_calls"], "llm_calls", inteiro=True)
    if arquitetura == "A1" and registro["llm_calls"] != 0:
        raise ValueError("A1 de recuperação não pode registrar chamadas à LLM.")
    if arquitetura == "A1" and registro.get("chamadas_llm"):
        raise ValueError("A1 de recuperação não pode conter chamadas à LLM.")
    retentativas = registro.get("retentativas")
    if retentativas is not None:
        if arquitetura != "A2":
            raise ValueError("A política de retentativas é exclusiva da A2.")
        chamadas = registro.get("chamadas_llm")
        historico = bool(registro.get("registro_reutilizado"))
        validar_documentacao_retentativas(retentativas, None if historico else chamadas)
        if not isinstance(chamadas, list) or len(chamadas) != registro["llm_calls"]:
            raise ValueError("llm_calls difere das chamadas HyDE registradas nesta execução.")
        if chamadas:
            validar_chamadas_hyde(
                chamadas, hipotese=registro["hipotese_hyde"],
                exigir_sucesso=registro["status"] == "sucesso",
                permitir_retentativas=True,
            )
    elif arquitetura == "A2" and registro["llm_calls"] > 1:
        raise ValueError("A2 permite somente a chamada HyDE; múltiplas tentativas exigem documentação explícita, sem orientação final.")
    for campo in CAMPOS_TOKENS:
        if registro[campo] is not None:
            _numero_nao_negativo(registro[campo], campo, inteiro=True)
    for campo in ("hipotese_reutilizada", "registro_reutilizado"):
        if not isinstance(registro[campo], bool):
            raise ValueError(f"{campo} deve ser booleano.")
    proveniencia = registro["proveniencia"]
    if not isinstance(proveniencia, dict):
        raise ValueError("proveniencia deve ser um objeto.")
    _hash_valido(proveniencia.get("assinatura_recuperacao"), "assinatura_recuperacao")
    hashes = proveniencia.get("hashes_entrada_sha256")
    if not isinstance(hashes, dict):
        raise ValueError("hashes_entrada_sha256 deve ser um objeto.")
    for campo in HASHES_OBRIGATORIOS:
        _hash_valido(hashes.get(campo), f"hashes_entrada_sha256.{campo}")
    if not isinstance(proveniencia.get("configuracao_recuperacao"), dict):
        raise ValueError("A configuração de recuperação deve estar registrada.")
    _texto(proveniencia.get("identificador_indice_pgvector"), "identificador_indice_pgvector")
    if arquitetura == "A2" and not isinstance(proveniencia.get("configuracao_hyde"), dict):
        raise ValueError("A2 deve registrar a configuração pública do HyDE.")
    if arquitetura == "A2":
        validar_consulta_hyde_registrada(registro)
        provedor = obter_provedor_hyde(proveniencia["configuracao_hyde"])
        for dados in (registro, proveniencia):
            if "provedor_llm" in dados and dados["provedor_llm"] != provedor:
                raise ValueError("O provedor LLM diverge da configuração HyDE documentada.")
        chamadas = registro.get("chamadas_llm", [])
        if isinstance(chamadas, list) and any(
            isinstance(chamada, dict) and chamada.get("provedor") not in (None, provedor)
            for chamada in chamadas
        ):
            raise ValueError("O provedor da chamada HyDE difere da configuração documentada.")
    obter_configuracao_experimental(registro)
    if arquitetura == "A1":
        validar_consulta_direta_registrada(registro)
    metricas_antes = validar_registro_reranking(registro)
    # Notas gravadas podem ter sido calculadas por outra versão: sempre recalcular.
    return {**registro, "metricas": metricas if registro["status"] == "sucesso" else None,
            **({"metricas_antes_reranking": metricas_antes} if obter_configuracao_reranking(registro) else {})}


def _carregar_registros(caminho: Path) -> list[dict]:
    registros = []
    for numero, linha in enumerate(caminho.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not linha.strip():
            continue
        try:
            def rejeitar_constante(valor):
                raise ValueError(f"Constante JSON inválida: {valor}.")
            registros.append(json.loads(linha, parse_constant=rejeitar_constante))
        except (json.JSONDecodeError, ValueError) as erro:
            raise ValueError(f"JSON inválido em {caminho}, linha {numero}: {erro}") from erro
    return registros


def _mapear(registros: list[dict], arquitetura: str) -> dict[str, dict]:
    if not registros:
        raise ValueError(f"O arquivo {arquitetura} não contém registros.")
    mapa = {}
    for numero, registro in enumerate(registros, 1):
        try:
            registro_validado = _validar_registro(registro, arquitetura)
        except (ValueError, KeyError, TypeError) as erro:
            raise ValueError(f"Registro inválido de {arquitetura}, linha {numero}: {erro}") from erro
        identificador = registro_validado["case_id"]
        if identificador in mapa:
            raise ValueError(f"case_id duplicado em {arquitetura}: {identificador}.")
        mapa[identificador] = registro_validado
    return mapa


def _controle_recuperacao(registro: dict) -> dict:
    proveniencia = registro["proveniencia"]
    return {
        "assinatura_recuperacao": proveniencia["assinatura_recuperacao"],
        "hashes_entrada_sha256": {nome: proveniencia["hashes_entrada_sha256"][nome] for nome in HASHES_OBRIGATORIOS},
        "configuracao_recuperacao": proveniencia["configuracao_recuperacao"],
        "identificador_indice_pgvector": proveniencia["identificador_indice_pgvector"],
    }


def _estatisticas(valores: list[float]) -> dict:
    if not valores:
        return {"quantidade": 0, "media": None, "mediana": None, "p95": None}
    ordenados = sorted(valores)
    posicao = (len(ordenados) - 1) * 0.95
    inferior = int(posicao)
    superior = min(inferior + 1, len(ordenados) - 1)
    percentil = ordenados[inferior] + (ordenados[superior] - ordenados[inferior]) * (posicao - inferior)
    return {"quantidade": len(valores), "media": mean(valores), "mediana": median(valores), "p95": percentil}


def _consumo(registros: list[dict]) -> dict:
    return {
        "llm_calls": sum(registro["llm_calls"] for registro in registros),
        "tokens": {
            campo: {
                "soma_conhecida": sum(registro[campo] for registro in registros if registro[campo] is not None),
                "registros_conhecidos": sum(registro[campo] is not None for registro in registros),
                "registros_desconhecidos": sum(registro[campo] is None for registro in registros),
            }
            for campo in CAMPOS_TOKENS
        },
        "hipoteses_reutilizadas": sum(registro["hipotese_reutilizada"] for registro in registros),
        "registros_reutilizados": sum(registro["registro_reutilizado"] for registro in registros),
        "custo_estimado": None,
        "motivo_custo": "Sem tabela de preços confiável registrada; tokens desconhecidos permanecem desconhecidos.",
    }


def _agregar(registros: list[dict]) -> dict:
    sucessos = [registro for registro in registros if registro["status"] == "sucesso"]
    novas = [registro for registro in sucessos if not registro["registro_reutilizado"] and not registro["hipotese_reutilizada"]]
    novas_recuperacoes = [registro for registro in sucessos if not registro["registro_reutilizado"]]
    return {
        "quantidade_registros": len(registros),
        "sucessos": len(sucessos),
        "falhas": len(registros) - len(sucessos),
        "sem_referencias_anotadas": sum(not registro["reference_context_ids"] for registro in sucessos),
        "metricas": {
            nome: {
                "media": mean(valores) if (valores := [registro["metricas"][nome] for registro in sucessos
                                                     if registro["metricas"][nome] is not None]) else None,
                "quantidade_avaliaveis": len(valores),
            }
            for nome in METRICAS_RANKING
        },
        "latencias_ms": {fase: _estatisticas([registro["latencias"].get(fase) for registro in sucessos
                                               if registro["latencias"].get(fase) is not None]) for fase in FASES_LATENCIA},
        "latencias_execucoes_novas_ms": {
            fase: _estatisticas([registro["latencias"].get(fase) for registro in novas if registro["latencias"].get(fase) is not None])
            for fase in FASES_LATENCIA
        },
        "latencias_recuperacoes_novas_ms": {
            fase: _estatisticas([registro["latencias"].get(fase) for registro in novas_recuperacoes
                                if registro["latencias"].get(fase) is not None])
            for fase in FASES_LATENCIA
        },
        "quantidade_recuperacoes_com_hipotese_reutilizada": sum(registro["hipotese_reutilizada"] for registro in novas_recuperacoes),
        "carregamento_reranker": list({registro["rodada_id"]: registro.get("preparacao_reranker")
                                     for registro in registros if registro.get("preparacao_reranker")}.values()),
        "metricas_antes_reranking": {
            nome: {"media": mean(valores) if (valores := [registro["metricas_antes_reranking"][nome]
                                                         for registro in sucessos if registro.get("metricas_antes_reranking")
                                                         and registro["metricas_antes_reranking"][nome] is not None]) else None,
                   "quantidade_avaliaveis": len(valores)}
            for nome in METRICAS_RANKING
        },
        "consumo_todos_registros": _consumo(registros),
        "consumo_sucessos": _consumo(sucessos),
        "retentativas": _resumir_retentativas(registros),
        "erros": [
            {"case_id": registro["case_id"], "etapa": registro.get("etapa_erro"),
             "categoria": registro.get("categoria_erro"), "errors": registro["errors"]}
            for registro in registros if registro["status"] == "erro"
        ],
    }


def _resumir_retentativas(registros):
    atuais = [registro for registro in registros if not registro["registro_reutilizado"]]
    falhas = [
        {"case_id": registro["case_id"], "etapa": evento["etapa"], "numero": evento["numero"],
         "codigo_http": evento.get("codigo_http"), "errors": evento.get("errors", [])}
        for registro in atuais for evento in (registro.get("retentativas") or {}).get("tentativas", [])
        if evento["status"] == "erro"
    ]
    return {
        "casos_com_repeticao": sum((registro.get("retentativas") or {}).get("quantidade_repeticoes", 0) > 0 for registro in atuais),
        "quantidade_repeticoes": sum((registro.get("retentativas") or {}).get("quantidade_repeticoes", 0) for registro in atuais),
        "espera_total_ms": sum((registro.get("retentativas") or {}).get("espera_total_ms", 0) for registro in atuais),
        "quantidade_falhas_tentativas": len(falhas), "falhas_tentativas": falhas,
        "registros_com_historico_reutilizado": sum(
            registro["registro_reutilizado"] and bool(registro.get("retentativas")) for registro in registros
        ),
    }


def _variacao(valor_a1: float | None, valor_a2: float | None) -> dict:
    diferenca = valor_a2 - valor_a1 if valor_a1 is not None and valor_a2 is not None else None
    return {
        "media_a1": valor_a1, "media_a2": valor_a2,
        "diferenca_absoluta_a2_a1": diferenca,
        "variacao_percentual": 100 * diferenca / valor_a1 if diferenca is not None and valor_a1 != 0 else None,
    }


def _comparacao_pareada(pares: list[tuple[dict, dict]]) -> dict:
    metricas = {}
    movimentos = {}
    for nome in METRICAS_RANKING:
        valores = [(a1["metricas"][nome], a2["metricas"][nome]) for a1, a2 in pares
                   if a1["metricas"][nome] is not None and a2["metricas"][nome] is not None]
        metricas[nome] = {
            **_variacao(mean(valor[0] for valor in valores) if valores else None,
                        mean(valor[1] for valor in valores) if valores else None),
            "quantidade_pares_avaliaveis": len(valores),
        }
        if nome in ("recall_5", "mrr_5", "ndcg_5_provisorio"):
            empates = sum(isclose(a1, a2, rel_tol=1e-12, abs_tol=1e-12) for a1, a2 in valores)
            melhorias = sum(a2 > a1 and not isclose(a1, a2, rel_tol=1e-12, abs_tol=1e-12) for a1, a2 in valores)
            pioras = len(valores) - melhorias - empates
            movimentos[nome] = {
                "quantidade_pares_avaliaveis": len(valores),
                "melhorias": melhorias, "empates": empates, "pioras": pioras,
                "percentual_melhorias": 100 * melhorias / len(valores) if valores else None,
                "percentual_empates": 100 * empates / len(valores) if valores else None,
                "percentual_pioras": 100 * pioras / len(valores) if valores else None,
            }
    def comparar_latencias(pares_selecionados):
        latencias = {}
        for fase in FASES_LATENCIA:
            valores = [(a1["latencias"].get(fase), a2["latencias"].get(fase)) for a1, a2 in pares_selecionados
                       if a1["latencias"].get(fase) is not None and a2["latencias"].get(fase) is not None]
            latencias[fase] = {
                **_variacao(mean(valor[0] for valor in valores) if valores else None,
                            mean(valor[1] for valor in valores) if valores else None),
                "quantidade_pares_avaliaveis": len(valores),
            }
        return latencias
    novos = [(a1, a2) for a1, a2 in pares if not any(
        registro["registro_reutilizado"] or registro["hipotese_reutilizada"] for registro in (a1, a2)
    )]
    return {
        "criterio": "Somente pares com sucesso nas duas arquiteturas; notas sem referência não entram nas médias.",
        "quantidade_pares_sucesso": len(pares),
        "metricas": metricas, "movimentos": movimentos,
        "latencias_ms": comparar_latencias(pares),
        "latencias_execucoes_novas_ms": comparar_latencias(novos),
        "descricao_latencias": "latencias_ms pode incluir hipóteses reutilizadas; latencias_execucoes_novas_ms exige ambos sem reutilização e tempos conhecidos.",
        "llm_calls": {
            "a1": sum(a1["llm_calls"] for a1, _ in pares),
            "a2": sum(a2["llm_calls"] for _, a2 in pares),
        },
    }


def _resumo_grupo(identificadores: list[str], a1: dict, a2: dict) -> dict:
    pares = [(a1[identificador], a2[identificador]) for identificador in identificadores
             if identificador in a1 and identificador in a2
             and a1[identificador]["status"] == "sucesso" and a2[identificador]["status"] == "sucesso"]
    return {
        "quantidade_casos": len(identificadores),
        "resultados_individuais": {
            "A1": _agregar([a1[identificador] for identificador in identificadores if identificador in a1]),
            "A2": _agregar([a2[identificador] for identificador in identificadores if identificador in a2]),
        },
        "comparacao_principal": _comparacao_pareada(pares),
    }


def comparar_registros(registros_a1: list[dict], registros_a2: list[dict]) -> dict:
    """Pareia por case_id e recalcula notas; não confia nas métricas gravadas."""
    a1 = _mapear(registros_a1, "A1")
    a2 = _mapear(registros_a2, "A2")
    todos = [*a1.values(), *a2.values()]
    controle = _controle_recuperacao(todos[0])
    if any(_controle_recuperacao(registro) != controle for registro in todos[1:]):
        raise ValueError("Corpus, entradas, referências, assinatura, índice ou configuração de recuperação diferem entre registros.")
    configuracao_hyde = next(iter(a2.values()))["proveniencia"]["configuracao_hyde"]
    composicao_hyde = obter_composicao_hyde(configuracao_hyde)
    versao_hyde = obter_versao_prompt_hyde(configuracao_hyde)
    identidade_a1 = obter_configuracao_experimental(next(iter(a1.values())))
    identidade_a2 = obter_configuracao_experimental(next(iter(a2.values())))
    if any(obter_configuracao_experimental(registro) != identidade_a1 for registro in a1.values()):
        raise ValueError("O arquivo A1 mistura configurações ou composições de consulta diferentes.")
    if any(obter_configuracao_experimental(registro) != identidade_a2 for registro in a2.values()):
        raise ValueError("O arquivo A2 mistura composições, versões ou configurações de reranking diferentes.")
    ativas = [cfg for registro in todos if (cfg := obter_configuracao_reranking(registro)) is not None]
    if ativas and any(cfg != ativas[0] for cfg in ativas[1:]):
        raise ValueError("Os modelos, revisoes ou quantidades de candidatos do reranker diferem.")
    if any(not configuracoes_hyde_compativeis(registro["proveniencia"]["configuracao_hyde"], configuracao_hyde)
           for registro in a2.values()):
        raise ValueError("O arquivo A2 mistura provedores, composições ou configurações HyDE diferentes.")
    for identificador in a1.keys() & a2.keys():
        for campo in ("solicitacao", "origem", "reference_context_ids", "consulta_recuperacao"):
            if a1[identificador][campo] != a2[identificador][campo]:
                raise ValueError(f"O caso {identificador} possui {campo} diferente entre A1 e A2.")
    identificadores = sorted(a1.keys() | a2.keys())
    base = {identificador: a1.get(identificador, a2.get(identificador)) for identificador in identificadores}
    comparacoes = []
    for identificador in identificadores:
        registro_a1, registro_a2 = a1.get(identificador), a2.get(identificador)
        pareado = bool(registro_a1 and registro_a2 and registro_a1["status"] == "sucesso" and registro_a2["status"] == "sucesso")
        solicitacao = base[identificador]["solicitacao"]
        linha = {
            "case_id": identificador, "caderno": solicitacao["caderno"]["titulo"],
            "especie_ig": solicitacao["caderno"]["especie_ig"], "titulo_secao": solicitacao["secao"]["titulo"],
            "requisitos_normativos": solicitacao["secao"]["requisitos_normativos"],
            "pareado_sucesso": pareado,
            "reference_context_ids": base[identificador]["reference_context_ids"],
            "composicao_consulta_hyde_a2": composicao_hyde if registro_a2 else None,
            "variante_hyde_a2": identidade_a2 if registro_a2 else None,
            "configuracao_experimental_a1": identidade_a1 if registro_a1 else None,
            "configuracao_experimental_a2": identidade_a2 if registro_a2 else None,
            "versao_prompt_hyde_a2": versao_hyde if registro_a2 else None,
        }
        for arquitetura, registro in (("a1", registro_a1), ("a2", registro_a2)):
            linha[f"status_{arquitetura}"] = registro["status"] if registro else "ausente"
            linha[f"errors_{arquitetura}"] = registro["errors"] if registro else []
            linha[f"etapa_erro_{arquitetura}"] = registro.get("etapa_erro") if registro else None
            linha[f"categoria_erro_{arquitetura}"] = registro.get("categoria_erro") if registro else None
            linha[f"retrieved_context_ids_{arquitetura}"] = registro["retrieved_context_ids"] if registro else []
            linha[f"posicoes_referencias_{arquitetura}"] = registro["metricas"]["posicoes_referencias"] if registro and registro["metricas"] else None
            for nome in METRICAS_RANKING:
                linha[f"{nome}_{arquitetura}"] = registro["metricas"][nome] if registro and registro["metricas"] else None
            for fase in FASES_LATENCIA:
                linha[f"{fase}_{arquitetura}"] = registro["latencias"].get(fase) if registro else None
            for campo in ("llm_calls", *CAMPOS_TOKENS, "hipotese_reutilizada", "registro_reutilizado", "run_id", "rodada_id"):
                linha[f"{campo}_{arquitetura}"] = registro[campo] if registro else None
            retentativas = (registro.get("retentativas") or {}) if registro else {}
            linha[f"repeticoes_etapas_{arquitetura}"] = retentativas.get("quantidade_repeticoes", 0) if registro else None
            linha[f"espera_retentativas_ms_{arquitetura}"] = retentativas.get("espera_total_ms", 0) if registro else None
            linha[f"retentativas_historicas_{arquitetura}"] = bool(
                registro and registro["registro_reutilizado"] and retentativas
            )
        for nome in (*METRICAS_RANKING, *FASES_LATENCIA, "llm_calls", *CAMPOS_TOKENS):
            valor_a1, valor_a2 = linha[f"{nome}_a1"], linha[f"{nome}_a2"]
            linha[f"delta_{nome}"] = valor_a2 - valor_a1 if pareado and valor_a1 is not None and valor_a2 is not None else None
        comparacoes.append(linha)
    resumo = {
        "versao_comparacao": 1,
        "natureza": "Comparação offline da recuperação, sem geração da orientação final.",
        "top_k": 5,
        "controle_experimental": {
            **controle, "configuracao_hyde": configuracao_hyde,
            "provedor_hyde": obter_provedor_hyde(configuracao_hyde),
            "provedor_hyde_inferido_do_historico": "provedor" not in configuracao_hyde,
            "composicao_consulta_hyde": composicao_hyde,
            "variante_hyde": identidade_a2,
            "versao_prompt_hyde": versao_hyde,
            "configuracao_experimental_a1": identidade_a1,
            "configuracao_experimental_a2": identidade_a2,
            "configuracao_reranking": ativas[0] if ativas else None,
            "composicao_consulta_a1": obter_composicao_consulta(next(iter(a1.values()))),
            "composicao_hyde_inferida_do_historico": "composicao_consulta_hyde" not in configuracao_hyde,
        },
        **_resumo_grupo(identificadores, a1, a2),
        "pareamento": {
            "quantidade_ids_a1": len(a1), "quantidade_ids_a2": len(a2),
            "quantidade_ids_comuns": len(a1.keys() & a2.keys()),
            "ausentes_a1": sorted(a2.keys() - a1.keys()), "ausentes_a2": sorted(a1.keys() - a2.keys()),
            "falhas_em_pares": [identificador for identificador in identificadores
                                if identificador in a1 and identificador in a2
                                and (a1[identificador]["status"] != "sucesso" or a2[identificador]["status"] != "sucesso")],
        },
        "por_especie_ig": {
            especie: _resumo_grupo([identificador for identificador in identificadores
                                   if base[identificador]["solicitacao"]["caderno"]["especie_ig"] == especie], a1, a2)
            for especie in ("IP", "DO")
        },
        "por_caderno": {
            titulo: _resumo_grupo([identificador for identificador in identificadores
                                  if base[identificador]["solicitacao"]["caderno"]["titulo"] == titulo], a1, a2)
            for titulo in sorted({registro["solicitacao"]["caderno"]["titulo"] for registro in base.values()})
        },
        "por_requisito_normativo": {
            requisito.value: _resumo_grupo([identificador for identificador in identificadores
                                            if requisito.value in base[identificador]["solicitacao"]["secao"]["requisitos_normativos"]], a1, a2)
            for requisito in RequisitoNormativo
        },
        "por_acerto": {
            arquitetura: {
                categoria: {
                    "case_ids": selecionados,
                    **_resumo_grupo(selecionados, a1, a2),
                }
                for categoria, selecionados in (
                    ("com_algum_acerto", [identificador for identificador, registro in mapa.items()
                                           if registro["metricas"] and registro["metricas"]["hit_5"] == 1]),
                    ("sem_acerto", [identificador for identificador, registro in mapa.items()
                                     if registro["metricas"] and registro["metricas"]["hit_5"] == 0]),
                    ("cobertura_completa", [identificador for identificador, registro in mapa.items()
                                             if registro["metricas"] and registro["metricas"]["cobertura_completa_5"] == 1]),
                )
            }
            for arquitetura, mapa in (("A1", a1), ("A2", a2))
        },
        "conferencia_transcricao_pendente": [identificador for identificador in identificadores
                                               if base[identificador]["origem"].get("necessita_conferencia_transcricao") is True],
        "definicoes": {
            "precision_5": "Número de IDs esperados recuperados entre os cinco primeiros dividido por 5.",
            "recall_5": "Número de IDs esperados recuperados entre os cinco primeiros dividido pelo total de referências.",
            "mrr_5": "Recíproco da primeira posição relevante, ou zero se nenhuma referência foi encontrada.",
            "priority_1_1": "1 quando a primeira referência do gabarito ocupa a primeira posição recuperada; 0 nos demais casos.",
            "ndcg_5_provisorio": "Ganho linear n-prioridade+1; DCG soma ganho/log2(posição+1); IDCG ordena as primeiras min(5,n) referências. Ganhos heurísticos, não relevância graduada validada.",
            "p95": "Percentil por interpolação linear no índice (n-1)*0,95 dos valores ordenados.",
            "sem_referencias": "Notas null, excluídas das médias; erros técnicos também não recebem notas artificiais.",
        },
        "limitacoes": [
            "Gabarito e prioridades precisam de revisão humana; validação de IDs/hash não autentica anotações nem transcrições.",
            "Referências não anotadas podem ser pertinentes. Precision@5 inferior a 1 não implica perda de cobertura quando há menos de cinco referências.",
            "nDCG usa ganhos lineares provisórios derivados da ordem, sem notas de relevância graduada humana.",
            "A comparação principal utiliza somente pares com sucesso em ambas as estratégias; resultados individuais podem ter denominadores diferentes.",
            "A amostra de seções de cadernos aprovados não constitui amostra aleatória; seções do mesmo caderno não são observações independentes.",
            "Grupos de requisitos se sobrepõem: um caso pode aparecer em vários grupos, sem duplicação na média geral.",
            "Reutilização de hipótese/registro não representa uma A2 com geração nova: consumo e latência atuais não estimam esse cenário; tempos históricos incompletos permanecem null.",
            "Temperatura/configuração mais determinística possível não garantem identidade entre gerações do provedor.",
            "Não foram calculados custo monetário, testes de significância ou superioridade estatística; não há avaliação de orientação final/faithfulness nesta rodada.",
            "Casos concluídos com sucesso podem conter tentativas técnicas falhas. Retentativas novas incluem esperas nas latências e todas as chamadas/consumos disponíveis; históricos reutilizados não representam novas tentativas.",
        ],
    }
    ordenados = [linha for linha in comparacoes if linha["pareado_sucesso"] and linha["delta_recall_5"] is not None]
    ordem = lambda linha: (linha["delta_recall_5"], linha["delta_ndcg_5_provisorio"] or 0, linha["case_id"])
    resumo["maiores_melhorias"] = sorted([linha for linha in ordenados if linha["delta_recall_5"] > 0], key=ordem, reverse=True)[:5]
    resumo["maiores_pioras"] = sorted([linha for linha in ordenados if linha["delta_recall_5"] < 0], key=ordem)[:5]
    return {"resumo": resumo, "comparacoes": comparacoes}


def _formatar(valor: object) -> str:
    if valor is None:
        return "—"
    if isinstance(valor, float):
        return f"{valor:.4f}"
    return str(valor).replace("|", "\\|").replace("\n", " ")


def _tabela_grupos(grupos: dict) -> list[str]:
    linhas = ["| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |",
              "|---|---:|---:|---:|---:|---:|"]
    for nome, grupo in grupos.items():
        principal = grupo["comparacao_principal"]
        recall = principal["metricas"]["recall_5"]
        linhas.append("| " + " | ".join(_formatar(valor) for valor in (
            nome, grupo["quantidade_casos"], principal["quantidade_pares_sucesso"], recall["media_a1"],
            recall["media_a2"], recall["diferenca_absoluta_a2_a1"],
        )) + " |")
    return linhas


def _relatorio(resumo: dict) -> str:
    principal = resumo["comparacao_principal"]
    controle = resumo["controle_experimental"]
    linhas = [
        "# Comparação experimental da recuperação A1 e A2", "",
        f"Comparação offline de {resumo['quantidade_casos']} casos; top-k = 5. Nenhuma busca, embedding ou chamada à LLM foi executada pela comparação.", "",
        f"Índice pgvector: `{controle['identificador_indice_pgvector']}`.",
        f"Assinatura da recuperação: `{controle['assinatura_recuperacao']}`.", "",
        f"Provedor HyDE: `{controle['provedor_hyde']}`; modelo solicitado: `{controle['configuracao_hyde'].get('modelo', 'não registrado')}`.",
        f"Variante HyDE: `{controle['variante_hyde']}`; composição da entrada da LLM: `{controle['composicao_consulta_hyde']}`.",
        f"Configurações: `{controle['configuracao_experimental_a1']}` × `{controle['configuracao_experimental_a2']}`; versão do prompt HyDE: `{controle['versao_prompt_hyde']}`.",
        "A composição completa de registros antigos sem esse campo é inferida do contrato histórico." if controle["composicao_hyde_inferida_do_historico"] else "",
        "A identidade Gemini de registros antigos sem campo de provedor é inferida do contrato histórico, sem novas chamadas." if controle["provedor_hyde_inferido_do_historico"] else "",
        "",
        "## Controle experimental", "", "```json",
        json.dumps(controle, ensure_ascii=False, indent=2), "```", "",
        "## Execuções e pareamento", "",
    ]
    for arquitetura, agregado in resumo["resultados_individuais"].items():
        linhas.append(f"- {arquitetura}: {agregado['quantidade_registros']} registros, {agregado['sucessos']} sucessos, {agregado['falhas']} falhas; {agregado['sem_referencias_anotadas']} sucessos sem referências.")
    pareamento = resumo["pareamento"]
    linhas += [
        "", f"Comparação principal: {principal['quantidade_pares_sucesso']} pares com sucesso nas duas estratégias.",
        f"Ausentes na A1: {len(pareamento['ausentes_a1'])}; ausentes na A2: {len(pareamento['ausentes_a2'])}; pares com falha: {len(pareamento['falhas_em_pares'])}.",
        f"Transcrições marcadas como pendentes: {len(resumo['conferencia_transcricao_pendente'])}.", "",
        "## Qualidade nos pares com sucesso", "",
        "| Métrica | Pares avaliáveis | A1 | A2 | Δ A2 − A1 | Variação (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for nome, valores in principal["metricas"].items():
        linhas.append("| " + " | ".join(_formatar(valor) for valor in (
            nome, valores["quantidade_pares_avaliaveis"], valores["media_a1"], valores["media_a2"],
            valores["diferenca_absoluta_a2_a1"], valores["variacao_percentual"],
        )) + " |")
    linhas += ["", "Variação percentual fica indefinida quando a média A1 é zero.", "",
               "| Métrica | Pares | Melhorou | Empatou | Piorou | % melhorou | % empatou | % piorou |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for nome, valores in principal["movimentos"].items():
        linhas.append("| " + " | ".join(_formatar(valor) for valor in (
            nome, valores["quantidade_pares_avaliaveis"], valores["melhorias"], valores["empates"], valores["pioras"],
            valores["percentual_melhorias"], valores["percentual_empates"], valores["percentual_pioras"],
        )) + " |")
    for titulo, chave in (("Espécie de IG", "por_especie_ig"), ("Caderno", "por_caderno"), ("Requisitos normativos", "por_requisito_normativo")):
        linhas += ["", f"## {titulo}", "", *_tabela_grupos(resumo[chave])]
    linhas += ["", "Grupos por requisito se sobrepõem; a média geral conta cada case_id uma única vez.", "",
               "## Acertos e cobertura", ""]
    for arquitetura, grupos in resumo["por_acerto"].items():
        linhas += [f"### {arquitetura}", "", *_tabela_grupos(grupos), ""]
    linhas += ["## Maiores mudanças de Recall@5", "",
               "Os casos abaixo são ordenados por Δ Recall, com Δ nDCG provisório como desempate; não representam inferência estatística.", ""]
    for titulo, chave in (("Melhorias", "maiores_melhorias"), ("Pioras", "maiores_pioras")):
        linhas += [f"### {titulo}", ""]
        if not resumo[chave]:
            linhas.append("Nenhum caso nesse grupo entre os pares avaliáveis.")
        for caso in resumo[chave]:
            linhas.append(f"- {caso['case_id']}: Recall A1={_formatar(caso['recall_5_a1'])}, A2={_formatar(caso['recall_5_a2'])}, Δ={_formatar(caso['delta_recall_5'])}.")
        linhas.append("")
    linhas += ["## Latências e consumo", "",
               "Tempos em milissegundos, somente sucessos. p95 usa interpolação linear. A tabela pode incluir hipóteses reutilizadas; o JSON separa execuções novas e pares sem reutilização, sempre com quantidade de tempos conhecidos. Tempos indisponíveis permanecem null e não entram nas estatísticas.", "",
               "| Arquitetura | Etapa | N conhecido | Média | Mediana | p95 |", "|---|---|---:|---:|---:|---:|"]
    for arquitetura, agregado in resumo["resultados_individuais"].items():
        for fase, valores in agregado["latencias_ms"].items():
            linhas.append("| " + " | ".join(_formatar(valor) for valor in (
                arquitetura, fase, valores["quantidade"], valores["media"], valores["mediana"], valores["p95"],
            )) + " |")
    linhas += ["", "| Arquitetura | Chamadas LLM (todos os registros) | Hipóteses reutilizadas | Registros reutilizados |",
               "|---|---:|---:|---:|"]
    for arquitetura, agregado in resumo["resultados_individuais"].items():
        consumo = agregado["consumo_todos_registros"]
        linhas.append(f"| {arquitetura} | {consumo['llm_calls']} | {consumo['hipoteses_reutilizadas']} | {consumo['registros_reutilizados']} |")
    linhas += ["", "| Arquitetura | Tokens | Soma conhecida | Registros conhecidos | Registros desconhecidos |",
               "|---|---|---:|---:|---:|"]
    for arquitetura, agregado in resumo["resultados_individuais"].items():
        for campo, valores in agregado["consumo_todos_registros"]["tokens"].items():
            linhas.append(f"| {arquitetura} | {campo} | {valores['soma_conhecida']} | {valores['registros_conhecidos']} | {valores['registros_desconhecidos']} |")
    linhas += ["", "Contagens null não são tratadas como zero. Sem preços confiáveis, nenhum custo monetário foi estimado. Cache não estima consumo/latência de uma A2 com hipótese nova.", "",
               "## Retentativas técnicas", "",
               "Sucesso por entrada não significa sucesso na primeira tentativa. Latências novas incluem as esperas; chamadas e consumo incluem também as tentativas falhas, quando informados. Históricos de registros reutilizados ficam fora dos totais abaixo.", "",
               "| Arquitetura | Casos com repetição | Repetições iniciadas | Falhas em tentativas | Espera total (ms) |",
               "|---|---:|---:|---:|---:|"]
    for arquitetura, agregado in resumo["resultados_individuais"].items():
        retentativas = agregado["retentativas"]
        linhas.append(f"| {arquitetura} | {retentativas['casos_com_repeticao']} | {retentativas['quantidade_repeticoes']} | {retentativas['quantidade_falhas_tentativas']} | {_formatar(retentativas['espera_total_ms'])} |")
        for falha in retentativas["falhas_tentativas"]:
            linhas.append(f"- {arquitetura}, {falha['case_id']}, {falha['etapa']}, tentativa {falha['numero']}, HTTP {_formatar(falha['codigo_http'])}: {'; '.join(falha['errors'])}.")
    linhas += ["", "## Falhas técnicas finais", ""]
    erros = False
    for arquitetura, agregado in resumo["resultados_individuais"].items():
        for erro in agregado["erros"]:
            erros = True
            linhas.append(f"- {arquitetura}, {erro['case_id']}, categoria {_formatar(erro['categoria'])}, etapa {_formatar(erro['etapa'])}: {_formatar('; '.join(erro['errors']))}.")
    if not erros:
        linhas.append("Nenhuma entrada terminou com falha técnica. As falhas das tentativas recuperadas constam acima.")
    linhas += ["", "## Definições e limitações", ""]
    linhas += [f"- {chave}: {descricao}" for chave, descricao in resumo["definicoes"].items()]
    linhas += ["", *[f"- {limitacao}" for limitacao in resumo["limitacoes"]], ""]
    return "\n".join(linhas)


def gerar_comparacao(caminho_a1: Path, caminho_a2: Path, diretorio_saida: Path) -> dict:
    """Lê resultados versionados e grava três artefatos novos, sem sobrescrever."""
    caminho_a1, caminho_a2, diretorio_saida = Path(caminho_a1), Path(caminho_a2), Path(diretorio_saida)
    if diretorio_saida.exists() and (not diretorio_saida.is_dir() or any(diretorio_saida.iterdir())):
        raise ValueError("O diretório de saída deve ser novo ou vazio; resultados anteriores não serão sobrescritos.")
    hashes_antes = {"a1": hashlib.sha256(caminho_a1.read_bytes()).hexdigest(),
                    "a2": hashlib.sha256(caminho_a2.read_bytes()).hexdigest()}
    comparacao = comparar_registros(_carregar_registros(caminho_a1), _carregar_registros(caminho_a2))
    hashes_depois = {"a1": hashlib.sha256(caminho_a1.read_bytes()).hexdigest(),
                     "a2": hashlib.sha256(caminho_a2.read_bytes()).hexdigest()}
    if hashes_antes != hashes_depois:
        raise ValueError("Um arquivo de resultados mudou durante a comparação; nenhum artefato foi salvo.")
    resumo = comparacao["resumo"]
    resumo["entradas_comparacao"] = {"a1": str(caminho_a1), "a2": str(caminho_a2), "hashes_sha256": hashes_antes}
    resumo["comparado_em_utc"] = datetime.now(timezone.utc).isoformat()
    quantidade = resumo["quantidade_casos"]
    caminhos = {
        "comparacao_csv": diretorio_saida / f"comparacao_A1_A2_{quantidade}.csv",
        "resumo_json": diretorio_saida / f"resumo_experimento_{quantidade}.json",
        "relatorio_md": diretorio_saida / f"relatorio_experimento_{quantidade}.md",
    }
    memoria_csv = io.StringIO(newline="")
    escritor = csv.DictWriter(memoria_csv, fieldnames=list(comparacao["comparacoes"][0]))
    escritor.writeheader()
    for linha in comparacao["comparacoes"]:
        escritor.writerow({chave: json.dumps(valor, ensure_ascii=False) if isinstance(valor, (list, dict)) else valor
                           for chave, valor in linha.items()})
    textos = {
        "comparacao_csv": memoria_csv.getvalue(),
        "resumo_json": json.dumps(resumo, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        "relatorio_md": _relatorio(resumo),
    }
    diretorio_saida.mkdir(parents=True, exist_ok=True)
    for nome, caminho in caminhos.items():
        with caminho.open("x", encoding="utf-8", newline="") as arquivo:
            arquivo.write(textos[nome])
    return {"arquivos": {nome: str(caminho) for nome, caminho in caminhos.items()}, "resumo": resumo}


def principal():
    argumentos = argparse.ArgumentParser(description="Compara A1/A2 offline por IDs, ordem e gabarito, sem chamadas externas.")
    argumentos.add_argument("--a1", type=Path, required=True)
    argumentos.add_argument("--a2", type=Path, required=True)
    argumentos.add_argument("--diretorio-saida", type=Path, required=True, help="Diretório novo ou vazio para CSV, JSON e Markdown.")
    opcoes = argumentos.parse_args()
    try:
        resultado = gerar_comparacao(opcoes.a1, opcoes.a2, opcoes.diretorio_saida)
    except (OSError, ValueError, KeyError, TypeError) as erro:
        argumentos.error(str(erro))
    resumo = resultado["resumo"]
    print(json.dumps({
        "status": "comparacao_offline_concluida", "quantidade_casos": resumo["quantidade_casos"],
        "pares_sucesso": resumo["comparacao_principal"]["quantidade_pares_sucesso"],
        "metricas_pareadas": resumo["comparacao_principal"]["metricas"],
        "arquivos": resultado["arquivos"], "novas_chamadas_llm": 0,
    }, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    principal()
