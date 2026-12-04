"""Valida casos anotados e avalia a recuperação compartilhada, sem geração por LLM."""

import argparse
import json
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from iguia_ai.catalogo_requisitos import VERSAO_CATALOGO
from iguia_ai.embeddings.bge import EmbeddingsBge
from iguia_ai.experimentos.dataset import (
    CasoExperimento, ReferenciasCaso, carregar_casos, carregar_referencias, validar_dataset,
)
from iguia_ai.experimentos.metricas import avaliar_contextos
from iguia_ai.experimentos.preparar_indice import CONFIGURACAO_PADRAO, carregar_configuracao
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.recuperacao.indice import (
    IndiceVetorial, calcular_hash, carregar_chunks, carregar_indice,
)
from iguia_ai.recuperacao.recuperador import recuperar
from iguia_ai.recuperacao.pgvector import IndicePgvector


def avaliar_casos(
    casos: tuple[CasoExperimento, ...], referencias: tuple[ReferenciasCaso, ...],
    modelo: EmbeddingsBge, indice: IndiceVetorial | IndicePgvector, top_k: int = 5,
) -> list[dict]:
    """Referências entram somente na pontuação, depois da recuperação de cada caso."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k deve ser um inteiro positivo.")
    validar_dataset(
        casos, referencias, tuple(chunk.id_chunk for chunk in indice.chunks),
        indice.metadados.get("hash_corpus_origem_sha256", indice.metadados.get("hash_corpus_sha256")),
    )
    if (
        modelo.nome_modelo != indice.metadados.get("modelo_embeddings")
        or modelo.revisao != indice.metadados.get("revisao_modelo")
        or modelo.limite_tokens != indice.metadados.get("limite_tokens")
    ):
        raise ValueError("O modelo da consulta difere do modelo usado na indexação.")
    consultas = [construir_consulta(caso.solicitacao) for caso in casos]
    # Todas as consultas precisam caber sem truncamento antes de carregar pesos.
    quantidades_tokens = modelo.validar_textos(consultas)
    modelo.carregar_modelo()
    referencias_por_caso = {item.identificador: item for item in referencias}
    registros = []
    for caso, consulta, tokens in zip(casos, consultas, quantidades_tokens, strict=True):
        registro = {
            "case_id": caso.identificador,
            "run_id": str(uuid4()),
            "executado_em_utc": datetime.now(timezone.utc).isoformat(),
            "etapa": "recuperacao_contextualizada",
            "solicitacao": asdict(caso.solicitacao),
            "origem": asdict(caso.origem),
            "consulta_recuperacao": consulta,
            "texto_efetivo_busca": consulta,
            "embedding_model": modelo.nome_modelo,
            "revisao_modelo_embeddings": modelo.revisao,
            "versao_catalogo_requisitos": VERSAO_CATALOGO,
            "top_k": top_k,
            "tokens_consulta_bge": tokens,
            "retrieval_calls": 1,
            "llm_calls": 0,
            "status": "sucesso",
            "errors": [],
            "resultados": [],
            "retrieved_context_ids": [],
            "metricas": None,
        }
        inicio = perf_counter()
        if isinstance(indice, IndicePgvector):
            registro.update(armazenamento_vetorial="pgvector", identificador_indice_pgvector=indice.identificador)
        try:
            resultados = recuperar(consulta, modelo, indice, top_k)
        except (OSError, ValueError, RuntimeError) as erro:
            registro["status"] = "erro"
            registro["errors"] = [str(erro)]
        # Apenas embedding da consulta e busca: não inclui pontuação/serialização/preparação.
        registro["latencia_recuperacao_ms"] = (perf_counter() - inicio) * 1000
        if registro["status"] != "erro":
            registro["resultados"] = [
                {"similaridade": item.similaridade, **asdict(item.chunk)} for item in resultados
            ]
            registro["retrieved_context_ids"] = [item.chunk.id_chunk for item in resultados]
        referencia = referencias_por_caso[caso.identificador]
        registro["reference_context_ids"] = list(referencia.ids_contexto)
        registro["justificativa_referencias"] = referencia.justificativa
        if registro["status"] != "erro":
            metricas = avaliar_contextos(registro["retrieved_context_ids"], referencia.ids_contexto)
            registro["metricas"] = asdict(metricas)
            if not referencia.ids_contexto:
                registro["status"] = "sem_referencias_anotadas"
        registros.append(registro)
    return registros


def _resumir(registros: list[dict]) -> dict:
    return {
        "quantidade_casos": len(registros),
        "sucessos": sum(item["status"] == "sucesso" for item in registros),
        "sem_referencias_anotadas": sum(
            item["status"] == "sem_referencias_anotadas" for item in registros
        ),
        "erros": sum(item["status"] == "erro" for item in registros),
        "precision_calculadas": sum(
            item["metricas"] is not None and item["metricas"]["context_precision"] is not None
            for item in registros
        ),
        "recall_calculadas": sum(
            item["metricas"] is not None and item["metricas"]["context_recall"] is not None
            for item in registros
        ),
        "llm_calls": 0,
    }


def _hashes_arquivos(caminhos: dict[str, Path]) -> dict[str, str]:
    return {nome: calcular_hash(caminho) for nome, caminho in caminhos.items()}


def _proveniencia(configuracao: dict, hashes: dict) -> dict:
    raiz_codigo = Path(__file__).resolve().parents[1]
    arquivos_codigo = (
        "catalogo_requisitos.py", "solicitacoes.py", "recuperacao/consulta.py", "recuperacao/recuperador.py",
        "recuperacao/indice.py", "embeddings/bge.py", "experimentos/dataset.py",
        "recuperacao/pgvector.py", "recuperacao/armazenamento.py", "configuracao/postgres.py",
        "experimentos/metricas.py", "experimentos/avaliar_recuperacao.py",
        "experimentos/preparar_indice.py",
    )
    return {
        "versao_registro": 2,
        "versao_catalogo_requisitos": VERSAO_CATALOGO,
        "natureza": "Avaliação técnica da recuperação; não é execução completa de Naive RAG ou HyDE.",
        "hashes_entrada_sha256": hashes,
        "hashes_codigo_sha256": _hashes_arquivos({
            nome: raiz_codigo / nome for nome in arquivos_codigo
        }),
        "configuracao_recuperacao": {
            chave: str(valor) if isinstance(valor, Path) else valor
            for chave, valor in configuracao.items()
        },
        "versao_python": platform.python_version(),
        "versoes_bibliotecas": {
            nome: version(nome) for nome in ("numpy", "sentence-transformers", "torch", "transformers")
        },
    }


def _salvar_resultados(caminho: Path, registros: list[dict]) -> None:
    texto = "".join(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n" for item in registros)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    # Nunca sobrescreve resultados anteriores ou um dos insumos do experimento.
    with caminho.open("x", encoding="utf-8") as arquivo:
        arquivo.write(texto)


def principal():
    argumentos = argparse.ArgumentParser(
        description="Validação do dataset e Precision/Recall por IDs na recuperação contextualizada.",
    )
    argumentos.add_argument("--casos", type=Path, required=True, help="Casos JSONL com origem preenchida.")
    argumentos.add_argument("--referencias", type=Path, required=True, help="Ground truth JSONL separado.")
    argumentos.add_argument("--configuracao", type=Path, default=CONFIGURACAO_PADRAO)
    argumentos.add_argument("--armazenamento", choices=("numpy", "pgvector"), default="numpy")
    modo = argumentos.add_mutually_exclusive_group(required=True)
    modo.add_argument("--somente-validar", action="store_true", help="Validar sem carregar BGE ou índice.")
    modo.add_argument("--saida", type=Path, help="Novo arquivo JSONL para os resultados; não sobrescreve.")
    opcoes = argumentos.parse_args()
    indice = None
    try:
        if opcoes.saida and opcoes.saida.exists():
            raise ValueError("O arquivo de saída já existe. Escolha outro caminho para preservar resultados.")
        configuracao = carregar_configuracao(opcoes.configuracao)
        caminhos = {
            "casos": opcoes.casos,
            "referencias": opcoes.referencias,
            "configuracao": opcoes.configuracao,
            "corpus": configuracao["arquivo_chunks"],
        }
        hashes = _hashes_arquivos(caminhos)
        casos = carregar_casos(opcoes.casos)
        referencias = carregar_referencias(opcoes.referencias)
        chunks = carregar_chunks(configuracao["arquivo_chunks"])
        hash_gabarito = configuracao.get("curadoria", {}).get("hash_corpus_origem_sha256", hashes["corpus"])
        validar_dataset(casos, referencias, tuple(chunk.id_chunk for chunk in chunks), hash_gabarito)
        if opcoes.somente_validar:
            if "curadoria" in configuracao:
                from iguia_ai.experimentos.curadoria_corpus import validar_versao_curada

                validar_versao_curada(configuracao)
            if _hashes_arquivos(caminhos) != hashes:
                raise ValueError("Um insumo mudou durante a validação. Nenhum resultado foi salvo.")
            conferencias_pendentes = [
                caso.identificador for caso in casos
                if caso.origem.necessita_conferencia_transcricao is True
            ]
            print(json.dumps({
                "status": "dataset_validado",
                "quantidade_casos": len(casos),
                "quantidade_conferencia_transcricao_pendente": len(conferencias_pendentes),
                "casos_com_conferencia_transcricao_pendente": conferencias_pendentes,
                "casos_sem_referencias": [item.identificador for item in referencias if not item.ids_contexto],
                "hashes_entrada_sha256": hashes,
                "llm_calls": 0,
            }, ensure_ascii=False, indent=2))
            return
        caminhos.update(
            matriz=configuracao["diretorio_indice"] / "embeddings.npy",
            metadados_indice=configuracao["diretorio_indice"] / "metadados.json",
        )
        hashes.update(_hashes_arquivos({
            nome: caminhos[nome] for nome in ("matriz", "metadados_indice")
        }))
        if opcoes.armazenamento == "pgvector":
            from iguia_ai.recuperacao.armazenamento import carregar_pgvector_configurado
            indice = carregar_pgvector_configurado(configuracao)
        else:
            indice = carregar_indice(configuracao["diretorio_indice"], configuracao["arquivo_chunks"])
        modelo = EmbeddingsBge(
            revisao=configuracao["revisao_modelo"],
            diretorio_modelos=configuracao["diretorio_modelos"],
            dispositivo=configuracao["dispositivo"],
            tamanho_lote=configuracao["tamanho_lote"],
            somente_local=True,
        )
        proveniencia = _proveniencia(configuracao, hashes)
        proveniencia["armazenamento_vetorial"] = opcoes.armazenamento
        if isinstance(indice, IndicePgvector):
            proveniencia["identificador_indice_pgvector"] = indice.identificador
        registros = avaliar_casos(casos, referencias, modelo, indice, configuracao["top_k"])
        if "curadoria" in configuracao:
            from iguia_ai.experimentos.curadoria_corpus import validar_versao_curada

            validar_versao_curada(configuracao)
        if _hashes_arquivos(caminhos) != hashes:
            raise ValueError("Um insumo mudou durante a execução. Nenhum resultado foi salvo.")
        for registro in registros:
            registro["proveniencia"] = proveniencia
        _salvar_resultados(opcoes.saida, registros)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as erro:
        argumentos.error(str(erro))
    finally:
        if isinstance(indice, IndicePgvector):
            indice.conexao.close()
    print(json.dumps({**_resumir(registros), "arquivo_resultados": str(opcoes.saida)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    principal()
