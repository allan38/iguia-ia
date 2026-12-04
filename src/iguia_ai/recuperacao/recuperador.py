"""Busca exata por cosseno, compartilhável pelas duas arquiteturas RAG."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from iguia_ai.catalogo_requisitos import VERSAO_CATALOGO
from iguia_ai.embeddings.bge import EmbeddingsBge
from iguia_ai.ingestao.modelos import Chunk
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.recuperacao.indice import IndiceVetorial, carregar_indice, normalizar_vetores
from iguia_ai.recuperacao.pgvector import IndicePgvector
from iguia_ai.solicitacoes import SolicitacaoOrientacao, carregar_solicitacao


@dataclass(frozen=True)
class ResultadoRecuperacao:
    chunk: Chunk
    similaridade: float


def buscar_por_vetor(
    indice: IndiceVetorial | IndicePgvector, vetor_consulta: np.ndarray, top_k: int = 5,
) -> list[ResultadoRecuperacao]:
    """Busca em um índice validado por salvar_indice ou carregar_indice."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k deve ser um inteiro positivo.")
    if isinstance(indice, IndicePgvector):
        return indice.buscar_por_vetor(vetor_consulta, top_k)
    vetor = np.asarray(vetor_consulta, dtype=np.float32)
    if vetor.ndim != 1 or vetor.shape[0] != indice.matriz.shape[1]:
        raise ValueError("A dimensão da consulta difere da dimensão do índice.")
    normalizado = normalizar_vetores(vetor[np.newaxis, :])[0]
    # Para vetores unitários, o produto escalar equivale ao cosseno.
    similaridades = np.clip(indice.matriz @ normalizado, -1.0, 1.0)
    # Empates mantêm a ordem original do corpus.
    posicoes = np.argsort(-similaridades, kind="stable")[:top_k]
    return [
        ResultadoRecuperacao(indice.chunks[posicao], float(similaridades[posicao]))
        for posicao in posicoes
    ]


def recuperar(
    texto: str, modelo: EmbeddingsBge, indice: IndiceVetorial | IndicePgvector, top_k: int = 5,
) -> list[ResultadoRecuperacao]:
    if (
        modelo.nome_modelo != indice.metadados.get("modelo_embeddings")
        or modelo.revisao != indice.metadados.get("revisao_modelo")
        or modelo.limite_tokens != indice.metadados.get("limite_tokens")
    ):
        raise ValueError("O modelo da consulta difere do modelo usado na indexação.")
    return buscar_por_vetor(indice, modelo.gerar([texto])[0], top_k)


def recuperar_solicitacao(
    solicitacao: SolicitacaoOrientacao, modelo: EmbeddingsBge,
    indice: IndiceVetorial | IndicePgvector, top_k: int = 5,
) -> list[ResultadoRecuperacao]:
    """Reutiliza a busca existente com a consulta contextualizada pelo domínio."""
    return recuperar(construir_consulta(solicitacao), modelo, indice, top_k)


def principal(*, inspecao: bool = False):
    from iguia_ai.experimentos.inspecao import SOLICITACAO_PADRAO, novo_caminho_saida, salvar_registro
    from iguia_ai.experimentos.preparar_indice import CONFIGURACAO_PADRAO, carregar_configuracao

    argumentos = argparse.ArgumentParser(description="Recuperação local dos chunks normativos.")
    entrada = argumentos.add_mutually_exclusive_group(required=not inspecao)
    entrada.add_argument("--texto", help="Texto livre para conferir a recuperação.")
    entrada.add_argument("--solicitacao", type=Path, help="Arquivo JSON com os dados da seção.")
    argumentos.add_argument("--configuracao", type=Path, default=CONFIGURACAO_PADRAO)
    argumentos.add_argument(
        "--armazenamento", choices=("numpy", "pgvector"), default="pgvector" if inspecao else "numpy",
        help="Local da busca vetorial; pgvector requer um índice previamente importado.",
    )
    argumentos.add_argument(
        "--somente-consulta", action="store_true",
        help="Validar e mostrar a consulta sem carregar BGE ou índice.",
    )
    argumentos.add_argument("--saida", type=Path, help="Novo JSON para inspecao; nao sobrescreve arquivos.")
    opcoes = argumentos.parse_args()
    if inspecao and opcoes.solicitacao is None and opcoes.texto is None:
        opcoes.solicitacao = SOLICITACAO_PADRAO
    if inspecao and not opcoes.somente_consulta and opcoes.saida is None:
        opcoes.saida = novo_caminho_saida("recuperacao")
    indice = None
    try:
        if opcoes.somente_consulta and opcoes.saida:
            raise ValueError("Use --saida somente quando executar a recuperacao.")
        if opcoes.saida and opcoes.saida.exists():
            raise ValueError("O arquivo de saida ja existe. Escolha outro caminho.")
        # Valida o contrato antes de carregar o índice ou os pesos do modelo.
        solicitacao = carregar_solicitacao(opcoes.solicitacao) if opcoes.solicitacao else None
        consulta = construir_consulta(solicitacao) if solicitacao else opcoes.texto
        if not consulta.strip():
            raise ValueError("O texto de consulta não pode ser vazio.")
        if opcoes.somente_consulta:
            registro = {"consulta_recuperacao": consulta, "recuperacao_executada": False}
            if solicitacao:
                registro.update(
                    solicitacao=asdict(solicitacao), versao_catalogo_requisitos=VERSAO_CATALOGO,
                )
            print(json.dumps(registro, ensure_ascii=False, indent=2))
            return
        configuracao = carregar_configuracao(opcoes.configuracao)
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
        # A consulta completa também precisa caber no BGE, sem truncamento.
        tokens_consulta = modelo.validar_textos([consulta])[0]
        modelo.carregar_modelo()
        inicio = perf_counter()
        resultados = recuperar(consulta, modelo, indice, configuracao["top_k"])
        latencia = (perf_counter() - inicio) * 1000
    except (OSError, ValueError, RuntimeError) as erro:
        argumentos.error(str(erro))
    finally:
        if isinstance(indice, IndicePgvector):
            indice.conexao.close()
    registro = {
        "texto_entrada": solicitacao.secao.conteudo if solicitacao else opcoes.texto,
        "texto_efetivo_busca": consulta,
        "recuperacao_executada": True,
        "llm_calls": 0,
        "armazenamento_vetorial": opcoes.armazenamento,
        "top_k": configuracao["top_k"],
        "latencia_recuperacao_ms": latencia,
        "resultados": [{"similaridade": item.similaridade, **asdict(item.chunk)} for item in resultados],
    }
    if solicitacao:
        registro.update(
            solicitacao=asdict(solicitacao), consulta_recuperacao=consulta,
            tokens_consulta_bge=tokens_consulta,
            versao_catalogo_requisitos=VERSAO_CATALOGO,
        )
    if isinstance(indice, IndicePgvector):
        registro.update(armazenamento_vetorial="pgvector", identificador_indice_pgvector=indice.identificador)
    try:
        if opcoes.saida:
            registro["arquivo_saida"] = str(opcoes.saida)
            texto = salvar_registro(registro, opcoes.saida)
        else:
            texto = json.dumps(registro, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    except (OSError, ValueError) as erro:
        argumentos.error(str(erro))
    print(texto, end="")


if __name__ == "__main__":
    principal()
