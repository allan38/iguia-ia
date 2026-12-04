"""Prepara o índice do corpus congelado, sem executar ingestão ou chunking."""

import argparse
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from iguia_ai.embeddings.bge import MODELO_BGE, EmbeddingsBge
from iguia_ai.recuperacao.indice import calcular_hash, carregar_chunks, carregar_indice, salvar_indice


RAIZ_PROJETO = Path(__file__).resolve().parents[3]
CONFIGURACAO_PADRAO = RAIZ_PROJETO / "dados/experimentos/configuracao_recuperacao.json"


def carregar_configuracao(caminho: Path) -> dict:
    configuracao = json.loads(caminho.read_text(encoding="utf-8"))
    if configuracao["modelo_embeddings"] != MODELO_BGE:
        raise ValueError("Este experimento utiliza somente BAAI/bge-m3.")
    for campo in ("top_k", "tamanho_lote"):
        valor = configuracao[campo]
        if not isinstance(valor, int) or isinstance(valor, bool) or valor < 1:
            raise ValueError(f"{campo} deve ser um inteiro positivo.")
    # Caminhos relativos da configuração partem sempre da raiz do projeto.
    for campo in ("arquivo_chunks", "diretorio_indice", "diretorio_modelos"):
        configuracao[campo] = (RAIZ_PROJETO / configuracao[campo]).resolve()
    if "curadoria" in configuracao:
        # Somente uma configuracao explicitamente curada aciona as novas verificacoes.
        from iguia_ai.experimentos.curadoria_corpus import validar_versao_curada

        validar_versao_curada(configuracao)
    return configuracao


def preparar_indice(
    configuracao: dict, somente_local: bool = False, validar_tokens: bool = False,
) -> None:
    diretorio = configuracao["diretorio_indice"]
    if diretorio.exists() and any(diretorio.iterdir()):
        # Evita reindexação acidental e sobrescrita da configuração congelada.
        indice = carregar_indice(diretorio, configuracao["arquivo_chunks"])
        if (
            indice.metadados["modelo_embeddings"] != configuracao["modelo_embeddings"]
            or indice.metadados["revisao_modelo"] != configuracao["revisao_modelo"]
        ):
            raise ValueError("O índice existente usa outro modelo/revisão. Escolha outro diretorio_indice.")
        print(f"Índice existente validado: {len(indice.chunks)} chunks em {diretorio}.")
        return

    caminho_chunks = configuracao["arquivo_chunks"]
    hash_corpus = calcular_hash(caminho_chunks)
    chunks = carregar_chunks(caminho_chunks)
    modelo = EmbeddingsBge(
        revisao=configuracao["revisao_modelo"],
        diretorio_modelos=configuracao["diretorio_modelos"],
        dispositivo=configuracao["dispositivo"],
        tamanho_lote=configuracao["tamanho_lote"],
        somente_local=somente_local,
    )
    textos = [chunk.texto_recuperacao for chunk in chunks]
    quantidades = modelo.validar_textos(textos)
    print(
        f"{len(chunks)} chunks validados; maior texto: {max(quantidades)} tokens; "
        f"limite do modelo: {modelo.limite_tokens}. Sem truncamento.", flush=True,
    )
    if validar_tokens:
        print(f"Total: {sum(quantidades)} tokens. Validação concluída sem carregar os pesos do encoder.")
        return
    matriz = modelo.gerar(textos, mostrar_progresso=True)
    if calcular_hash(caminho_chunks) != hash_corpus:
        raise ValueError("O corpus mudou durante a indexação; os embeddings não serão salvos.")
    metadados = {
        "criado_em": datetime.now(timezone.utc).isoformat(),
        "arquivo_chunks": str(caminho_chunks),
        "hash_corpus_sha256": hash_corpus,
        "modelo_embeddings": modelo.nome_modelo,
        "revisao_modelo": modelo.revisao,
        "limite_tokens": modelo.limite_tokens,
        "tokens_por_chunk": dict(zip((chunk.id_chunk for chunk in chunks), quantidades)),
        "total_tokens_corpus": sum(quantidades),
        "maior_chunk_tokens": max(quantidades),
        "dispositivo": configuracao["dispositivo"],
        "tamanho_lote": configuracao["tamanho_lote"],
        "top_k_piloto": configuracao["top_k"],
        "versao_python": platform.python_version(),
        "versoes_bibliotecas": {
            nome: version(nome) for nome in (
                "numpy", "sentence-transformers", "torch", "transformers", "tokenizers", "huggingface-hub",
            )
        },
    }
    salvar_indice(diretorio, chunks, matriz, metadados)
    print(f"Índice salvo em {diretorio}; matriz: {matriz.shape}. Nenhuma chamada à LLM.")


def principal():
    argumentos = argparse.ArgumentParser(description="Embeddings BGE-M3 e índice local do corpus congelado.")
    argumentos.add_argument("--configuracao", type=Path, default=CONFIGURACAO_PADRAO)
    argumentos.add_argument("--somente-local", action="store_true", help="Usar apenas o modelo já baixado.")
    argumentos.add_argument("--validar-tokens", action="store_true", help="Validar o corpus sem baixar os pesos do encoder.")
    opcoes = argumentos.parse_args()
    preparar_indice(carregar_configuracao(opcoes.configuracao), opcoes.somente_local, opcoes.validar_tokens)


if __name__ == "__main__":
    principal()
