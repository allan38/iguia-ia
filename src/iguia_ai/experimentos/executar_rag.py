"""Executa uma solicitacao em A1 ou A2 com o provedor LLM selecionado."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

from iguia_ai.configuracao.llm import carregar_configuracao_llm
from iguia_ai.embeddings.bge import EmbeddingsBge
from iguia_ai.experimentos.inspecao import SOLICITACAO_PADRAO, novo_caminho_saida, salvar_registro
from iguia_ai.experimentos.preparar_indice import CONFIGURACAO_PADRAO, carregar_configuracao
from iguia_ai.geracao.arquiteturas import ArquiteturaRag, executar_arquitetura
from iguia_ai.geracao.consulta_hyde import (
    COMPOSICOES_CONSULTA_HYDE, VERSOES_PROMPT_HYDE, identificar_configuracao_experimental,
)
from iguia_ai.geracao.provedores import criar_cliente_llm
from iguia_ai.recuperacao.armazenamento import carregar_pgvector_configurado
from iguia_ai.recuperacao.indice import calcular_hash, carregar_indice
from iguia_ai.recuperacao.pgvector import IndicePgvector
from iguia_ai.solicitacoes import carregar_solicitacao


def principal(*, arquitetura_fixa: ArquiteturaRag | None = None) -> None:
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument(
        "--solicitacao", type=Path, required=arquitetura_fixa is None,
        default=SOLICITACAO_PADRAO if arquitetura_fixa is not None else None,
    )
    if arquitetura_fixa is None:
        argumentos.add_argument("--arquitetura", choices=[item.value for item in ArquiteturaRag], default="A1_NAIVE")
    else:
        argumentos.set_defaults(arquitetura=ArquiteturaRag(arquitetura_fixa).value)
    argumentos.add_argument("--armazenamento", choices=("numpy", "pgvector"), default="pgvector")
    argumentos.add_argument("--configuracao", type=Path, default=CONFIGURACAO_PADRAO)
    argumentos.add_argument("--provedor", choices=("groq", "gemini"), help="Prevalece sobre PROVEDOR_LLM; Gemini permanece bloqueado enquanto desabilitado.")
    argumentos.add_argument("--modelo", help="Prevalece sobre o modelo do provedor selecionado no ambiente.")
    argumentos.add_argument(
        "--composicao-consulta", "--composicao-hyde", choices=COMPOSICOES_CONSULTA_HYDE, default="completa",
        help="Consulta completa (padrao) ou normativa; o nome anterior --composicao-hyde continua aceito.",
    )
    argumentos.add_argument("--versao-prompt-hyde", choices=VERSOES_PROMPT_HYDE, default="1",
                            help="Instrucoes anteriores (1) ou recalibradas (2, somente A2 normativa).")
    argumentos.add_argument("--somente-validar", action="store_true", help="Validar entrada/configuracao sem API, BGE ou banco.")
    argumentos.add_argument("--saida", type=Path, help="Novo JSON de resultado; nao sobrescreve arquivos.")
    opcoes = argumentos.parse_args()
    if arquitetura_fixa is not None and not opcoes.somente_validar and opcoes.saida is None:
        opcoes.saida = novo_caminho_saida(opcoes.arquitetura.lower())
    cliente = None
    indice = None
    registro = None
    try:
        configuracao_experimental = identificar_configuracao_experimental(
            "A1" if opcoes.arquitetura == ArquiteturaRag.A1_NAIVE.value else "A2",
            opcoes.composicao_consulta, opcoes.versao_prompt_hyde,
        )
        if opcoes.somente_validar and opcoes.saida:
            raise ValueError("Use --saida somente para uma execucao; a validacao imprime sua configuracao.")
        if opcoes.saida and opcoes.saida.exists():
            raise ValueError("O arquivo de saida ja existe. Escolha outro caminho.")
        caminhos = {
            "solicitacao": opcoes.solicitacao,
            "configuracao_recuperacao": opcoes.configuracao,
        }
        hashes = {nome: calcular_hash(caminho) for nome, caminho in caminhos.items()}
        solicitacao = carregar_solicitacao(opcoes.solicitacao)
        configuracao_llm = carregar_configuracao_llm(provedor=opcoes.provedor, modelo=opcoes.modelo)
        configuracao = carregar_configuracao(opcoes.configuracao)
        if any(calcular_hash(caminho) != hashes[nome] for nome, caminho in caminhos.items()):
            raise ValueError("Um arquivo de entrada mudou durante a leitura. Execute novamente.")
        parametros_publicos = {
            "provedor": configuracao_llm.provedor,
            "modelo": configuracao_llm.modelo,
            "tempo_limite_ms": configuracao_llm.tempo_limite_ms,
            "limite_caracteres_entrada": configuracao_llm.limite_caracteres_entrada,
            "parametros_geracao": asdict(configuracao_llm.parametros),
            "pensamento": "padrao_do_modelo",
            "tentativas_sdk": 1,
        }
        if configuracao_llm.provedor == "groq":
            parametros_publicos.update(
                incluir_raciocinio=False, esforco_raciocinio=configuracao_llm.esforco_raciocinio,
                pensamento="esforco_configurado_sem_raciocinio_no_texto",
            )
        if opcoes.arquitetura == ArquiteturaRag.A2_HYDE.value:
            parametros_publicos["composicao_consulta_hyde"] = opcoes.composicao_consulta
            parametros_publicos["versao_prompt_hyde"] = opcoes.versao_prompt_hyde
        if opcoes.somente_validar:
            print(json.dumps({
                "status": "configuracao_validada_localmente",
                "arquitetura": opcoes.arquitetura,
                "configuracao_experimental": configuracao_experimental,
                "composicao_consulta": opcoes.composicao_consulta,
                "armazenamento_vetorial": opcoes.armazenamento,
                "solicitacao": asdict(solicitacao),
                "llm": parametros_publicos,
                "provedor_llm": configuracao_llm.provedor,
                configuracao_llm.provedor: parametros_publicos,
                "chave_configurada": True,
                "chamadas_api_reais": 0,
                "conexao_banco_executada": False,
                "bge_carregado": False,
                "autenticacao_provedor_validada": False,
            }, ensure_ascii=False, indent=2))
            return

        for nome, caminho in (
            ("corpus", configuracao["arquivo_chunks"]),
            ("metadados_indice", configuracao["diretorio_indice"] / "metadados.json"),
        ):
            caminhos[nome] = caminho
            hashes[nome] = calcular_hash(caminho)
        if opcoes.armazenamento == "pgvector":
            indice = carregar_pgvector_configurado(configuracao)
        else:
            caminhos["matriz"] = configuracao["diretorio_indice"] / "embeddings.npy"
            hashes["matriz"] = calcular_hash(caminhos["matriz"])
            indice = carregar_indice(configuracao["diretorio_indice"], configuracao["arquivo_chunks"])
        modelo = EmbeddingsBge(
            revisao=configuracao["revisao_modelo"],
            diretorio_modelos=configuracao["diretorio_modelos"],
            dispositivo=configuracao["dispositivo"],
            tamanho_lote=configuracao["tamanho_lote"],
            somente_local=True,
        )
        cliente = criar_cliente_llm(configuracao_llm)
        registro = executar_arquitetura(
            solicitacao, modelo, indice, cliente,
            ArquiteturaRag(opcoes.arquitetura), configuracao["top_k"], configuracao_llm.parametros,
            composicao_consulta=opcoes.composicao_consulta,
            versao_prompt_hyde=opcoes.versao_prompt_hyde,
        )
        versoes = {}
        for nome in ("groq" if configuracao_llm.provedor == "groq" else "google-genai", "python-dotenv"):
            try:
                versoes[nome] = version(nome)
            except PackageNotFoundError:
                versoes[nome] = None
        registro.update(
            run_id=str(uuid4()), executado_em_utc=datetime.now(timezone.utc).isoformat(),
            armazenamento_vetorial=opcoes.armazenamento,
            chamadas_api_reais=cliente.chamadas_api,
            provedor_llm=configuracao_llm.provedor, configuracao_llm=parametros_publicos,
            hashes_entrada_sha256=hashes,
            versoes_bibliotecas=versoes,
        )
        registro[f"configuracao_{configuracao_llm.provedor}"] = parametros_publicos
        if any(calcular_hash(caminho) != hashes[nome] for nome, caminho in caminhos.items()):
            registro["status"] = "erro"
            registro["errors"].append("Um insumo mudou durante a execucao; nao use esse resultado no experimento.")
    except (OSError, ValueError, RuntimeError, ImportError) as erro:
        argumentos.error(str(erro))
    finally:
        if cliente is not None:
            try:
                cliente.encerrar()
            except Exception:
                if registro is not None:
                    registro["status"] = "erro"
                    registro["errors"].append("Nao foi possivel encerrar o cliente da LLM.")
        if isinstance(indice, IndicePgvector):
            try:
                indice.conexao.close()
            except Exception:
                if registro is not None:
                    registro["status"] = "erro"
                    registro["errors"].append("Nao foi possivel encerrar a conexao PostgreSQL.")
    try:
        if opcoes.saida:
            registro["arquivo_saida"] = str(opcoes.saida)
            texto = salvar_registro(registro, opcoes.saida)
        else:
            texto = json.dumps(registro, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    except (OSError, ValueError) as erro:
        argumentos.error(str(erro))
    print(texto, end="")
    if registro["status"] == "erro":
        raise SystemExit(1)


if __name__ == "__main__":
    principal()
