"""Avaliação controlada A1/A2: consulta ou hipótese HyDE, BGE e pgvector top-5."""

import argparse
import json
import re
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from uuid import uuid4

from iguia_ai.configuracao.llm import carregar_configuracao_llm
from iguia_ai.configuracao.reranking import CONFIGURACAO_RERANKING_PADRAO, carregar_configuracao_reranking
from iguia_ai.embeddings.bge import EmbeddingsBge
from iguia_ai.experimentos.dataset import carregar_casos, carregar_referencias, validar_dataset
from iguia_ai.experimentos.estado_experimento import (
    carregar_registros, construir_proveniencia, importar_a1_legada, validar_reutilizacao,
    validar_hipotese_entre_corpus,
    validar_reutilizacao_hipotese,
)
from iguia_ai.experimentos.fluxo_recuperacao import (
    criar_registro, executar_caso, registrar_erro, reutilizar_sucesso,
)
from iguia_ai.experimentos.metricas_ranking import avaliar_ranking
from iguia_ai.experimentos.preparar_indice import CONFIGURACAO_PADRAO, carregar_configuracao
from iguia_ai.experimentos.retentativas import PoliticaRetentativas
from iguia_ai.geracao.cliente import ParametrosGeracao
from iguia_ai.geracao.consulta_hyde import (
    COMPOSICOES_CONSULTA_HYDE, construir_consulta_hyde,
    identificar_configuracao_experimental, selecionar_composicao_consulta,
)
from iguia_ai.geracao.provedores import criar_cliente_llm
from iguia_ai.geracao.prompts import construir_prompt_hyde
from iguia_ai.recuperacao.armazenamento import carregar_pgvector_configurado
from iguia_ai.recuperacao.indice import calcular_hash, carregar_chunks
from iguia_ai.reranking.bge import RerankerBge


def _configuracao_publica(configuracao, composicao_consulta_hyde="completa", versao_prompt_hyde="1"):
    dados = {
        "provedor": configuracao.provedor,
        "composicao_consulta_hyde": composicao_consulta_hyde,
        "versao_prompt_hyde": versao_prompt_hyde,
        "modelo": configuracao.modelo,
        "tempo_limite_ms": configuracao.tempo_limite_ms,
        "limite_caracteres_entrada": configuracao.limite_caracteres_entrada,
        "parametros_geracao": asdict(configuracao.parametros),
        "pensamento": "padrao_do_modelo",
        "tentativas_sdk": 1,
        "variabilidade": "Temperatura zero nao garante determinismo entre execucoes do provedor.",
    }
    if configuracao.provedor == "groq":
        dados["incluir_raciocinio"] = False
        dados["esforco_raciocinio"] = configuracao.esforco_raciocinio
        dados["pensamento"] = "esforco_configurado_sem_raciocinio_no_texto"
    return dados


def resumir_execucao(registros):
    sucessos = [item for item in registros if item["status"] == "sucesso"]
    def media(campo):
        valores = [item["metricas"][campo] for item in sucessos if item["metricas"][campo] is not None]
        return mean(valores) if valores else None
    tempos = [
        item["latencias"]["total_ms"] for item in sucessos
        if item["latencias"]["total_ms"] is not None
        and not item.get("registro_reutilizado") and not item.get("hipotese_reutilizada")
    ]
    return {
        "quantidade_casos": len(registros), "sucessos": len(sucessos),
        "erros": len(registros) - len(sucessos),
        "precision_5_media": media("precision_5"), "recall_5_media": media("recall_5"),
        "mrr_5_media": media("mrr_5"),
        "latencia_total_media_ms_sem_reuso": mean(tempos) if tempos else None,
        "latencias_sem_reuso_disponiveis": len(tempos),
        "llm_calls_nesta_rodada": sum(item["llm_calls"] for item in registros),
        "registros_reutilizados": sum(item.get("registro_reutilizado", False) for item in registros),
        "hipoteses_reutilizadas": sum(item.get("hipotese_reutilizada", False) for item in registros),
        "repeticoes_automaticas": sum((item.get("retentativas") or {}).get("quantidade_repeticoes", 0) for item in registros),
        "espera_retentativas_total_ms": sum((item.get("retentativas") or {}).get("espera_total_ms", 0) for item in registros),
    }


def _validar_fontes_reuso(casos, referencias, anteriores, proveniencia, arquitetura, *, somente_hipoteses=False):
    casos_por_id = {caso.identificador: caso for caso in casos}
    referencias_por_id = {item.identificador: item for item in referencias}
    extras = anteriores.keys() - casos_por_id.keys()
    if extras:
        raise ValueError(f"Arquivo de reutilizacao contem casos fora da amostra: {sorted(extras)}.")
    for identificador, registro in anteriores.items():
        if somente_hipoteses:
            validar_reutilizacao_hipotese(
                registro, casos_por_id[identificador], referencias_por_id[identificador], proveniencia,
            )
        else:
            validar_reutilizacao(
                registro, casos_por_id[identificador], referencias_por_id[identificador],
                proveniencia, arquitetura,
                exigir_hyde=arquitetura == "A2" and bool(registro.get("hipotese_hyde")),
            )


def _rotulo_rodada(caminho):
    if caminho is not None:
        for parte in reversed(Path(caminho).parts):
            if correspondencia := re.fullmatch(r"rodada_(\d+)", parte):
                return f"rodada_{int(correspondencia[1]):02d}"
    return None


def _validar_rotulo_rodada(origem, destino, rotulo_explicito):
    """Nao permite apresentar uma retomada ou hipotese como outra repeticao."""
    rotulo_origem = _rotulo_rodada(origem)
    rotulo_destino = _rotulo_rodada(destino)
    if rotulo_explicito is not None and re.fullmatch(r"rodada_\d+", rotulo_explicito) is None:
        raise ValueError("--rodada-experimento deve usar o formato rodada_01.")
    rotulo = _rotulo_rodada(rotulo_explicito) or rotulo_destino
    if rotulo is None or rotulo_origem is None or rotulo != rotulo_origem:
        raise ValueError("Origem e destino devem pertencer a mesma rodada_NN; informe --rodada-experimento no preflight.")
    if rotulo_destino is not None and rotulo_destino != rotulo:
        raise ValueError("A pasta de saida diverge da rodada declarada.")
    return rotulo


def _validar_rodada_hipoteses(hipoteses, casos, origem, destino, rotulo_explicito):
    """Pareia a repeticao declarada; nao confunde UUID de geracao com nova busca."""
    rotulo = _validar_rotulo_rodada(origem, destino, rotulo_explicito)
    if set(hipoteses) != {caso.identificador for caso in casos}:
        raise ValueError("O reuso controlado com reranking exige hipoteses para exatamente os mesmos casos.")
    ids_rodada = {registro.get("rodada_id") for registro in hipoteses.values()}
    if len(ids_rodada) != 1 or any(not isinstance(valor, str) or not valor.strip() for valor in ids_rodada):
        raise ValueError("O arquivo de hipoteses mistura rodadas de geracao.")
    if any(not isinstance(registro.get("hipotese_hyde"), str) or not registro["hipotese_hyde"].strip()
           for registro in hipoteses.values()):
        raise ValueError("Todas as entradas devem possuir uma hipotese valida para evitar novas geracoes involuntarias.")
    return rotulo


def _verificar_insumos(caminhos, proveniencia):
    esperados = proveniencia["hashes_entrada_sha256"]
    if any(calcular_hash(caminho) != esperados[nome] for nome, caminho in caminhos.items()):
        raise ValueError("Um insumo mudou durante a execucao. Resultado invalidado; preserve o arquivo para auditoria.")
    if proveniencia.get("curadoria"):
        from iguia_ai.experimentos.curadoria_corpus import validar_versao_curada

        # Inclui a matriz de origem e os dois gabaritos registrados, mesmo se
        # a rodada atual utilizar somente um deles.
        validar_versao_curada(proveniencia["configuracao_recuperacao"])


def _gravar(arquivo, registro):
    arquivo.write(json.dumps(registro, ensure_ascii=False, allow_nan=False) + "\n")
    arquivo.flush()  # Checkpoint por caso; um novo arquivo retoma as falhas sem sobrescrever este.


def _atualizar_inspecao(arquivo_inspecao, registros, origem):
    if arquivo_inspecao is None:
        return
    from iguia_ai.experimentos.inspecionar_recuperacao import gerar_html, preparar_inspecao

    texto = gerar_html(preparar_inspecao(registros, str(origem)), [{"arquivo": str(origem)}])
    # Atualiza apenas o arquivo reservado por esta rodada, apos o checkpoint JSONL.
    arquivo_inspecao.seek(0)
    arquivo_inspecao.write(texto)
    arquivo_inspecao.truncate()
    arquivo_inspecao.flush()


def principal():
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--arquitetura", choices=("A1", "A2"), required=True)
    argumentos.add_argument("--casos", type=Path, required=True)
    argumentos.add_argument("--referencias", type=Path, required=True)
    argumentos.add_argument("--configuracao", type=Path, default=CONFIGURACAO_PADRAO)
    argumentos.add_argument("--provedor", choices=("groq", "gemini"), help="Prevalece sobre PROVEDOR_LLM; Gemini permanece bloqueado enquanto desabilitado.")
    argumentos.add_argument("--modelo", help="Modelo do provedor selecionado; prevalece sobre seu MODEL no ambiente.")
    argumentos.add_argument("--temperatura", type=float, default=0.0, help="Default experimental: zero, sem alterar o .env.")
    argumentos.add_argument(
        "--composicao-consulta", choices=COMPOSICOES_CONSULTA_HYDE,
        help="Consulta completa (padrao) ou normativa, tanto na A1 quanto na A2.",
    )
    argumentos.add_argument(
        "--composicao-hyde", choices=COMPOSICOES_CONSULTA_HYDE,
        help="Alias historico de --composicao-consulta; permanece compativel.",
    )
    argumentos.add_argument(
        "--versao-prompt-hyde", choices=("1", "2"), default="1",
        help="1 preserva instrucoes anteriores; 2 seleciona A2.3 com consulta normativa.",
    )
    argumentos.add_argument(
        "--max-tentativas-a2", type=int, default=0,
        help="Tentativas por etapa transitoria da A2; 0 insiste ate sucesso, 1 desativa novas tentativas.",
    )
    argumentos.add_argument("--reranking", action="store_true", help="Recupera candidatos e seleciona top-5 com o reranker local.")
    argumentos.add_argument("--configuracao-reranking", type=Path, default=CONFIGURACAO_RERANKING_PADRAO)
    argumentos.add_argument("--candidatos-reranking", type=int, help="Sobrescreve a quantidade de candidatos; padrao 20, resultado final sempre 5.")
    argumentos.add_argument("--rodada-experimento", help="Rotulo rodada_NN para validar a origem das hipoteses no reuso controlado.")
    modo = argumentos.add_mutually_exclusive_group(required=True)
    modo.add_argument("--somente-validar", action="store_true", help="Sem pesos BGE, conexao PostgreSQL ou API.")
    modo.add_argument("--saida", type=Path, help="Novo JSONL; gravado e descarregado por caso, sem sobrescrever.")
    argumentos.add_argument(
        "--inspecao", action="store_true",
        help="Gera HTML ao lado do JSONL (nome.inspecao.html), atualizado a cada caso; sem chamadas extras.",
    )
    reuso = argumentos.add_mutually_exclusive_group()
    reuso.add_argument("--retomar", type=Path, help="Preserva sucessos e reprocessa erros/ausentes de uma rodada anterior.")
    reuso.add_argument("--reaproveitar-a1", type=Path, help="Importa resultados A1 legados compativeis, sem BGE/banco/API.")
    argumentos.add_argument("--reutilizar-hipoteses", type=Path, help="JSONL A2 com hipoteses e proveniencia compativeis.")
    argumentos.add_argument(
        "--reutilizar-hipoteses-entre-corpus", type=Path,
        help="Reutiliza so as hipoteses de A2 no indice curado, com entradas/prompt/configuracao identicos.",
    )
    opcoes = argumentos.parse_args()
    caminho_inspecao = opcoes.saida.with_suffix(".inspecao.html") if opcoes.inspecao and opcoes.saida else None
    caminho_tentativas = opcoes.saida.with_suffix(".tentativas.jsonl") if opcoes.arquitetura == "A2" and opcoes.saida else None
    indice = cliente = reranker = None
    registros = []
    try:
        if (opcoes.composicao_hyde is not None and opcoes.composicao_consulta is not None
            and opcoes.composicao_hyde != opcoes.composicao_consulta):
            raise ValueError("As opcoes de composicao da consulta sao contraditorias.")
        composicao = selecionar_composicao_consulta(opcoes.composicao_hyde or "completa", opcoes.composicao_consulta)
        identidade = identificar_configuracao_experimental(
            opcoes.arquitetura, composicao, opcoes.versao_prompt_hyde, reranking_habilitado=opcoes.reranking,
        )
        configuracao_reranking = (
            carregar_configuracao_reranking(opcoes.configuracao_reranking, quantidade_candidatos=opcoes.candidatos_reranking)
            if opcoes.reranking else None
        )
        if not opcoes.reranking and opcoes.candidatos_reranking is not None:
            raise ValueError("--candidatos-reranking exige --reranking.")
        if opcoes.reranking and opcoes.reaproveitar_a1:
            raise ValueError("Reranking exige nova busca e avaliacao dos candidatos; nao importe rankings A1 legados.")
        if opcoes.versao_prompt_hyde == "2" and not opcoes.reranking and (opcoes.reutilizar_hipoteses or opcoes.reutilizar_hipoteses_entre_corpus):
            raise ValueError("A2.3 exige hipoteses novas em cada rodada; nao utilize cache de outras rodadas.")
        if opcoes.arquitetura != "A2" and opcoes.max_tentativas_a2 != 0:
            raise ValueError("--max-tentativas-a2 e exclusivo da A2.")
        politica_retentativas = (
            PoliticaRetentativas(limite_tentativas=opcoes.max_tentativas_a2)
            if opcoes.arquitetura == "A2" else None
        )
        if caminho_tentativas and caminho_tentativas.exists():
            raise ValueError("O historico de tentativas ja existe. Escolha outra --saida para preservar a rodada.")
        if opcoes.inspecao and opcoes.somente_validar:
            raise ValueError("--inspecao exige --saida; --somente-validar nao executa os casos.")
        if caminho_inspecao and caminho_inspecao.exists():
            raise ValueError("O HTML de inspecao ja existe. Escolha outra --saida para preservar a rodada anterior.")
        if opcoes.saida and opcoes.saida.exists():
            raise ValueError("A saida ja existe. Escolha outro nome para preservar a rodada anterior.")
        if opcoes.arquitetura != "A2" and (opcoes.reutilizar_hipoteses or opcoes.reutilizar_hipoteses_entre_corpus):
            raise ValueError("Somente A2 utiliza hipoteses HyDE.")
        if opcoes.reutilizar_hipoteses and opcoes.reutilizar_hipoteses_entre_corpus:
            raise ValueError("Escolha apenas uma origem de hipoteses.")
        if opcoes.reaproveitar_a1 and (opcoes.arquitetura != "A1" or opcoes.reutilizar_hipoteses):
            raise ValueError("O reaproveitamento legado e exclusivo da A1.")
        configuracao = carregar_configuracao(opcoes.configuracao)
        if configuracao["top_k"] != 5:
            raise ValueError("O protocolo comparativo exige top_k = 5 nas duas estrategias.")
        caminhos = {
            "casos": opcoes.casos, "referencias": opcoes.referencias,
            "configuracao": opcoes.configuracao, "corpus": configuracao["arquivo_chunks"],
            "metadados_indice": configuracao["diretorio_indice"] / "metadados.json",
        }
        if opcoes.reranking:
            caminhos["configuracao_reranking"] = opcoes.configuracao_reranking
            fonte_hipoteses = opcoes.reutilizar_hipoteses or opcoes.reutilizar_hipoteses_entre_corpus
            if fonte_hipoteses:
                caminhos["hipoteses_reutilizadas"] = fonte_hipoteses
        if "curadoria" in configuracao:
            curadoria = configuracao["curadoria"]
            caminhos.update({
                "corpus_origem": Path(curadoria["arquivo_corpus_origem"]),
                "manifesto_curadoria": Path(curadoria["arquivo_manifesto"]),
                "registro_versao": Path(curadoria["arquivo_registro_versao"]),
            })
        hashes_antes = {nome: calcular_hash(caminho) for nome, caminho in caminhos.items()}
        casos, referencias = carregar_casos(opcoes.casos), carregar_referencias(opcoes.referencias)
        chunks = carregar_chunks(configuracao["arquivo_chunks"])
        hash_gabarito = configuracao.get("curadoria", {}).get("hash_corpus_origem_sha256", hashes_antes["corpus"])
        validar_dataset(casos, referencias, tuple(chunk.id_chunk for chunk in chunks), hash_gabarito)
        for referencia in referencias:
            avaliar_ranking([], referencia.ids_contexto)  # Detecta prioridade ambigua antes de qualquer chamada.
        configuracao_llm = None
        if opcoes.arquitetura == "A2":
            configuracao_llm = carregar_configuracao_llm(provedor=opcoes.provedor, modelo=opcoes.modelo)
            configuracao_llm = replace(
                configuracao_llm, parametros=ParametrosGeracao(
                    temperatura=opcoes.temperatura,
                    limite_tokens_saida=configuracao_llm.parametros.limite_tokens_saida,
                ),
            )
            for caso in casos:
                prompt = construir_prompt_hyde(
                    construir_consulta_hyde(caso.solicitacao, composicao),
                    versao_prompt_hyde=opcoes.versao_prompt_hyde,
                )
                if len(prompt.instrucoes) + len(prompt.entrada) > configuracao_llm.limite_caracteres_entrada:
                    raise ValueError(f"Prompt HyDE do caso {caso.identificador} excede o limite local de caracteres.")
        proveniencia = construir_proveniencia(
            configuracao, caminhos,
            _configuracao_publica(configuracao_llm, composicao, opcoes.versao_prompt_hyde) if configuracao_llm else None,
            composicao_consulta=composicao,
            configuracao_reranking=configuracao_reranking.publica() if configuracao_reranking else None,
        )
        proveniencia["configuracao_experimental"] = identidade
        if politica_retentativas is not None:
            proveniencia["politica_retentativas_a2"] = asdict(politica_retentativas)
        if proveniencia["hashes_entrada_sha256"] != hashes_antes:
            raise ValueError("Um insumo mudou durante a preparacao. Execute novamente.")
        metadados = json.loads(caminhos["metadados_indice"].read_text(encoding="utf-8"))
        if (metadados["hash_corpus_sha256"] != hashes_antes["corpus"]
            or metadados["modelo_embeddings"] != configuracao["modelo_embeddings"]
            or metadados["revisao_modelo"] != configuracao["revisao_modelo"]
            or metadados["ids_chunks"] != [chunk.id_chunk for chunk in chunks]):
            raise ValueError("O indice configurado difere do corpus ou modelo congelados.")
        anteriores = carregar_registros(opcoes.retomar) if opcoes.retomar else {}
        hipoteses = carregar_registros(opcoes.reutilizar_hipoteses) if opcoes.reutilizar_hipoteses else {}
        _validar_fontes_reuso(casos, referencias, anteriores, proveniencia, opcoes.arquitetura)
        _validar_fontes_reuso(casos, referencias, hipoteses, proveniencia, "A2", somente_hipoteses=opcoes.reranking)
        if opcoes.reutilizar_hipoteses_entre_corpus:
            hipoteses = carregar_registros(opcoes.reutilizar_hipoteses_entre_corpus)
            casos_por_id = {caso.identificador: caso for caso in casos}
            referencias_por_id = {item.identificador: item for item in referencias}
            if hipoteses.keys() != casos_por_id.keys():
                raise ValueError("A reutilizacao entre corpora exige hipoteses para exatamente os mesmos casos.")
            for identificador, hipotese in hipoteses.items():
                validar_hipotese_entre_corpus(
                    hipotese, casos_por_id[identificador], referencias_por_id[identificador], proveniencia,
                )
        if opcoes.reranking and opcoes.retomar:
            proveniencia["rotulo_rodada"] = _validar_rotulo_rodada(
                opcoes.retomar, opcoes.saida, opcoes.rodada_experimento,
            )
        elif opcoes.reranking and (opcoes.reutilizar_hipoteses or opcoes.reutilizar_hipoteses_entre_corpus):
            proveniencia["rotulo_rodada"] = _validar_rodada_hipoteses(
                hipoteses, casos, opcoes.reutilizar_hipoteses or opcoes.reutilizar_hipoteses_entre_corpus,
                opcoes.saida, opcoes.rodada_experimento,
            )
        elif opcoes.rodada_experimento or _rotulo_rodada(opcoes.saida):
            proveniencia["rotulo_rodada"] = opcoes.rodada_experimento or _rotulo_rodada(opcoes.saida)
        legados = None
        if opcoes.reaproveitar_a1:
            legados = importar_a1_legada(
                casos, referencias, carregar_registros(opcoes.reaproveitar_a1), proveniencia,
            )
        _verificar_insumos(caminhos, proveniencia)
        if opcoes.somente_validar:
            print(json.dumps({
                "status": "experimento_validado_localmente", "arquitetura": opcoes.arquitetura,
                "configuracao_experimental": identidade, "composicao_consulta": composicao,
                "versao_prompt_hyde": opcoes.versao_prompt_hyde if opcoes.arquitetura == "A2" else None,
                "quantidade_casos": len(casos),
                "transcricoes_pendentes": sum(caso.origem.necessita_conferencia_transcricao is True for caso in casos),
                "proveniencia": proveniencia,
                "llm_calls": 0, "bge_carregado": False, "conexao_banco_executada": False,
                "reranker_carregado": False,
                "autenticacao_provedor_validada": False,
            }, ensure_ascii=False, indent=2))
            return
        opcoes.saida.parent.mkdir(parents=True, exist_ok=True)
        rodada_id = str(uuid4())
        referencias_por_id = {item.identificador: item for item in referencias}
        pendentes = [caso for caso in casos if anteriores.get(caso.identificador, {}).get("status") != "sucesso"]

        def obter_indice_atual():
            nonlocal indice
            conexao = getattr(indice, "conexao", None)
            if conexao is not None and getattr(conexao, "closed", False):
                indice = carregar_pgvector_configurado(configuracao)
                if indice.identificador != proveniencia["identificador_indice_pgvector"]:
                    raise ValueError("O indice restabelecido difere da versao da rodada.")
            return indice

        # Reserva a saida antes de abrir recursos ou consumir tokens; nunca sobrescreve.
        with ExitStack() as recursos_saida:
            arquivo = recursos_saida.enter_context(opcoes.saida.open("x", encoding="utf-8"))
            arquivo_inspecao = (
                recursos_saida.enter_context(caminho_inspecao.open("x", encoding="utf-8"))
                if caminho_inspecao else None
            )
            arquivo_tentativas = (
                recursos_saida.enter_context(caminho_tentativas.open("x", encoding="utf-8"))
                if caminho_tentativas else None
            )
            _atualizar_inspecao(arquivo_inspecao, registros, opcoes.saida)
            if legados is not None:
                for registro in legados:
                    _gravar(arquivo, registro)
                    registros.append(registro)
                    _atualizar_inspecao(arquivo_inspecao, registros, opcoes.saida)
            else:
                erro_preparacao = None
                etapa_preparacao = "preparacao_indice"
                modelo = None
                if pendentes:
                    try:
                        indice = carregar_pgvector_configurado(configuracao)
                        etapa_preparacao = "preparacao_embeddings"
                        modelo = EmbeddingsBge(
                            revisao=configuracao["revisao_modelo"],
                            diretorio_modelos=configuracao["diretorio_modelos"],
                            dispositivo=configuracao["dispositivo"],
                            tamanho_lote=configuracao["tamanho_lote"], somente_local=True,
                        )
                        if opcoes.arquitetura == "A1":
                            modelo.validar_textos([
                                construir_consulta_hyde(caso.solicitacao, composicao) for caso in pendentes
                            ])
                        modelo.carregar_modelo()
                        if configuracao_reranking is not None:
                            etapa_preparacao = "preparacao_reranker"
                            reranker = RerankerBge(
                                configuracao_reranking, diretorio_modelos=configuracao["diretorio_modelos"],
                                somente_local=True,
                            )
                            reranker.carregar_modelo()
                        precisa_cliente = configuracao_llm is not None and any(
                            not hipoteses.get(caso.identificador, {}).get("hipotese_hyde")
                            and not anteriores.get(caso.identificador, {}).get("hipotese_hyde")
                            for caso in pendentes
                        )
                        if precisa_cliente:
                            etapa_preparacao = "preparacao_llm"
                            cliente = criar_cliente_llm(configuracao_llm)
                    except (OSError, ValueError, RuntimeError, ImportError) as erro:
                        erro_preparacao = erro
                for caso in casos:
                    _verificar_insumos(caminhos, proveniencia)
                    anterior = anteriores.get(caso.identificador)
                    if anterior and anterior["status"] == "sucesso":
                        registro = reutilizar_sucesso(anterior, rodada_id)
                    elif erro_preparacao is not None:
                        registro = criar_registro(caso, referencias_por_id[caso.identificador], opcoes.arquitetura, proveniencia, rodada_id)
                        registrar_erro(registro, etapa_preparacao, erro_preparacao)
                    else:
                        hipotese = hipoteses.get(caso.identificador)
                        if hipotese is not None and not hipotese.get("hipotese_hyde"):
                            hipotese = None
                        if hipotese is None and anterior and anterior.get("hipotese_hyde"):
                            hipotese = anterior
                        registro = executar_caso(
                            caso, referencias_por_id[caso.identificador], modelo, indice,
                            opcoes.arquitetura, proveniencia, cliente=cliente,
                            parametros=configuracao_llm.parametros if configuracao_llm else ParametrosGeracao(),
                            hipotese_anterior=hipotese, rodada_id=rodada_id,
                            politica_retentativas=politica_retentativas,
                            registrar_tentativa=(lambda evento: _gravar(arquivo_tentativas, evento)) if arquivo_tentativas else None,
                            verificar_insumos=lambda: _verificar_insumos(caminhos, proveniencia),
                            obter_indice=obter_indice_atual if opcoes.arquitetura == "A2" else None,
                            reranker=reranker,
                        )
                        if opcoes.reranking and hipotese is not None:
                            registro.update(
                                reutilizacao_hipotese_reranking=True,
                                arquivo_hipoteses_origem=str(opcoes.reutilizar_hipoteses or opcoes.retomar or opcoes.reutilizar_hipoteses_entre_corpus),
                                rodada_hyde_origem={
                                    "rotulo": proveniencia.get("rotulo_rodada"),
                                    "rodada_id": hipotese.get("rodada_id"), "run_id": hipotese.get("run_id"),
                                },
                            )
                        if opcoes.reutilizar_hipoteses_entre_corpus:
                            registro["reutilizacao_hipotese_entre_corpus"] = True
                            registro["arquivo_hipoteses_origem"] = str(opcoes.reutilizar_hipoteses_entre_corpus)
                    try:
                        _verificar_insumos(caminhos, proveniencia)
                    except (OSError, ValueError) as erro:
                        registrar_erro(registro, "integridade_insumos", erro)
                        _gravar(arquivo, registro)
                        registros.append(registro)
                        _atualizar_inspecao(arquivo_inspecao, registros, opcoes.saida)
                        break
                    _gravar(arquivo, registro)
                    registros.append(registro)
                    _atualizar_inspecao(arquivo_inspecao, registros, opcoes.saida)
                    print(f"{len(registros)}/{len(casos)} {caso.identificador}: {registro['status']}", flush=True)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as erro:
        argumentos.error(str(erro))
    finally:
        for recurso, metodo in ((cliente, "encerrar"), (getattr(indice, "conexao", None), "close")):
            if recurso is not None:
                try:
                    getattr(recurso, metodo)()
                except (OSError, RuntimeError):
                    # O checkpoint nao e perdido; a falha de encerramento fica visivel no console.
                    print("Aviso: falha ao encerrar recurso da execucao.", flush=True)
    resumo = {**resumir_execucao(registros), "arquivo_resultados": str(opcoes.saida),
              "configuracao_experimental": identidade}
    if caminho_inspecao:
        resumo["arquivo_inspecao"] = str(caminho_inspecao)
    if caminho_tentativas:
        resumo["arquivo_tentativas"] = str(caminho_tentativas)
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    if any(item["status"] == "erro" for item in registros):
        raise SystemExit(1)


if __name__ == "__main__":
    principal()
