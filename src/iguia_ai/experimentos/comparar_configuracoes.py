"""Consolida configuracoes e rodadas de recuperacao exclusivamente em disco."""

import argparse
import csv
import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from iguia_ai.experimentos.comparar_recuperacao import (
    CAMPOS_TOKENS, FASES_LATENCIA, _agregar, _carregar_registros,
    _comparacao_pareada, _controle_recuperacao, _formatar, _mapear,
)
from iguia_ai.experimentos.estado_experimento import (
    configuracoes_hyde_compativeis, obter_composicao_consulta,
    obter_configuracao_experimental, obter_provedor_hyde, obter_versao_prompt_hyde,
    obter_configuracao_reranking,
)
from iguia_ai.experimentos.metricas_ranking import METRICAS_RANKING


CONFIGURACOES = ("A1", "A1.2", "A2.1", "A2.2", "A2.3")
TODAS_CONFIGURACOES = CONFIGURACOES + tuple(nome + "-R" for nome in CONFIGURACOES)
CONTRASTES = (("A1", "A1.2"), ("A2.1", "A2.2"), ("A1.2", "A2.2"),
              ("A2.2", "A2.3"), ("A1.2", "A2.3")) + tuple((nome, nome + "-R") for nome in CONFIGURACOES)


def _rotulo_rodada(fonte):
    for parte in reversed(Path(fonte).parts):
        if correspondencia := re.fullmatch(r"rodada_(\d+)", parte):
            return f"rodada_{int(correspondencia[1]):02d}"
    return None


def _base_llm(configuracao):
    """Compara os controles de geracao, permitindo somente as variaveis do estudo."""
    if configuracao is None:
        return None
    dados = dict(configuracao)
    dados["provedor"] = obter_provedor_hyde(configuracao)
    for campo in ("composicao_consulta_hyde", "versao_prompt_hyde"):
        dados.pop(campo, None)
    return dados


def _prompts_documentados(registro):
    fontes = [registro.get("chamadas_llm") or []]
    fontes.extend((registro.get(campo) or {}).get("chamadas_llm") or []
                  for campo in ("hyde_origem", "uso_origem"))
    for chamadas in fontes:
        for chamada in chamadas:
            if chamada.get("finalidade") == "hipotese_hyde" and isinstance(chamada.get("prompt"), dict):
                prompt = chamada["prompt"]
                yield (prompt.get("instrucoes"), prompt.get("versao"), prompt.get("finalidade"))


def _preparar_rodadas(registros_por_arquivo):
    if not isinstance(registros_por_arquivo, dict) or not registros_por_arquivo:
        raise ValueError("Informe pelo menos um arquivo de resultados para consolidar.")
    rodadas = {nome: [] for nome in TODAS_CONFIGURACOES}
    ids_execucao, ids_rodada = set(), set()
    controle = entradas = base_llm = None
    prompts_por_versao = {}
    configuracoes_hyde = {}
    reranking_controlado = None
    for fonte, registros in registros_por_arquivo.items():
        if not isinstance(fonte, str) or not fonte.strip() or not isinstance(registros, list) or not registros:
            raise ValueError("Cada fonte deve possuir um nome textual e uma lista nao vazia de registros.")
        arquitetura = registros[0].get("arquitetura") if isinstance(registros[0], dict) else None
        if arquitetura not in ("A1", "A2"):
            raise ValueError("A consolidacao requer resultados experimentais de recuperacao A1 ou A2.")
        mapa = _mapear(registros, arquitetura)
        identidades = {obter_configuracao_experimental(registro) for registro in mapa.values()}
        execucoes = {registro["rodada_id"] for registro in mapa.values()}
        if len(identidades) != 1 or len(execucoes) != 1:
            raise ValueError("Um arquivo nao pode misturar configuracoes experimentais ou rodadas.")
        identidade, rodada_id = next(iter(identidades)), next(iter(execucoes))
        if (identidade, rodada_id) in ids_rodada:
            raise ValueError("A mesma rodada foi fornecida novamente para uma configuracao.")
        ids_rodada.add((identidade, rodada_id))
        dados_entrada = {identificador: {campo: registro[campo] for campo in (
            "solicitacao", "origem", "reference_context_ids", "consulta_recuperacao",
        )} for identificador, registro in mapa.items()}
        if entradas is not None and dados_entrada != entradas:
            raise ValueError("Os arquivos devem preservar os mesmos casos, entradas, origens e gabarito.")
        entradas = dados_entrada
        for registro in mapa.values():
            if registro["run_id"] in ids_execucao:
                raise ValueError("run_id repetido: uma execucao nao pode representar outra repeticao.")
            ids_execucao.add(registro["run_id"])
            atual = _controle_recuperacao(registro)
            if controle is not None and atual != controle:
                raise ValueError("Corpus, amostra, gabarito, indice ou controles de recuperacao diferem.")
            controle = atual
            cfg_reranking = obter_configuracao_reranking(registro)
            if cfg_reranking is not None:
                if reranking_controlado is not None and cfg_reranking != reranking_controlado:
                    raise ValueError("Os modelos, revisoes ou candidatos do reranker diferem entre execucoes.")
                reranking_controlado = cfg_reranking
            configuracao_hyde = registro["proveniencia"].get("configuracao_hyde")
            if arquitetura == "A2":
                if identidade in configuracoes_hyde and not configuracoes_hyde_compativeis(
                    configuracoes_hyde[identidade], configuracao_hyde,
                ):
                    raise ValueError("Uma configuracao experimental possui parametros HyDE diferentes.")
                configuracoes_hyde[identidade] = configuracao_hyde
                atual_llm = _base_llm(configuracao_hyde)
                if base_llm is not None and atual_llm != base_llm:
                    raise ValueError("Os controles de geracao diferem alem da composicao e do prompt.")
                base_llm = atual_llm
                versao = obter_versao_prompt_hyde(configuracao_hyde)
                for prompt in _prompts_documentados(registro):
                    if versao in prompts_por_versao and prompts_por_versao[versao] != prompt:
                        raise ValueError("A mesma versao do prompt registra instrucoes diferentes.")
                    prompts_por_versao[versao] = prompt
        rodadas[identidade].append({"fonte": fonte, "rodada_id": rodada_id,
                                    "rotulo": _rotulo_rodada(fonte), "registros": mapa})
    rodadas = {nome: valores for nome, valores in rodadas.items() if valores}
    for valores in rodadas.values():
        if len(valores) > 1 and any(valor["rotulo"] is None for valor in valores):
            raise ValueError("Use diretorios rodada_01, rodada_02 etc. para parear multiplas rodadas.")
        rotulos = [valor["rotulo"] or "rodada_unica" for valor in valores]
        if len(set(rotulos)) != len(rotulos):
            raise ValueError("Duas fontes da mesma configuracao possuem o mesmo rotulo de rodada.")
        for valor, rotulo in zip(valores, rotulos, strict=True):
            valor["rotulo"] = rotulo
        valores.sort(key=lambda valor: valor["rotulo"])
    return rodadas, controle, base_llm


def _media_disponivel(valores):
    conhecidos = [valor for valor in valores if valor is not None]
    return {"media": mean(conhecidos) if conhecidos else None, "rodadas_avaliaveis": len(conhecidos)}


def _medias_rodadas(agregados):
    return {
        "metricas": {nome: _media_disponivel([rodada["metricas"][nome]["media"] for rodada in agregados])
                     for nome in METRICAS_RANKING},
        "metricas_antes_reranking": {
            nome: _media_disponivel([rodada["metricas_antes_reranking"][nome]["media"] for rodada in agregados])
            for nome in METRICAS_RANKING
        },
        **{campo: {fase: {estatistica: _media_disponivel([
            rodada[campo][fase][estatistica] for rodada in agregados
        ]) for estatistica in ("media", "mediana", "p95")} for fase in FASES_LATENCIA}
           for campo in ("latencias_ms", "latencias_execucoes_novas_ms", "latencias_recuperacoes_novas_ms")},
    }


def _resumir_configuracao(rodadas):
    resumos, todos = [], []
    for rodada in rodadas:
        registros = list(rodada["registros"].values())
        todos.extend(registros)
        nova = not any(registro["registro_reutilizado"] or registro["hipotese_reutilizada"]
                       for registro in registros)
        resumos.append({"rotulo": rodada["rotulo"], "rodada_id": rodada["rodada_id"],
                        "fonte": rodada["fonte"], "execucao_inteiramente_nova": nova,
                        "recuperacao_nova": not any(registro["registro_reutilizado"] for registro in registros),
                        **_agregar(registros)})
    totais = _agregar(todos)
    return {
        "quantidade_rodadas": len(resumos),
        "protocolo_tres_rodadas_completo": (
            len(resumos) == 3 and all(rodada["execucao_inteiramente_nova"] for rodada in resumos)
            and totais["falhas"] == 0
        ),
        "quantidade_rodadas_inteiramente_novas": sum(rodada["execucao_inteiramente_nova"] for rodada in resumos),
        "quantidade_rodadas_recuperacao_nova": sum(rodada["recuperacao_nova"] for rodada in resumos),
        "protocolo_tres_recuperacoes_novas_completo": (
            len(resumos) == 3 and all(rodada["recuperacao_nova"] for rodada in resumos) and totais["falhas"] == 0
        ),
        "quantidade_casos_distintos": len(rodadas[0]["registros"]),
        "quantidade_observacoes": len(todos), "sucessos": totais["sucessos"], "falhas": totais["falhas"],
        "rodadas": resumos, "media_das_rodadas": _medias_rodadas(resumos),
        "consumo_todos_registros": totais["consumo_todos_registros"], "retentativas": totais["retentativas"],
        "quantidade_recuperacoes_com_hipotese_reutilizada": totais["quantidade_recuperacoes_com_hipotese_reutilizada"],
        "configuracao_reranking": obter_configuracao_reranking(next(iter(rodadas[0]["registros"].values()))),
        "carregamento_reranker": totais["carregamento_reranker"],
        "metricas_antes_reranking": totais["metricas_antes_reranking"],
    }


def _renomear_pareamento(dados):
    nomes = {"media_a1": "media_esquerda", "media_a2": "media_direita",
             "diferenca_absoluta_a2_a1": "diferenca_direita_esquerda"}
    if isinstance(dados, dict):
        return {nomes.get(chave, chave): _renomear_pareamento(valor) for chave, valor in dados.items()}
    return dados


def _contrastar(esquerda, direita, rodadas):
    mapas = [{rodada["rotulo"]: rodada for rodada in rodadas[nome]} for nome in (esquerda, direita)]
    comuns = sorted(mapas[0].keys() & mapas[1].keys())
    resultados = []
    for rotulo in comuns:
        primeiro, segundo = (mapa[rotulo]["registros"] for mapa in mapas)
        pares = [(primeiro[identificador], segundo[identificador]) for identificador in sorted(primeiro)
                 if primeiro[identificador]["status"] == segundo[identificador]["status"] == "sucesso"]
        pareamento = _renomear_pareamento(_comparacao_pareada(pares))
        resultados.append({"rotulo": rotulo, "rodada_id_esquerda": mapas[0][rotulo]["rodada_id"],
                           "rodada_id_direita": mapas[1][rotulo]["rodada_id"],
                           "casos_com_falha": [identificador for identificador in sorted(primeiro)
                                               if primeiro[identificador]["status"] != "sucesso"
                                               or segundo[identificador]["status"] != "sucesso"],
                           **pareamento})
    return {
        "esquerda": esquerda, "direita": direita, "rodadas_pareadas": len(comuns),
        "rotulos_sem_par_esquerda": sorted(mapas[0].keys() - mapas[1].keys()),
        "rotulos_sem_par_direita": sorted(mapas[1].keys() - mapas[0].keys()),
        "por_rodada": resultados,
        "media_das_rodadas": {nome: {campo: _media_disponivel([
            rodada["metricas"][nome][campo] for rodada in resultados
        ]) for campo in ("media_esquerda", "media_direita", "diferenca_direita_esquerda")}
            for nome in METRICAS_RANKING},
    }


def comparar_configuracoes(registros_por_arquivo: dict[str, list[dict]]) -> dict:
    """Consolida repeticoes dos mesmos casos, sem trata-las como casos independentes."""
    rodadas, controle, base_llm = _preparar_rodadas(registros_por_arquivo)
    configuracoes = {nome: _resumir_configuracao(valores) for nome, valores in rodadas.items()}
    contrastes = [par for par in CONTRASTES if all(nome in rodadas for nome in par)]
    if len(rodadas) == 2 and not contrastes:
        contrastes = [tuple(rodadas)]
    linhas = []
    for nome, valores in rodadas.items():
        for rodada in valores:
            for identificador, registro in sorted(rodada["registros"].items()):
                hyde = registro["proveniencia"].get("configuracao_hyde")
                retentativas = registro.get("retentativas") or {}
                linhas.append({
                    "configuracao_experimental": nome, "rodada": rodada["rotulo"],
                    "rodada_id": rodada["rodada_id"], "fonte": rodada["fonte"],
                    "case_id": identificador, "run_id": registro["run_id"], "status": registro["status"],
                    "composicao_consulta": obter_composicao_consulta(registro),
                    "versao_prompt_hyde": obter_versao_prompt_hyde(hyde),
                    "configuracao_reranking": obter_configuracao_reranking(registro),
                    "reference_context_ids": registro["reference_context_ids"],
                    "retrieved_context_ids": registro["retrieved_context_ids"],
                    **{metrica: registro["metricas"][metrica] if registro["metricas"] else None
                       for metrica in METRICAS_RANKING},
                    **{metrica + "_antes_reranking": (registro.get("metricas_antes_reranking") or {}).get(metrica)
                       for metrica in METRICAS_RANKING},
                    **{fase: registro["latencias"].get(fase) for fase in FASES_LATENCIA}, "llm_calls": registro["llm_calls"],
                    **{campo: registro[campo] for campo in CAMPOS_TOKENS},
                    "registro_reutilizado": registro["registro_reutilizado"],
                    "hipotese_reutilizada": registro["hipotese_reutilizada"],
                    "repeticoes": retentativas.get("quantidade_repeticoes", 0),
                    "espera_retentativas_ms": retentativas.get("espera_total_ms", 0),
                    "etapa_erro": registro.get("etapa_erro"), "categoria_erro": registro.get("categoria_erro"),
                    "errors": registro["errors"],
                })
    resumo = {
        "versao_comparacao": 1, "natureza": "Consolidacao offline de configuracoes e rodadas de recuperacao.",
        "top_k": 5, "controle_experimental": {**controle, "controles_comuns_llm": base_llm},
        "quantidade_casos_distintos": len(rodadas[next(iter(rodadas))][0]["registros"]),
        "quantidade_observacoes": len(linhas), "configuracoes": configuracoes,
        "contrastes": {f"{esquerda}_vs_{direita}": _contrastar(esquerda, direita, rodadas)
                       for esquerda, direita in contrastes},
        "rankings_descritivos": {
            "criterio": "Recall@5 medio decrescente; desempates por Precision@5, MRR@5 e identificador. Nao e teste de significancia.",
            "geral": _ranking_descritivo(configuracoes),
            "somente_reranking": _ranking_descritivo({nome: valor for nome, valor in configuracoes.items() if nome.endswith("-R")}),
        },
        "criterios": {
            "rodadas": "Uma fonte por configuracao e rodada_id; rotulo rodada_NN extraido do caminho, sem equiparar UUIDs diferentes.",
            "medias": "Media aritmetica das medias de cada rodada avaliavel; contagens e denominadores permanecem explicitos.",
            "latencias": "Media das medias, medianas e percentis95 por rodada; a media dos p95 nao e um p95 global.",
            "contrastes": "Mesmos casos e gabarito, pareados por case_id e rotulo da rodada; somente pares com sucesso recebem notas.",
        },
        "limitacoes": [
            "As rodadas repetem a mesma amostra; nao constituem novos casos independentes nem um teste de significancia.",
            "As variantes foram propostas apos inspecao desta amostra; os contrastes sao exploratorios e requerem validacao independente.",
            "nDCG utiliza prioridades provisorias do gabarito, sem relevancia graduada humana validada.",
            "A1 historica pode ser referencia em varios contrastes; isso nao produz novas medicoes contemporaneas de latencia.",
            "Rodadas com hipoteses ou registros reutilizados sao identificadas e nao contam como execucoes inteiramente novas.",
            "Consumos desconhecidos continuam null ou discriminados como desconhecidos; nao se estima custo monetario.",
            "Falhas finais e de tentativas permanecem documentadas; denominadores das medias pareadas podem variar entre rodadas.",
        ],
    }
    return {"resumo": resumo, "comparacoes": linhas}


def _ranking_descritivo(configuracoes):
    def nota(dados, metrica):
        valor = dados["media_das_rodadas"]["metricas"][metrica]["media"]
        return valor if valor is not None else float("-inf")
    ordenados = sorted(configuracoes.items(), key=lambda item: (
        -nota(item[1], "recall_5"), -nota(item[1], "precision_5"), -nota(item[1], "mrr_5"), item[0],
    ))
    return [{"posicao": posicao, "configuracao": nome,
             **{metrica: dados["media_das_rodadas"]["metricas"][metrica]["media"]
                for metrica in ("recall_5", "precision_5", "mrr_5")}}
            for posicao, (nome, dados) in enumerate(ordenados, 1)]


def _relatorio(resumo):
    linhas = ["# Comparacao das configuracoes experimentais de recuperacao", "",
              f"Amostra: {resumo['quantidade_casos_distintos']} casos distintos, com {resumo['quantidade_observacoes']} observacoes em repeticoes.",
              "Consolidacao offline; nenhuma busca, embedding ou chamada a LLM.", "",
              "## Configuracoes e medias das rodadas", "",
              "| Configuracao | Rodadas | Pipeline novo | Recuperacao nova | Sucessos | Falhas | Precision@5 | Recall@5 | Hit@5 | MRR@5 | Priority@1 | nDCG@5 provis. | Cobertura completa@5 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    ordem_metricas = ("precision_5", "recall_5", "hit_5", "mrr_5", "priority_1_1", "ndcg_5_provisorio", "cobertura_completa_5")
    for nome, dados in resumo["configuracoes"].items():
        valores = (nome, dados["quantidade_rodadas"], dados["quantidade_rodadas_inteiramente_novas"],
                   dados["quantidade_rodadas_recuperacao_nova"], dados["sucessos"], dados["falhas"],
                   *(dados["media_das_rodadas"]["metricas"][metrica]["media"] for metrica in ordem_metricas))
        linhas.append("| " + " | ".join(_formatar(valor) for valor in valores) + " |")
    linhas += ["", "## Contrastes pareados por rodada", "",
               "Deltas representam direita menos esquerda, calculados nas mesmas entradas com sucesso em ambas as configuracoes.", "",
               "| Contraste | Rodadas pareadas | Delta Precision@5 | Delta Recall@5 | Delta Hit@5 | Delta MRR@5 | Delta Priority@1 | Delta nDCG@5 | Delta cobertura@5 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for dados in resumo["contrastes"].values():
        valores = (f"{dados['esquerda']} x {dados['direita']}", dados["rodadas_pareadas"],
                   *(dados["media_das_rodadas"][metrica]["diferenca_direita_esquerda"]["media"] for metrica in ordem_metricas))
        linhas.append("| " + " | ".join(_formatar(valor) for valor in valores) + " |")
    linhas += ["", "## Latencia e consumo", "",
               "Media das estatisticas por rodada de recuperacoes novas bem-sucedidas. Hipoteses reutilizadas sao identificadas; sua latencia nao equivale ao pipeline com nova geracao. A media dos p95 nao e um percentil global.", "",
               "| Configuracao | Media total ms | Media das medianas ms | Media dos p95 ms | Hipoteses reutilizadas | Chamadas LLM | Repeticoes | Espera ms |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for nome, dados in resumo["configuracoes"].items():
        tempos = dados["media_das_rodadas"]["latencias_recuperacoes_novas_ms"]["total_ms"]
        valores = (nome, *(tempos[campo]["media"] for campo in ("media", "mediana", "p95")),
                   dados["quantidade_recuperacoes_com_hipotese_reutilizada"], dados["consumo_todos_registros"]["llm_calls"],
                   dados["retentativas"]["quantidade_repeticoes"], dados["retentativas"]["espera_total_ms"])
        linhas.append("| " + " | ".join(_formatar(valor) for valor in valores) + " |")
    linhas += ["", "## Rankings descritivos", "", resumo["rankings_descritivos"]["criterio"], ""]
    for titulo, chave in (("Geral", "geral"), ("Configuracoes com reranking", "somente_reranking")):
        linhas += ["### " + titulo, "", "| Posicao | Configuracao | Recall@5 | Precision@5 | MRR@5 |",
                   "|---:|---|---:|---:|---:|"]
        for item in resumo["rankings_descritivos"][chave]:
            linhas.append("| " + " | ".join(_formatar(item[campo]) for campo in ("posicao", "configuracao", "recall_5", "precision_5", "mrr_5")) + " |")
        linhas.append("")
    linhas += ["", "## Top-5 vetorial antes do reranking na mesma execucao", "",
               "Estas medias utilizam somente os cinco primeiros da lista de candidatos; nao sao metricas sobre todos os candidatos.", "",
               "| Configuracao | Precision@5 anterior | Recall@5 anterior | Precision@5 final | Recall@5 final |",
               "|---|---:|---:|---:|---:|"]
    for nome, dados in resumo["configuracoes"].items():
        if dados["configuracao_reranking"] is not None:
            medias = dados["media_das_rodadas"]
            valores = (nome, medias["metricas_antes_reranking"]["precision_5"]["media"],
                       medias["metricas_antes_reranking"]["recall_5"]["media"],
                       medias["metricas"]["precision_5"]["media"], medias["metricas"]["recall_5"]["media"])
            linhas.append("| " + " | ".join(_formatar(valor) for valor in valores) + " |")
    linhas += ["", "Estatisticas de todas as etapas, tokens conhecidos/desconhecidos, falhas e fontes por rodada estao no JSON consolidado.",
               "", "## Criterios e limitacoes", ""]
    linhas.extend(f"- {descricao}" for descricao in resumo["criterios"].values())
    linhas.extend(f"- {limitacao}" for limitacao in resumo["limitacoes"])
    return "\n".join([*linhas, ""])


def gerar_comparacao_configuracoes(caminhos, diretorio_saida):
    """Grava CSV, JSON e Markdown novos e conserva os arquivos de origem."""
    caminhos, diretorio_saida = [Path(caminho) for caminho in caminhos], Path(diretorio_saida)
    if not caminhos or any(caminho.name.lower() == ".env" for caminho in caminhos):
        raise ValueError("Informe arquivos de resultados, sem utilizar credenciais como entrada.")
    if len({caminho.resolve() for caminho in caminhos}) != len(caminhos):
        raise ValueError("O mesmo arquivo foi fornecido mais de uma vez.")
    if diretorio_saida.exists() and (not diretorio_saida.is_dir() or any(diretorio_saida.iterdir())):
        raise ValueError("O diretorio de saida deve ser novo ou vazio; arquivos nao serao sobrescritos.")
    hashes = {str(caminho): hashlib.sha256(caminho.read_bytes()).hexdigest() for caminho in caminhos}
    resultado = comparar_configuracoes({str(caminho): _carregar_registros(caminho) for caminho in caminhos})
    if hashes != {str(caminho): hashlib.sha256(caminho.read_bytes()).hexdigest() for caminho in caminhos}:
        raise ValueError("Um arquivo de resultados mudou durante a comparacao; nada foi salvo.")
    resumo = resultado["resumo"]
    resumo.update(entradas_comparacao_sha256=hashes, comparado_em_utc=datetime.now(timezone.utc).isoformat())
    memoria = io.StringIO(newline="")
    escritor = csv.DictWriter(memoria, fieldnames=list(resultado["comparacoes"][0]))
    escritor.writeheader()
    for linha in resultado["comparacoes"]:
        escritor.writerow({chave: json.dumps(valor, ensure_ascii=False) if isinstance(valor, (list, dict)) else valor
                           for chave, valor in linha.items()})
    textos = {"resultados_configuracoes.csv": memoria.getvalue(),
              "resumo_configuracoes.json": json.dumps(resumo, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
              "relatorio_configuracoes.md": _relatorio(resumo)}
    diretorio_saida.mkdir(parents=True, exist_ok=True)
    for nome, texto in textos.items():
        with (diretorio_saida / nome).open("x", encoding="utf-8", newline="") as arquivo:
            arquivo.write(texto)
    return {"arquivos": {nome: str(diretorio_saida / nome) for nome in textos}, "resumo": resumo}


def principal():
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--resultados", nargs="+", type=Path, required=True, help="JSONL principais; nao incluir diarios de tentativas.")
    argumentos.add_argument("--diretorio-saida", type=Path, required=True, help="Diretorio novo ou vazio para CSV, JSON e Markdown.")
    opcoes = argumentos.parse_args()
    try:
        resultado = gerar_comparacao_configuracoes(opcoes.resultados, opcoes.diretorio_saida)
    except (OSError, ValueError, KeyError, TypeError) as erro:
        argumentos.error(str(erro))
    print(json.dumps({"status": "configuracoes_consolidadas_offline", "novas_chamadas_llm": 0,
                      "arquivos": resultado["arquivos"],
                      "quantidade_casos_distintos": resultado["resumo"]["quantidade_casos_distintos"]},
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    principal()
