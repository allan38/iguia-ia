"""Visualizacao local de registros existentes, sem modelos, banco ou novas buscas."""

import argparse
import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from iguia_ai.experimentos.estado_experimento import (
    obter_composicao_consulta, obter_composicao_registro_hyde,
    obter_configuracao_experimental, obter_provedor_hyde,
    obter_configuracao_base, obter_configuracao_reranking, obter_versao_prompt_hyde,
)


def _chamada_hyde(registro):
    for campo in ("hyde_origem", "uso_origem"):
        if registro.get(campo) is not None and not isinstance(registro[campo], dict):
            raise ValueError(f"{campo} deve ser um objeto JSON ou null.")
    fontes = (
        (registro.get("chamadas_llm"), "execucao_atual"),
        ((registro.get("hyde_origem") or {}).get("chamadas_llm"), "origem"),
        ((registro.get("uso_origem") or {}).get("chamadas_llm"), "origem"),
    )
    for chamadas, origem in fontes:
        if not isinstance(chamadas, list):
            continue
        hipoteses = [chamada for chamada in chamadas if isinstance(chamada, dict) and chamada.get("finalidade") == "hipotese_hyde"]
        if hipoteses:
            chamada = next((item for item in reversed(hipoteses) if item.get("status") == "sucesso"), hipoteses[-1])
            if origem == "origem":
                origem = "hipotese_reutilizada" if registro.get("hipotese_reutilizada") else "execucao_anterior"
            return chamada, origem
    return {}, "nao_registrado"


def _dados_retentativas(dados):
    if dados is None:
        return None
    if not isinstance(dados, dict) or not isinstance(dados.get("politica"), dict) or not isinstance(dados.get("tentativas"), list):
        raise ValueError("As retentativas devem registrar política e tentativas em objetos JSON.")
    tentativas = []
    for evento in dados["tentativas"]:
        if not isinstance(evento, dict):
            raise ValueError("Cada tentativa deve ser um objeto JSON.")
        tentativas.append({campo: deepcopy(evento.get(campo)) for campo in (
            "etapa", "numero", "status", "errors", "categoria", "codigo_http", "latencia_ms",
            "espera_programada_segundos", "repetir",
        )})
    return {
        "politica": {campo: dados["politica"].get(campo) for campo in (
            "limite_tentativas", "espera_inicial_segundos", "espera_maxima_segundos",
        )},
        "quantidade_repeticoes": dados.get("quantidade_repeticoes"),
        "espera_total_ms": dados.get("espera_total_ms"), "tentativas": tentativas,
    }


def _provedor_da_chamada(registro, chamada, origem_prompt):
    provedor = chamada.get("provedor")
    if provedor is not None:
        return obter_provedor_hyde({"provedor": provedor}), False
    proveniencia = registro.get("proveniencia") or {}
    configuracoes = []
    if origem_prompt != "execucao_atual":
        configuracoes.extend((registro.get(campo) or {}).get("configuracao_hyde")
                             for campo in ("hyde_origem", "uso_origem"))
    configuracoes.extend((proveniencia.get("configuracao_hyde"), registro.get("configuracao_llm")))
    for configuracao in configuracoes:
        if configuracao is not None:
            return obter_provedor_hyde(configuracao), "provedor" not in configuracao
    if chamada:
        provedor = registro.get("provedor_llm", proveniencia.get("provedor_llm"))
        if provedor is not None:
            return obter_provedor_hyde({"provedor": provedor}), False
        # Antes da seleção de provedores, as chamadas registradas eram Gemini.
        return "gemini", True
    return None, False


def preparar_inspecao(registros: list[dict], origem: str) -> list[dict]:
    """Seleciona os dados registrados; nao reconstroi prompts nem recalcula metricas."""
    preparados = []
    identificadores = set()
    for registro in registros:
        if not isinstance(registro, dict) or "consulta_recuperacao" not in registro:
            raise ValueError("Cada resultado deve conter uma consulta_recuperacao registrada.")
        identificador = registro.get("case_id") or "solicitacao_individual"
        if not isinstance(identificador, str) or identificador in identificadores:
            raise ValueError("Cada arquivo deve conter case_id textuais e unicos.")
        identificadores.add(identificador)
        arquitetura = registro.get("arquitetura", registro.get("architecture"))
        arquitetura = {"A1_NAIVE": "A1", "A2_HYDE": "A2"}.get(arquitetura, arquitetura)
        if arquitetura is None:
            arquitetura = "RECUPERACAO"
        if arquitetura not in ("A1", "A2", "RECUPERACAO"):
            raise ValueError("Arquitetura de recuperacao desconhecida no resultado.")
        chamada, origem_prompt = _chamada_hyde(registro)
        prompt = chamada.get("prompt")
        if prompt is not None:
            if not isinstance(prompt, dict) or any(
                prompt.get(campo) is not None and not isinstance(prompt[campo], str)
                for campo in ("instrucoes", "entrada", "versao", "finalidade")
            ):
                raise ValueError("O prompt registrado deve preservar seus campos textuais.")
            prompt = {campo: prompt.get(campo) for campo in ("instrucoes", "entrada", "versao", "finalidade")}
        for campo in ("consulta_recuperacao", "consulta_direta", "consulta_hyde", "texto_efetivo_busca", "hipotese_hyde"):
            if registro.get(campo) is not None and not isinstance(registro[campo], str):
                raise ValueError(f"{campo} deve ser texto ou null na inspecao.")
        for campo in ("solicitacao", "proveniencia"):
            if registro.get(campo) is not None and not isinstance(registro[campo], dict):
                raise ValueError(f"{campo} deve ser um objeto JSON ou null.")
        provedor_hyde, provedor_inferido = _provedor_da_chamada(registro, chamada, origem_prompt)
        solicitacao = registro.get("solicitacao") or {}
        for campo in ("caderno", "secao"):
            if solicitacao.get(campo) is not None and not isinstance(solicitacao[campo], dict):
                raise ValueError(f"solicitacao.{campo} deve ser um objeto JSON ou null.")
        caderno = solicitacao.get("caderno") or {}
        secao = solicitacao.get("secao") or {}
        proveniencia = registro.get("proveniencia") or {}
        identidade = obter_configuracao_experimental(registro) if arquitetura in ("A1", "A2") else None
        identidade_base = obter_configuracao_base(registro) if identidade else None
        cfg_reranking = obter_configuracao_reranking(registro) if identidade else None
        if registro.get("reranking") is not None and not isinstance(registro["reranking"], dict):
            raise ValueError("A auditoria de reranking deve ser um objeto JSON ou null.")
        composicao_consulta = obter_composicao_consulta(registro) if identidade else None
        composicao_hyde = obter_composicao_registro_hyde(registro) if arquitetura == "A2" else None
        configuracoes_hyde = [registro, proveniencia, registro.get("configuracao_hyde"),
                             registro.get("configuracao_llm"), proveniencia.get("configuracao_hyde")]
        composicao_inferida = arquitetura == "A2" and not any(
            isinstance(dados, dict) and "composicao_consulta_hyde" in dados for dados in configuracoes_hyde
        )
        resultados = []
        for posicao, resultado in enumerate(registro.get("resultados") or [], 1):
            if not isinstance(resultado, dict):
                raise ValueError("Os chunks retornados devem estar registrados como objetos JSON.")
            resultados.append({
                **{campo: deepcopy(resultado[campo]) for campo in (
                    "id_chunk", "similaridade", "fonte", "caminho_estrutural", "tipo_bloco", "pagina_inicio", "pagina_fim",
                    "conteudo", "texto_recuperacao", "fragmentos", "fragmentos_contexto",
                ) if campo in resultado},
                "rank": resultado.get("rank", posicao),
            })
        preparados.append({
            "case_id": identificador, "arquitetura": arquitetura, "origem_arquivo": origem,
            "run_id": registro.get("run_id"), "executado_em_utc": registro.get("executado_em_utc"),
            "versao_corpus": registro.get("versao_corpus", proveniencia.get("versao_corpus")),
            "identificador_indice": registro.get("identificador_indice_pgvector", proveniencia.get("identificador_indice_pgvector")),
            "caderno": caderno.get("titulo"), "especie_ig": caderno.get("especie_ig"),
            "titulo_secao": secao.get("titulo"), "conteudo_secao": secao.get("conteudo"),
            "requisitos_normativos": deepcopy(secao.get("requisitos_normativos")),
            "consulta_recuperacao": registro.get("consulta_recuperacao"),
            "consulta_direta": registro.get("consulta_direta"),
            "composicao_consulta": composicao_consulta,
            "configuracao_experimental": identidade,
            "configuracao_base": identidade_base,
            "configuracao_reranking": deepcopy(cfg_reranking),
            "reranking": deepcopy(registro.get("reranking")),
            "preparacao_reranker": deepcopy(registro.get("preparacao_reranker")),
            "metricas_antes_reranking": deepcopy(registro.get("metricas_antes_reranking")),
            "retrieved_context_ids_antes_reranking": deepcopy(registro.get("retrieved_context_ids_antes_reranking")),
            # A entrada literal da chamada prevalece sobre qualquer campo preparado no fluxo.
            "consulta_hyde": prompt.get("entrada") if prompt is not None else registro.get("consulta_hyde"),
            "composicao_consulta_hyde": composicao_hyde,
            "variante_hyde": identidade_base if arquitetura == "A2" else None,
            "versao_prompt_hyde": (registro.get("versao_prompt_hyde") or obter_versao_prompt_hyde(
                registro.get("configuracao_llm") or proveniencia.get("configuracao_hyde"))
                or ("2" if identidade_base == "A2.3" else "1")) if arquitetura == "A2" else None,
            "composicao_hyde_inferida_do_historico": composicao_inferida,
            "texto_efetivo_busca": registro.get("texto_efetivo_busca"),
            "hipotese_hyde": registro.get("hipotese_hyde"),
            "prompt_hyde": prompt, "origem_prompt": origem_prompt,
            "resposta_hyde": chamada.get("resposta"),
            "modelo_hyde": chamada.get("modelo"),
            "provedor_hyde": provedor_hyde,
            "provedor_hyde_inferido_do_historico": provedor_inferido,
            "parametros_hyde": {campo: (chamada.get("parametros_geracao") or {}).get(campo)
                                 for campo in ("temperatura", "limite_tokens_saida")},
            "uso_hyde": {campo: deepcopy(chamada.get(campo)) for campo in (
                "tokens_entrada", "tokens_saida", "tokens_pensamento", "tokens_total", "latencia_ms", "status", "errors",
            )},
            "hipotese_reutilizada": bool(registro.get("hipotese_reutilizada")),
            "registro_reutilizado": bool(registro.get("registro_reutilizado")),
            "llm_calls": registro.get("llm_calls"), "tokens_consulta_bge": registro.get("tokens_consulta_bge"),
            "retentativas": _dados_retentativas(registro.get("retentativas")),
            "consumo_total": {campo: registro.get(campo) for campo in (
                "input_tokens", "output_tokens", "thought_tokens", "total_tokens",
            )},
            "resultados": resultados, "reference_context_ids": deepcopy(registro.get("reference_context_ids")),
            "retrieved_context_ids": deepcopy(registro.get("retrieved_context_ids")),
            "metricas": deepcopy(registro.get("metricas")), "latencias": deepcopy(registro.get("latencias")),
            "status": registro.get("status"), "errors": deepcopy(registro.get("errors") or []),
            "etapa_erro": registro.get("etapa_erro"), "categoria_erro": registro.get("categoria_erro"),
        })
    return preparados


def gerar_html(registros_normalizados: list[dict], fontes: list[dict] | None = None) -> str:
    dados = {
        "versao_inspecao": 1, "gerado_em_utc": datetime.now(timezone.utc).isoformat(),
        "registros": registros_normalizados, "fontes": fontes or [],
    }
    # Dados nao entram em HTML ativo. O JSON continua literal apos JSON.parse.
    dados_json = json.dumps(dados, ensure_ascii=True, allow_nan=False)
    for caractere, escape in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026")):
        dados_json = dados_json.replace(caractere, escape)
    return MODELO_HTML.replace("__DADOS_INSPECAO__", dados_json)


def _ler_resultados(caminho: Path) -> list[dict]:
    if caminho.suffix.lower() not in (".json", ".jsonl") or caminho.resolve().name.lower() == ".env":
        raise ValueError("Informe somente arquivos JSON/JSONL de resultados; credenciais nao sao insumos.")
    def rejeitar_constante(valor):
        raise ValueError(f"Constante JSON nao finita: {valor}.")
    texto = caminho.read_text(encoding="utf-8-sig")
    if caminho.suffix.lower() == ".jsonl":
        registros = [json.loads(linha, parse_constant=rejeitar_constante) for linha in texto.splitlines() if linha.strip()]
    else:
        dados = json.loads(texto, parse_constant=rejeitar_constante)
        registros = dados if isinstance(dados, list) else [dados]
    if not registros:
        raise ValueError(f"O arquivo {caminho} nao possui resultados.")
    return registros


def gerar_inspecao(caminhos: list[Path], saida: Path) -> dict:
    saida = Path(saida)
    if saida.suffix.lower() != ".html" or saida.exists():
        raise ValueError("A inspecao exige um arquivo .html novo, sem sobrescrever resultados.")
    caminhos = [Path(caminho) for caminho in caminhos]
    if not caminhos or len({caminho.resolve() for caminho in caminhos}) != len(caminhos):
        raise ValueError("Informe arquivos de resultados distintos.")
    if saida.resolve() in {caminho.resolve() for caminho in caminhos}:
        raise ValueError("A saida nao pode substituir um arquivo de entrada.")
    registros, fontes = [], []
    for caminho in caminhos:
        # Verifica a extensao antes de abrir qualquer arquivo, inclusive aliases.
        if caminho.resolve().name.lower() == ".env" or caminho.suffix.lower() not in (".json", ".jsonl"):
            raise ValueError("Credenciais nao sao arquivos de resultados.")
        hash_antes = hashlib.sha256(caminho.read_bytes()).hexdigest()
        preparados = preparar_inspecao(_ler_resultados(caminho), str(caminho))
        if hashlib.sha256(caminho.read_bytes()).hexdigest() != hash_antes:
            raise ValueError("Um arquivo mudou durante a leitura; nenhuma inspecao foi salva.")
        registros.extend(preparados)
        fontes.append({"arquivo": str(caminho), "sha256": hash_antes, "quantidade_registros": len(preparados)})
    texto = gerar_html(registros, fontes)
    for caminho, fonte in zip(caminhos, fontes, strict=True):
        if hashlib.sha256(caminho.read_bytes()).hexdigest() != fonte["sha256"]:
            raise ValueError("Um insumo mudou durante a inspecao; nenhum arquivo foi salvo.")
    saida.parent.mkdir(parents=True, exist_ok=True)
    with saida.open("x", encoding="utf-8", newline="\n") as arquivo:
        arquivo.write(texto)
    return {
        "arquivo_saida": str(saida), "quantidade_casos": len({r["case_id"] for r in registros}),
        "quantidade_registros": len(registros), "fontes_sha256": fontes, "llm_calls": 0,
    }


def principal():
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--resultados", nargs="+", type=Path, required=True)
    argumentos.add_argument("--saida", type=Path, required=True, help="Novo HTML local, sem servidor ou dependencias externas.")
    opcoes = argumentos.parse_args()
    try:
        resumo = gerar_inspecao(opcoes.resultados, opcoes.saida)
    except (OSError, ValueError, KeyError, TypeError) as erro:
        argumentos.error(str(erro))
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


MODELO_HTML = r'''<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; img-src 'none'; base-uri 'none'; form-action 'none'">
<title>IGuia — Inspeção da recuperação</title>
<style>
:root{font-family:Segoe UI,Arial,sans-serif;color:#213044;background:#f1f4f8;line-height:1.5;font-size:15px;--azul:#235cb6;--borda:#dce3ec;--muted:#63748a}
*{box-sizing:border-box}body{margin:0}header{background:#152d48;color:white;padding:28px max(24px,calc((100vw - 1440px)/2));border-top:5px solid #69d5bd}header p{color:#c1d0df;margin:8px 0 0;max-width:920px}h1{font-size:27px;letter-spacing:-.6px;margin:0}h2{font-size:19px;margin:0}h3{font-size:15px;margin:0 0 10px}.marca{color:#83e6cf;font-weight:700;font-size:12px;letter-spacing:2px;margin-bottom:10px}.pagina{max-width:1488px;margin:auto;padding:24px}.barra{background:white;border:1px solid var(--borda);border-radius:12px;padding:18px;display:grid;grid-template-columns:1fr 2fr auto;gap:12px;align-items:end}.campo{display:flex;flex-direction:column;gap:6px;font-weight:600;font-size:13px}input,select,button{font:inherit;border:1px solid #bdc9d8;border-radius:7px;padding:10px 12px;background:#fff;color:#213044;min-width:0}input:focus,select:focus,button:focus{outline:3px solid #c1d9ff;outline-offset:1px}button{cursor:pointer;font-weight:600}button:hover{background:#eef4fc}.resumo{display:flex;gap:10px;flex-wrap:wrap;color:var(--muted);font-size:13px;margin:14px 0 20px}.etiqueta{display:inline-block;background:#eaf0f7;color:#425871;border-radius:5px;padding:3px 8px;font-size:12px;font-weight:600}.sucesso{background:#def4e8;color:#236442}.erro{background:#fde5e4;color:#9c3232}.aviso{background:#fff1d6;color:#73501b}.colunas{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,500px),1fr));gap:20px;align-items:start}.cartao{min-width:0;border:1px solid var(--borda);border-radius:12px;background:#fff;overflow:hidden}.cabecalho_cartao{padding:20px;border-bottom:1px solid var(--borda);background:#f9fbfe}.cabecalho_cartao h2{margin:8px 0}.subtitulo{color:var(--muted);font-size:13px;overflow-wrap:anywhere}.corpo{padding:20px}.etapa{margin:0 0 22px;padding-bottom:20px;border-bottom:1px solid #edf0f4}.texto{font-family:Consolas,monospace;white-space:pre-wrap;tab-size:4;overflow-wrap:anywhere;font-size:13px;line-height:1.65;background:#f6f8fb;border:1px solid #e1e7ee;border-radius:7px;padding:14px;margin:10px 0;max-height:420px;overflow:auto}.nota{font-size:13px;color:var(--muted);margin:8px 0}.atencao{padding:12px;background:#fff4df;border-left:3px solid #db9e29;border-radius:4px;font-size:13px;margin:12px 0}.grupo_metricas{display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:8px;margin:12px 0}.metrica{border:1px solid var(--borda);border-radius:7px;padding:10px}.metrica span{display:block;font-size:11px;color:var(--muted)}.metrica strong{font-size:20px;font-variant-numeric:tabular-nums}details{border:1px solid var(--borda);border-radius:7px;margin:10px 0;padding:10px 12px}summary{font-weight:600;cursor:pointer;overflow-wrap:anywhere}table{border-collapse:collapse;font-size:12px;width:100%}th,td{text-align:left;border-bottom:1px solid var(--borda);padding:9px 6px;vertical-align:top;overflow-wrap:anywhere}td.id{max-width:280px}th{color:var(--muted)}.vazio{background:white;border:1px dashed #b9c6d8;border-radius:10px;padding:32px;text-align:center;color:var(--muted)}.origem{font-size:12px;color:var(--muted);overflow-wrap:anywhere;margin-top:16px}footer{font-size:12px;color:var(--muted);padding:24px 0 8px}.oculto{display:none!important}@media(max-width:760px){.barra{grid-template-columns:1fr}.pagina{padding:14px}header{padding:24px 18px}.corpo,.cabecalho_cartao{padding:15px}}
</style>
</head>
<body>
<header><div class="marca">IGUIA · EXPERIMENTO RAG</div><h1>Inspeção da recuperação</h1><p>Compare o que entrou na busca, como o HyDE representou a seção e quais evidências foram retornadas. Os textos abaixo vêm dos registros da execução.</p></header>
<main class="pagina">
<div class="barra"><label class="campo">Localizar caso<input id="busca" type="search" placeholder="Caso, caderno ou título da seção"></label><label class="campo">Caso analisado<select id="caso"></select></label><button id="atualizar" type="button">Atualizar arquivo</button></div>
<div id="resumo" class="resumo"></div><div id="colunas" class="colunas"></div>
<details><summary>Arquivos de origem e rastreabilidade</summary><div id="fontes"></div></details>
<footer>Visualização local e somente leitura. Não executa embeddings, buscas ou chamadas à LLM; não recalcula as métricas nem identifica automaticamente as causas dos resultados. Em uma execução em andamento, atualize este arquivo para ver os casos já concluídos.</footer>
</main>
<script id="dados-inspecao" type="application/json">__DADOS_INSPECAO__</script>
<script>
'use strict';
const dados=JSON.parse(document.getElementById('dados-inspecao').textContent);
const registros=dados.registros;
const seletor=document.getElementById('caso');
const busca=document.getElementById('busca');
const painel=document.getElementById('colunas');
const nomes_versao={corpus_original_v1:'Corpus original',corpus_curado_estrito_v2:'Curado estrito',corpus_curado_ampliado_v2:'Curado ampliado'};
function criar(tag,texto,classe){const no=document.createElement(tag);if(texto!==undefined&&texto!==null)no.textContent=String(texto);if(classe)no.className=classe;return no;}
function limpar(no){no.replaceChildren();}
function desconhecido(valor){return valor===null||valor===undefined?'Não registrado':String(valor);}
function numero(valor){return typeof valor==='number'?valor.toFixed(4):'—';}
function bloco(pai,titulo,texto,aberto=true){const d=criar('details');d.open=aberto;d.append(criar('summary',titulo));if(texto===null||texto===undefined)d.append(criar('p','Este texto não está disponível no registro.','nota'));else d.append(criar('pre',texto,'texto'));pai.append(d);return d;}
function etapa(pai,titulo){const no=criar('section',null,'etapa');no.append(criar('h3',titulo));pai.append(no);return no;}
function valores(pai,objeto){for(const [nome,valor] of Object.entries(objeto)){pai.append(criar('p',nome+': '+desconhecido(valor),'nota'));}}
function montar_metricas(pai,r){const nomes={precision_5:'Precision@5',recall_5:'Recall@5',mrr_5:'MRR@5',hit_5:'Hit@5',cobertura_completa_5:'Cobertura completa@5',priority_1_1:'Priority-1@1',ndcg_5_provisorio:'nDCG@5 provisório',context_precision:'Precision por IDs',context_recall:'Recall por IDs'};if(!r.metricas){pai.append(criar('p','Métricas não calculadas ou não registradas.','nota'));return;}const grupo=criar('div',null,'grupo_metricas');for(const [campo,nome] of Object.entries(nomes)){if(Object.hasOwn(r.metricas,campo)){const m=criar('div',null,'metrica');m.append(criar('span',nome),criar('strong',numero(r.metricas[campo])));grupo.append(m);}}pai.append(grupo);}
function tabela_referencias(pai,r){const refs=r.reference_context_ids;if(!Array.isArray(refs)){pai.append(criar('p','Este arquivo não contém gabarito para o caso.','nota'));return;}if(!refs.length){pai.append(criar('p','O gabarito foi registrado sem referências anotadas.','nota'));return;}const tabela=criar('table');const cab=criar('tr');for(const t of ['Prioridade','ID esperado','Posição obtida'])cab.append(criar('th',t));tabela.append(cab);const ids=r.retrieved_context_ids||[];for(const [i,id] of refs.entries()){const pos=ids.indexOf(id);const linha=criar('tr');linha.append(criar('td',i+1),criar('td',id,'id'),criar('td',pos<0?'Ausente':pos+1));tabela.append(linha);}pai.append(tabela,criar('p','A prioridade é a ordem do gabarito. Um retorno não anotado pode ser pertinente; a visualização não julga sua relevância.','nota'));}
function montar_chunks(pai,r){const refs=r.reference_context_ids||[];if(!r.resultados.length){pai.append(criar('p','Não há chunks retornados neste registro.','nota'));return;}for(const item of r.resultados){const d=criar('details');const esperado=refs.includes(item.id_chunk);d.append(criar('summary',String(item.rank)+'. '+desconhecido(item.id_chunk)));d.append(criar('span',esperado?'Presente no gabarito':'Não anotado no gabarito',esperado?'etiqueta sucesso':'etiqueta'));valores(d,{'Similaridade':item.similaridade,'Fonte':item.fonte,'Páginas':desconhecido(item.pagina_inicio)+'–'+desconhecido(item.pagina_fim),'Caminho estrutural':item.caminho_estrutural});bloco(d,'Texto de recuperação do chunk — usado na indexação',item.texto_recuperacao);bloco(d,'Conteúdo original do chunk',item.conteudo,false);for(const campo of ['fragmentos','fragmentos_contexto']){const fragmentos=item[campo];if(Array.isArray(fragmentos)&&fragmentos.length){const f=criar('details');f.append(criar('summary',campo==='fragmentos'?'Fragmentos por página':'Contexto hierárquico por página'));for(const frag of fragmentos){f.append(criar('p','Página '+desconhecido(frag.numero_pagina),'nota'),criar('pre',frag.texto,'texto'));}d.append(f);}}pai.append(d);}}
function montar_retentativas(pai,r){
if(!r.retentativas)return;
const ret=r.retentativas;const secao=etapa(pai,'Tentativas e espera da recuperação');
secao.append(criar('p',r.registro_reutilizado?'Histórico de uma execução anterior; estas tentativas não ocorreram novamente.':'As falhas abaixo foram preservadas mesmo quando a entrada terminou com sucesso.','nota'));
valores(secao,{'Repetições iniciadas':ret.quantidade_repeticoes,'Espera total (ms)':ret.espera_total_ms,'Limite de tentativas por etapa':ret.politica.limite_tentativas===0?'Sem limite para erros transitórios':ret.politica.limite_tentativas});
for(const evento of ret.tentativas){const d=criar('details');d.append(criar('summary',desconhecido(evento.etapa)+' · tentativa '+desconhecido(evento.numero)+' · '+desconhecido(evento.status)));valores(d,{'HTTP':evento.codigo_http,'Categoria':evento.categoria,'Latência (ms)':evento.latencia_ms,'Espera programada (s)':evento.espera_programada_segundos});if(Array.isArray(evento.errors)&&evento.errors.length)bloco(d,'Erro da tentativa',evento.errors.join('\n'));secao.append(d);}
const uso=criar('details');uso.append(criar('summary','Consumo total registrado, incluindo tentativas falhas'));valores(uso,r.consumo_total);secao.append(uso);
}
function montar_reranking(pai,r){
if(!r.configuracao_reranking)return;
const secao=etapa(pai,'Re-ranking dos candidatos');const cfg=r.configuracao_reranking;const auditoria=r.reranking||{};
valores(secao,{'Modelo':cfg.modelo,'Revisão':cfg.revisao,'Backend':cfg.backend,'Dispositivo':cfg.dispositivo,'Tamanho do lote':cfg.tamanho_lote,'Limite de tokens do par':cfg.limite_tokens,'Limite de tokens da consulta':cfg.limite_tokens_consulta,'Candidatos solicitados':cfg.quantidade_candidatos,'Candidatos recuperados':auditoria.quantidade_candidatos_recuperados,'Candidatos avaliados':auditoria.quantidade_candidatos_avaliados,'Selecionados':auditoria.quantidade_selecionados});
bloco(secao,'Consulta original utilizada pelo reranker',auditoria.consulta);
secao.append(criar('p','O vetor pode usar uma hipótese HyDE; o reranker compara os candidatos com a consulta original. Os scores vetorial e do reranker são mantidos separadamente.','nota'));
if(r.preparacao_reranker){const carga=criar('details');carga.append(criar('summary','Carregamento do modelo, fora da latência por caso'));valores(carga,r.preparacao_reranker);secao.append(carga);}
bloco(secao,'Top-5 vetorial antes do reranking',Array.isArray(r.retrieved_context_ids_antes_reranking)?r.retrieved_context_ids_antes_reranking.join('\n'):null,false);
if(r.metricas_antes_reranking){const antes=criar('details');antes.append(criar('summary','Métricas do top-5 anterior, na mesma execução'));valores(antes,r.metricas_antes_reranking);secao.append(antes);}
for(const candidato of auditoria.candidatos||[]){const detalhes=criar('details');detalhes.append(criar('summary',String(candidato.rank_vetorial)+'. '+candidato.id_chunk+' → posição '+desconhecido(candidato.rank_reranking)+(candidato.selecionado?' · selecionado':' · fora do top-5 final')));valores(detalhes,{'Posição vetorial':candidato.rank_vetorial,'Similaridade vetorial':candidato.similaridade,'Score do reranker':candidato.score_reranker,'Posição após reranking':candidato.rank_reranking,'Selecionado':candidato.selecionado,'Fonte':candidato.fonte,'Páginas':String(candidato.pagina_inicio)+'–'+String(candidato.pagina_fim)});bloco(detalhes,'Texto do candidato avaliado',candidato.texto_recuperacao,false);secao.append(detalhes);}
if(Array.isArray(auditoria.tokens_pares)&&auditoria.tokens_pares.length){const tokens=criar('details');tokens.append(criar('summary','Tokens e truncamento dos pares'));bloco(tokens,'Contagem registrada',JSON.stringify(auditoria.tokens_pares,null,2));secao.append(tokens);}
}
function cartao(r){const cartao_arquitetura=criar('article',null,'cartao');const cab=criar('div',null,'cabecalho_cartao');cab.append(criar('span',r.arquitetura==='RECUPERACAO'?'Recuperação':r.configuracao_experimental||r.variante_hyde||r.arquitetura,'etiqueta'));cab.append(criar('span',r.status||'Estado não registrado',r.status==='sucesso'?'etiqueta sucesso':'etiqueta erro'));cab.append(criar('h2',nomes_versao[r.versao_corpus]||r.versao_corpus||'Versão do corpus não registrada'));cab.append(criar('div',r.origem_arquivo,'subtitulo'));const corpo=criar('div',null,'corpo');cartao_arquitetura.append(cab,corpo);
const original=etapa(corpo,'Seção analisada');valores(original,{'Caderno':r.caderno,'Espécie de IG':r.especie_ig,'Seção':r.titulo_secao,'Requisitos':(r.requisitos_normativos||[]).join(', ')});bloco(original,'Conteúdo original da seção',r.conteudo_secao,false);bloco(original,'Consulta de recuperação construída pelo projeto',r.consulta_recuperacao,false);
valores(original,{'Configuração experimental':r.configuracao_experimental,'Composição da consulta':r.composicao_consulta});if(r.arquitetura==='A1'&&r.consulta_direta)bloco(original,'Consulta direta selecionada para o embedding',r.consulta_direta,false);
if(r.registro_reutilizado||r.hipotese_reutilizada)corpo.append(criar('p',r.registro_reutilizado?'Resultado reaproveitado de execução anterior. As operações desta rodada não representam uma nova geração.':'Hipótese reaproveitada. Não houve nova chamada HyDE nesta rodada; o prompt e a resposta abaixo pertencem à geração de origem.','atencao'));
if(r.arquitetura==='A2'){
const hyde=etapa(corpo,'1. Geração da hipótese HyDE');
valores(hyde,{'Variante':r.variante_hyde,'Composição da consulta HyDE':r.composicao_consulta_hyde,'Versão de prompt selecionada':r.versao_prompt_hyde});
if(r.composicao_hyde_inferida_do_historico)hyde.append(criar('p','Composição completa inferida do contrato histórico; o prompt exibido permanece o texto salvo na execução.','nota'));
const origens={execucao_atual:'Chamada documentada nesta execução',hipotese_reutilizada:'Geração de origem da hipótese reutilizada',execucao_anterior:'Chamada histórica de execução anterior',nao_registrado:'Prompt não registrado; não foi reconstruído'};
hyde.append(criar('p',origens[r.origem_prompt],'nota'));
if(r.prompt_hyde){
bloco(hyde,r.provedor_hyde==='groq'?'Instruções de sistema — messages[system]':'Instruções de sistema — system_instruction',r.prompt_hyde.instrucoes,false);
bloco(hyde,r.provedor_hyde==='groq'?'Entrada enviada à LLM — messages[user]':'Entrada enviada à LLM — contents',r.prompt_hyde.entrada);
valores(hyde,{'Versão do prompt':r.prompt_hyde.versao});
}else{hyde.append(criar('p','O arquivo não preserva o prompt HyDE desta chamada.','nota'));bloco(hyde,'Consulta HyDE preparada no fluxo, quando registrada',r.consulta_hyde);}
valores(hyde,{'Provedor registrado':r.provedor_hyde,'Modelo registrado':r.modelo_hyde,'Temperatura':r.parametros_hyde.temperatura,'Limite de saída':r.parametros_hyde.limite_tokens_saida,'Estado da chamada':r.uso_hyde.status});
if(r.provedor_hyde_inferido_do_historico)hyde.append(criar('p','Provedor Gemini inferido do contrato histórico, anterior ao campo explícito de provedor.','nota'));
bloco(hyde,'Resposta literal da chamada HyDE selecionada',r.resposta_hyde);
if(r.hipotese_hyde!==r.resposta_hyde)bloco(hyde,'Hipótese registrada no fluxo',r.hipotese_hyde);
const uso=criar('details');uso.append(criar('summary','Consumo e tempo da chamada de origem'));
valores(uso,{'Tokens de entrada':r.uso_hyde.tokens_entrada,'Tokens de saída':r.uso_hyde.tokens_saida,'Tokens de pensamento':r.uso_hyde.tokens_pensamento,'Tokens totais':r.uso_hyde.tokens_total,'Latência (ms)':r.uso_hyde.latencia_ms});hyde.append(uso);
}
const emb=etapa(corpo,r.arquitetura==='A2'?'2. Texto da busca transformado em embedding':'Texto da busca transformado em embedding');bloco(emb,'Texto efetivo da busca — entrada do BGE-M3',r.texto_efetivo_busca);valores(emb,{'Tokens da consulta no BGE':r.tokens_consulta_bge});const base=r.arquitetura==='A2'?r.hipotese_hyde:(r.consulta_direta||r.consulta_recuperacao);if(r.texto_efetivo_busca!==null&&r.texto_efetivo_busca!==undefined){emb.append(criar('p',r.texto_efetivo_busca===base?(r.arquitetura==='A2'?'O texto do embedding coincide exatamente com a hipótese registrada.':'O texto do embedding coincide exatamente com a consulta registrada.'):'O texto efetivo difere da representação esperada para esta arquitetura. Confira os valores registrados.','nota'));}if(r.status!=='sucesso')emb.append(criar('p','Em uma falha, texto ou prompt registrados podem ter sido apenas preparados; sua presença não comprova que a etapa terminou.','atencao'));
montar_reranking(corpo,r);montar_retentativas(corpo,r);const metr=etapa(corpo,'Resultado e gabarito');montar_metricas(metr,r);tabela_referencias(metr,r);const chunks=etapa(corpo,'Chunks recuperados, na ordem da busca');montar_chunks(chunks,r);const rast=etapa(corpo,'Execução e falhas');valores(rast,{'Caso':r.case_id,'Run ID':r.run_id,'Executado em UTC':r.executado_em_utc,'Chamadas LLM no registro':r.llm_calls,'Etapa da falha':r.etapa_erro,'Categoria da falha':r.categoria_erro,'Índice vetorial':r.identificador_indice});if(r.latencias)for(const [chave,valor] of Object.entries(r.latencias))rast.append(criar('p',chave+': '+desconhecido(valor)+' ms','nota'));if(r.errors.length)bloco(rast,'Erros registrados',r.errors.join('\n'));return cartao_arquitetura;}
const casos=Array.from(new Set(registros.map(r=>r.case_id)));
function atualizar_opcoes(){const anterior=seletor.value;const termo=busca.value.toLocaleLowerCase('pt-BR');limpar(seletor);for(const id of casos){const fontes=registros.filter(r=>r.case_id===id);const r=fontes[0];const titulo=id+' · '+(r.caderno||'Caderno não registrado')+' · '+(r.titulo_secao||'Seção não registrada');if(titulo.toLocaleLowerCase('pt-BR').includes(termo)){const op=criar('option',titulo);op.value=id;seletor.append(op);}}if(Array.from(seletor.options).some(o=>o.value===anterior))seletor.value=anterior;mostrar();}
function mostrar(){limpar(painel);const escolhidos=registros.filter(r=>r.case_id===seletor.value);if(!escolhidos.length)painel.append(criar('div',registros.length?'Nenhum caso corresponde à busca.':'Aguardando o primeiro caso. Atualize o arquivo após sua conclusão.','vazio'));for(const r of escolhidos)painel.append(cartao(r));const resumo=document.getElementById('resumo');limpar(resumo);for(const texto of [casos.length+' casos disponíveis',registros.length+' registros',escolhidos.length+' visões neste caso','Atualizado em UTC: '+dados.gerado_em_utc])resumo.append(criar('span',texto,'etiqueta'));}
const fontes=document.getElementById('fontes');for(const f of dados.fontes){fontes.append(criar('p',f.arquivo,'origem'));if(f.sha256)fontes.append(criar('p','SHA-256: '+f.sha256,'origem'));}
busca.addEventListener('input',atualizar_opcoes);seletor.addEventListener('change',mostrar);document.getElementById('atualizar').addEventListener('click',()=>location.reload());atualizar_opcoes();
</script>
</body></html>'''


if __name__ == "__main__":
    principal()
