"""Comparação offline 2 × 2: arquitetura e curadoria são fatores separados."""

import argparse
import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

from iguia_ai.catalogo_requisitos import RequisitoNormativo
from iguia_ai.experimentos.comparar_recuperacao import (
    _agregar, _carregar_registros, _comparacao_pareada, _controle_recuperacao,
    _formatar, _hash_valido, _mapear,
)
from iguia_ai.experimentos.metricas_ranking import METRICAS_RANKING
from iguia_ai.experimentos.estado_experimento import (
    configuracoes_hyde_compativeis, obter_composicao_hyde, obter_configuracao_experimental,
    obter_provedor_hyde, obter_versao_prompt_hyde,
    obter_configuracao_reranking,
    validar_chamadas_hyde, validar_consulta_hyde_registrada, validar_documentacao_retentativas,
)


CONDICOES = ("a1_original", "a2_original", "a1_curado", "a2_curado")
# O carregador e os executores podem ganhar guardas de versão. O algoritmo
# e os textos que representam a solicitação e os documentos permanecem fixos.
CODIGO_CONTROLADO = (
    "catalogo_requisitos.py", "solicitacoes.py", "recuperacao/consulta.py",
    "embeddings/bge.py", "recuperacao/recuperador.py", "recuperacao/indice.py",
    "recuperacao/pgvector.py",
    "geracao/cliente.py", "geracao/gemini.py",
)
CODIGO_GROQ_CONTROLADO = (
    "geracao/groq.py", "geracao/provedores.py", "configuracao/groq.py", "configuracao/llm.py",
)
CONFIGURACAO_VARIAVEL = frozenset({"arquivo_chunks", "diretorio_indice", "curadoria", "versao_corpus"})
LIMITACOES = (
    "Curadoria formulada após examinar o baseline: os mesmos 36 casos são avaliação exploratória; reservar casos independentes para validação final.",
    "Preservar referências do gabarito é controle de integridade, não evidência independente de relevância nem de superioridade; a proteção de IDs deve ser declarada.",
    "Arquitetura e corpus são fatores diferentes. Δ curado − original não é melhora atribuível à arquitetura HyDE.",
    "Gabarito, prioridades e transcrições exigem revisão humana; a rodada de 36 possui 24 transcrições sinalizadas. O resumo informa a contagem efetiva dos arquivos.",
    "nDCG usa ganhos lineares provisórios da ordem do gabarito; não substitui relevância graduada validada.",
    "Seções do mesmo caderno não são observações independentes; grupos por requisito se sobrepõem e não devem ser somados.",
    "Hipóteses reutilizadas não medem uma nova geração A2: consumo original permanece em hyde_origem e latências atuais não estimam A2 sem cache.",
    "Novas gerações podem produzir hipóteses diferentes mesmo com temperatura zero; nesse caso o efeito observado não isola perfeitamente a mudança do corpus.",
    "Falhas técnicas têm métricas null; o contraste principal utiliza apenas casos com sucesso nas quatro condições, sem atribuir zero a erros.",
    "Sem custos monetários, inferência causal, significância estatística ou avaliação de geração final/faithfulness nesta comparação.",
)


def _configuracao_controlada(registro: dict) -> dict:
    configuracao = registro["proveniencia"]["configuracao_recuperacao"]
    obrigatorios = {"modelo_embeddings", "revisao_modelo", "dispositivo", "tamanho_lote", "top_k"}
    if obrigatorios - configuracao.keys():
        raise ValueError("A configuração deve registrar BGE, revisão, dispositivo, lote e top_k.")
    if configuracao["modelo_embeddings"] != "BAAI/bge-m3" or configuracao["top_k"] != 5:
        raise ValueError("O experimento controlado exige BGE-M3 e top_k=5.")
    return {chave: valor for chave, valor in configuracao.items() if chave not in CONFIGURACAO_VARIAVEL}


def _controle_corpus(registro: dict, *, curado: bool) -> dict:
    proveniencia = registro["proveniencia"]
    hashes = proveniencia["hashes_entrada_sha256"]
    hash_origem = proveniencia.get("hash_corpus_origem_sha256", hashes["corpus"])
    _hash_valido(hash_origem, "hash_corpus_origem_sha256")
    versao = proveniencia.get("versao_corpus", "corpus_original_v1")
    curadoria = proveniencia.get("curadoria")
    if curado:
        if not isinstance(curadoria, dict) or not curadoria:
            raise ValueError("O corpus curado deve registrar a curadoria verificada na proveniência.")
        _hash_valido(curadoria.get("hash_manifesto_sha256"), "curadoria.hash_manifesto_sha256")
        if not isinstance(curadoria.get("perfil"), str) or not curadoria["perfil"].strip():
            raise ValueError("A curadoria deve identificar o perfil selecionado.")
        if not isinstance(versao, str) or not versao.strip() or versao == "corpus_original_v1":
            raise ValueError("O corpus curado deve possuir versão explícita diferente da original.")
        if curadoria.get("versao_corpus") != versao:
            raise ValueError("A versão do manifesto difere da versão do corpus registrada.")
        if curadoria.get("hash_corpus_origem_sha256") != hash_origem:
            raise ValueError("A origem declarada na curadoria difere da proveniência.")
    elif curadoria or versao != "corpus_original_v1" or hash_origem != hashes["corpus"]:
        raise ValueError("O baseline deve representar corpus_original_v1, sem curadoria.")
    return {
        **_controle_recuperacao(registro), "versao_corpus": versao,
        "hash_corpus_origem_sha256": hash_origem, "curadoria": curadoria,
    }


def _validar_documentacao_hyde(registro: dict) -> tuple[str | None, dict | None]:
    validar_consulta_hyde_registrada(registro)
    hipotese = registro["hipotese_hyde"]
    if hipotese is None:
        if registro["status"] == "sucesso":
            raise ValueError("A2 bem-sucedida precisa da hipótese documentada.")
        return None, None
    if not isinstance(hipotese, str) or not hipotese.strip():
        raise ValueError("A hipótese documentada deve ser um texto não vazio.")
    origem = registro.get("hyde_origem")
    chamadas = registro.get("chamadas_llm", [])
    configuracao = registro["proveniencia"]["configuracao_hyde"]
    if registro["hipotese_reutilizada"] or registro["registro_reutilizado"]:
        if registro["llm_calls"] != 0 or chamadas:
            raise ValueError("Uma hipótese reutilizada não deve representar nova chamada LLM.")
        if not isinstance(origem, dict) or origem.get("hipotese_hyde") != hipotese:
            raise ValueError("A hipótese em cache precisa preservar seu texto e origem de geração.")
        if not configuracoes_hyde_compativeis(origem.get("configuracao_hyde"), configuracao):
            raise ValueError("A configuração da hipótese em cache difere da atual.")
        chamadas = origem.get("chamadas_llm")
    documentacao = (origem or {}).get("retentativas") if registro["hipotese_reutilizada"] or registro["registro_reutilizado"] else registro.get("retentativas")
    if isinstance(chamadas, list) and len(chamadas) > 1:
        validar_documentacao_retentativas(documentacao, chamadas)
    chamada = validar_chamadas_hyde(
        chamadas, hipotese=hipotese, exigir_sucesso=True,
        permitir_retentativas=isinstance(documentacao, dict),
        parametros=configuracao.get("parametros_geracao"), provedor=obter_provedor_hyde(configuracao),
    )
    modelo = chamada.get("modelo")
    if not isinstance(modelo, str) or not modelo.strip():
        raise ValueError("A chamada HyDE deve preservar o nome do modelo resolvido pelo provedor.")
    # O SDK pode resolver um alias configurado para uma revisão concreta.
    return modelo, {campo: valor for campo, valor in chamada["prompt"].items() if campo != "entrada"}


def _renomear_contraste(dados: dict, primeiro: str, segundo: str) -> dict:
    nomes = {
        "media_a1": f"media_{primeiro}", "media_a2": f"media_{segundo}",
        "diferenca_absoluta_a2_a1": f"diferenca_absoluta_{segundo}_{primeiro}",
        "a1": primeiro, "a2": segundo,
    }
    def substituir(valor):
        if isinstance(valor, dict):
            return {nomes.get(chave, chave): substituir(item) for chave, item in valor.items()}
        return valor
    resultado = substituir(dados)
    resultado["criterio"] = "Mesmos casos com sucesso nas quatro condições; métricas sem referências ficam fora das médias."
    resultado["sentido_diferenca"] = f"{segundo} - {primeiro}"
    return resultado


def _efeitos(mapas: dict, identificadores: list[str]) -> dict:
    selecionados = [identificador for identificador in identificadores
                    if all(mapa[identificador]["status"] == "sucesso" for mapa in mapas.values())]
    def contraste(esquerda, direita, primeiro, segundo):
        pares = [(mapas[esquerda][identificador], mapas[direita][identificador]) for identificador in selecionados]
        return _renomear_contraste(_comparacao_pareada(pares), primeiro, segundo)
    return {
        "quantidade_casos": len(identificadores), "case_ids_quatro_sucessos": selecionados,
        "quantidade_quatro_sucessos": len(selecionados),
        "arquitetura": {
            corpus: contraste(f"a1_{corpus}", f"a2_{corpus}", "a1", "a2")
            for corpus in ("original", "curado")
        },
        "corpus": {
            arquitetura.upper(): contraste(f"{arquitetura}_original", f"{arquitetura}_curado", "original", "curado")
            for arquitetura in ("a1", "a2")
        },
    }


def comparar_condicoes(registros: dict[str, list[dict]]) -> dict:
    """Valida as quatro condições e compara somente observações disponíveis em disco."""
    if set(registros) != set(CONDICOES):
        raise ValueError(f"São necessárias exatamente as condições {CONDICOES}.")
    mapas = {nome: _mapear(registros[nome], nome[:2].upper()) for nome in CONDICOES}
    ids = sorted(mapas[CONDICOES[0]])
    if any(set(mapa) != set(ids) for mapa in mapas.values()):
        raise ValueError("As quatro condições devem conter exatamente os mesmos case_id, inclusive falhas.")
    controles = {}
    for corpus in ("original", "curado"):
        controles[corpus] = _controle_corpus(mapas[f"a1_{corpus}"][ids[0]], curado=corpus == "curado")
        for nome in (f"a1_{corpus}", f"a2_{corpus}"):
            for registro in mapas[nome].values():
                if _controle_corpus(registro, curado=corpus == "curado") != controles[corpus]:
                    raise ValueError(f"O corpus {corpus} mistura índice, configuração, assinatura, hashes ou curadoria.")
    original, curado = controles["original"], controles["curado"]
    if curado["hash_corpus_origem_sha256"] != original["hash_corpus_origem_sha256"]:
        raise ValueError("O corpus curado não deriva do baseline congelado.")
    if (
        curado["hashes_entrada_sha256"]["corpus"] == original["hashes_entrada_sha256"]["corpus"]
        or curado["identificador_indice_pgvector"] == original["identificador_indice_pgvector"]
        or curado["assinatura_recuperacao"] == original["assinatura_recuperacao"]
    ):
        raise ValueError("Os fatores corpus devem possuir hashes, índices e assinaturas independentes.")
    referencia = mapas["a1_original"][ids[0]]
    configuracao = _configuracao_controlada(referencia)
    codigo = referencia["proveniencia"].get("hashes_codigo_sha256", {})
    hyde = mapas["a2_original"][ids[0]]["proveniencia"]["configuracao_hyde"]
    composicao_hyde = obter_composicao_hyde(hyde)
    versao_hyde = obter_versao_prompt_hyde(hyde)
    identidade_a1 = obter_configuracao_experimental(referencia)
    identidade_a2 = obter_configuracao_experimental(mapas["a2_original"][ids[0]])
    codigo_controlado = CODIGO_CONTROLADO + (CODIGO_GROQ_CONTROLADO if obter_provedor_hyde(hyde) == "groq" else ())
    for nome in codigo_controlado:
        _hash_valido(codigo.get(nome), f"hashes_codigo_sha256.{nome}")
    modelos_hyde = {"a2_original": {}, "a2_curado": {}}
    prompt_controlado = None
    for nome, mapa in mapas.items():
        for registro in mapa.values():
            proveniencia = registro["proveniencia"]
            identidade_esperada = identidade_a2 if nome.startswith("a2") else identidade_a1
            if obter_configuracao_experimental(registro) != identidade_esperada:
                raise ValueError("A composição da consulta ou versão do prompt difere entre corpora.")
            base_reranking = mapas["a2_original" if nome.startswith("a2") else "a1_original"][ids[0]]
            if obter_configuracao_reranking(registro) != obter_configuracao_reranking(base_reranking):
                raise ValueError("Modelo, revisao ou candidatos do reranker diferem entre corpora.")
            for campo in ("casos", "referencias"):
                if proveniencia["hashes_entrada_sha256"][campo] != referencia["proveniencia"]["hashes_entrada_sha256"][campo]:
                    raise ValueError(f"Hash de {campo} mudou entre as condições.")
            if _configuracao_controlada(registro) != configuracao:
                raise ValueError("Configuração de BGE, top-k ou outro parâmetro controlado mudou entre corpora.")
            atual = proveniencia.get("hashes_codigo_sha256", {})
            if any(atual.get(arquivo) != codigo[arquivo] for arquivo in codigo_controlado):
                raise ValueError("Código de consulta, catálogo, embeddings, buscador ou prompt mudou entre condições.")
            if nome.startswith("a2"):
                if not configuracoes_hyde_compativeis(proveniencia["configuracao_hyde"], hyde):
                    raise ValueError("Provedor, modelo, prompt, composição ou configuração HyDE diferem entre condições.")
                modelo, prompt = _validar_documentacao_hyde(registro)
                modelos_hyde[nome][registro["case_id"]] = modelo
                if prompt is not None:
                    if prompt_controlado is not None and prompt != prompt_controlado:
                        raise ValueError("As instruções ou a versão do prompt HyDE diferem entre condições.")
                    prompt_controlado = prompt
    divergencias_hipotese, caches = [], []
    linhas = []
    for identificador in ids:
        base = mapas["a1_original"][identificador]
        for mapa in mapas.values():
            for campo in ("solicitacao", "origem", "consulta_recuperacao", "reference_context_ids"):
                if mapa[identificador][campo] != base[campo]:
                    raise ValueError(f"Caso {identificador}: {campo} mudou entre condições.")
        hipoteses = [mapas[f"a2_{corpus}"][identificador]["hipotese_hyde"] for corpus in ("original", "curado")]
        iguais = hipoteses[0] is not None and hipoteses[0] == hipoteses[1]
        if all(hipoteses) and not iguais:
            divergencias_hipotese.append(identificador)
        if any(mapas["a2_curado"][identificador][campo] for campo in ("hipotese_reutilizada", "registro_reutilizado")):
            caches.append(identificador)
            if mapas["a2_curado"][identificador].get("reutilizacao_hipotese_entre_corpus") and not iguais:
                raise ValueError("A hipótese curada declarada como reutilizada difere da hipótese baseline do mesmo caso.")
        solicitacao = base["solicitacao"]
        linha = {
            "case_id": identificador, "caderno": solicitacao["caderno"]["titulo"],
            "especie_ig": solicitacao["caderno"]["especie_ig"], "titulo_secao": solicitacao["secao"]["titulo"],
            "requisitos_normativos": solicitacao["secao"]["requisitos_normativos"],
            "reference_context_ids": base["reference_context_ids"],
            "quatro_sucessos": all(mapa[identificador]["status"] == "sucesso" for mapa in mapas.values()),
            "hipoteses_a2_identicas": iguais,
            "composicao_consulta_hyde": composicao_hyde,
            "variante_hyde": identidade_a2,
            "configuracao_experimental_a1": identidade_a1,
            "versao_prompt_hyde": versao_hyde,
        }
        for nome, mapa in mapas.items():
            registro = mapa[identificador]
            linha[f"status_{nome}"] = registro["status"]
            linha[f"errors_{nome}"] = registro["errors"]
            linha[f"retrieved_context_ids_{nome}"] = registro["retrieved_context_ids"]
            linha[f"posicoes_referencias_{nome}"] = registro["metricas"]["posicoes_referencias"] if registro["metricas"] else None
            for metrica in METRICAS_RANKING:
                linha[f"{metrica}_{nome}"] = registro["metricas"][metrica] if registro["metricas"] else None
        for metrica in METRICAS_RANKING:
            for fator, grupos in (("arquitetura", ("original", "curado")), ("corpus", ("a1", "a2"))):
                for grupo in grupos:
                    esquerda, direita = ((f"a1_{grupo}", f"a2_{grupo}") if fator == "arquitetura"
                                          else (f"{grupo}_original", f"{grupo}_curado"))
                    a, b = linha[f"{metrica}_{esquerda}"], linha[f"{metrica}_{direita}"]
                    linha[f"delta_{metrica}_{fator}_{grupo}"] = b - a if a is not None and b is not None else None
        linhas.append(linha)
    base = mapas["a1_original"]
    def grupo(selecionados):
        return {
            "condicoes": {nome: _agregar([mapa[identificador] for identificador in selecionados]) for nome, mapa in mapas.items()},
            "efeitos_pareados": _efeitos(mapas, selecionados),
        }
    resumo = {
        "versao_comparacao": 1, "quantidade_casos": len(ids),
        "controle_experimental": {"corpora": controles, "configuracao_constante": configuracao,
                                    "hashes_codigo_controlado_sha256": {nome: codigo[nome] for nome in codigo_controlado},
                                    "configuracao_hyde": hyde,
                                    "provedor_hyde": obter_provedor_hyde(hyde),
                                    "provedor_hyde_inferido_do_historico": "provedor" not in hyde,
                                    "composicao_consulta_hyde": composicao_hyde,
                                    "variante_hyde": identidade_a2,
                                    "configuracao_experimental_a1": identidade_a1,
                                    "configuracao_experimental_a2": identidade_a2,
                                    "versao_prompt_hyde": versao_hyde,
                                    "composicao_hyde_inferida_do_historico": "composicao_consulta_hyde" not in hyde},
        **grupo(ids),
        "pareamento": {"mesmos_ids_nas_quatro_condicoes": True,
                       "casos_com_falha": {nome: [cid for cid in ids if mapa[cid]["status"] != "sucesso"] for nome, mapa in mapas.items()}},
        "hipoteses_hyde": {"case_ids_diferentes": divergencias_hipotese, "case_ids_cache_curado": caches,
                           "efeito_corpus_a2_com_hipotese_constante": not divergencias_hipotese,
                           "modelos_resolvidos_por_caso": modelos_hyde,
                           "case_ids_modelos_resolvidos_diferentes": [cid for cid in ids
                               if modelos_hyde["a2_original"][cid] is not None and modelos_hyde["a2_curado"][cid] is not None
                               and modelos_hyde["a2_original"][cid] != modelos_hyde["a2_curado"][cid]]},
        "conferencia_transcricao_pendente": [cid for cid in ids if base[cid]["origem"].get("necessita_conferencia_transcricao") is True],
        "por_especie_ig": {especie: grupo([cid for cid in ids if base[cid]["solicitacao"]["caderno"]["especie_ig"] == especie]) for especie in ("IP", "DO")},
        "por_caderno": {titulo: grupo([cid for cid in ids if base[cid]["solicitacao"]["caderno"]["titulo"] == titulo])
                        for titulo in sorted({registro["solicitacao"]["caderno"]["titulo"] for registro in base.values()})},
        "por_requisito_normativo": {requisito.value: grupo([cid for cid in ids if requisito.value in base[cid]["solicitacao"]["secao"]["requisitos_normativos"]]) for requisito in RequisitoNormativo},
        "limitacoes": list(LIMITACOES),
    }
    return {"resumo": resumo, "comparacoes": linhas}


def _relatorio_corpora(resumo: dict) -> str:
    linhas = ["# Comparação exploratória de arquitetura e curadoria do corpus", "",
              f"{resumo['quantidade_casos']} casos; quatro condições; top-k = 5. Leitura offline, sem novas buscas, embeddings ou chamadas LLM.", "",
              f"Contrastes principais: {resumo['efeitos_pareados']['quantidade_quatro_sucessos']} casos com sucesso nas quatro condições.",
              f"Transcrições sinalizadas: {len(resumo['conferencia_transcricao_pendente'])}.", "",
              f"Provedor HyDE: `{resumo['controle_experimental']['provedor_hyde']}`; modelo solicitado: `{resumo['controle_experimental']['configuracao_hyde'].get('modelo', 'não registrado')}`.", "",
              f"Variante HyDE: `{resumo['controle_experimental']['variante_hyde']}`; composição da entrada da LLM: `{resumo['controle_experimental']['composicao_consulta_hyde']}`.", "",
              f"Recuperação direta: `{resumo['controle_experimental']['configuracao_experimental_a1']}`; versão do prompt HyDE: `{resumo['controle_experimental']['versao_prompt_hyde']}`.", "",
              "## Condições individuais", "", "| Condição | Sucessos | Falhas | Recall@5 | MRR@5 |", "|---|---:|---:|---:|---:|"]
    for nome, agregado in resumo["condicoes"].items():
        linhas.append("| " + " | ".join(_formatar(x) for x in (
            nome, agregado["sucessos"], agregado["falhas"], agregado["metricas"]["recall_5"]["media"], agregado["metricas"]["mrr_5"]["media"],
        )) + " |")
    for fator, titulo in (("arquitetura", "Efeito descritivo da arquitetura: A2 − A1"), ("corpus", "Efeito descritivo do corpus: curado − original")):
        linhas += ["", "## " + titulo, "", "| Estrato | Métrica | N pareado | Primeiro | Segundo | Diferença |", "|---|---|---:|---:|---:|---:|"]
        a, b = ("a1", "a2") if fator == "arquitetura" else ("original", "curado")
        for nome, efeito in resumo["efeitos_pareados"][fator].items():
            for metrica, valores in efeito["metricas"].items():
                linhas.append("| " + " | ".join(_formatar(x) for x in (
                    nome, metrica, valores["quantidade_pares_avaliaveis"], valores[f"media_{a}"], valores[f"media_{b}"], valores[f"diferenca_absoluta_{b}_{a}"],
                )) + " |")
    hipoteses = resumo["hipoteses_hyde"]
    linhas += ["", "## Hipóteses, latência e consumo", "",
               f"Hipóteses diferentes entre corpora: {len(hipoteses['case_ids_diferentes'])}; cache curado: {len(hipoteses['case_ids_cache_curado'])}.",
               f"Modelos resolvidos pelo provedor diferentes: {len(hipoteses['case_ids_modelos_resolvidos_diferentes'])}. O alias solicitado permanece controlado; revisões resolvidas podem variar.",
               "Latências e tokens conhecidos, desconhecidos e de execuções novas estão separados por condição no resumo JSON. Cache não permite estimar uma nova geração A2; o uso original permanece em hyde_origem dos registros.", "",
               "## Proveniência", "", "```json", json.dumps(resumo["controle_experimental"], ensure_ascii=False, indent=2), "```", "",
               "## Limitações", "", *["- " + item for item in resumo["limitacoes"]], ""]
    return "\n".join(linhas)


def gerar_comparacao_corpora(
    a1_original: Path, a2_original: Path, a1_curado: Path, a2_curado: Path, diretorio_saida: Path,
) -> dict:
    """Cria CSV/JSON/Markdown em diretório novo; preserva os quatro arquivos-fonte."""
    caminhos = dict(zip(CONDICOES, map(Path, (a1_original, a2_original, a1_curado, a2_curado)), strict=True))
    diretorio_saida = Path(diretorio_saida)
    if diretorio_saida.exists():
        raise ValueError("O diretório de saída deve ser novo; resultados não serão sobrescritos.")
    if any(caminho.name.lower() == ".env" for caminho in caminhos.values()):
        raise ValueError("Credenciais não são arquivos de resultados experimentais.")
    hashes = {nome: hashlib.sha256(caminho.read_bytes()).hexdigest() for nome, caminho in caminhos.items()}
    comparacao = comparar_condicoes({nome: _carregar_registros(caminho) for nome, caminho in caminhos.items()})
    if hashes != {nome: hashlib.sha256(caminho.read_bytes()).hexdigest() for nome, caminho in caminhos.items()}:
        raise ValueError("Um resultado mudou durante a leitura; nenhum relatório foi salvo.")
    resumo = comparacao["resumo"]
    resumo["entradas_comparacao"] = {"caminhos": {nome: str(caminho) for nome, caminho in caminhos.items()}, "hashes_sha256": hashes}
    resumo["comparado_em_utc"] = datetime.now(timezone.utc).isoformat()
    memoria = io.StringIO(newline="")
    escritor = csv.DictWriter(memoria, fieldnames=list(comparacao["comparacoes"][0]))
    escritor.writeheader()
    for linha in comparacao["comparacoes"]:
        escritor.writerow({chave: json.dumps(valor, ensure_ascii=False) if isinstance(valor, (list, dict)) else valor for chave, valor in linha.items()})
    textos = {"comparacao_corpora.csv": memoria.getvalue(), "resumo_corpora.json": json.dumps(resumo, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
              "relatorio_corpora.md": _relatorio_corpora(resumo)}
    diretorio_saida.mkdir(parents=True, exist_ok=False)
    for nome, texto in textos.items():
        with (diretorio_saida / nome).open("x", encoding="utf-8", newline="") as arquivo:
            arquivo.write(texto)
    return {"arquivos": {nome: str(diretorio_saida / nome) for nome in textos}, "resumo": resumo}


def principal() -> None:
    argumentos = argparse.ArgumentParser(description="Compara A1/A2 × corpus original/curado offline.")
    for nome in CONDICOES:
        argumentos.add_argument("--" + nome.replace("_", "-"), type=Path, required=True)
    argumentos.add_argument("--diretorio-saida", type=Path, required=True)
    opcoes = argumentos.parse_args()
    try:
        resultado = gerar_comparacao_corpora(*(getattr(opcoes, nome) for nome in CONDICOES), opcoes.diretorio_saida)
    except (OSError, ValueError, KeyError, TypeError) as erro:
        argumentos.error(str(erro))
    print(json.dumps({"status": "comparacao_corpora_offline_concluida", "quantidade_casos": resultado["resumo"]["quantidade_casos"],
                      "quatro_sucessos": resultado["resumo"]["efeitos_pareados"]["quantidade_quatro_sucessos"],
                      "arquivos": resultado["arquivos"], "novas_chamadas_llm": 0}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    principal()
