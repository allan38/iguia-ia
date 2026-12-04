"""Proveniência, leitura e reutilização auditável das execuções experimentais."""

import hashlib
import json
from math import isfinite
import platform
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version
from uuid import uuid4

from iguia_ai.geracao.consulta_hyde import (
    construir_consulta_hyde, identificar_configuracao_experimental,
    validar_composicao_hyde, validar_versao_prompt_hyde,
)
from iguia_ai.geracao.prompts import construir_prompt_hyde
from iguia_ai.recuperacao.consulta import construir_consulta
from iguia_ai.solicitacoes import solicitacao_de_dados


ARQUIVOS_RECUPERACAO = (
    "catalogo_requisitos.py", "solicitacoes.py", "recuperacao/consulta.py",
    "embeddings/bge.py", "recuperacao/recuperador.py", "recuperacao/indice.py",
    "recuperacao/pgvector.py", "recuperacao/armazenamento.py",
)
HASHES_ENTRADA = ("casos", "referencias", "corpus", "configuracao", "metadados_indice")


def _json_canonico(objeto: object) -> str:
    try:
        return json.dumps(
            objeto, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
    except (TypeError, ValueError) as erro:
        raise ValueError("Os dados experimentais devem ser representáveis em JSON finito.") from erro


def hash_objeto(objeto: object) -> str:
    """Hash estável, independente da ordem das chaves e da indentação."""
    return hashlib.sha256(_json_canonico(objeto).encode("utf-8")).hexdigest()


def _hash_arquivo(caminho: Path) -> str:
    caminho = Path(caminho)
    if caminho.name.lower() == ".env":
        raise ValueError("O arquivo .env não pode integrar a proveniência experimental.")
    with caminho.open("rb") as arquivo:
        return hashlib.file_digest(arquivo, "sha256").hexdigest()


def _dados_publicos(objeto: object) -> object:
    if isinstance(objeto, Path):
        return str(objeto)
    if isinstance(objeto, dict):
        for chave in objeto:
            if not isinstance(chave, str):
                raise ValueError("A configuração pública deve possuir chaves textuais.")
            if chave.lower() in {
                "chave_api", "api_key", "gemini_api_key", "groq_api_key", "pgpassword", "senha", "password",
            }:
                raise ValueError("Credenciais não podem integrar a configuração pública.")
        return {chave: _dados_publicos(valor) for chave, valor in objeto.items()}
    if isinstance(objeto, (list, tuple)):
        return [_dados_publicos(valor) for valor in objeto]
    return objeto


def construir_proveniencia(
    configuracao: dict, caminhos: dict[str, Path], configuracao_hyde: dict | None,
    *, composicao_consulta: str | None = None, configuracao_reranking: dict | None = None,
) -> dict:
    """Não abre serviços: registra somente insumos e configuração sem credenciais."""
    from iguia_ai.recuperacao.pgvector import calcular_identificador_indice

    ausentes = set(HASHES_ENTRADA) - caminhos.keys()
    if ausentes:
        raise ValueError(f"Caminhos de proveniência ausentes: {sorted(ausentes)}.")
    # Valida todos os caminhos antes de ler qualquer arquivo.
    if any(Path(caminho).name.lower() == ".env" for caminho in caminhos.values()):
        raise ValueError("O arquivo .env não pode integrar a proveniência experimental.")
    configuracao_publica = _dados_publicos(configuracao)
    hyde_publico = _dados_publicos(configuracao_hyde)
    reranking_publico = _validar_configuracao_reranking(_dados_publicos(configuracao_reranking))
    composicao = validar_composicao_hyde(
        composicao_consulta if composicao_consulta is not None
        else obter_composicao_hyde(hyde_publico) or "completa"
    )
    if hyde_publico is not None and composicao != obter_composicao_hyde(hyde_publico):
        raise ValueError("A composição da consulta diverge da configuração HyDE.")
    identificar_configuracao_experimental(
        "A2" if hyde_publico is not None else "A1", composicao,
        obter_versao_prompt_hyde(hyde_publico) or "1",
    )
    hashes = {nome: _hash_arquivo(caminho) for nome, caminho in caminhos.items()}
    metadados = json.loads(Path(caminhos["metadados_indice"]).read_text(encoding="utf-8-sig"))
    raiz = Path(__file__).resolve().parents[1]
    # Inclui a infraestrutura experimental sem alterar a assinatura da busca de produção.
    arquivos = set(ARQUIVOS_RECUPERACAO)
    for diretorio in ("experimentos", "geracao", "configuracao", "reranking"):
        arquivos.update(str(caminho.relative_to(raiz)).replace("\\", "/") for caminho in (raiz / diretorio).glob("*.py"))
    hashes_codigo = {nome: _hash_arquivo(raiz / nome) for nome in sorted(arquivos)}
    identificador_indice = calcular_identificador_indice(metadados)
    dados_assinatura = {
        "hashes_entrada_sha256": {nome: hashes[nome] for nome in ("corpus", "configuracao", "metadados_indice")},
        "hashes_codigo_sha256": {nome: hashes_codigo[nome] for nome in ARQUIVOS_RECUPERACAO},
        "configuracao_recuperacao": configuracao_publica,
        "identificador_indice_pgvector": identificador_indice,
    }
    curadoria = None
    if "curadoria" in configuracao:
        from iguia_ai.experimentos.curadoria_corpus import validar_versao_curada

        validar_versao_curada(configuracao)
        curadoria = _dados_publicos(configuracao["curadoria"])
        dados_assinatura["curadoria"] = curadoria
    assinatura = hash_objeto(dados_assinatura)
    versoes = {}
    for nome in ("numpy", "sentence-transformers", "torch", "transformers", "psycopg", "google-genai", "groq", "FlagEmbedding"):
        try:
            versoes[nome] = version(nome)
        except PackageNotFoundError:
            versoes[nome] = None
    proveniencia = {
        "versao_registro": 3,
        "hashes_entrada_sha256": hashes,
        "hashes_codigo_sha256": hashes_codigo,
        "configuracao_recuperacao": configuracao_publica,
        "assinatura_recuperacao": assinatura,
        "identificador_indice_pgvector": identificador_indice,
        "configuracao_hyde": hyde_publico,
        "composicao_consulta": composicao,
        "configuracao_reranking": reranking_publico,
        "provedor_llm": obter_provedor_hyde(hyde_publico),
        "versao_corpus": metadados.get("versao_corpus", "corpus_original_v1"),
        "hash_corpus_origem_sha256": (
            curadoria["hash_corpus_origem_sha256"] if curadoria else hashes["corpus"]
        ),
        "curadoria": curadoria,
        "versao_python": platform.python_version(),
        "versoes_bibliotecas": versoes,
    }
    proveniencia["assinatura_pipeline"] = _calcular_assinatura_pipeline(proveniencia)
    return proveniencia


def _validar_configuracao_reranking(configuracao):
    """Normaliza ausencia historica e valida os controles publicos do reranker."""
    if configuracao is None:
        return None
    if not isinstance(configuracao, dict) or not isinstance(configuracao.get("habilitado"), bool):
        raise ValueError("A configuracao de reranking deve informar habilitado booleano.")
    if not configuracao["habilitado"]:
        return None
    for campo in ("modelo", "revisao", "dispositivo", "backend", "truncamento"):
        if campo not in configuracao or not configuracao[campo]:
            raise ValueError(f"A configuracao de reranking deve informar {campo}.")
    revisao = configuracao["revisao"]
    if not isinstance(revisao, str) or len(revisao) != 40 or any(c not in "0123456789abcdef" for c in revisao):
        raise ValueError("A revisao do reranker deve ser um commit SHA de 40 caracteres.")
    for campo in ("tamanho_lote", "limite_tokens", "limite_tokens_consulta", "quantidade_candidatos", "quantidade_final"):
        valor = configuracao.get(campo)
        if isinstance(valor, bool) or not isinstance(valor, int) or valor <= 0:
            raise ValueError(f"{campo} deve ser inteiro positivo no reranking.")
    if configuracao["quantidade_final"] != 5 or configuracao["quantidade_candidatos"] < 5:
        raise ValueError("O reranking deve selecionar cinco resultados dentre pelo menos cinco candidatos.")
    if configuracao.get("campo_documento") != "texto_recuperacao" or configuracao.get("normalizar_scores") is not False:
        raise ValueError("O reranking utiliza texto_recuperacao e scores sem normalizacao.")
    return configuracao


def obter_configuracao_reranking(registro: dict) -> dict | None:
    """Le configuracao explicita e impede contradicoes com a proveniencia."""
    configuracoes = [_validar_configuracao_reranking(dados["configuracao_reranking"])
                     for dados in (registro, registro.get("proveniencia") or {})
                     if "configuracao_reranking" in dados]
    if configuracoes and any(not _iguais(valor, configuracoes[0]) for valor in configuracoes[1:]):
        raise ValueError("As configuracoes de reranking divergem entre registro e proveniencia.")
    return configuracoes[0] if configuracoes else None


def _calcular_assinatura_pipeline(proveniencia: dict) -> str:
    hyde = proveniencia.get("configuracao_hyde")
    if hyde is not None:
        hyde = {**hyde, "provedor": obter_provedor_hyde(hyde),
                "composicao_consulta_hyde": obter_composicao_hyde(hyde),
                "versao_prompt_hyde": obter_versao_prompt_hyde(hyde)}
    cfg = _validar_configuracao_reranking(proveniencia.get("configuracao_reranking"))
    codigo = {nome: valor for nome, valor in proveniencia.get("hashes_codigo_sha256", {}).items()
              if cfg and (nome.startswith("reranking/") or nome == "configuracao/reranking.py")}
    return hash_objeto({"assinatura_recuperacao": proveniencia.get("assinatura_recuperacao"),
                        "composicao_consulta": proveniencia.get("composicao_consulta", obter_composicao_hyde(hyde) or "completa"),
                        "configuracao_hyde": hyde, "configuracao_reranking": cfg,
                        "hashes_codigo_reranking_sha256": codigo})


def carregar_registros(caminho: Path) -> dict[str, dict]:
    """Lê resultados JSONL sem permitir perda silenciosa de case_id repetido."""
    registros = {}
    with Path(caminho).open(encoding="utf-8-sig") as arquivo:
        for numero, linha in enumerate(arquivo, 1):
            if not linha.strip():
                continue
            try:
                registro = json.loads(linha)
                _json_canonico(registro)
            except (json.JSONDecodeError, ValueError) as erro:
                raise ValueError(f"Resultado JSON inválido em {caminho}, linha {numero}.") from erro
            if not isinstance(registro, dict):
                raise ValueError(f"O resultado da linha {numero} deve ser um objeto JSON.")
            identificador = registro.get("case_id")
            if not isinstance(identificador, str) or not identificador.strip():
                raise ValueError(f"O resultado da linha {numero} deve informar case_id textual.")
            if identificador in registros:
                raise ValueError(f"case_id repetido nos resultados: {identificador}.")
            registros[identificador] = registro
    if not registros:
        raise ValueError("O arquivo de resultados não contém registros.")
    return registros


def _iguais(primeiro: object, segundo: object) -> bool:
    return _json_canonico(primeiro) == _json_canonico(segundo)


def obter_provedor_hyde(configuracao: dict | None) -> str | None:
    """Identifica o provedor; registros anteriores à seleção usavam somente Gemini."""
    if configuracao is None:
        return None
    if not isinstance(configuracao, dict):
        raise ValueError("A configuração pública HyDE deve ser um objeto JSON.")
    provedor = configuracao.get("provedor", "gemini")
    if provedor not in ("gemini", "groq"):
        raise ValueError("O provedor HyDE deve ser gemini ou groq.")
    return provedor


def configuracoes_hyde_compativeis(primeira: dict | None, segunda: dict | None) -> bool:
    """Normaliza as identidades históricas de provedor e composição, sem mudar parâmetros."""
    if primeira is None or segunda is None:
        return primeira is None and segunda is None
    return _iguais(
        {**primeira, "provedor": obter_provedor_hyde(primeira),
         "composicao_consulta_hyde": obter_composicao_hyde(primeira),
         "versao_prompt_hyde": obter_versao_prompt_hyde(primeira)},
        {**segunda, "provedor": obter_provedor_hyde(segunda),
         "composicao_consulta_hyde": obter_composicao_hyde(segunda),
         "versao_prompt_hyde": obter_versao_prompt_hyde(segunda)},
    )


def obter_composicao_hyde(configuracao: dict | None) -> str | None:
    """Registros sem composição explícita usavam a consulta completa."""
    if configuracao is None:
        return None
    if not isinstance(configuracao, dict):
        raise ValueError("A configuração HyDE deve ser um objeto JSON.")
    return validar_composicao_hyde(configuracao.get("composicao_consulta_hyde", "completa"))


def obter_versao_prompt_hyde(configuracao: dict | None) -> str | None:
    """Configurações históricas sem versão explícita utilizavam o prompt 1."""
    if configuracao is None:
        return None
    if not isinstance(configuracao, dict):
        raise ValueError("A configuração HyDE deve ser um objeto JSON.")
    return validar_versao_prompt_hyde(configuracao.get("versao_prompt_hyde", "1"))


def obter_composicao_consulta(registro: dict) -> str:
    """Lê a composição de A1 ou A2 sem alterar os registros históricos."""
    proveniencia = registro.get("proveniencia") or {}
    valores = [validar_composicao_hyde(dados["composicao_consulta"])
               for dados in (registro, proveniencia) if "composicao_consulta" in dados]
    arquitetura = registro.get("arquitetura", registro.get("architecture"))
    if arquitetura in ("A2", "A2_HYDE"):
        valores.append(obter_composicao_registro_hyde(registro))
    if len(set(valores)) > 1:
        raise ValueError("As composições da consulta divergem entre registro e proveniência.")
    return valores[0] if valores else "completa"


def _obter_versao_registro_hyde(registro: dict) -> str:
    proveniencia = registro.get("proveniencia") or {}
    configuracoes = [valor for valor in (
        registro.get("configuracao_hyde"), proveniencia.get("configuracao_hyde"),
        registro.get("configuracao_llm"),
    ) if valor is not None]
    valores = [obter_versao_prompt_hyde(configuracao) for configuracao in configuracoes]
    valores.extend(validar_versao_prompt_hyde(dados["versao_prompt_hyde"])
                   for dados in (registro, proveniencia) if "versao_prompt_hyde" in dados)
    if len(set(valores)) > 1:
        raise ValueError("As versões do prompt HyDE divergem da configuração documentada.")
    return valores[0] if valores else "1"


def obter_configuracao_base(registro: dict) -> str:
    """Identifica a consulta e o prompt, independentemente do reranking."""
    arquitetura = registro.get("arquitetura", registro.get("architecture"))
    arquitetura = {"A1_NAIVE": "A1", "A2_HYDE": "A2"}.get(arquitetura, arquitetura)
    identidade = identificar_configuracao_experimental(
        arquitetura, obter_composicao_consulta(registro),
        _obter_versao_registro_hyde(registro) if arquitetura == "A2" else "1",
    )
    for dados in (registro, registro.get("proveniencia") or {}):
        if "configuracao_base" in dados and dados["configuracao_base"] != identidade:
            raise ValueError("A configuracao base diverge da composicao ou da versao do prompt.")
    return identidade


def obter_configuracao_experimental(registro: dict) -> str:
    """Distingue as dez condicoes sem reetiquetar resultados historicos."""
    identidade = obter_configuracao_base(registro)
    if obter_configuracao_reranking(registro) is not None:
        identidade += "-R"
    for dados in (registro, registro.get("proveniencia") or {}):
        if "configuracao_experimental" in dados and dados["configuracao_experimental"] != identidade:
            raise ValueError("A configuração experimental diverge da composição, do prompt ou do reranking.")
    return identidade


def obter_composicao_registro_hyde(registro: dict) -> str:
    """Confere a variante declarada sem modificar registros anteriores."""
    proveniencia = registro.get("proveniencia") or {}
    configuracoes = [valor for valor in (
        registro.get("configuracao_hyde"), proveniencia.get("configuracao_hyde"),
        registro.get("configuracao_llm"),
    ) if valor is not None]
    composicoes = {obter_composicao_hyde(valor) for valor in configuracoes}
    if len(composicoes) > 1:
        raise ValueError("As configurações registradas declaram composições HyDE diferentes.")
    composicao = next(iter(composicoes), None)
    if composicao is None:
        composicao = next((
            validar_composicao_hyde(dados["composicao_consulta_hyde"])
            for dados in (registro, proveniencia) if "composicao_consulta_hyde" in dados
        ), "completa")
    for dados in (registro, proveniencia):
        if "composicao_consulta_hyde" in dados and validar_composicao_hyde(dados["composicao_consulta_hyde"]) != composicao:
            raise ValueError("A composição da consulta HyDE diverge da configuração documentada.")
        identidade = identificar_configuracao_experimental("A2", composicao, _obter_versao_registro_hyde(registro))
        if "variante_hyde" in dados and dados["variante_hyde"] != identidade:
            raise ValueError("A identificação da variante HyDE diverge da composição documentada.")
    return composicao


def validar_consulta_hyde_registrada(registro: dict) -> str:
    """Confere a entrada do HyDE; instruções históricas não são reconstruídas aqui."""
    composicao = obter_composicao_registro_hyde(registro)
    versao = _obter_versao_registro_hyde(registro)
    if composicao == "normativa":
        esperada = construir_consulta_hyde(solicitacao_de_dados(registro["solicitacao"]), composicao)
        if registro.get("consulta_hyde") != esperada:
            raise ValueError("A consulta HyDE normativa difere dos dados normativos da seção.")
    else:
        esperada = registro["consulta_recuperacao"]
        if "consulta_hyde" in registro and registro["consulta_hyde"] != esperada:
            raise ValueError("A consulta HyDE completa difere da consulta de recuperação registrada.")
    fontes = [registro.get("chamadas_llm") or []]
    for campo in ("hyde_origem", "uso_origem"):
        origem = registro.get(campo) or {}
        if not isinstance(origem, dict):
            raise ValueError("A origem do HyDE deve ser um objeto JSON.")
        chamadas = origem.get("chamadas_llm") or []
        if chamadas:
            composicao_origem = obter_composicao_hyde(origem.get("configuracao_hyde")) or "completa"
            if composicao_origem != composicao:
                raise ValueError("A origem da hipótese registra outra composição da consulta HyDE.")
            if obter_versao_prompt_hyde(origem.get("configuracao_hyde")) not in (None, versao):
                raise ValueError("A origem da hipótese registra outra versão do prompt HyDE.")
            if versao != "1" and origem.get("configuracao_hyde") is None:
                raise ValueError("A origem da hipótese não documenta a versão do prompt HyDE.")
        fontes.append(chamadas)
    possui_prompt_hyde = False
    for chamadas in fontes:
        for chamada in chamadas:
            if isinstance(chamada, dict) and chamada.get("finalidade") == "hipotese_hyde":
                possui_prompt_hyde = True
                prompt = chamada.get("prompt")
                if not isinstance(prompt, dict) or prompt.get("entrada") != esperada:
                    raise ValueError("A entrada das tentativas HyDE difere da consulta da variante registrada.")
                if prompt.get("versao") != versao:
                    raise ValueError("A versão do prompt das tentativas HyDE difere da configuração registrada.")
                if versao == "2" and prompt != asdict(construir_prompt_hyde(esperada, versao_prompt_hyde=versao)):
                    raise ValueError("As instruções do prompt HyDE recalibrado diferem da versão registrada.")
    if versao == "2" and registro.get("hipotese_hyde") and not possui_prompt_hyde:
        raise ValueError("A hipótese da A2.3 exige o prompt efetivamente utilizado nos registros.")
    return esperada


def validar_consulta_direta_registrada(registro: dict) -> str:
    """Confere a entrada BGE da recuperação direta, sem inferência por LLM."""
    composicao = obter_composicao_consulta(registro)
    if composicao == "normativa":
        solicitacao = solicitacao_de_dados(json.loads(json.dumps(registro["solicitacao"])))
        esperada = construir_consulta_hyde(solicitacao, "normativa")
        if registro.get("consulta_direta") != esperada:
            raise ValueError("A consulta direta normativa difere da composição normativa existente.")
    else:
        esperada = registro["consulta_recuperacao"]
        if registro.get("consulta_direta", esperada) != esperada:
            raise ValueError("A consulta direta completa difere da consulta de recuperação registrada.")
    if registro.get("status") == "sucesso" and registro.get("texto_efetivo_busca") != esperada:
        raise ValueError("O embedding da recuperação direta difere da consulta selecionada.")
    return esperada


def validar_documentacao_retentativas(dados, chamadas=None):
    """Confere a política e o histórico que autorizam múltiplas tentativas HyDE."""
    if not isinstance(dados, dict) or not isinstance(dados.get("politica"), dict):
        raise ValueError("As retentativas devem registrar sua política.")
    politica = dados["politica"]
    for nome, valor in (("limite_tentativas", politica.get("limite_tentativas")),
                        ("quantidade_repeticoes", dados.get("quantidade_repeticoes"))):
        if isinstance(valor, bool) or not isinstance(valor, int) or valor < 0:
            raise ValueError(f"{nome} deve ser um inteiro não negativo nas retentativas.")
    for nome, valor in (("espera_inicial_segundos", politica.get("espera_inicial_segundos")),
                        ("espera_maxima_segundos", politica.get("espera_maxima_segundos")),
                        ("espera_total_ms", dados.get("espera_total_ms"))):
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not isfinite(valor) or valor < 0:
            raise ValueError(f"{nome} deve ser não negativo e finito nas retentativas.")
    if politica["espera_maxima_segundos"] < politica["espera_inicial_segundos"]:
        raise ValueError("A espera máxima não pode ser menor que a inicial.")
    eventos = dados.get("tentativas")
    if not isinstance(eventos, list):
        raise ValueError("As retentativas devem preservar a lista de tentativas.")
    chamadas_documentadas = []
    repeticoes = 0
    ultimas_etapas = {}
    for evento in eventos:
        if not isinstance(evento, dict) or evento.get("etapa") not in ("geracao_hyde", "embeddings", "busca_vetorial", "reranking"):
            raise ValueError("A tentativa registra uma etapa desconhecida da recuperação.")
        numero = evento.get("numero")
        if isinstance(numero, bool) or not isinstance(numero, int) or numero < 1:
            raise ValueError("A tentativa deve registrar seu número positivo.")
        anterior = ultimas_etapas.get(evento["etapa"])
        if numero != (anterior["numero"] + 1 if anterior else 1) or (anterior and not anterior["repetir"]):
            raise ValueError("A sequência de tentativas da etapa é incompatível com as repetições.")
        if evento.get("status") not in ("sucesso", "erro", "interrompido") or not isinstance(evento.get("repetir"), bool):
            raise ValueError("A tentativa deve registrar seu estado e a decisão de repetir.")
        if evento["repetir"] and evento["status"] != "erro":
            raise ValueError("Somente uma tentativa com falha pode solicitar repetição.")
        erros = evento.get("errors", [])
        if not isinstance(erros, list) or any(not isinstance(erro, str) for erro in erros):
            raise ValueError("Os erros de cada tentativa devem ser uma lista de textos.")
        chamadas_evento = evento.get("chamadas_llm", [])
        if not isinstance(chamadas_evento, list) or (evento["etapa"] != "geracao_hyde" and chamadas_evento):
            raise ValueError("Somente a etapa HyDE pode registrar chamadas à LLM.")
        chamadas_documentadas.extend(chamadas_evento)
        repeticoes += numero > 1
        ultimas_etapas[evento["etapa"]] = evento
    if repeticoes != dados["quantidade_repeticoes"]:
        raise ValueError("A quantidade de repetições difere do histórico documentado.")
    if chamadas is not None and not _iguais(chamadas_documentadas, chamadas):
        raise ValueError("As chamadas HyDE diferem das tentativas documentadas.")


def validar_chamadas_hyde(
    chamadas, *, hipotese=None, exigir_sucesso=False, permitir_retentativas=False,
    prompt=None, parametros=None, provedor=None,
):
    """Valida tentativas da mesma hipótese; orientação final nunca faz parte delas."""
    if not isinstance(chamadas, list) or not chamadas:
        raise ValueError("O HyDE deve possuir chamadas de geração documentadas.")
    if len(chamadas) != 1 and not permitir_retentativas:
        raise ValueError("Múltiplas chamadas HyDE exigem retentativas documentadas.")
    esperado_prompt = prompt if prompt is not None else chamadas[0].get("prompt") if isinstance(chamadas[0], dict) else None
    esperados_parametros = parametros if parametros is not None else chamadas[0].get("parametros_geracao") if isinstance(chamadas[0], dict) else None
    if not isinstance(esperado_prompt, dict) or esperado_prompt.get("finalidade") != "hipotese_hyde":
        raise ValueError("O prompt HyDE documentado é inválido.")
    if not isinstance(esperados_parametros, dict):
        raise ValueError("Os parâmetros da geração HyDE devem estar documentados.")
    sucesso = None
    parametros_provedor = chamadas[0].get("parametros_provedor") if isinstance(chamadas[0], dict) else None
    for posicao, chamada in enumerate(chamadas):
        if (
            not isinstance(chamada, dict) or chamada.get("finalidade") != "hipotese_hyde"
            or not _iguais(chamada.get("prompt"), esperado_prompt)
            or not _iguais(chamada.get("parametros_geracao"), esperados_parametros)
        ):
            raise ValueError("Todas as tentativas devem preservar a finalidade, o prompt e os parâmetros HyDE.")
        if provedor is not None and chamada.get("provedor") not in (None, provedor):
            raise ValueError("O provedor da chamada HyDE difere da configuração documentada.")
        if not _iguais(chamada.get("parametros_provedor"), parametros_provedor):
            raise ValueError("As tentativas HyDE devem preservar os parâmetros específicos do provedor.")
        if chamada.get("status") == "sucesso":
            if sucesso is not None or posicao != len(chamadas) - 1:
                raise ValueError("A hipótese deve ter somente uma geração bem-sucedida, na última tentativa.")
            resposta = chamada.get("resposta")
            if not isinstance(resposta, str) or not resposta.strip() or (hipotese is not None and resposta != hipotese):
                raise ValueError("A resposta documentada difere da hipótese utilizada na recuperação.")
            sucesso = chamada
        elif chamada.get("status") == "erro":
            resposta = chamada.get("resposta")
            if resposta is not None and (not isinstance(resposta, str) or resposta.strip()):
                raise ValueError("Uma tentativa HyDE com falha não pode registrar uma hipótese utilizável.")
            erros = chamada.get("errors")
            if not isinstance(erros, list) or not erros or any(not isinstance(erro, str) or not erro.strip() for erro in erros):
                raise ValueError("Tentativas HyDE com falha devem registrar seus erros.")
        else:
            raise ValueError("Cada tentativa HyDE deve registrar sucesso ou erro.")
    if exigir_sucesso and sucesso is None:
        raise ValueError("Não há uma geração HyDE bem-sucedida para reutilizar.")
    return sucesso


def _validar_entrada(registro: dict, caso, referencia) -> None:
    consulta = construir_consulta(caso.solicitacao)
    if referencia.identificador != caso.identificador:
        raise ValueError("O gabarito não corresponde ao caso solicitado.")
    if registro.get("case_id") != caso.identificador:
        raise ValueError("O case_id do resultado difere do caso solicitado.")
    if not _iguais(registro.get("solicitacao"), asdict(caso.solicitacao)):
        raise ValueError(f"A solicitação do caso {caso.identificador} mudou.")
    if not _iguais(registro.get("origem"), asdict(caso.origem)):
        raise ValueError(f"A origem do caso {caso.identificador} mudou.")
    if registro.get("consulta_recuperacao") != consulta:
        raise ValueError(f"A consulta do caso {caso.identificador} mudou.")
    if not _iguais(registro.get("reference_context_ids"), list(referencia.ids_contexto)):
        raise ValueError(f"As referências ou sua ordem mudaram no caso {caso.identificador}.")


def _validar_hipotese(registro: dict, configuracao_hyde: dict | None) -> None:
    hipotese = registro.get("hipotese_hyde")
    if not isinstance(hipotese, str) or not hipotese.strip():
        raise ValueError("Não há hipótese HyDE válida para reutilizar.")
    configuracao = registro.get("configuracao_hyde", registro.get("proveniencia", {}).get("configuracao_hyde"))
    if not configuracao_hyde or not configuracoes_hyde_compativeis(configuracao, configuracao_hyde):
        raise ValueError("A configuração HyDE do resultado difere da configuração atual.")
    chamadas = registro.get("chamadas_llm", [])
    documentacao_retentativas = registro.get("retentativas")
    if not chamadas:
        origem = registro.get("hyde_origem", {})
        if not isinstance(origem, dict):
            raise ValueError("A hipótese reutilizada não possui proveniência de geração.")
        chamadas = origem.get("chamadas_llm", [])
        documentacao_retentativas = origem.get("retentativas") or documentacao_retentativas
        if not configuracoes_hyde_compativeis(origem.get("configuracao_hyde"), configuracao_hyde):
            raise ValueError("A origem da hipótese registra outra configuração HyDE.")
        if origem.get("hipotese_hyde") != hipotese:
            raise ValueError("O texto hipotético difere do texto documentado na origem.")
        assinatura = registro.get("proveniencia", {}).get("assinatura_recuperacao")
        if not assinatura or origem.get("assinatura_recuperacao") != assinatura:
            raise ValueError("A origem da hipótese registra outra assinatura de recuperação.")
    consulta_hyde = validar_consulta_hyde_registrada(registro)
    prompt = asdict(construir_prompt_hyde(
        consulta_hyde, versao_prompt_hyde=obter_versao_prompt_hyde(configuracao_hyde),
    ))
    parametros = configuracao_hyde.get("parametros_geracao")
    if isinstance(chamadas, list) and len(chamadas) > 1:
        validar_documentacao_retentativas(documentacao_retentativas, chamadas)
    validar_chamadas_hyde(
        chamadas, hipotese=hipotese, exigir_sucesso=True,
        permitir_retentativas=isinstance(documentacao_retentativas, dict),
        prompt=prompt, parametros=parametros, provedor=obter_provedor_hyde(configuracao_hyde),
    )


def validar_reutilizacao(
    registro: dict, caso, referencia, proveniencia: dict, arquitetura: str,
    exigir_hyde: bool = False,
) -> None:
    if arquitetura not in ("A1", "A2") or registro.get("arquitetura") != arquitetura:
        raise ValueError("A arquitetura do resultado difere da arquitetura solicitada.")
    _validar_entrada(registro, caso, referencia)
    anterior = registro.get("proveniencia")
    if not isinstance(anterior, dict) or anterior.get("versao_registro") != 3:
        raise ValueError("O resultado não possui proveniência experimental versão 3.")
    for campo in ("assinatura_recuperacao", "identificador_indice_pgvector", "configuracao_recuperacao"):
        if campo not in anterior or not _iguais(anterior[campo], proveniencia.get(campo)):
            raise ValueError(f"A proveniência do resultado diverge em {campo}.")
    anteriores = anterior.get("hashes_entrada_sha256", {})
    atuais = proveniencia.get("hashes_entrada_sha256", {})
    if any(nome not in anteriores or anteriores[nome] != atuais.get(nome) for nome in HASHES_ENTRADA):
        raise ValueError("Os hashes dos insumos mudaram; o resultado não pode ser reutilizado.")
    if arquitetura == "A2" and not configuracoes_hyde_compativeis(anterior.get("configuracao_hyde"), proveniencia.get("configuracao_hyde")):
        raise ValueError("A configuração HyDE mudou; o resultado não pode ser reutilizado.")
    atual = {"arquitetura": arquitetura, "proveniencia": proveniencia}
    if obter_configuracao_experimental(registro) != obter_configuracao_experimental(atual):
        raise ValueError("A configuração experimental ou a composição da consulta mudou; o resultado não pode ser reutilizado.")
    if _calcular_assinatura_pipeline(anterior) != _calcular_assinatura_pipeline(proveniencia):
        raise ValueError("A assinatura do pipeline, os candidatos ou a revisao do reranker mudaram.")
    validar_registro_reranking(registro)
    if arquitetura == "A2":
        validar_consulta_hyde_registrada(registro)
    else:
        validar_consulta_direta_registrada(registro)
    if exigir_hyde:
        if arquitetura != "A2":
            raise ValueError("A reutilização de hipótese requer a arquitetura A2.")
        _validar_hipotese(registro, proveniencia.get("configuracao_hyde"))


def validar_reutilizacao_hipotese(registro: dict, caso, referencia, proveniencia: dict) -> None:
    """Autoriza somente o texto HyDE; o ranking deve ser recuperado novamente."""
    if registro.get("arquitetura") != "A2":
        raise ValueError("Somente resultados A2 podem fornecer hipoteses HyDE.")
    _validar_entrada(registro, caso, referencia)
    anterior = registro.get("proveniencia")
    if not isinstance(anterior, dict) or anterior.get("versao_registro") != 3:
        raise ValueError("A hipotese requer proveniencia experimental versao 3.")
    for campo in ("assinatura_recuperacao", "identificador_indice_pgvector", "configuracao_recuperacao"):
        if not _iguais(anterior.get(campo), proveniencia.get(campo)):
            raise ValueError(f"Os controles da hipotese diferem em {campo}.")
    for campo in HASHES_ENTRADA:
        valor = anterior.get("hashes_entrada_sha256", {}).get(campo)
        if not valor or valor != proveniencia.get("hashes_entrada_sha256", {}).get(campo):
            raise ValueError("Os insumos da hipotese mudaram.")
    for nome in ARQUIVOS_RECUPERACAO:
        valor = anterior.get("hashes_codigo_sha256", {}).get(nome)
        if not valor or valor != proveniencia.get("hashes_codigo_sha256", {}).get(nome):
            raise ValueError(f"O componente {nome} mudou desde a geracao da hipotese.")
    obter_configuracao_experimental(registro)
    destino = {"arquitetura": "A2", "proveniencia": proveniencia}
    if obter_configuracao_base(registro) != obter_configuracao_base(destino):
        raise ValueError("A hipotese pertence a outra configuracao base.")
    _validar_hipotese(registro, proveniencia.get("configuracao_hyde"))


def validar_registro_reranking(registro: dict) -> dict | None:
    """Confere candidatos e top-5 final; gabarito participa apenas da pontuacao."""
    from iguia_ai.experimentos.metricas_ranking import avaliar_ranking

    cfg = obter_configuracao_reranking(registro)
    auditoria = registro.get("reranking")
    if cfg is None:
        if auditoria:
            raise ValueError("O registro documenta reranking sem uma configuracao habilitada.")
        return None
    sucesso = registro.get("status") == "sucesso"
    latencia = registro.get("latencias", {}).get("reranking_ms")
    if sucesso and (isinstance(latencia, bool) or not isinstance(latencia, (int, float))
                    or not isfinite(latencia) or latencia < 0):
        raise ValueError("A execucao com reranking deve registrar sua latencia de inferencia.")
    if auditoria is None and not sucesso:
        return None
    if not isinstance(auditoria, dict):
        raise ValueError("O reranking deve preservar sua auditoria de candidatos.")
    consulta = (registro.get("consulta_hyde") or registro.get("consulta_recuperacao")) if registro["arquitetura"] == "A2" else validar_consulta_direta_registrada(registro)
    if auditoria.get("consulta") != consulta:
        raise ValueError("O reranker deve usar a consulta original da configuracao, e nao a hipotese.")
    candidatos = auditoria.get("candidatos")
    if not isinstance(candidatos, list) or len(candidatos) > cfg["quantidade_candidatos"]:
        raise ValueError("A quantidade de candidatos difere da configuracao de reranking.")
    ids = []
    for posicao, candidato in enumerate(candidatos, 1):
        if not isinstance(candidato, dict) or candidato.get("rank_vetorial") != posicao:
            raise ValueError("Os candidatos devem preservar a ordem e as posicoes vetoriais.")
        identificador = candidato.get("id_chunk")
        if not isinstance(identificador, str) or not identificador or identificador in ids:
            raise ValueError("Os candidatos devem possuir IDs unicos e textuais.")
        ids.append(identificador)
        valor = candidato.get("similaridade")
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not isfinite(valor):
            raise ValueError("A similaridade vetorial dos candidatos deve ser finita.")
    if auditoria.get("quantidade_candidatos_recuperados") != len(candidatos):
        raise ValueError("A contagem de candidatos recuperados difere da auditoria.")
    anteriores = ids[:5]
    declarados = registro.get("retrieved_context_ids_antes_reranking")
    if declarados != anteriores:
        raise ValueError("O top-5 anterior deve corresponder aos primeiros candidatos vetoriais.")
    antes = avaliar_ranking(anteriores, registro["reference_context_ids"])
    if not sucesso:
        if registro.get("etapa_erro") == "reranking" and registro.get("retrieved_context_ids"):
            raise ValueError("Uma falha de reranking nao pode utilizar o ranking vetorial como resultado final.")
        return antes
    if auditoria.get("quantidade_candidatos_avaliados") != len(candidatos):
        raise ValueError("Todos os candidatos devem ser avaliados pelo reranker.")
    for candidato in candidatos:
        score = candidato.get("score_reranker")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not isfinite(score):
            raise ValueError("O score do reranker deve ser finito, podendo ser negativo.")
    ordenados = sorted(candidatos, key=lambda item: (-item["score_reranker"], item["rank_vetorial"]))
    for posicao, candidato in enumerate(ordenados, 1):
        if candidato.get("rank_reranking") != posicao or candidato.get("selecionado") is not (posicao <= 5):
            raise ValueError("O ranking final deve seguir o reranker, com desempate pela ordem vetorial.")
    finais = ordenados[:5]
    if registro.get("retrieved_context_ids") != [item["id_chunk"] for item in finais]:
        raise ValueError("Os resultados finais divergem dos cinco melhores candidatos do reranker.")
    if auditoria.get("quantidade_selecionados") != len(finais):
        raise ValueError("A contagem de selecionados difere do top-5 final.")
    for resultado, candidato in zip(registro.get("resultados", []), finais, strict=True):
        for campo in ("score_reranker", "rank_vetorial", "rank_reranking", "similaridade"):
            if resultado.get(campo) != candidato[campo]:
                raise ValueError("Os scores e as posicoes finais diferem da auditoria de candidatos.")
    return antes


def validar_hipotese_entre_corpus(registro: dict, caso, referencia, proveniencia: dict) -> None:
    """Reutiliza somente a geracao; resultados de buscas de outro corpus nunca entram."""
    if registro.get("arquitetura") != "A2" or not proveniencia.get("curadoria"):
        raise ValueError("A reutilizacao entre corpora exige uma hipotese A2 e uma versao curada explicita.")
    _validar_entrada(registro, caso, referencia)
    anterior = registro.get("proveniencia", {})
    hashes_anteriores = anterior.get("hashes_entrada_sha256", {})
    hashes_atuais = proveniencia.get("hashes_entrada_sha256", {})
    for nome in ("casos", "referencias"):
        if not hashes_anteriores.get(nome) or hashes_anteriores[nome] != hashes_atuais.get(nome):
            raise ValueError("Casos ou gabarito mudaram; a hipotese nao pode ser reutilizada entre corpora.")
    hash_original = anterior.get("hash_corpus_origem_sha256", hashes_anteriores.get("corpus"))
    if not hash_original or hash_original != proveniencia.get("hash_corpus_origem_sha256"):
        raise ValueError("Os corpora nao possuem a mesma origem congelada.")
    for nome in ARQUIVOS_RECUPERACAO:
        antigo = anterior.get("hashes_codigo_sha256", {}).get(nome)
        if not antigo or antigo != proveniencia.get("hashes_codigo_sha256", {}).get(nome):
            raise ValueError(f"O componente {nome} mudou; nao reutilize a hipotese nesta comparacao controlada.")
    for campo in ("modelo_embeddings", "revisao_modelo", "dispositivo", "tamanho_lote", "top_k"):
        if anterior.get("configuracao_recuperacao", {}).get(campo) != proveniencia["configuracao_recuperacao"].get(campo):
            raise ValueError(f"A configuracao controlada difere em {campo}.")
    _validar_hipotese(registro, proveniencia.get("configuracao_hyde"))


def _validar_proveniencia_legada(registro: dict, proveniencia: dict) -> None:
    anterior = registro.get("proveniencia", {})
    if not isinstance(anterior, dict):
        raise ValueError("O resultado legado não possui proveniência.")
    for campo in ("configuracao_recuperacao", "identificador_indice_pgvector"):
        if not _iguais(anterior.get(campo), proveniencia.get(campo)):
            raise ValueError(f"O resultado legado diverge em {campo}.")
    hashes = anterior.get("hashes_entrada_sha256", {})
    atuais = proveniencia["hashes_entrada_sha256"]
    if any(hashes.get(nome) != atuais.get(nome) for nome in ("corpus", "configuracao", "metadados_indice")):
        raise ValueError("O corpus, índice ou configuração do resultado legado mudou.")
    codigo = anterior.get("hashes_codigo_sha256", {})
    codigo_atual = proveniencia["hashes_codigo_sha256"]
    if any(nome not in codigo or codigo[nome] != codigo_atual.get(nome) for nome in ARQUIVOS_RECUPERACAO):
        raise ValueError("O código de recuperação do resultado legado mudou.")


def importar_a1_legada(casos, referencias, registros_legados, proveniencia: dict) -> list[dict]:
    """Converte o subconjunto selecionado; mantém tempos históricos desconhecidos como null."""
    from iguia_ai.experimentos.metricas_ranking import avaliar_ranking

    if obter_composicao_consulta({"arquitetura": "A1", "proveniencia": proveniencia}) != "completa":
        raise ValueError("A importação A1 legada não pode produzir a configuração normativa A1.2.")

    if not isinstance(registros_legados, dict) or len(registros_legados) != 125:
        raise ValueError("A importação histórica requer os 125 resultados originais com IDs únicos.")
    if any(chave != valor.get("case_id") for chave, valor in registros_legados.items() if isinstance(valor, dict)) or any(
        not isinstance(valor, dict) for valor in registros_legados.values()
    ):
        raise ValueError("Os registros legados precisam corresponder aos próprios case_id.")
    referencias_por_caso = {item.identificador: item for item in referencias}
    if len(referencias_por_caso) != len(referencias) or len({caso.identificador for caso in casos}) != len(casos):
        raise ValueError("Os casos e referências selecionados não podem conter IDs repetidos.")
    if set(referencias_por_caso) != {caso.identificador for caso in casos}:
        raise ValueError("Os casos e referências selecionados não correspondem.")
    registros = []
    rodada = str(uuid4())
    for caso in casos:
        if caso.identificador not in registros_legados:
            raise ValueError(f"O caso {caso.identificador} não existe na execução legada.")
        legado = registros_legados[caso.identificador]
        referencia = referencias_por_caso[caso.identificador]
        _validar_entrada(legado, caso, referencia)
        _validar_proveniencia_legada(legado, proveniencia)
        if (
            legado.get("status") != "sucesso" or legado.get("llm_calls") != 0
            or legado.get("texto_efetivo_busca") != legado.get("consulta_recuperacao")
            or legado.get("top_k") != 5 or legado.get("armazenamento_vetorial") != "pgvector"
            or legado.get("identificador_indice_pgvector") != proveniencia["identificador_indice_pgvector"]
        ):
            raise ValueError(f"O caso legado {caso.identificador} não é uma recuperação A1 compatível bem-sucedida.")
        ids = legado.get("retrieved_context_ids")
        resultados = legado.get("resultados")
        if (
            not isinstance(ids, list) or not isinstance(resultados, list)
            or any(not isinstance(item, dict) for item in resultados)
            or ids != [item.get("id_chunk") for item in resultados]
        ):
            raise ValueError(f"Os chunks do caso legado {caso.identificador} são inconsistentes.")
        registro = deepcopy(legado)
        registro.update(
            versao_registro=3, arquitetura="A1", run_id=str(uuid4()), rodada_id=rodada,
            origem_run_id=legado.get("run_id"),
            executado_em_utc=datetime.now(timezone.utc).isoformat(), proveniencia=deepcopy(proveniencia),
            registro_reutilizado=True, hipotese_reutilizada=False,
            hipotese_hyde=None, configuracao_hyde=None, chamadas_llm=[],
            llm_calls=0, retrieval_calls=0, input_tokens=0, output_tokens=0, thought_tokens=0, total_tokens=0,
            latencias={
                "hyde_ms": None, "embeddings_ms": None, "busca_vetorial_ms": None,
                "total_ms": None, "recuperacao_conjunta_ms": legado.get("latencia_recuperacao_ms"),
            },
            decomposicao_historica_indisponivel=True,
            metricas=avaliar_ranking(ids, referencia.ids_contexto, 5),
        )
        for posicao, resultado in enumerate(registro["resultados"], 1):
            resultado["rank"] = posicao
        registros.append(registro)
    return registros
