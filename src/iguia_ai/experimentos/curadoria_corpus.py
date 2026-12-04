"""Versões curadas por seleção auditável de chunks e vetores originais imutáveis."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from iguia_ai.catalogo_requisitos import EspecieIg, RequisitoNormativo
from iguia_ai.experimentos.dataset import carregar_casos, carregar_referencias, validar_dataset
from iguia_ai.experimentos.preparar_indice import CONFIGURACAO_PADRAO, carregar_configuracao
from iguia_ai.recuperacao.indice import carregar_indice
from iguia_ai.recuperacao.pgvector import calcular_identificador_indice


RAIZ_PROJETO = Path(__file__).resolve().parents[3]
CATEGORIAS = frozenset({
    "NUCLEO_NORMATIVO", "APOIO_DIRETO", "APOIO_INDIRETO", "FORA_ESCOPO", "RUIDO_ESTRUTURAL",
})
ESTADOS = frozenset({"ATIVO", "RESERVADO", "INATIVO"})
PERFIS = {"estrito": {"ATIVO"}, "ampliado": {"ATIVO", "RESERVADO"}}
CAMPOS_MANIFESTO = frozenset({
    "id_chunk", "hash_chunk_sha256", "hash_corpus_origem_sha256", "versao_manifesto",
    "categoria_curadoria", "estado", "justificativa", "papel_documental",
    "requisitos_normativos", "especies_aplicaveis", "protegido_por_referencia", "ambiguidade",
    "precisa_validacao_humana", "classificacao_anterior", "estado_anterior",
})


def _hash_arquivo(caminho: Path) -> str:
    caminho = Path(caminho).resolve()
    if caminho.name.lower() == ".env":
        raise ValueError("O arquivo .env não pode integrar a curadoria.")
    with caminho.open("rb") as arquivo:
        return hashlib.file_digest(arquivo, "sha256").hexdigest()


def _json_canonico(dados: object) -> str:
    return json.dumps(
        dados, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )


def _hash_objeto(dados: object) -> str:
    return hashlib.sha256(_json_canonico(dados).encode("utf-8")).hexdigest()


def _dados_publicos(dados: object) -> object:
    if isinstance(dados, Path):
        return str(dados.resolve())
    if isinstance(dados, dict):
        if any(str(chave).lower() in {
            "senha", "password", "pgpassword", "chave_api", "api_key", "gemini_api_key",
        } for chave in dados):
            raise ValueError("Credenciais não podem integrar a configuração de curadoria.")
        return {chave: _dados_publicos(valor) for chave, valor in dados.items()}
    if isinstance(dados, (list, tuple)):
        return [_dados_publicos(valor) for valor in dados]
    return dados


def _ler_json(caminho: Path) -> dict:
    caminho = Path(caminho).resolve()
    if caminho.name.lower() == ".env":
        raise ValueError("O arquivo .env não pode integrar a curadoria.")
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    if not isinstance(dados, dict):
        raise ValueError(f"O arquivo {caminho} deve conter um objeto JSON.")
    return dados


def _carregar_configuracao_segura(caminho: Path) -> dict:
    dados = _ler_json(caminho)
    if "curadoria" in dados:
        # O loader público também valida curadoria. Esta leitura interna evita recursão.
        for campo in ("arquivo_chunks", "diretorio_indice", "diretorio_modelos"):
            dados[campo] = (RAIZ_PROJETO / dados[campo]).resolve()
        return dados
    return carregar_configuracao(Path(caminho))


def _gravar_json(caminho: Path, dados: dict) -> None:
    with caminho.open("x", encoding="utf-8", newline="\n") as arquivo:
        arquivo.write(json.dumps(dados, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _registro_arquivo(caminho: Path) -> dict:
    return {"caminho": str(caminho.resolve()), "sha256": _hash_arquivo(caminho)}


def _validar_registro_arquivo(registro: dict) -> Path:
    if not isinstance(registro, dict) or set(registro) != {"caminho", "sha256"}:
        raise ValueError("Registro de arquivo inválido na versão curada.")
    caminho = Path(registro["caminho"])
    if not caminho.is_absolute() or _hash_arquivo(caminho) != registro["sha256"]:
        raise ValueError(f"Arquivo alterado ou caminho inválido na versão curada: {caminho}.")
    return caminho.resolve()


def _caminho_configuracao(configuracao: dict, campo: str) -> Path:
    return (RAIZ_PROJETO / configuracao[campo]).resolve()


def _linhas_chunks(caminho: Path) -> list[bytes]:
    # Mantém inclusive espaços, ordem de chaves e separadores originais de cada linha.
    return [linha for linha in caminho.read_bytes().splitlines(keepends=True) if linha.strip()]


def _validar_texto(valor: object, campo: str) -> None:
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(f"{campo} deve ser um texto não vazio.")


def _validar_lista_enum(valor: object, permitidos: set, campo: str) -> None:
    if (
        not isinstance(valor, list)
        or any(not isinstance(item, str) or item not in permitidos for item in valor)
        or len(valor) != len(set(valor))
    ):
        raise ValueError(f"{campo} deve conter uma lista sem duplicações de valores permitidos.")


def _carregar_manifesto(caminho: Path, indice, hash_corpus: str) -> list[dict]:
    if caminho.name.lower() == ".env":
        raise ValueError("O arquivo .env não pode integrar a curadoria.")
    registros = []
    for numero, linha in enumerate(caminho.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not linha.strip():
            continue
        try:
            dados = json.loads(linha)
            if not isinstance(dados, dict) or set(dados) != CAMPOS_MANIFESTO:
                raise ValueError("Campos ausentes ou desconhecidos no manifesto revisado.")
            for campo in ("id_chunk", "justificativa", "papel_documental"):
                _validar_texto(dados[campo], campo)
            if dados["versao_manifesto"] != "2":
                raise ValueError("A curadoria exige o manifesto revisado de versão 2.")
            if dados["categoria_curadoria"] not in CATEGORIAS or dados["estado"] not in ESTADOS:
                raise ValueError("Categoria ou estado desconhecido no manifesto.")
            if not isinstance(dados["protegido_por_referencia"], bool):
                raise ValueError("protegido_por_referencia deve ser booleano.")
            if dados["precisa_validacao_humana"] is not True:
                raise ValueError("A revisão preliminar deve preservar precisa_validacao_humana=true.")
            if dados["ambiguidade"] is not None:
                _validar_texto(dados["ambiguidade"], "ambiguidade")
            for campo in ("classificacao_anterior", "estado_anterior"):
                _validar_texto(dados[campo], campo)
            _validar_lista_enum(dados["requisitos_normativos"], set(RequisitoNormativo), "requisitos_normativos")
            _validar_lista_enum(dados["especies_aplicaveis"], set(EspecieIg), "especies_aplicaveis")
            registros.append(dados)
        except (TypeError, ValueError) as erro:
            raise ValueError(f"Manifesto inválido na linha {numero}: {erro}") from erro
    ids = [registro["id_chunk"] for registro in registros]
    ids_originais = [chunk.id_chunk for chunk in indice.chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("O manifesto contém IDs de chunks repetidos.")
    if ids != ids_originais:
        raise ValueError("O manifesto deve cobrir todos os IDs do corpus na ordem original.")
    for chunk, registro in zip(indice.chunks, registros, strict=True):
        if registro["hash_corpus_origem_sha256"] != hash_corpus:
            raise ValueError("O hash do corpus de origem diverge no manifesto.")
        if registro["hash_chunk_sha256"] != _hash_objeto(asdict(chunk)):
            raise ValueError(f"O conteúdo ou a rastreabilidade do chunk {chunk.id_chunk} mudou.")
    return registros


def _referencias_padrao() -> list[Path]:
    diretorio = RAIZ_PROJETO / "dados/experimentos/avaliacao"
    return [diretorio / "referencias.jsonl", diretorio / "referencias_36_selecionados.jsonl"]


def _validar_referencias(caminhos: list[Path], indice, hash_corpus: str) -> tuple[set[str], list[dict]]:
    if not caminhos:
        raise ValueError("A curadoria exige arquivos de referências explícitos.")
    ids = set()
    insumos = []
    for caminho in caminhos:
        caminho = Path(caminho).resolve()
        if not caminho.name.startswith("referencias"):
            raise ValueError("O arquivo de referências deve começar por referencias para localizar os casos.")
        casos = caminho.with_name(caminho.name.replace("referencias", "casos", 1))
        # Verifica o nome antes de ler: arquivos de credenciais nunca são insumos de curadoria.
        registro_casos = _registro_arquivo(casos)
        registro_referencias = _registro_arquivo(caminho)
        referencias = carregar_referencias(caminho)
        validar_dataset(
            carregar_casos(casos), referencias,
            tuple(chunk.id_chunk for chunk in indice.chunks), hash_corpus,
        )
        ids.update(identificador for item in referencias for identificador in item.ids_contexto)
        insumos.append({"casos": registro_casos, "referencias": registro_referencias})
    return ids, insumos


def _validar_protecao(registros: list[dict], ids_referencias: set[str]) -> None:
    for registro in registros:
        esperado = registro["id_chunk"] in ids_referencias
        if registro["protegido_por_referencia"] is not esperado:
            raise ValueError(f"Proteção de referência divergente para {registro['id_chunk']}.")
        if esperado and registro["estado"] != "ATIVO":
            raise ValueError(f"Referência protegida deve estar ATIVO: {registro['id_chunk']}.")
        categoria = registro["categoria_curadoria"]
        estado_esperado = (
            "ATIVO" if esperado or categoria in {"NUCLEO_NORMATIVO", "APOIO_DIRETO"}
            else "RESERVADO" if categoria == "APOIO_INDIRETO" else "INATIVO"
        )
        if registro["estado"] != estado_esperado:
            raise ValueError(f"Categoria e estado de curadoria incompatíveis: {registro['id_chunk']}.")


def _carregar_fontes(
    configuracao: dict, caminho_configuracao: Path, manifesto: Path,
    perfil: str, referencias_paths: list[Path] | None,
) -> dict:
    if perfil not in PERFIS:
        raise ValueError("Perfil de curadoria deve ser estrito ou ampliado.")
    if "curadoria" in configuracao:
        raise ValueError("Uma versão curada deve partir do corpus original, sem curadoria aninhada.")
    caminho_configuracao = Path(caminho_configuracao).resolve()
    configuracao_disco = _carregar_configuracao_segura(caminho_configuracao)
    if _dados_publicos(configuracao_disco) != _dados_publicos(configuracao):
        raise ValueError("A configuração de origem diverge do arquivo informado.")
    corpus = _caminho_configuracao(configuracao, "arquivo_chunks")
    diretorio = _caminho_configuracao(configuracao, "diretorio_indice")
    hash_corpus = _hash_arquivo(corpus)
    indice = carregar_indice(diretorio, corpus)
    if indice.matriz.dtype != np.float32:
        raise ValueError("A curadoria preserva exclusivamente os embeddings float32 originais.")
    for campo in ("modelo_embeddings", "revisao_modelo"):
        if configuracao[campo] != indice.metadados.get(campo):
            raise ValueError(f"O índice original usa outro {campo}.")
    arquivo_chunks_metadata = indice.metadados.get("arquivo_chunks")
    if arquivo_chunks_metadata is not None and Path(arquivo_chunks_metadata).resolve() != corpus:
        raise ValueError("O caminho do corpus nos metadados originais diverge.")
    registros = _carregar_manifesto(Path(manifesto), indice, hash_corpus)
    referencias_paths = _referencias_padrao() if referencias_paths is None else referencias_paths
    ids_referencias, referencias = _validar_referencias(referencias_paths, indice, hash_corpus)
    _validar_protecao(registros, ids_referencias)
    linhas = [i for i, registro in enumerate(registros) if registro["estado"] in PERFIS[perfil]]
    if len(linhas) < 5:
        raise ValueError("A versão curada deve preservar pelo menos cinco chunks para o top-5.")
    return {
        "indice": indice, "registros": registros, "linhas": linhas,
        "corpus": corpus, "diretorio_indice": diretorio,
        "hash_corpus": hash_corpus, "referencias": referencias,
        "origem": {
            "versao_corpus": "corpus_original_v1",
            "configuracao": _registro_arquivo(caminho_configuracao),
            "corpus": _registro_arquivo(corpus),
            "matriz": _registro_arquivo(diretorio / "embeddings.npy"),
            "metadados_indice": _registro_arquivo(diretorio / "metadados.json"),
            "identificador_indice": calcular_identificador_indice(indice.metadados),
        },
        "manifesto": _registro_arquivo(Path(manifesto)),
    }


def _metadados_curados(fontes: dict, corpus: Path, matriz: Path, versao: str, criado_em: str) -> dict:
    indice = fontes["indice"]
    selecionados = [fontes["registros"][i] for i in fontes["linhas"]]
    ids = [registro["id_chunk"] for registro in selecionados]
    metadados = {
        **indice.metadados,
        "criado_em": criado_em,
        "arquivo_chunks": str(corpus.resolve()),
        "hash_corpus_sha256": _hash_arquivo(corpus),
        "hash_matriz_sha256": _hash_arquivo(matriz),
        "quantidade_chunks": len(ids),
        "ids_chunks": ids,
        "versao_corpus": versao,
        "hash_manifesto_sha256": fontes["manifesto"]["sha256"],
        "hash_corpus_origem_sha256": fontes["hash_corpus"],
        "identificador_indice_origem": fontes["origem"]["identificador_indice"],
        "indices_linhas_origem": fontes["linhas"],
        "metadados_recuperacao": {
            registro["id_chunk"]: {
                **{campo: registro[campo] for campo in (
                    "categoria_curadoria", "estado", "requisitos_normativos", "papel_documental",
                    "especies_aplicaveis", "protegido_por_referencia", "ambiguidade",
                    "precisa_validacao_humana", "justificativa",
                )},
                "ativo_no_experimento": True, "versao_corpus": versao,
            } for registro in selecionados
        },
    }
    if "tokens_por_chunk" in metadados:
        tokens = {identificador: metadados["tokens_por_chunk"][identificador] for identificador in ids}
        metadados.update(
            tokens_por_chunk=tokens, total_tokens_corpus=sum(tokens.values()),
            maior_chunk_tokens=max(tokens.values()),
        )
    return metadados


def _estatisticas(fontes: dict, perfil: str) -> dict:
    registros = fontes["registros"]
    return {
        "perfil": perfil, "quantidade_chunks_origem": len(registros),
        "quantidade_chunks_selecionados": len(fontes["linhas"]),
        "quantidades_por_estado": dict(Counter(registro["estado"] for registro in registros)),
        "quantidades_por_categoria": dict(Counter(registro["categoria_curadoria"] for registro in registros)),
        "ids_ativos": [registro["id_chunk"] for registro in registros if registro["estado"] == "ATIVO"],
        "ids_reservados": [registro["id_chunk"] for registro in registros if registro["estado"] == "RESERVADO"],
        "ids_inativos": [registro["id_chunk"] for registro in registros if registro["estado"] == "INATIVO"],
        "ids_selecionados": [registros[i]["id_chunk"] for i in fontes["linhas"]],
        "hash_corpus_origem_sha256": fontes["hash_corpus"],
        "hash_manifesto_sha256": fontes["manifesto"]["sha256"],
        "precisa_validacao_humana": True,
    }


def preparar_versao(
    configuracao: dict, caminho_configuracao: Path, manifesto: Path, diretorio_saida: Path,
    perfil: str = "estrito", referencias_paths: list[Path] | None = None,
) -> dict:
    """Seleciona linhas sem gerar embeddings, reformatar chunks ou abrir banco/LLM."""
    diretorio_saida = Path(diretorio_saida).resolve()
    if diretorio_saida.exists():
        raise ValueError("O diretório de saída já existe. Escolha um diretório novo.")
    fontes = _carregar_fontes(configuracao, caminho_configuracao, manifesto, perfil, referencias_paths)
    if diretorio_saida.is_relative_to(fontes["diretorio_indice"]):
        raise ValueError("A versão curada deve usar um diretório independente do índice original.")
    # Todos os insumos são verificados antes da primeira escrita e novamente ao final.
    for registro in [fontes["manifesto"], *(
        fontes["origem"][campo] for campo in ("configuracao", "corpus", "matriz", "metadados_indice")
    ), *(registro for item in fontes["referencias"] for registro in item.values())]:
        _validar_registro_arquivo(registro)
    diretorio_saida.mkdir(parents=True, exist_ok=False)
    diretorio_indice = diretorio_saida / "indice"
    diretorio_indice.mkdir()
    corpus = diretorio_saida / "chunks.jsonl"
    matriz = diretorio_indice / "embeddings.npy"
    arquivo_metadados = diretorio_indice / "metadados.json"
    arquivo_configuracao = diretorio_saida / "configuracao_recuperacao.json"
    arquivo_registro = diretorio_saida / "registro_versao.json"
    versao = f"corpus_curado_{perfil}_v2"
    criado_em = datetime.now(timezone.utc).isoformat()
    linhas_originais = _linhas_chunks(fontes["corpus"])
    with corpus.open("xb") as arquivo:
        arquivo.write(b"".join(linhas_originais[i] for i in fontes["linhas"]))
    # Não utiliza salvar_indice: uma nova normalização alteraria os float32 originais.
    with matriz.open("xb") as arquivo:
        np.save(arquivo, fontes["indice"].matriz[fontes["linhas"]], allow_pickle=False)
    metadados = _metadados_curados(fontes, corpus, matriz, versao, criado_em)
    _gravar_json(arquivo_metadados, metadados)
    curadoria = {
        "versao_corpus": versao,
        "arquivo_corpus_origem": str(fontes["corpus"]),
        "diretorio_indice_origem": str(fontes["diretorio_indice"]),
        "arquivo_manifesto": fontes["manifesto"]["caminho"],
        "arquivo_registro_versao": str(arquivo_registro),
        "hash_corpus_origem_sha256": fontes["hash_corpus"],
        "hash_manifesto_sha256": fontes["manifesto"]["sha256"],
        "perfil": perfil,
        "arquivos_referencias": [item["referencias"]["caminho"] for item in fontes["referencias"]],
    }
    configuracao_nova = {
        **_dados_publicos(configuracao), "arquivo_chunks": str(corpus),
        "diretorio_indice": str(diretorio_indice), "curadoria": curadoria,
    }
    _gravar_json(arquivo_configuracao, configuracao_nova)
    registro = {
        "versao_registro": 1, "versao_corpus": versao, "criado_em": criado_em,
        **_estatisticas(fontes, perfil),
        "origem": fontes["origem"], "manifesto": fontes["manifesto"],
        "referencias": fontes["referencias"],
        "artefatos": {
            "corpus": _registro_arquivo(corpus), "matriz": _registro_arquivo(matriz),
            "metadados_indice": _registro_arquivo(arquivo_metadados),
            "configuracao": _registro_arquivo(arquivo_configuracao),
        },
        "identificador_indice": calcular_identificador_indice(metadados),
        "indices_linhas_origem": fontes["linhas"],
    }
    # O registro é escrito por último e não inclui o próprio hash, evitando circularidade.
    _gravar_json(arquivo_registro, registro)
    validacao = validar_versao_curada(_carregar_configuracao_segura(arquivo_configuracao))
    return {
        **validacao, "configuracao": str(arquivo_configuracao),
        "registro_versao": str(arquivo_registro), "arquivo_chunks": str(corpus),
        "diretorio_indice": str(diretorio_indice),
    }


def validar_versao_curada(configuracao: dict) -> dict:
    """Impede uso de versões alteradas, incompletas ou incompatíveis com a origem."""
    curadoria = configuracao.get("curadoria")
    if not isinstance(curadoria, dict):
        raise ValueError("A configuração não declara uma versão curada.")
    perfil = curadoria.get("perfil")
    if perfil not in PERFIS:
        raise ValueError("Perfil de curadoria desconhecido.")
    versao = f"corpus_curado_{perfil}_v2"
    if curadoria.get("versao_corpus") != versao:
        raise ValueError("A versão do corpus diverge do perfil de curadoria.")
    caminho_registro = Path(curadoria["arquivo_registro_versao"])
    registro = _ler_json(caminho_registro)
    if registro.get("versao_registro") != 1 or registro.get("versao_corpus") != versao:
        raise ValueError("Registro de versão curada não suportado ou divergente.")
    origem = registro["origem"]
    caminhos_origem = {
        campo: _validar_registro_arquivo(origem[campo])
        for campo in ("configuracao", "corpus", "matriz", "metadados_indice")
    }
    caminho_manifesto = _validar_registro_arquivo(registro["manifesto"])
    caminhos = {campo: _validar_registro_arquivo(item) for campo, item in registro["artefatos"].items()}
    referencias = []
    for item in registro["referencias"]:
        _validar_registro_arquivo(item["casos"])
        referencias.append(_validar_registro_arquivo(item["referencias"]))
    configuracao_disco = _carregar_configuracao_segura(caminhos["configuracao"])
    if _dados_publicos(configuracao_disco) != _dados_publicos(configuracao):
        raise ValueError("A configuração em memória diverge da versão curada registrada.")
    configuracao_original = _carregar_configuracao_segura(caminhos_origem["configuracao"])
    fontes = _carregar_fontes(
        configuracao_original, caminhos_origem["configuracao"], caminho_manifesto, perfil, referencias,
    )
    if fontes["origem"] != origem or fontes["referencias"] != registro["referencias"]:
        raise ValueError("A origem ou as referências da versão curada divergem do registro.")
    esperados_curadoria = {
        "versao_corpus": versao, "perfil": perfil,
        "arquivo_corpus_origem": str(fontes["corpus"]),
        "diretorio_indice_origem": str(fontes["diretorio_indice"]),
        "arquivo_manifesto": str(caminho_manifesto),
        "arquivo_registro_versao": str(caminho_registro.resolve()),
        "hash_corpus_origem_sha256": fontes["hash_corpus"],
        "hash_manifesto_sha256": fontes["manifesto"]["sha256"],
        "arquivos_referencias": [str(caminho) for caminho in referencias],
    }
    if curadoria != esperados_curadoria:
        raise ValueError("Os caminhos, hashes ou insumos da curadoria divergem.")
    corpus = _caminho_configuracao(configuracao, "arquivo_chunks")
    diretorio = _caminho_configuracao(configuracao, "diretorio_indice")
    if (
        caminhos["corpus"] != corpus or caminhos["matriz"] != diretorio / "embeddings.npy"
        or caminhos["metadados_indice"] != diretorio / "metadados.json"
        or fontes["corpus"] != caminhos_origem["corpus"]
        or fontes["diretorio_indice"] / "embeddings.npy" != caminhos_origem["matriz"]
        or fontes["diretorio_indice"] / "metadados.json" != caminhos_origem["metadados_indice"]
    ):
        raise ValueError("Os artefatos da versão e seus caminhos são incompatíveis.")
    esperada = {
        **_dados_publicos(configuracao_original), "arquivo_chunks": str(corpus),
        "diretorio_indice": str(diretorio), "curadoria": curadoria,
    }
    if _dados_publicos(configuracao) != esperada:
        raise ValueError("A curadoria deve preservar os parâmetros originais de recuperação.")
    indice = carregar_indice(diretorio, corpus)
    linhas_originais = _linhas_chunks(fontes["corpus"])
    esperado_conteudo = b"".join(linhas_originais[i] for i in fontes["linhas"])
    if corpus.read_bytes() != esperado_conteudo:
        raise ValueError("Os chunks curados não preservam integralmente as linhas originais.")
    matriz_original = fontes["indice"].matriz[fontes["linhas"]]
    if (
        indice.matriz.dtype != matriz_original.dtype or indice.matriz.shape != matriz_original.shape
        or indice.matriz.tobytes(order="C") != matriz_original.tobytes(order="C")
    ):
        raise ValueError("Os embeddings curados não correspondem exatamente às linhas originais.")
    esperados_metadados = _metadados_curados(
        fontes, corpus, caminhos["matriz"], versao, registro["criado_em"],
    )
    if indice.metadados != esperados_metadados:
        raise ValueError("Os metadados do índice não correspondem ao manifesto e à origem.")
    if registro.get("identificador_indice") != calcular_identificador_indice(indice.metadados):
        raise ValueError("O identificador pgvector da versão curada diverge.")
    if registro.get("indices_linhas_origem") != fontes["linhas"]:
        raise ValueError("As posições dos vetores de origem divergem.")
    estatisticas = _estatisticas(fontes, perfil)
    if any(registro.get(campo) != valor for campo, valor in estatisticas.items()):
        raise ValueError("As contagens ou os IDs do registro de versão divergem.")
    return {
        "status": "versao_curada_validada", "versao_corpus": versao, **estatisticas,
        "identificador_indice": registro["identificador_indice"],
        "identificador_indice_origem": origem["identificador_indice"],
        "hash_corpus_sha256": _hash_arquivo(corpus),
        "hash_matriz_sha256": _hash_arquivo(caminhos["matriz"]), "llm_calls": 0,
    }


def principal() -> None:
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--configuracao", type=Path, default=CONFIGURACAO_PADRAO)
    argumentos.add_argument("--manifesto", type=Path)
    argumentos.add_argument("--diretorio-saida", type=Path)
    argumentos.add_argument("--perfil", choices=tuple(PERFIS), default="estrito")
    modo = argumentos.add_mutually_exclusive_group()
    modo.add_argument("--somente-validar", action="store_true")
    modo.add_argument("--validar-versao", type=Path)
    opcoes = argumentos.parse_args()
    try:
        if opcoes.validar_versao:
            if opcoes.manifesto or opcoes.diretorio_saida:
                raise ValueError("--validar-versao recebe somente a configuração da versão pronta.")
            resultado = validar_versao_curada(_carregar_configuracao_segura(opcoes.validar_versao))
        else:
            if opcoes.manifesto is None:
                raise ValueError("Informe --manifesto para validar ou preparar uma versão.")
            configuracao = _carregar_configuracao_segura(opcoes.configuracao)
            if opcoes.somente_validar:
                fontes = _carregar_fontes(
                    configuracao, opcoes.configuracao, opcoes.manifesto, opcoes.perfil, None,
                )
                resultado = {"status": "fontes_validadas", **_estatisticas(fontes, opcoes.perfil), "llm_calls": 0}
            else:
                if opcoes.diretorio_saida is None:
                    raise ValueError("Informe --diretorio-saida com um diretório novo.")
                resultado = preparar_versao(
                    configuracao, opcoes.configuracao, opcoes.manifesto,
                    opcoes.diretorio_saida, opcoes.perfil,
                )
        print(json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError) as erro:
        argumentos.error(str(erro))


if __name__ == "__main__":
    principal()
