"""Cross-encoder BGE local com scores brutos e auditoria de todos os candidatos."""

from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Sequence

from iguia_ai.configuracao.reranking import ConfiguracaoReranking
from iguia_ai.recuperacao.recuperador import ResultadoRecuperacao


ARQUIVOS_MODELO = (
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "sentencepiece.bpe.model",
)


@dataclass(frozen=True)
class ResultadoReranking:
    selecionados: tuple[ResultadoRecuperacao, ...]
    candidatos: tuple[dict, ...]
    tokens_pares: tuple[dict, ...]


class RerankerBge:
    def __init__(
        self, configuracao: ConfiguracaoReranking, *, diretorio_modelos: Path | None = None,
        somente_local: bool = True,
    ):
        if not isinstance(configuracao, ConfiguracaoReranking):
            raise ValueError("Forneca uma ConfiguracaoReranking validada.")
        if not isinstance(somente_local, bool):
            raise ValueError("somente_local deve ser booleano.")
        self.configuracao = configuracao
        self.diretorio_modelos = Path(diretorio_modelos) if diretorio_modelos is not None else None
        self.somente_local = somente_local
        self.modelo = None
        self.tempo_carregamento_ms: float | None = None

    def carregar_modelo(self) -> None:
        """Carrega uma unica vez; a preparacao e medida fora da inferencia por caso."""
        if self.modelo is not None:
            return
        inicio = perf_counter()
        try:
            from huggingface_hub import snapshot_download
            from FlagEmbedding import FlagReranker

            instalada = version("FlagEmbedding")
            if instalada != self.configuracao.versao_backend:
                raise ValueError("A versao instalada do FlagEmbedding difere da configuracao experimental.")
            caminho = Path(snapshot_download(
                repo_id=self.configuracao.modelo, revision=self.configuracao.revisao,
                cache_dir=str(self.diretorio_modelos) if self.diretorio_modelos else None,
                local_files_only=self.somente_local, allow_patterns=list(ARQUIVOS_MODELO),
            ))
            if caminho.name != self.configuracao.revisao:
                raise ValueError("O snapshot encontrado nao corresponde a revisao fixada do reranker.")
            modelo = FlagReranker(
                str(caminho), use_fp16=False, devices=[self.configuracao.dispositivo],
                batch_size=self.configuracao.tamanho_lote,
                max_length=self.configuracao.limite_tokens,
                query_max_length=self.configuracao.limite_tokens_consulta,
                normalize=False, trust_remote_code=False,
            )
            modelo.tokenizer.truncation_side = "right"
            self.modelo = modelo
        except (ImportError, PackageNotFoundError) as erro:
            raise RuntimeError("Instale as dependencias do projeto com o extra reranking para carregar o cross-encoder.") from erro
        finally:
            self.tempo_carregamento_ms = (perf_counter() - inicio) * 1000

    def metadados_publicos(self) -> dict:
        versoes = {}
        for nome in ("FlagEmbedding", "torch", "transformers", "tokenizers", "huggingface-hub"):
            try:
                versoes[nome] = version(nome)
            except PackageNotFoundError:
                versoes[nome] = None
        return {
            **self.configuracao.publica(), "versoes_bibliotecas": versoes,
            "revisao_efetiva": self.configuracao.revisao if self.modelo is not None else None,
            "tempo_carregamento_ms": self.tempo_carregamento_ms,
            "modelo_carregado": self.modelo is not None,
        }

    def _auditar_tokens(self, consulta: str, candidatos: Sequence[ResultadoRecuperacao]) -> tuple[dict, ...]:
        tokenizer = self.modelo.tokenizer
        consulta_tokens = tokenizer(consulta, add_special_tokens=False, truncation=False, padding=False)["input_ids"]
        documentos_tokens = tokenizer(
            [getattr(item.chunk, self.configuracao.campo_documento) for item in candidatos],
            add_special_tokens=False, truncation=False, padding=False,
        )["input_ids"]
        especiais = tokenizer.num_special_tokens_to_add(pair=True)
        consulta_usados = min(len(consulta_tokens), self.configuracao.limite_tokens_consulta)
        if consulta_usados + especiais > self.configuracao.limite_tokens:
            raise ValueError("O limite do par nao comporta a consulta e os tokens especiais.")
        auditoria = []
        for item, documento in zip(candidatos, documentos_tokens, strict=True):
            documento_usados = min(len(documento), self.configuracao.limite_tokens,
                                   self.configuracao.limite_tokens - consulta_usados - especiais)
            auditoria.append({
                "id_chunk": item.chunk.id_chunk,
                "tokens_consulta_original": len(consulta_tokens), "tokens_consulta_utilizados": consulta_usados,
                "tokens_documento_original": len(documento), "tokens_documento_utilizados": documento_usados,
                "tokens_especiais": especiais,
                "tokens_par_original": len(consulta_tokens) + len(documento) + especiais,
                "tokens_par_utilizados": consulta_usados + documento_usados + especiais,
                "consulta_truncada": consulta_usados < len(consulta_tokens),
                "documento_truncado": documento_usados < len(documento),
            })
        return tuple(auditoria)

    def reordenar(self, consulta: str, candidatos: Sequence[ResultadoRecuperacao]) -> ResultadoReranking:
        if not isinstance(consulta, str) or not consulta.strip():
            raise ValueError("A consulta de referencia para o reranker deve ser um texto nao vazio.")
        candidatos = tuple(candidatos)
        if len(candidatos) > self.configuracao.quantidade_candidatos:
            raise ValueError("A lista excede a quantidade de candidatos configurada.")
        if any(not isinstance(item, ResultadoRecuperacao) for item in candidatos):
            raise ValueError("O reranker requer candidatos ResultadoRecuperacao.")
        if len({item.chunk.id_chunk for item in candidatos}) != len(candidatos):
            raise ValueError("Os candidatos nao podem repetir identificadores de chunks.")
        if any(not isinstance(item.similaridade, (int, float)) or not isfinite(item.similaridade) for item in candidatos):
            raise ValueError("As similaridades vetoriais devem ser numeros finitos.")
        if not candidatos:
            return ResultadoReranking((), (), ())
        self.carregar_modelo()
        pares = [[consulta, getattr(item.chunk, self.configuracao.campo_documento)] for item in candidatos]
        auditoria = self._auditar_tokens(consulta, candidatos)
        scores = self.modelo.compute_score(
            pares, batch_size=self.configuracao.tamanho_lote,
            max_length=self.configuracao.limite_tokens,
            query_max_length=self.configuracao.limite_tokens_consulta, normalize=False,
        )
        if hasattr(scores, "tolist"):
            scores = scores.tolist()
        if isinstance(scores, (int, float)):
            scores = [scores]
        try:
            scores = [float(score) for score in scores]
        except (TypeError, ValueError) as erro:
            raise ValueError("O reranker retornou scores invalidos.") from erro
        if len(scores) != len(candidatos) or any(not isfinite(score) for score in scores):
            raise ValueError("O reranker deve retornar um score finito para cada candidato.")
        ordem = sorted(range(len(candidatos)), key=lambda indice: (-scores[indice], indice))
        documentos = tuple({
            **asdict(candidatos[indice].chunk), "rank_vetorial": indice + 1,
            "similaridade": float(candidatos[indice].similaridade), "score_reranker": scores[indice],
            "rank_reranking": posicao, "selecionado": posicao <= self.configuracao.quantidade_final,
        } for posicao, indice in enumerate(ordem, 1))
        return ResultadoReranking(
            tuple(candidatos[indice] for indice in ordem[:self.configuracao.quantidade_final]),
            documentos, auditoria,
        )
