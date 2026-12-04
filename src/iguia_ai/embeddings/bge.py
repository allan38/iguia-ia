"""Embeddings dense locais, sem modificar ou truncar os textos do corpus."""

import json
import os
import re
from pathlib import Path

import numpy as np


MODELO_BGE = "BAAI/bge-m3"
REVISAO_BGE = "5617a9f61b028005a4858fdac845db406aefb181"


class EmbeddingsBge:
    def __init__(
        self,
        revisao: str = REVISAO_BGE,
        diretorio_modelos: Path | None = None,
        dispositivo: str = "cpu",
        tamanho_lote: int = 2,
        somente_local: bool = False,
    ):
        if not re.fullmatch(r"[0-9a-f]{40}", revisao):
            raise ValueError("A revisão do BGE deve ser um hash de commit completo.")
        if not isinstance(tamanho_lote, int) or isinstance(tamanho_lote, bool) or tamanho_lote < 1:
            raise ValueError("O tamanho do lote deve ser um inteiro positivo.")
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        self.nome_modelo = MODELO_BGE
        self.revisao = revisao
        self.tamanho_lote = tamanho_lote
        self.dispositivo = dispositivo
        opcoes = {
            "revision": revisao,
            "cache_dir": str(diretorio_modelos) if diretorio_modelos else None,
            "local_files_only": somente_local,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(MODELO_BGE, trust_remote_code=False, **opcoes)
        caminho_configuracao = hf_hub_download(
            MODELO_BGE, filename="sentence_bert_config.json", **opcoes,
        )
        self.limite_tokens = json.loads(Path(caminho_configuracao).read_text(encoding="utf-8"))["max_seq_length"]
        self.opcoes_modelo = {
            "revision": revisao,
            "cache_folder": opcoes["cache_dir"],
            "device": dispositivo,
            "local_files_only": somente_local,
            "trust_remote_code": False,
            "model_kwargs": {"use_safetensors": False},
        }
        # Pesos só são carregados quando há textos válidos para gerar embeddings.
        self.modelo = None

    def contar_tokens(self, textos: list[str]) -> list[int]:
        if not textos or any(not isinstance(texto, str) or not texto.strip() for texto in textos):
            raise ValueError("É necessário fornecer textos não vazios.")
        # Inclui tokens especiais e desativa o corte padrão do tokenizer.
        tokens = self.tokenizer(
            textos, add_special_tokens=True, truncation=False, padding=False,
        )
        return [len(sequencia) for sequencia in tokens["input_ids"]]

    def validar_textos(self, textos: list[str]) -> list[int]:
        quantidades = self.contar_tokens(textos)
        excessos = [
            f"posição {posicao}: {quantidade} tokens"
            for posicao, quantidade in enumerate(quantidades)
            if quantidade > self.limite_tokens
        ]
        if excessos:
            raise ValueError(
                f"Textos excedem o limite de {self.limite_tokens} tokens do BGE: "
                + "; ".join(excessos)
                + ". Nenhum texto foi truncado; reveja a entrada antes de indexar."
            )
        return quantidades

    def carregar_modelo(self) -> None:
        """Carrega o encoder uma vez; permite separar preparação de latência de busca."""
        # Transformers pode converter .bin remotamente em segundo plano.
        # O experimento utiliza somente os pesos originais da revisão fixada.
        os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
        if self.modelo is None:
            from sentence_transformers import SentenceTransformer

            self.modelo = SentenceTransformer(MODELO_BGE, **self.opcoes_modelo)
        if self.modelo.max_seq_length != self.limite_tokens:
            raise ValueError("O limite efetivo do encoder difere da configuração validada.")

    def gerar(self, textos: list[str], mostrar_progresso: bool = False) -> np.ndarray:
        self.validar_textos(textos)
        self.carregar_modelo()
        return self.modelo.encode(
            textos,
            batch_size=self.tamanho_lote,
            normalize_embeddings=True,
            convert_to_numpy=True,
            precision="float32",
            prompt="",
            show_progress_bar=mostrar_progresso,
        )
