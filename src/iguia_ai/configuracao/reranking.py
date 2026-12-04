"""Parametros publicos e reproduziveis do reranker local."""

import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path


MODELO_RERANKER = "BAAI/bge-reranker-v2-m3"
REVISAO_RERANKER = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
VERSAO_FLAG_EMBEDDING = "1.4.2"
RAIZ_PROJETO = Path(__file__).resolve().parents[3]
CONFIGURACAO_RERANKING_PADRAO = RAIZ_PROJETO / "dados/experimentos/configuracao_reranking.json"


@dataclass(frozen=True)
class ConfiguracaoReranking:
    habilitado: bool = True
    modelo: str = MODELO_RERANKER
    revisao: str = REVISAO_RERANKER
    backend: str = "FlagEmbedding"
    versao_backend: str = VERSAO_FLAG_EMBEDDING
    dispositivo: str = "cpu"
    tamanho_lote: int = 2
    limite_tokens: int = 1024
    limite_tokens_consulta: int = 256
    quantidade_candidatos: int = 20
    quantidade_final: int = 5
    campo_documento: str = "texto_recuperacao"
    normalizar_scores: bool = False

    def __post_init__(self):
        if self.habilitado is not True:
            raise ValueError("Esta configuracao representa reranking habilitado; omita --reranking para desabilitar.")
        if self.modelo != MODELO_RERANKER:
            raise ValueError("O experimento utiliza somente BAAI/bge-reranker-v2-m3.")
        if not isinstance(self.revisao, str) or not re.fullmatch(r"[0-9a-f]{40}", self.revisao):
            raise ValueError("A revisao do reranker deve ser um commit completo de 40 caracteres.")
        if self.backend != "FlagEmbedding" or self.versao_backend != VERSAO_FLAG_EMBEDDING:
            raise ValueError("O backend do reranker deve ser FlagEmbedding 1.4.2.")
        if self.dispositivo != "cpu":
            raise ValueError("Este protocolo de reranking utiliza CPU.")
        for campo in ("tamanho_lote", "limite_tokens", "limite_tokens_consulta", "quantidade_candidatos", "quantidade_final"):
            valor = getattr(self, campo)
            if not isinstance(valor, int) or isinstance(valor, bool) or valor < 1:
                raise ValueError(f"{campo} deve ser um inteiro positivo.")
        if self.quantidade_final != 5:
            raise ValueError("O protocolo exige cinco resultados finais.")
        if self.quantidade_candidatos < self.quantidade_final:
            raise ValueError("A quantidade de candidatos deve ser igual ou superior a quantidade final.")
        if not 8 <= self.limite_tokens <= 8192:
            raise ValueError("O limite do par deve estar entre 8 e 8192 tokens.")
        if self.limite_tokens_consulta > self.limite_tokens - 4:
            raise ValueError("Reserve pelo menos quatro tokens especiais no limite do par.")
        if self.campo_documento != "texto_recuperacao":
            raise ValueError("O reranker utiliza o texto_recuperacao integral de cada candidato.")
        if self.normalizar_scores is not False:
            raise ValueError("Os scores devem ser logits brutos, sem normalizacao ou fusao.")

    def publica(self) -> dict:
        """Nao inclui caminhos locais, credenciais ou tempos de execucao."""
        return {
            **asdict(self), "precisao": "float32",
            "truncamento": {
                "lado": "right", "consulta": "ate_limite_tokens_consulta_sem_especiais",
                "documento": "ate_limite_tokens_sem_especiais",
                "par": "only_second_ate_limite_tokens_com_especiais",
            },
            "desempate": "ordem_original_da_busca_vetorial",
        }


def carregar_configuracao_reranking(
    caminho: Path = CONFIGURACAO_RERANKING_PADRAO, *, quantidade_candidatos: int | None = None,
) -> ConfiguracaoReranking:
    dados = json.loads(Path(caminho).read_text(encoding="utf-8-sig"))
    if not isinstance(dados, dict):
        raise ValueError("A configuracao de reranking deve ser um objeto JSON.")
    desconhecidos = dados.keys() - ConfiguracaoReranking.__dataclass_fields__.keys()
    if desconhecidos:
        raise ValueError(f"Campos de reranking desconhecidos: {sorted(desconhecidos)}.")
    configuracao = ConfiguracaoReranking(**dados)
    return replace(configuracao, quantidade_candidatos=quantidade_candidatos) if quantidade_candidatos is not None else configuracao
