# Comparação experimental da recuperação A1 e A2

Comparação offline de 36 casos; top-k = 5. Nenhuma busca, embedding ou chamada à LLM foi executada pela comparação.

Índice pgvector: `e93830222753d2c88e730eff0fb67a25250db197646b044f840dde6d3f33bd45`.
Assinatura da recuperação: `96c8f5cdc64a4ccd2a860ff2a74f47d35cf22523b289f1661eeed3e0801f538f`.

Provedor HyDE: `groq`; modelo solicitado: `openai/gpt-oss-120b`.


## Controle experimental

```json
{
  "assinatura_recuperacao": "96c8f5cdc64a4ccd2a860ff2a74f47d35cf22523b289f1661eeed3e0801f538f",
  "hashes_entrada_sha256": {
    "casos": "264bcbfc355eb7d80d6836aed30de3cb2c9dc6bb24a94f464cb087f1cdf985ed",
    "referencias": "51a9a8cd1b86deac361adf84726f9654b8629fd4ec4c54ae3d63d1ff01fc301a",
    "corpus": "009871497dad4b1bcca4090722c1c5198a3a12ad0207b2eceff8357c92e0bdd1",
    "configuracao": "d139bf21ab49f7d09bf457e705078c4727d85ebee2a73d3972ca32c6ffeca2e2"
  },
  "configuracao_recuperacao": {
    "arquivo_chunks": "C:\\Users\\allan\\Projetos\\iguia-ai\\dados\\processados\\chunks.jsonl",
    "diretorio_indice": "C:\\Users\\allan\\Projetos\\iguia-ai\\dados\\experimentos\\indice",
    "diretorio_modelos": "C:\\Users\\allan\\Projetos\\iguia-ai\\dados\\modelos",
    "modelo_embeddings": "BAAI/bge-m3",
    "revisao_modelo": "5617a9f61b028005a4858fdac845db406aefb181",
    "dispositivo": "cpu",
    "tamanho_lote": 2,
    "top_k": 5
  },
  "identificador_indice_pgvector": "e93830222753d2c88e730eff0fb67a25250db197646b044f840dde6d3f33bd45",
  "configuracao_hyde": {
    "provedor": "groq",
    "modelo": "openai/gpt-oss-120b",
    "tempo_limite_ms": 30000,
    "limite_caracteres_entrada": 60000,
    "parametros_geracao": {
      "temperatura": 0.0,
      "limite_tokens_saida": 1024
    },
    "pensamento": "esforco_configurado_sem_raciocinio_no_texto",
    "tentativas_sdk": 1,
    "variabilidade": "Temperatura zero nao garante determinismo entre execucoes do provedor.",
    "incluir_raciocinio": false,
    "esforco_raciocinio": "low"
  },
  "provedor_hyde": "groq",
  "provedor_hyde_inferido_do_historico": false
}
```

## Execuções e pareamento

- A1: 36 registros, 36 sucessos, 0 falhas; 0 sucessos sem referências.
- A2: 36 registros, 36 sucessos, 0 falhas; 0 sucessos sem referências.

Comparação principal: 36 pares com sucesso nas duas estratégias.
Ausentes na A1: 0; ausentes na A2: 0; pares com falha: 0.
Transcrições marcadas como pendentes: 24.

## Qualidade nos pares com sucesso

| Métrica | Pares avaliáveis | A1 | A2 | Δ A2 − A1 | Variação (%) |
|---|---:|---:|---:|---:|---:|
| precision_5 | 36 | 0.2889 | 0.2167 | -0.0722 | -25.0000 |
| recall_5 | 36 | 0.5120 | 0.3847 | -0.1273 | -24.8644 |
| hit_5 | 36 | 0.9444 | 0.7778 | -0.1667 | -17.6471 |
| cobertura_completa_5 | 36 | 0.0278 | 0.0556 | 0.0278 | 100.0000 |
| mrr_5 | 36 | 0.7741 | 0.6213 | -0.1528 | -19.7368 |
| priority_1_1 | 36 | 0.5278 | 0.4167 | -0.1111 | -21.0526 |
| ndcg_5_provisorio | 36 | 0.5229 | 0.4078 | -0.1151 | -22.0198 |

Variação percentual fica indefinida quando a média A1 é zero.

| Métrica | Pares | Melhorou | Empatou | Piorou | % melhorou | % empatou | % piorou |
|---|---:|---:|---:|---:|---:|---:|---:|
| recall_5 | 36 | 4 | 17 | 15 | 11.1111 | 47.2222 | 41.6667 |
| mrr_5 | 36 | 8 | 12 | 16 | 22.2222 | 33.3333 | 44.4444 |
| ndcg_5_provisorio | 36 | 13 | 5 | 18 | 36.1111 | 13.8889 | 50.0000 |

## Espécie de IG

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| IP | 18 | 18 | 0.5278 | 0.3796 | -0.1481 |
| DO | 18 | 18 | 0.4963 | 0.3898 | -0.1065 |

## Caderno

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| Denominação de Origem Erva-mate Planalto Norte Catarinense | 6 | 6 | 0.4500 | 0.3806 | -0.0694 |
| Denominação de Origem Mel de Aroeira do Norte de Minas | 6 | 6 | 0.6111 | 0.3333 | -0.2778 |
| Denominação de Origem Vale dos Vinhedos | 6 | 6 | 0.4278 | 0.4556 | 0.0278 |
| Indicação de Procedência Região dos Inhamuns | 6 | 6 | 0.5000 | 0.2778 | -0.2222 |
| Indicação de Procedência Vale do São Francisco | 6 | 6 | 0.4444 | 0.3889 | -0.0556 |
| Indicação de Procedência Viçosa do Ceará | 6 | 6 | 0.6389 | 0.4722 | -0.1667 |

## Requisitos normativos

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| NOME_GEOGRAFICO | 2 | 2 | 0.3333 | 0.3333 | 0.0000 |
| DESCRICAO_PRODUTO | 4 | 4 | 0.3167 | 0.2333 | -0.0833 |
| DELIMITACAO_AREA | 2 | 2 | 0.5000 | 0.6667 | 0.1667 |
| PROCESSO_IP | 4 | 4 | 0.6667 | 0.1667 | -0.5000 |
| CARACTERISTICAS_DO | 4 | 4 | 0.3833 | 0.3000 | -0.0833 |
| MECANISMO_CONTROLE | 9 | 9 | 0.6185 | 0.5537 | -0.0648 |
| CONDICOES_USO | 8 | 8 | 0.4792 | 0.1771 | -0.3021 |
| SANCOES | 6 | 6 | 0.5000 | 0.5833 | 0.0833 |

Grupos por requisito se sobrepõem; a média geral conta cada case_id uma única vez.

## Acertos e cobertura

### A1

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| com_algum_acerto | 34 | 34 | 0.5422 | 0.3681 | -0.1740 |
| sem_acerto | 2 | 2 | 0.0000 | 0.6667 | 0.6667 |
| cobertura_completa | 1 | 1 | 1.0000 | 0.0000 | -1.0000 |

### A2

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| com_algum_acerto | 28 | 28 | 0.4976 | 0.4946 | -0.0030 |
| sem_acerto | 8 | 8 | 0.5625 | 0.0000 | -0.5625 |
| cobertura_completa | 2 | 2 | 0.2500 | 1.0000 | 0.7500 |

## Maiores mudanças de Recall@5

Os casos abaixo são ordenados por Δ Recall, com Δ nDCG provisório como desempate; não representam inferência estatística.

### Melhorias

- caso_0125: Recall A1=0.0000, A2=1.0000, Δ=1.0000.
- caso_0024: Recall A1=0.5000, A2=1.0000, Δ=0.5000.
- caso_0085: Recall A1=0.3333, A2=0.6667, Δ=0.3333.
- caso_0001: Recall A1=0.0000, A2=0.3333, Δ=0.3333.

### Pioras

- caso_0109: Recall A1=1.0000, A2=0.0000, Δ=-1.0000.
- caso_0030: Recall A1=0.6667, A2=0.0000, Δ=-0.6667.
- caso_0005: Recall A1=0.6667, A2=0.0000, Δ=-0.6667.
- caso_0014: Recall A1=0.5000, A2=0.0000, Δ=-0.5000.
- caso_0111: Recall A1=0.5000, A2=0.0000, Δ=-0.5000.

## Latências e consumo

Tempos em milissegundos, somente sucessos. p95 usa interpolação linear. A tabela pode incluir hipóteses reutilizadas; o JSON separa execuções novas e pares sem reutilização, sempre com quantidade de tempos conhecidos. Tempos indisponíveis permanecem null e não entram nas estatísticas.

| Arquitetura | Etapa | N conhecido | Média | Mediana | p95 |
|---|---|---:|---:|---:|---:|
| A1 | hyde_ms | 0 | — | — | — |
| A1 | embeddings_ms | 36 | 1479.4946 | 1287.1263 | 2417.0456 |
| A1 | busca_vetorial_ms | 36 | 7.1349 | 7.0428 | 8.7106 |
| A1 | total_ms | 36 | 1486.7961 | 1294.1090 | 2423.0310 |
| A2 | hyde_ms | 36 | 5021.1857 | 791.1203 | 30931.5233 |
| A2 | embeddings_ms | 36 | 487.2979 | 476.8946 | 633.3754 |
| A2 | busca_vetorial_ms | 36 | 7.9088 | 7.8522 | 8.9701 |
| A2 | total_ms | 36 | 5516.5534 | 1260.7552 | 31490.2936 |

| Arquitetura | Chamadas LLM (todos os registros) | Hipóteses reutilizadas | Registros reutilizados |
|---|---:|---:|---:|
| A1 | 0 | 0 | 0 |
| A2 | 41 | 0 | 0 |

| Arquitetura | Tokens | Soma conhecida | Registros conhecidos | Registros desconhecidos |
|---|---|---:|---:|---:|
| A1 | input_tokens | 0 | 36 | 0 |
| A1 | output_tokens | 0 | 36 | 0 |
| A1 | thought_tokens | 0 | 36 | 0 |
| A1 | total_tokens | 0 | 36 | 0 |
| A2 | input_tokens | 23164 | 31 | 5 |
| A2 | output_tokens | 4949 | 31 | 5 |
| A2 | thought_tokens | 532 | 31 | 5 |
| A2 | total_tokens | 28645 | 31 | 5 |

Contagens null não são tratadas como zero. Sem preços confiáveis, nenhum custo monetário foi estimado. Cache não estima consumo/latência de uma A2 com hipótese nova.

## Retentativas técnicas

Sucesso por entrada não significa sucesso na primeira tentativa. Latências novas incluem as esperas; chamadas e consumo incluem também as tentativas falhas, quando informados. Históricos de registros reutilizados ficam fora dos totais abaixo.

| Arquitetura | Casos com repetição | Repetições iniciadas | Falhas em tentativas | Espera total (ms) |
|---|---:|---:|---:|---:|
| A1 | 0 | 0 | 0 | 0 |
| A2 | 5 | 5 | 5 | 150003.0326 |
- A2, caso_0046, geracao_hyde, tentativa 1, HTTP 429: Geração da hipótese HyDE: A chamada Groq falhou (HTTP 429)..
- A2, caso_0066, geracao_hyde, tentativa 1, HTTP 429: Geração da hipótese HyDE: A chamada Groq falhou (HTTP 429)..
- A2, caso_0093, geracao_hyde, tentativa 1, HTTP 429: Geração da hipótese HyDE: A chamada Groq falhou (HTTP 429)..
- A2, caso_0103, geracao_hyde, tentativa 1, HTTP 429: Geração da hipótese HyDE: A chamada Groq falhou (HTTP 429)..
- A2, caso_0125, geracao_hyde, tentativa 1, HTTP 429: Geração da hipótese HyDE: A chamada Groq falhou (HTTP 429)..

## Falhas técnicas finais

Nenhuma entrada terminou com falha técnica. As falhas das tentativas recuperadas constam acima.

## Definições e limitações

- precision_5: Número de IDs esperados recuperados entre os cinco primeiros dividido por 5.
- recall_5: Número de IDs esperados recuperados entre os cinco primeiros dividido pelo total de referências.
- mrr_5: Recíproco da primeira posição relevante, ou zero se nenhuma referência foi encontrada.
- priority_1_1: 1 quando a primeira referência do gabarito ocupa a primeira posição recuperada; 0 nos demais casos.
- ndcg_5_provisorio: Ganho linear n-prioridade+1; DCG soma ganho/log2(posição+1); IDCG ordena as primeiras min(5,n) referências. Ganhos heurísticos, não relevância graduada validada.
- p95: Percentil por interpolação linear no índice (n-1)*0,95 dos valores ordenados.
- sem_referencias: Notas null, excluídas das médias; erros técnicos também não recebem notas artificiais.

- Gabarito e prioridades precisam de revisão humana; validação de IDs/hash não autentica anotações nem transcrições.
- Referências não anotadas podem ser pertinentes. Precision@5 inferior a 1 não implica perda de cobertura quando há menos de cinco referências.
- nDCG usa ganhos lineares provisórios derivados da ordem, sem notas de relevância graduada humana.
- A comparação principal utiliza somente pares com sucesso em ambas as estratégias; resultados individuais podem ter denominadores diferentes.
- A amostra de seções de cadernos aprovados não constitui amostra aleatória; seções do mesmo caderno não são observações independentes.
- Grupos de requisitos se sobrepõem: um caso pode aparecer em vários grupos, sem duplicação na média geral.
- Reutilização de hipótese/registro não representa uma A2 com geração nova: consumo e latência atuais não estimam esse cenário; tempos históricos incompletos permanecem null.
- Temperatura/configuração mais determinística possível não garantem identidade entre gerações do provedor.
- Não foram calculados custo monetário, testes de significância ou superioridade estatística; não há avaliação de orientação final/faithfulness nesta rodada.
- Casos concluídos com sucesso podem conter tentativas técnicas falhas. Retentativas novas incluem esperas nas latências e todas as chamadas/consumos disponíveis; históricos reutilizados não representam novas tentativas.
