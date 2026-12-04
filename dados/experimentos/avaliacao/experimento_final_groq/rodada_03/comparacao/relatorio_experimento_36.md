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
| precision_5 | 36 | 0.2889 | 0.2000 | -0.0889 | -30.7692 |
| recall_5 | 36 | 0.5120 | 0.3727 | -0.1394 | -27.2152 |
| hit_5 | 36 | 0.9444 | 0.7500 | -0.1944 | -20.5882 |
| cobertura_completa_5 | 36 | 0.0278 | 0.0833 | 0.0556 | 200.0000 |
| mrr_5 | 36 | 0.7741 | 0.5528 | -0.2213 | -28.5885 |
| priority_1_1 | 36 | 0.5278 | 0.3333 | -0.1944 | -36.8421 |
| ndcg_5_provisorio | 36 | 0.5229 | 0.3855 | -0.1374 | -26.2703 |

Variação percentual fica indefinida quando a média A1 é zero.

| Métrica | Pares | Melhorou | Empatou | Piorou | % melhorou | % empatou | % piorou |
|---|---:|---:|---:|---:|---:|---:|---:|
| recall_5 | 36 | 5 | 12 | 19 | 13.8889 | 33.3333 | 52.7778 |
| mrr_5 | 36 | 5 | 13 | 18 | 13.8889 | 36.1111 | 50.0000 |
| ndcg_5_provisorio | 36 | 9 | 6 | 21 | 25.0000 | 16.6667 | 58.3333 |

## Espécie de IG

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| IP | 18 | 18 | 0.5278 | 0.4074 | -0.1204 |
| DO | 18 | 18 | 0.4963 | 0.3380 | -0.1583 |

## Caderno

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| Denominação de Origem Erva-mate Planalto Norte Catarinense | 6 | 6 | 0.4500 | 0.4306 | -0.0194 |
| Denominação de Origem Mel de Aroeira do Norte de Minas | 6 | 6 | 0.6111 | 0.4167 | -0.1944 |
| Denominação de Origem Vale dos Vinhedos | 6 | 6 | 0.4278 | 0.1667 | -0.2611 |
| Indicação de Procedência Região dos Inhamuns | 6 | 6 | 0.5000 | 0.3889 | -0.1111 |
| Indicação de Procedência Vale do São Francisco | 6 | 6 | 0.4444 | 0.3333 | -0.1111 |
| Indicação de Procedência Viçosa do Ceará | 6 | 6 | 0.6389 | 0.5000 | -0.1389 |

## Requisitos normativos

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| NOME_GEOGRAFICO | 2 | 2 | 0.3333 | 0.3333 | 0.0000 |
| DESCRICAO_PRODUTO | 4 | 4 | 0.3167 | 0.0000 | -0.3167 |
| DELIMITACAO_AREA | 2 | 2 | 0.5000 | 0.5000 | 0.0000 |
| PROCESSO_IP | 4 | 4 | 0.6667 | 0.2500 | -0.4167 |
| CARACTERISTICAS_DO | 4 | 4 | 0.3833 | 0.2500 | -0.1333 |
| MECANISMO_CONTROLE | 9 | 9 | 0.6185 | 0.4722 | -0.1463 |
| CONDICOES_USO | 8 | 8 | 0.4792 | 0.2188 | -0.2604 |
| SANCOES | 6 | 6 | 0.5000 | 0.6667 | 0.1667 |

Grupos por requisito se sobrepõem; a média geral conta cada case_id uma única vez.

## Acertos e cobertura

### A1

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| com_algum_acerto | 34 | 34 | 0.5422 | 0.3848 | -0.1574 |
| sem_acerto | 2 | 2 | 0.0000 | 0.1667 | 0.1667 |
| cobertura_completa | 1 | 1 | 1.0000 | 0.5000 | -0.5000 |

### A2

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| com_algum_acerto | 27 | 27 | 0.5556 | 0.4969 | -0.0586 |
| sem_acerto | 9 | 9 | 0.3815 | 0.0000 | -0.3815 |
| cobertura_completa | 3 | 3 | 0.5000 | 1.0000 | 0.5000 |

## Maiores mudanças de Recall@5

Os casos abaixo são ordenados por Δ Recall, com Δ nDCG provisório como desempate; não representam inferência estatística.

### Melhorias

- caso_0024: Recall A1=0.5000, A2=1.0000, Δ=0.5000.
- caso_0094: Recall A1=0.5000, A2=1.0000, Δ=0.5000.
- caso_0066: Recall A1=0.5000, A2=1.0000, Δ=0.5000.
- caso_0085: Recall A1=0.3333, A2=0.6667, Δ=0.3333.
- caso_0001: Recall A1=0.0000, A2=0.3333, Δ=0.3333.

### Pioras

- caso_0005: Recall A1=0.6667, A2=0.0000, Δ=-0.6667.
- caso_0014: Recall A1=0.5000, A2=0.0000, Δ=-0.5000.
- caso_0111: Recall A1=0.5000, A2=0.0000, Δ=-0.5000.
- caso_0090: Recall A1=0.5000, A2=0.0000, Δ=-0.5000.
- caso_0109: Recall A1=1.0000, A2=0.5000, Δ=-0.5000.

## Latências e consumo

Tempos em milissegundos, somente sucessos. p95 usa interpolação linear. A tabela pode incluir hipóteses reutilizadas; o JSON separa execuções novas e pares sem reutilização, sempre com quantidade de tempos conhecidos. Tempos indisponíveis permanecem null e não entram nas estatísticas.

| Arquitetura | Etapa | N conhecido | Média | Mediana | p95 |
|---|---|---:|---:|---:|---:|
| A1 | hyde_ms | 0 | — | — | — |
| A1 | embeddings_ms | 36 | 1502.9286 | 1302.3291 | 2741.2896 |
| A1 | busca_vetorial_ms | 36 | 8.1166 | 7.7720 | 10.4346 |
| A1 | total_ms | 36 | 1511.2324 | 1310.4457 | 2750.8845 |
| A2 | hyde_ms | 36 | 4186.9247 | 830.6627 | 30873.0507 |
| A2 | embeddings_ms | 36 | 525.0151 | 509.0100 | 636.8690 |
| A2 | busca_vetorial_ms | 36 | 8.1627 | 7.9834 | 9.7330 |
| A2 | total_ms | 36 | 4720.2620 | 1386.7428 | 31328.6303 |

| Arquitetura | Chamadas LLM (todos os registros) | Hipóteses reutilizadas | Registros reutilizados |
|---|---:|---:|---:|
| A1 | 0 | 0 | 0 |
| A2 | 40 | 0 | 0 |

| Arquitetura | Tokens | Soma conhecida | Registros conhecidos | Registros desconhecidos |
|---|---|---:|---:|---:|
| A1 | input_tokens | 0 | 36 | 0 |
| A1 | output_tokens | 0 | 36 | 0 |
| A1 | thought_tokens | 0 | 36 | 0 |
| A1 | total_tokens | 0 | 36 | 0 |
| A2 | input_tokens | 24275 | 32 | 4 |
| A2 | output_tokens | 5261 | 32 | 4 |
| A2 | thought_tokens | 599 | 32 | 4 |
| A2 | total_tokens | 30135 | 32 | 4 |

Contagens null não são tratadas como zero. Sem preços confiáveis, nenhum custo monetário foi estimado. Cache não estima consumo/latência de uma A2 com hipótese nova.

## Retentativas técnicas

Sucesso por entrada não significa sucesso na primeira tentativa. Latências novas incluem as esperas; chamadas e consumo incluem também as tentativas falhas, quando informados. Históricos de registros reutilizados ficam fora dos totais abaixo.

| Arquitetura | Casos com repetição | Repetições iniciadas | Falhas em tentativas | Espera total (ms) |
|---|---:|---:|---:|---:|
| A1 | 0 | 0 | 0 | 0 |
| A2 | 4 | 4 | 4 | 120001.6025 |
- A2, caso_0050, geracao_hyde, tentativa 1, HTTP 429: Geração da hipótese HyDE: A chamada Groq falhou (HTTP 429)..
- A2, caso_0085, geracao_hyde, tentativa 1, HTTP 429: Geração da hipótese HyDE: A chamada Groq falhou (HTTP 429)..
- A2, caso_0098, geracao_hyde, tentativa 1, HTTP 429: Geração da hipótese HyDE: A chamada Groq falhou (HTTP 429)..
- A2, caso_0118, geracao_hyde, tentativa 1, HTTP 429: Geração da hipótese HyDE: A chamada Groq falhou (HTTP 429)..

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
