# Comparação experimental da recuperação A1 e A2

Comparação offline de 36 casos; top-k = 5. Nenhuma busca, embedding ou chamada à LLM foi executada pela comparação.

Índice pgvector: `e93830222753d2c88e730eff0fb67a25250db197646b044f840dde6d3f33bd45`.
Assinatura da recuperação: `96c8f5cdc64a4ccd2a860ff2a74f47d35cf22523b289f1661eeed3e0801f538f`.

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
    "modelo": "gemini-3.5-flash-lite",
    "tempo_limite_ms": 30000,
    "limite_caracteres_entrada": 60000,
    "parametros_geracao": {
      "temperatura": 0.0,
      "limite_tokens_saida": 1024
    },
    "pensamento": "padrao_do_modelo",
    "tentativas_sdk": 1,
    "variabilidade": "Temperatura zero nao garante determinismo entre execucoes do provedor."
  }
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
| recall_5 | 36 | 0.5120 | 0.3644 | -0.1477 | -28.8427 |
| hit_5 | 36 | 0.9444 | 0.7778 | -0.1667 | -17.6471 |
| cobertura_completa_5 | 36 | 0.0278 | 0.0556 | 0.0278 | 100.0000 |
| mrr_5 | 36 | 0.7741 | 0.6167 | -0.1574 | -20.3349 |
| priority_1_1 | 36 | 0.5278 | 0.4444 | -0.0833 | -15.7895 |
| ndcg_5_provisorio | 36 | 0.5229 | 0.4245 | -0.0984 | -18.8259 |

Variação percentual fica indefinida quando a média A1 é zero.

| Métrica | Pares | Melhorou | Empatou | Piorou | % melhorou | % empatou | % piorou |
|---|---:|---:|---:|---:|---:|---:|---:|
| recall_5 | 36 | 3 | 15 | 18 | 8.3333 | 41.6667 | 50.0000 |
| mrr_5 | 36 | 5 | 18 | 13 | 13.8889 | 50.0000 | 36.1111 |
| ndcg_5_provisorio | 36 | 10 | 4 | 22 | 27.7778 | 11.1111 | 61.1111 |

## Espécie de IG

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| IP | 18 | 18 | 0.5278 | 0.4167 | -0.1111 |
| DO | 18 | 18 | 0.4963 | 0.3120 | -0.1843 |

## Caderno

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| Denominação de Origem Erva-mate Planalto Norte Catarinense | 6 | 6 | 0.4500 | 0.2361 | -0.2139 |
| Denominação de Origem Mel de Aroeira do Norte de Minas | 6 | 6 | 0.6111 | 0.4167 | -0.1944 |
| Denominação de Origem Vale dos Vinhedos | 6 | 6 | 0.4278 | 0.2833 | -0.1444 |
| Indicação de Procedência Região dos Inhamuns | 6 | 6 | 0.5000 | 0.3056 | -0.1944 |
| Indicação de Procedência Vale do São Francisco | 6 | 6 | 0.4444 | 0.4444 | 0.0000 |
| Indicação de Procedência Viçosa do Ceará | 6 | 6 | 0.6389 | 0.5000 | -0.1389 |

## Requisitos normativos

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| NOME_GEOGRAFICO | 2 | 2 | 0.3333 | 0.1667 | -0.1667 |
| DESCRICAO_PRODUTO | 4 | 4 | 0.3167 | 0.1333 | -0.1833 |
| DELIMITACAO_AREA | 2 | 2 | 0.5000 | 0.5000 | 0.0000 |
| PROCESSO_IP | 4 | 4 | 0.6667 | 0.5000 | -0.1667 |
| CARACTERISTICAS_DO | 4 | 4 | 0.3833 | 0.2500 | -0.1333 |
| MECANISMO_CONTROLE | 9 | 9 | 0.6185 | 0.4574 | -0.1611 |
| CONDICOES_USO | 8 | 8 | 0.4792 | 0.1354 | -0.3438 |
| SANCOES | 6 | 6 | 0.5000 | 0.5833 | 0.0833 |

Grupos por requisito se sobrepõem; a média geral conta cada case_id uma única vez.

## Acertos e cobertura

### A1

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| com_algum_acerto | 34 | 34 | 0.5422 | 0.3711 | -0.1711 |
| sem_acerto | 2 | 2 | 0.0000 | 0.2500 | 0.2500 |
| cobertura_completa | 1 | 1 | 1.0000 | 0.5000 | -0.5000 |

### A2

| Grupo | Casos | Pares com sucesso | Recall A1 | Recall A2 | Δ Recall |
|---|---:|---:|---:|---:|---:|
| com_algum_acerto | 28 | 28 | 0.5500 | 0.4685 | -0.0815 |
| sem_acerto | 8 | 8 | 0.3792 | 0.0000 | -0.3792 |
| cobertura_completa | 2 | 2 | 0.5833 | 1.0000 | 0.4167 |

## Maiores mudanças de Recall@5

Os casos abaixo são ordenados por Δ Recall, com Δ nDCG provisório como desempate; não representam inferência estatística.

### Melhorias

- caso_0125: Recall A1=0.0000, A2=0.5000, Δ=0.5000.
- caso_0066: Recall A1=0.5000, A2=1.0000, Δ=0.5000.
- caso_0005: Recall A1=0.6667, A2=1.0000, Δ=0.3333.

### Pioras

- caso_0063: Recall A1=0.6667, A2=0.0000, Δ=-0.6667.
- caso_0111: Recall A1=0.5000, A2=0.0000, Δ=-0.5000.
- caso_0090: Recall A1=0.5000, A2=0.0000, Δ=-0.5000.
- caso_0039: Recall A1=0.5000, A2=0.0000, Δ=-0.5000.
- caso_0109: Recall A1=1.0000, A2=0.5000, Δ=-0.5000.

## Latências e consumo

Tempos em milissegundos, somente sucessos. p95 usa interpolação linear. A tabela pode incluir hipóteses reutilizadas; o JSON separa execuções novas e pares sem reutilização, sempre com quantidade de tempos conhecidos. Tempos indisponíveis permanecem null e não entram nas estatísticas.

| Arquitetura | Etapa | N conhecido | Média | Mediana | p95 |
|---|---|---:|---:|---:|---:|
| A1 | hyde_ms | 0 | — | — | — |
| A1 | embeddings_ms | 36 | 1779.6540 | 1665.2625 | 2958.7138 |
| A1 | busca_vetorial_ms | 36 | 10.5020 | 9.9459 | 15.2991 |
| A1 | total_ms | 36 | 1790.3763 | 1675.3513 | 2968.9546 |
| A2 | hyde_ms | 36 | 8956.3094 | 8337.2342 | 23025.5638 |
| A2 | embeddings_ms | 36 | 862.6882 | 763.7587 | 1554.9658 |
| A2 | busca_vetorial_ms | 36 | 9.8761 | 9.5337 | 12.9360 |
| A2 | total_ms | 36 | 9829.1165 | 9003.5903 | 23820.1524 |

| Arquitetura | Chamadas LLM (todos os registros) | Hipóteses reutilizadas | Registros reutilizados |
|---|---:|---:|---:|
| A1 | 0 | 0 | 0 |
| A2 | 36 | 0 | 0 |

| Arquitetura | Tokens | Soma conhecida | Registros conhecidos | Registros desconhecidos |
|---|---|---:|---:|---:|
| A1 | input_tokens | 0 | 36 | 0 |
| A1 | output_tokens | 0 | 36 | 0 |
| A1 | thought_tokens | 0 | 36 | 0 |
| A1 | total_tokens | 0 | 36 | 0 |
| A2 | input_tokens | 20206 | 36 | 0 |
| A2 | output_tokens | 6786 | 36 | 0 |
| A2 | thought_tokens | 0 | 0 | 36 |
| A2 | total_tokens | 26992 | 36 | 0 |

Contagens null não são tratadas como zero. Sem preços confiáveis, nenhum custo monetário foi estimado. Cache não estima consumo/latência de uma A2 com hipótese nova.

## Falhas técnicas

Nenhuma falha técnica registrada nos arquivos comparados.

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
