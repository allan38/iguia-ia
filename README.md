# IGuia AI

Serviço experimental de inteligência artificial do **IGuia**, projeto de
pesquisa voltado ao apoio à construção de Cadernos de Especificações Técnicas
de Indicações Geográficas brasileiras. Este repositório reúne o pipeline RAG
e o pacote de replicação dos experimentos de recuperação de evidências do INPI.

O backend Java/Spring Boot é desenvolvido separadamente. A integração HTTP
com esse backend ainda não está implementada neste serviço Python.

## O que está implementado

```text
PDF → extração → parsing estrutural → chunking → embeddings BGE-M3
    → PostgreSQL/pgvector → recuperação → reranking opcional → contexto → LLM
```

O experimento quantitativo termina na recuperação dos chunks. A geração de
orientação final existe como fluxo separado e não integra suas métricas.

| Configuração | Consulta | HyDE | Prompt da hipótese |
|---|---|---|---|
| A1 | completa | não | — |
| A1.2 | normativa | não | — |
| A2.1 | completa | sim | 1 |
| A2.2 | normativa | sim | 1 |
| A2.3 | normativa | sim | 2, recalibrado |

A consulta normativa contém espécie de IG, título original da seção e
descrições dos requisitos associados, obtidas do catálogo semântico.
Na recuperação com HyDE, somente a hipótese gerada é convertida em embedding.

Cada configuração também possui uma variante **`-R`**, habilitada por
`--reranking`: recupera inicialmente 20 candidatos, aplica o cross-encoder
local e seleciona cinco resultados. O reranker recebe a consulta original
da configuração, inclusive nas variantes HyDE.

**Estado dos resultados distribuídos:** existem três rodadas de cada uma
das cinco configurações sem reranking, com 36 casos por execução. As cinco
variantes `-R` estão implementadas e possuem testes locais; não há resultados
experimentais delas nesta distribuição. Curadoria de corpus é uma preparação
exploratória separada e não deve ser confundida com o corpus principal.

## Conteúdo do pacote de replicação

| Local | Conteúdo |
|---|---|
| `src/iguia_ai/` | Código do pipeline e comandos de avaliação/análise |
| `src/iguia_ai/geracao/prompts.py` | Instruções e versões dos prompts |
| `testes/` | Testes automatizados; não são resíduos de desenvolvimento |
| `dados/brutos/` | PDFs do Manual e da Portaria utilizados no corpus |
| `dados/processados/` | 272 chunks congelados e relatório de processamento |
| `dados/experimentos/configuracao_recuperacao.json` | Modelo, revisão, caminhos e top-k |
| `dados/experimentos/indice/` | Embeddings documentais NumPy e metadados verificáveis |
| `dados/experimentos/avaliacao/casos_36_selecionados.jsonl` | Amostra experimental |
| `dados/experimentos/avaliacao/referencias_36_selecionados.jsonl` | Gabarito ordenado da amostra |
| `dados/experimentos/avaliacao/casos.jsonl` e `referencias.jsonl` | Conjunto original de 125 casos e referências |
| `dados/experimentos/avaliacao/experimento_final_groq/` | A1 e A2.1, três rodadas |
| `dados/experimentos/avaliacao/experimento_final_groq_normativa/` | A2.2, três rodadas |
| `dados/experimentos/avaliacao/experimento_cinco_configuracoes/` | A1.2 e A2.3, três rodadas |
| `docs/` | Metodologia, registro de desenvolvimento e guias de execução |

Os JSONL principais preservam os casos, as consultas, prompts e hipóteses
quando aplicáveis, chunks recuperados, métricas, latências e consumo.
Os diários `*.tentativas.jsonl` conservam falhas intermediárias e esperas.
Arquivos de avaliações anteriores, retomadas e exemplos históricos também
foram mantidos, pois são citados no registro metodológico; não são novas
rodadas das cinco configurações acima.

Os pesos dos modelos, o ambiente virtual e as credenciais não integram o
Git. As pequenas matrizes de embeddings documentais são distribuídas para
permitir seu reuso, sem recalcular a representação do corpus.

## Requisitos e instalação

- Python `>=3.12`, conforme `pyproject.toml`. O ambiente documentado e validado
  neste projeto é Windows com Python **3.14.8**; a instalação completa não foi
  validada em todas as combinações de sistema operacional e versão Python.
- PostgreSQL com a extensão **pgvector** instalada. O ambiente de referência
  utiliza PostgreSQL 18 e pgvector 0.8.7.
- Espaço e memória para os modelos locais, caso sejam executadas novas buscas.
- Chave **Groq** para geração e para a configuração local do preflight/reuso
  HyDE. O preflight e o reuso integral validado não fazem novas chamadas de
  geração nem autenticam a chave no provedor, mas o carregador exige o campo.

Após clonar o repositório, no PowerShell:

```powershell
cd iguia-ai
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Em Linux, os comandos equivalentes de ambiente virtual são
`python3 -m venv .venv` e `source .venv/bin/activate`. As dependências e
versões diretas estão em `pyproject.toml`; `requirements.txt` instala o
projeto em modo editável com seus extras. Não há um lockfile de todas as
dependências transitivas; os registros experimentais também conservam
informações das versões utilizadas.

Na primeira instalação, criar a configuração local:

```powershell
Copy-Item -LiteralPath .env.example -Destination .env
```

Preencher `PGPASSWORD` e, para geração, preflight ou reuso HyDE,
`GROQ_API_KEY` no `.env` local.
O arquivo de exemplo contém os demais parâmetros. Variáveis já definidas no
processo têm prioridade sobre o `.env`. **Não versionar chaves ou senhas.**

O provedor experimental é Groq, com `openai/gpt-oss-120b`, temperatura 0,
esforço `low` e limite de 1.024 tokens. A integração Gemini está preservada,
mas desabilitada por `GEMINI_HABILITADO=false`, sem fallback automático.

## 1. Verificar dados e testes, sem modelos ou serviços

```powershell
python -B -X utf8 -m unittest discover -s testes
python -B -X utf8 -m iguia_ai.experimentos.avaliar_recuperacao --casos dados/experimentos/avaliacao/casos_36_selecionados.jsonl --referencias dados/experimentos/avaliacao/referencias_36_selecionados.jsonl --somente-validar
python -B -X utf8 -m iguia_ai.experimentos.executar_recuperacao --arquitetura A1 --composicao-consulta normativa --casos dados/experimentos/avaliacao/casos_36_selecionados.jsonl --referencias dados/experimentos/avaliacao/referencias_36_selecionados.jsonl --somente-validar
```

A suíte usa componentes simulados para não depender de LLM, pesos ou banco.
A integração PostgreSQL real é opt-in, mediante `IGUIA_TESTAR_PGVECTOR=1`.
O preflight valida estrutura e integridade; não certifica qualidade das
anotações nem autenticação no provedor.

É possível examinar o corpus sem instalar dependências, abrindo no navegador
o [explorador HTML autocontido dos chunks](dados/experimentos/inspecao_chunks_corpus.html).

## 2. Preparar a recuperação local

### Modelo de embeddings e índice

O corpus contém **272 chunks**: 135 do Manual e 137 da Portaria. A
representação é BGE-M3 densa, normalizada, com 1.024 dimensões. A revisão fixa
é `5617a9f61b028005a4858fdac845db406aefb181`.

O índice publicado pode ser reutilizado. Para baixar e carregar o encoder
em uma máquina nova, sem refazer os embeddings documentais:

```powershell
python -B -X utf8 -c "from pathlib import Path; from iguia_ai.embeddings.bge import EmbeddingsBge; EmbeddingsBge(diretorio_modelos=Path('dados/modelos'), somente_local=False).carregar_modelo()"
python -B -X utf8 -m iguia_ai.experimentos.preparar_indice --somente-local
```

O primeiro comando utiliza a rede para obter os pesos, sem chamar LLM.
As buscas posteriores usam o cache local. `preparar_indice` sozinho apenas
valida o índice quando ele já existe; nesse caso não baixa o encoder.

### Banco vetorial

Com PostgreSQL e a extensão pgvector instalados, criar o banco e habilitar
a extensão, se isso ainda não tiver sido feito:

```powershell
createdb -h localhost -p 5432 -U postgres -W iguia_rag
psql -h localhost -p 5432 -U postgres -W -d iguia_rag -c "CREATE EXTENSION IF NOT EXISTS vector;"
python -B -X utf8 -m iguia_ai.experimentos.migrar_pgvector --validar
```

`createdb` e `psql` solicitam senha e não leem o `.env` do Python. A migração
Python usa `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER` e `PGPASSWORD`; reutiliza
os vetores e confere a recuperação contra o índice NumPy. Essa validação
técnica não é uma avaliação de relevância. Não repetir `createdb` se o banco
já existir. A importação do mesmo índice é idempotente.

### Uma busca sem LLM

```powershell
python -B -X utf8 -m iguia_ai.experimentos.testar_recuperacao --texto "Delimitação da área geográfica da Indicação Geográfica"
```

O padrão desse comando é pgvector. Acrescentar `--armazenamento numpy`
permite consultar o índice local sem PostgreSQL, após preparar o encoder.
As saídas são gravadas em `dados/experimentos/saidas/` com nomes novos.

## 3. Executar os experimentos

Exemplo de uma nova rodada **A1.2**, sem chamadas LLM, em diretório próprio:

```powershell
python -B -X utf8 -m iguia_ai.experimentos.executar_recuperacao --arquitetura A1 --composicao-consulta normativa --casos dados/experimentos/avaliacao/casos_36_selecionados.jsonl --referencias dados/experimentos/avaliacao/referencias_36_selecionados.jsonl --configuracao dados/experimentos/configuracao_recuperacao.json --inspecao --saida dados/experimentos/avaliacao/reproducao_local/rodada_01/A1_2.jsonl
```

O executor recusa sobrescrever resultados. Para as demais configurações,
rodadas e opções, seguir os guias:

- [Cinco configurações, uma execução por vez e três rodadas](docs/EXECUCAO_EXPERIMENTO.md).
- [Cinco variantes com reranking e reuso das hipóteses anteriores](docs/EXECUCAO_RERANKING.md).

**HyDE com hipótese nova consome a API Groq.** Reutilizar explicitamente as
hipóteses históricas nas variantes `-R` evita nova geração e faz uma nova
busca de candidatos. O reuso valida caso, configuração, prompt e rodada.
Essas latências não equivalem à execução completa com geração.

Para habilitar o reranker é necessário preparar seus pesos uma vez:

```powershell
python -B -X utf8 -m iguia_ai.experimentos.preparar_reranker --baixar-modelo
```

O modelo é `BAAI/bge-reranker-v2-m3`, revisão
`953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, com FlagEmbedding 1.4.2.
A configuração inicial usa CPU/float32, lote 2, limite de 1.024 tokens por
par e 256 para a consulta, truncamento explicitamente registrado, 20
candidatos e cinco resultados finais. Os pesos têm aproximadamente 2,27 GB;
CPU e memória podem limitar a velocidade. O guia explica alteração de
candidatos, consulta do reranker, auditoria e separação dos tempos.

Os comandos `testar_a1` e `testar_a2` executam o **RAG completo**, incluindo
orientação final por LLM. Não são equivalentes ao executor quantitativo de
recuperação acima e também consomem o provedor configurado.

## 4. Conferir os resultados existentes, sem reexecutar buscas

Este exemplo compara uma rodada já distribuída, sem banco, encoder ou LLM:

```powershell
python -B -X utf8 -m iguia_ai.experimentos.comparar_configuracoes --resultados dados/experimentos/avaliacao/experimento_final_groq/rodada_01/A1.jsonl dados/experimentos/avaliacao/experimento_cinco_configuracoes/rodada_01/A1_2.jsonl --diretorio-saida dados/experimentos/avaliacao/comparacao_replicacao_A1_A12_01
```

O diretório deve ser novo ou vazio. São gerados:

- `resultados_configuracoes.csv`: resultados por caso, configuração e rodada;
- `resumo_configuracoes.json`: médias, contrastes, latências, consumo e falhas;
- `relatorio_configuracoes.md`: tabelas e critérios de interpretação.

Fornecer apenas os JSONL principais, não `*.tentativas.jsonl`. O comparador
recalcula métricas, preserva as origens e aceita as dez configurações.
Para consolidar três repetições, conservar `rodada_01`, `rodada_02` e
`rodada_03` nos caminhos e seguir os arrays de entrada dos guias.

Os painéis HTML de inspeção são derivados dos registros e podem ser gerados
novamente. Por exemplo:

```powershell
python -B -X utf8 -m iguia_ai.experimentos.inspecionar_recuperacao --resultados dados/experimentos/avaliacao/experimento_final_groq/rodada_01/A1.jsonl dados/experimentos/avaliacao/experimento_cinco_configuracoes/rodada_01/A1_2.jsonl --saida dados/experimentos/avaliacao/replicacao_A1_A12.inspecao.html
```

## 5. Reconstruir o corpus, se necessário

O corpus e os vetores congelados são suficientes para repetir as buscas.
Para conferir a extração e o chunking a partir dos PDFs, gravar em outro
diretório, preservando os artefatos que fundamentam os resultados:

```powershell
python -B -X utf8 -m iguia_ai.main --max-palavras 350 --saida dados/reconstruidos/corpus_350
```

**Sem `--saida`, a Main grava sobre o corpus padrão.** Não usá-la para
atualizar silenciosamente um corpus associado a resultados já publicados.
Uma nova versão documental exige configuração e índice próprios.

Os metadados históricos do índice original contêm caminhos da máquina de
origem, conservados como proveniência. Seu carregamento usa os caminhos
locais da configuração e os hashes; não é necessário editar esses JSON.
Já os perfis curados validam caminhos absolutos operacionais: em outra
máquina, reconstruí-los em diretório novo com `curadoria_corpus`, conforme
o [contexto técnico](docs/CONTEXTO_PROJETO.md), em vez de substituir strings
nos arquivos congelados.

## Metodologia, limites e referências

- [Metodologia em formato acadêmico](docs/metodologia.md).
- [Registro metodológico, parâmetros e histórico](docs/artigo.md).
- [Estado técnico e continuidade](docs/CONTEXTO_PROJETO.md).
- [Auditoria dos arquivos para publicação](docs/AUDITORIA_PUBLICACAO.md).
- Documentos oficiais e referências bibliográficas estão identificados na
  [metodologia](docs/metodologia.md#referências).

As métricas são Precision@5, Recall@5, Hit@5, MRR@5, Priority@1, nDCG@5
provisório e cobertura completa, além de latências, uso e retentativas.
O gabarito conserva prioridades anotadas; não participa da recuperação.

Três rodadas dos mesmos 36 casos não representam 108 casos independentes.
Persistem 24 transcrições sinalizadas, a natureza provisória dos ganhos de
nDCG e a dependência entre seções do mesmo caderno. As variantes foram
desenvolvidas após a inspeção da amostra. Reexecutar o método não garante
hipóteses LLM, scores ou latências idênticos em outro ambiente. O sistema
não certifica conformidade e não substitui a análise oficial do INPI.

## Publicação, licença e citação

O `.gitignore` exclui credenciais, ambientes, pesos, caches, metadados de
instalação e painéis HTML regeneráveis, preservando código, testes e dados
experimentais. O explorador autocontido do corpus continua incluído.

Não há uma licença de código definida neste repositório. A licença deve
ser escolhida pelo responsável antes da distribuição; a disponibilidade
dos documentos e modelos não deve ser apresentada como uma licença única
de todo o pacote. Consultar as fontes originais dos dados e modelos.

Para citar o pacote no artigo, utilizar a URL real do repositório e a tag
ou o commit da versão disponibilizada, conservando a correspondência entre
código, corpus, gabarito e resultados. URL, versão de publicação e DOI não
foram inventados nesta preparação local.
