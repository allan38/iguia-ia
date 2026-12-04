# Diagnóstico técnico do processamento, indexação e segmentação

Data: 24/10/2026. Corpus original: 272 registros, 135 do Manual e 137 da Portaria. SHA-256 `009871497dad4b1bcca4090722c1c5198a3a12ad0207b2eceff8357c92e0bdd1`.

Esta auditoria não editou corpus, chunks, embeddings, consultas, hipóteses, gabaritos ou resultados anteriores. Sem conexão PostgreSQL, geração LLM, rede ou carregamento do encoder. O código do repositório é a fonte principal. As observações abaixo são técnicas, sem revisão jurídica especializada.

## Implementação atual

1. **Extração** — `ingestao/leitor_pdf.py` abre PDFs com PyMuPDF e chama `pagina.get_text("text", sort=True)`. Página física começa em 1. Não há OCR, extração de células, preservação de coordenadas ou análise de imagens. Manual: 110 páginas; Portaria: 10.
2. **Limpeza do Manual** — `ingestao/parser_manual.py` remove páginas 1–4 (capa e sumário), linhas exatamente iguais ao aviso editorial e ao número impresso `pagina_fisica - 1`, e vazios. Reconhece seções numeradas até três níveis e continuação indentada de título. Introdução anterior à primeira seção é conservada. `processamento_corpus.py` registra exclusões e compara a sequência de palavras pós-exclusões com as seções. Esses critérios editoriais são próprios da versão atual do PDF, não cortes de chunks por página.
3. **Portaria** — `parser_portaria.py` identifica início de artigo e conserva preâmbulo e continuações. Não limpa sistematicamente assinatura ou títulos intermediários. `parser_estrutural_portaria.py` reconhece inciso, alínea, item, parágrafo e parágrafo único. Títulos das seções posteriores podem ficar anexados à última folha anterior.
4. **Manual estrutural** — `ParserEstruturalManual` possui perfil detalhado de 7.1.1: nove blocos iniciais, introdução e a–h. Âncoras editoriais subdividem introdução em contexto/requisitos/orientações, e f em finalidade_condicoes/tipos/configuracao_custos/estrutura_controle. As demais seções são inicialmente blocos inteiros. O perfil detalhado é específico; a subdivisão genérica permanece reutilizável.
5. **Limites** — `SubdivisorTextual` usa heurística de 350 palavras. Prioriza marcadores/parágrafos; em prosa grande usa sentenças evitando algumas abreviações/enumerações. Agrupa unidades vizinhas sem sobreposição nem mistura de seções. Item grande pode permanecer completo como pendência. Não há semantic chunking, janela deslizante, junção de seções ou corte por página.
6. **Conteúdo e contexto** — `conteudo` contém o corpo da unidade; `texto_recuperacao` acrescenta contexto. Manual: fonte, títulos próprios e ancestrais numéricos disponíveis, caminho e corpo. Os 135 registros têm `fragmentos_contexto` vazio; corpos das partes anteriores não são copiados. Portaria: artigo/caput e ancestrais são concatenados antes da folha e preservados também em `fragmentos_contexto` em 125/137 registros. O inciso II do art.16 continua embutido em suas alíneas mesmo sem linha-pai independente no JSONL.
7. **Páginas** — `FragmentoPagina` conserva número e texto. `recortar_fragmentos` recorta intervalos do texto unido por quebra de linha e remapeia cada trecho à origem. `pagina_inicio/fim` descrevem o corpo; contexto ancestral pode ter página fora desse intervalo, registrada separadamente em `fragmentos_contexto`. Isso não é inconsistência.
8. **Embeddings** — `experimentos/preparar_indice.py` usa `texto_recuperacao`, não apenas `conteudo`. BGE-M3 dense, revisão `5617a9f61b028005a4858fdac845db406aefb181`, 1024 dimensões, CPU/lote 2, float32 normalizado. Conta tokens com especiais e sem truncamento e rejeita excesso antes de carregar o encoder. A matriz NumPy `embeddings.npy` é associada à lista ordenada de IDs em `metadados.json`; não é DataFrame.
9. **pgvector** — `recuperacao/pgvector.py` importa a matriz e o JSON completo do Chunk de forma transacional/idempotente. Tabelas `iguia_rag.indices` e `iguia_rag.chunks`; `indice_id`, posição e ID separam as versões. O identificador é o hash canônico dos metadados. Busca exata com `<=>`, `WHERE indice_id`, top-5 e desempate pela posição; sem ANN, reranking, filtro por requisito ou vizinhos automáticos. O novo subconjunto deve selecionar vetores pelos IDs e conservar ordem relativa, guardando seus próprios hashes.
10. **A1/A2 e gabarito** — A1 usa embedding da consulta contextualizada; A2, apenas da hipótese HyDE. Ambas chegam ao mesmo buscador. O experimento de recuperação não gera orientação final; o fluxo completo de produção mantém essa etapa separada. `geracao/contexto.py` usa `texto_recuperacao` sem resolver pais/vizinhos em tempo de consulta. Gabaritos usam IDs completos `fonte::caminho` e hash do corpus original; não são entrada do embedding ou da busca.

## Verificação de cobertura e integridade

O pipeline foi reproduzido em memória desde os PDFs, sem escrever saídas: os 272 objetos resultantes são integralmente iguais ao JSONL salvo após desserialização. Foram obtidas 85 seções do Manual e 40 da Portaria (39 artigos mais preâmbulo). O parsing conserva em ordem as 28.755 palavras do Manual após exclusões e as 4.430 da Portaria. O pipeline registra 319 ocorrências de exclusões editoriais: inclui quatro páginas inteiras e linhas repetidas, não 319 páginas.

Nas 272 unidades, o próprio conteúdo é encontrado integralmente em `texto_recuperacao`, normalizando apenas espaços. Os fragmentos de corpo correspondem ao conteúdo e os fragmentos de contexto estão integralmente no texto de recuperação. Todas as páginas dos fragmentos do corpo pertencem ao intervalo declarado. Nenhuma omissão do próprio conteúdo foi comprovada. Uma linha extraída que atravessa duas partes pode deixar de existir contiguamente numa só unidade sem ter perdido palavras.

Estas checagens não certificam leitura visual perfeita do PDF, autonomia semântica ou relevância normativa. Preservar todas as palavras não preserva automaticamente relações de tabela, escopo jurídico ou dependências de remissão.

## Tokens reais e unidades longas

Somente o tokenizador local foi carregado, com revisão fixada, especiais incluídos e truncamento/padding desativados. `AutoTokenizer` local e `tokenizers.Tokenizer` confirmaram as contagens armazenadas por ID. Não foram carregados pesos do encoder.

- Total: **56.873 tokens**.
- Mínimo: **19**; mediana: **101**; máximo: **1.191**.
- Limite de entrada: **8.192**.
- Acima do limite: **0/272**.
- Maior unidade: 14,54% do limite; não há evidência de truncamento BGE no corpus atual.

Nove conteúdos excedem a heurística de 350 palavras. Isso é pendência de granularidade, não falha de capacidade do encoder:

| ID | Palavras do conteúdo | Tokens do texto de recuperação |
|---|---:|---:|
| Manual de Indicações Geográficas::2.3.parte_02 | 780 | 1191 |
| Manual de Indicações Geográficas::3.1.parte_02 | 498 | 761 |
| Manual de Indicações Geográficas::3.1.parte_04 | 424 | 689 |
| Manual de Indicações Geográficas::6.1.1.parte_03 | 539 | 806 |
| Manual de Indicações Geográficas::6.2.parte_02 | 688 | 961 |
| Manual de Indicações Geográficas::7.1.3.parte_03 | 714 | 1035 |
| Manual de Indicações Geográficas::7.1.5.parte_02 | 504 | 776 |
| Manual de Indicações Geográficas::9.2.parte_02 | 382 | 560 |
| Manual de Indicações Geográficas::9.5.2.parte_02 | 463 | 709 |

Aumentar ou reduzir cortes agora confundiria o efeito da curadoria com uma nova segmentação. Não foi aplicado novo limite.

## Alertas por unidade

- `ASSINATURA_AUTENTICACAO`: 1 registros.
- `CABECALHO_CAPITULO_SEGUINTE`: 1 registros.
- `CABECALHO_ISOLADO`: 5 registros.
- `CONTEUDO_CURTO`: 24 registros.
- `CONTINUACAO_CONTEXTUAL_IDENTIFICADA`: 4 registros.
- `EXCEDE_HEURISTICA_PALAVRAS`: 9 registros.
- `MULTIPLAS_FINALIDADES`: 5 registros.
- `PARTE_SEQUENCIAL_SEM_CORPO_ANTERIOR`: 37 registros.
- `TABELA_LINEARIZADA`: 13 registros.
- `TITULO_SEGUINTE_INCORPORADO`: 13 registros.

Os contadores se sobrepõem. Cada alerta no JSONL tem evidência e grau `COMPROVADO` ou `INDICIO`. Ausência de alerta não certifica perfeição semântica.

- **Cabeçalhos isolados**: Manual `1`, `2`, `2.6`, `3`, `6`. Seus títulos estão no contexto dos descendentes pertinentes. Dispositivos curtos da Portaria são diferentes: alíneas como art.16,II,b/g/h têm poucas palavras mas relevância material e contexto embutido; não são ruído automaticamente.
- **Múltiplas finalidades**: `2.3.parte_02` mistura definição de características, exemplos, escolha/alteração de espécie e ausência de hierarquia IP/DO. `7.1.3.parte_03` inclui documentos, assembleias, declaração territorial e regra material de uso no final. `9.9.parte_02` inclui continuação do modelo III e orientação do IOD/modelo IV. Foram anotados cinco casos explícitos; isso não esgota todas as misturas possíveis e não autoriza excluir automaticamente unidades parcialmente úteis.
- **Tabelas**: `PyMuPDF.find_tables()` confirmou células nas páginas 22/23/25/29/30/34/36/78/82/83. Treze chunks foram relacionados a essas tabelas: produto/serviço/descrição, designações, IP/DO e área, fatores/propriedades/provas, área/órgão/observação. O esquema atual não guarda linhas/colunas. `2.6.2.parte_02` começa “Cicloturismo Turismo de bicicleta em Cicloturismo...”; `7.1.5.parte_03` começa no meio da tabela; `7.1.6.parte_05`, “ou Secretaria...”. A perda de representação de células é comprovada; sua influência nas métricas ainda é hipótese.
- **Exemplos fragmentados**: `3.1.parte_03` tem 19 palavras sobre BH/Belo Horizonte; a sequência continua em `3.1.parte_04`. Trata-se de lista de exemplos, não tabela: o alerta preliminar deve distinguir esses casos. `3.2.parte_02` inicia “– ES”, completando frase da parte anterior. São dependências de leitura observáveis, ainda que o título hierárquico esteja presente.
- **Títulos posteriores**: 13 registros da Portaria incluem títulos da seção seguinte; `Art.15.§unico` traz “Do pedido de registro”. `Art.31.§unico` também inclui o cabeçalho do capítulo IV. `Art.39` inclui assinatura/cargo/autenticação. A versão de curadoria não retirou esses trechos mistos; uma edição futura requer novos IDs.

## Dependências implícitas

O índice local depende de ordem exata para associar linha de matriz e ID. Filtrar JSONL sem selecionar as mesmas posições da matriz corrompe a associação. O desempate depende da ordem; conservar sua ordem relativa evita uma variável adicional.

Há 62 registros `.parte_NN`, 37 com número maior que 01. O JSONL da auditoria registra o antecessor e sua existência. Não há `previous_id/next_id` nem expansão de vizinhos. Manter as duas partes no índice não garante que a busca recupere ambas; autonomia semântica não decorre da integridade dos IDs.

Não é correto exigir um registro-pai independente para toda folha da Portaria: o texto necessário do caput e dos ancestrais já está materializado no filho, inclusive seus fragmentos por página. No Manual, os títulos ancestrais estão em `texto_recuperacao`, mas sem fragmentos próprios adicionais. A curadoria deve manter o registro completo, não reconstruir texto de recuperação a partir do corpo isolado.

Para a proposta preliminar de 56 ativos, nenhum ativo com antecessor sequencial perdeu esse antecessor entre ativos. Isso não substitui a revisão do manifesto final nem resolve dependências de exemplos ou remissões. A ausência de uma linha-pai no JSONL não é, sozinha, falha de contexto.

## Variante posterior, mantida separada

Primeiro comparar original e curado mantendo corpos, contexto e vetores. Uma futura variante pode tratar tabelas por células/linhas com cabeçalhos, exemplos quebrados e unidades mistas/longas. Exigirá novos IDs, mapeamento original→novo e gabaritos versionados. Não houve semantic chunking ou extração por LLM neste incremento.

Os mesmos 36 casos motivaram a curadoria após inspeção dos resultados; avaliação nesses casos é exploratória. Conservar prompt, texto de consulta, BGE, top-5 e gabarito; reservar amostra independente para validação final. Não atribuir eventual efeito do subconjunto à arquitetura HyDE.

## Artefato individual

`auditoria_segmentacao.jsonl` contém uma linha por cada um dos 272 IDs: medidas de palavras/caracteres/tokens, hash canônico, checagens de corpo/contexto/páginas, antecessor e alertas com evidências. A auditoria não alterou as classificações de curadoria nem reutilizou gabaritos para modificar o texto.
