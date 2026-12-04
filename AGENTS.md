# IGuia AI - Instruções para o Codex

## Sobre o projeto

Este repositório contém o serviço de Inteligência Artificial e RAG do IGuia.

O IGuia é um projeto de pesquisa voltado ao apoio à construção de Cadernos de
Especificações Técnicas de Indicações Geográficas brasileiras, considerando
documentos oficiais do INPI.

O backend principal da aplicação é desenvolvido separadamente em Java com
Spring Boot.

Este repositório, `iguia-ai`, concentra as funcionalidades relacionadas a:

- ingestão de documentos;
- parsing;
- chunking;
- embeddings;
- recuperação;
- reranking, se necessário;
- construção de contexto;
- interação com LLM;
- avaliação do pipeline RAG.

## Antes de alterar código

Antes de implementar qualquer mudança:

1. Leia `docs/CONTEXTO_PROJETO.md`.
2. Inspecione o código atual em `src/iguia_ai`.
3. Considere o código do repositório como a principal fonte da verdade.
4. Compare o código com o contexto documentado.
5. Preserve comportamentos que já estejam funcionando.
6. Informe divergências relevantes antes de alterar a arquitetura.
7. Prefira mudanças pequenas, incrementais e testáveis.

Não assuma que algo descrito como planejado em `CONTEXTO_PROJETO.md` já foi
implementado.

## Convenção de nomes

Use português nos nomes próprios do projeto: módulos, arquivos, classes,
métodos, atributos, variáveis, constantes, comentários e mensagens.
Nos identificadores e arquivos, use português sem acentos, com `snake_case`
para funções, variáveis e módulos, e `PascalCase` para classes.

Preserve termos técnicos usados em inglês, como `parse`, `parser`, `chunk`,
`chunking`, `chunker`, `embeddings` e `reranking`.
Preserve também as palavras reservadas e APIs do Python e das bibliotecas:
por exemplo, `self`, `cls`, `__init__`, `append`, `match`, `setUpClass`,
`assertEqual` e o prefixo `test_` exigido pelo `unittest`.

Os nomes convencionais `AGENTS.md`, `pyproject.toml`, `requirements.txt`,
`__init__.py`, `src` e `docs` permanecem. O contexto técnico fica em
`docs/CONTEXTO_PROJETO.md`, os testes em `testes/` e os PDFs em `dados/brutos/`.
Identificadores documentais já estabelecidos, como `7.1.1.intro`, permanecem
estáveis; nomes descritivos no código devem seguir a convenção em português.

## Forma de trabalho

Este projeto também está sendo usado como processo de aprendizado.

Ao propor ou implementar algo:

- explique o objetivo da mudança;
- explique decisões técnicas relevantes;
- explique conceitos de Python quando forem importantes;
- prefira código legível e explícito;
- evite abstrações prematuras;
- não introduza frameworks sem necessidade concreta;
- mantenha responsabilidades separadas.

Evite implementar várias etapas grandes de uma vez quando for possível validar
cada etapa separadamente.

## Pipeline conceitual

A direção atual do pipeline é:

PDF
→ extração de texto
→ parsing estrutural
→ blocos estruturais
→ chunking
→ embeddings
→ armazenamento vetorial
→ recuperação
→ possível reranking
→ construção de contexto
→ LLM

As etapas devem permanecer desacopladas sempre que possível.

### Escopo do corpus

O Manual e a Portaria completos devem passar por ingestão e transformação
em chunks. A seção 7.1.1 do Manual e o Art. 16 da Portaria são casos de
desenvolvimento e validação; não limitam o corpus de recuperação.
Avalie cobertura, identificadores, hierarquia e rastreabilidade em todas as
unidades. Unidades ainda sem tratamento devem aparecer como pendências,
sem omissão silenciosa. Exclusões editoriais devem ter justificativa explícita.

## Princípios de parsing e chunking

### Estrutura documental

Sempre que possível, utilize primeiro a estrutura explícita dos documentos.

Exemplos:

- artigos;
- incisos;
- alíneas;
- itens;
- parágrafos;
- capítulos;
- seções;
- subseções;
- tópicos explícitos.

### Páginas

Páginas de PDF NÃO devem ser utilizadas diretamente como chunks.

A página deve ser preservada como metadata de rastreabilidade.

Ao subdividir um bloco, preserve a origem por página sempre que essa informação
estiver disponível.

### Estratégia de chunking

A preferência atual é:

estrutura explícita
→ avaliar o tamanho da unidade
→ procurar subestrutura explícita
→ somente depois considerar semantic chunking

Não implementar semantic chunking automaticamente antes de verificar se a
estrutura do próprio documento resolve o problema.

Limites atuais baseados em quantidade de palavras são apenas heurísticas de
desenvolvimento e não devem ser tratados como decisão final.

## Frameworks

Não introduza LangChain, LlamaIndex ou frameworks semelhantes sem uma razão
concreta.

A intenção atual é compreender e implementar explicitamente o pipeline antes de
adicionar abstrações externas.

## Arquitetura Java x Python

### Java / Spring Boot

Responsável pelo domínio e pela aplicação principal do IGuia.

Exemplos:

- usuários;
- projetos de IG;
- cadernos;
- seções e subseções;
- regras de domínio;
- persistência da aplicação;
- API principal para o frontend.

### Python / IGuia AI

Responsável pelas funcionalidades de IA/RAG.

O backend Java não deve depender de detalhes internos como:

- modelo de embeddings;
- estratégia de chunking;
- vector store;
- modelo de linguagem;
- estratégia de reranking.

A integração entre Java e Python será definida posteriormente, provavelmente
por uma API HTTP com FastAPI.

## Continuidade do desenvolvimento

O estado atual e o ponto exato onde a implementação parou estão descritos em:

`docs/CONTEXTO_PROJETO.md`

Antes de continuar:

1. leia esse arquivo;
2. inspecione o código real;
3. confirme que o estado documentado corresponde ao repositório;
4. informe divergências;
5. proponha o próximo passo;
6. somente depois altere código.

Ao concluir um marco relevante de arquitetura ou pipeline, atualize
`docs/CONTEXTO_PROJETO.md`.

Não atualize o contexto por alterações triviais.

## Registro metodológico do experimento

Mantenha `docs/artigo.md` como registro vivo para apoiar a redação do trabalho
de pesquisa. Ao concluir um marco de preparação do corpus, implementação das
arquiteturas ou avaliação experimental, registre as decisões metodológicas,
parâmetros, evidências verificadas, limitações e etapas pendentes.

Distinga planejamento, validação técnica e resultados experimentais. Não trate
buscas ilustrativas como casos anotados ou evidência de superioridade de uma
arquitetura. Preserve a origem dos dados e as referências utilizadas.
