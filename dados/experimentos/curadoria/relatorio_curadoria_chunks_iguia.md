# Auditoria de curadoria dos chunks normativos — IGuia

**Data da análise:** 24/10/2026  
**Corpus:** Manual de Indicações Geográficas (atualização 03/02/2026) e Portaria INPI/PR nº 04/2022.  
**Escopo:** avaliar se um chunk contribui para orientar a **redação e a avaliação de uma seção de Caderno de Especificações Técnicas**, e não para o processo administrativo de pedido ou alteração do registro.  
**Status:** proposta conservadora de triagem por função documental, com leitura de conteúdo e amostras; **não é revisão jurídica especializada nem decisão definitiva de exclusão**. Nenhum chunk original foi alterado.

## Diagnóstico quantitativo

- **272 chunks, todos com `id_chunk` único**, sendo 135 do Manual e 137 da Portaria.
- **SHA-256 original:** `009871497dad4b1bcca4090722c1c5198a3a12ad0207b2eceff8357c92e0bdd1`; coincide com o arquivo original dos experimentos anteriores.
- **22** classificados como núcleo diretamente dedicado ao caderno (14 do item 7.1.1 do Manual; oito alíneas do art. 16, II da Portaria).
- **33** como apoio direto (definição da espécie, nome geográfico, produto/serviço, uso e controle).
- **33** como apoio indireto (provas externas, nomenclatura, representação, delimitação oficial).
- **172** como fora do escopo restrito atual (peticionamento, associação requerente, prazos, exigências processuais, recursos e alteração posterior).
- **12** como ruído estrutural/administrativo (cabeçalhos isolados, remissões soltas, revogações, preâmbulo, assinaturas).
- As categorias são **anotações de adequação ao experimento**, não juízos de validade ou importância jurídica dos dispositivos.

| Categoria | Manual | Portaria | Total | Decisão recomendada no piloto |
|---|---:|---:|---:|---|
| Núcleo do caderno | 14 | 8 | 22 | Manter |
| Apoio direto | 21 | 12 | 33 | Manter |
| Apoio indireto | 24 | 9 | 33 | Reservar para contexto complementar; reter qualquer ID usado pelo gabarito |
| Fora do escopo atual | 70 | 102 | 172 | Inativar **apenas no índice restrito**, não excluir do corpus original |
| Ruído estrutural | 6 | 6 | 12 | Inativar no índice restrito; revisar segmentação |

**Manifesto de piloto estrito:** 56 IDs ativos (22 núcleo + 33 apoio direto + 1 apoio indireto protegido), 32 reservados e 184 inativos apenas no piloto. O manifesto não aplica mudanças ao banco.

## Por que o corpus integral pode desviar a recuperação

Dois exemplos particularmente claros:

1. `Portaria INPI/PR nº 04/2022::Art.16.II.e`: exige que o **caderno** descreva qualidades ou características de DO e sua relação com o meio geográfico. **Núcleo.**
2. `Portaria INPI/PR nº 04/2022::Art.16.VII.a`, `...VII.b`, `...VII.c`: disciplinam **documentos comprobatórios apresentados no pedido de DO**, externos ao texto do caderno. **Apoio indireto.**

A2 recuperou `Art.16.VII.a` **11** vezes, `Art.16.VII.b` **9** vezes e `Art.16.VII.c` **5** vezes. Esses trechos são tecnicamente relacionados, mas podem ocupar posições destinadas a instruções específicas de redação do caderno. O erro observado é de **função normativa**, não necessariamente de ausência total de pertinência temática.

Outro exemplo: `Manual de Indicações Geográficas::7.1.1.f.finalidade_condicoes` foi recuperado 24 vezes nas 36 consultas da A2, incluindo seções sobre processo IP, descrição de produto e sanções. Esse chunk é importante para mecanismo de controle, mas aparece como resultado de muitas consultas não direcionadas a controle. **Não deve ser apagado; cabe testar filtro por requisito ou aumento de especificidade do ranqueamento.**

## Uso dos resultados anteriores, sem confundir correlação com causalidade

| Adequação ao escopo estreito | A1 (36 casos; 180 retornos) | A2 (36 casos; 180 retornos) |
|---|---:|---:|
| Núcleo do caderno | 92 | 82 |
| Apoio direto | 57 | 49 |
| Apoio indireto | 22 | 41 |
| Fora de escopo atual | 9 | 8 |

Estes números indicam **frequência de classes documentais**, não Precision, Recall ou julgamentos de relevância. Um chunk de apoio indireto pode ser relevante em determinado caso. A A1 apresentou 31 posições de apoio indireto/fora do escopo, contra 49 da A2. Isso apoia a hipótese de desvio para documentação paralela, mas **não prova que a curadoria, isoladamente, melhorará o Recall**.

## Problemas técnicos de segmentação

1. **Cabeçalhos sem conteúdo suficiente:** `Manual::1`, `Manual::2`, `Manual::2.6`, `Manual::3`, `Manual::6` são praticamente apenas títulos. Esses chunks não ajudam sozinhos a orientar uma seção.
2. **Unidades longas/tematicamente misturadas:** `Manual::2.3.parte_02` possui 5.209 caracteres no texto de recuperação e mistura definição, exemplos e passagens sobre diferentes DO; `Manual::6.2.parte_02` (4.285) e `Manual::7.1.3.parte_03` (4.805) também são extensos. A quantidade de caracteres não prova truncamento pelo BGE-M3: conferir tokens reais e limite do modelo.
3. **Divisões sequenciais:** há diversos IDs `.parte_01`, `.parte_02` etc.; alguns iniciam com continuação de exemplos ou itens de tabela e dependem do antecedente.
4. **Extração de tabelas e exemplos:** `Manual::3.1.parte_03`, `Manual::7.1.5.parte_03`, `Manual::7.1.6.parte_05` mostram conteúdo tabular achatado ou fragmentado; carecem de revisão contextual.
5. **Rodapés, assinaturas e títulos seguintes:** `Portaria::Art.39` incorpora assinatura digital e dados de autenticação; alguns parágrafos trazem o título da seção posterior no texto (alertas listados na auditoria individual).
6. **Cabeçalhos hierárquicos já embutidos:** chunks como `Portaria::Art.16.II.g` têm contexto de `Art. 16` + `INCISO II` + `ALÍNEA g` no `texto_recuperacao`, mesmo quando `conteudo` contém só a alínea. Não perder esse cabeçalho ao refazer o índice.
7. **Metadados insuficientes para filtragem:** cada chunk registra fonte, caminho, tipo e páginas, mas não possui metadados explícitos e uniformes sobre **requisito**, **papel documental** (`CONTEUDO_CADERNO` vs. `COMPROVACAO_EXTERNA`) ou **espécie aplicável**. A auditoria fornece uma primeira proposta de requisitos; ela deve ser revisada antes de ser usada como verdade normativa.

## Integridade das referências e dependências

- Os **25 IDs distintos** usados nas referências dos 125 casos existem no arquivo original.
- Uma referência do gabarito foi classificada como apoio indireto: `Manual de Indicações Geográficas::7.1.6.parte_01`, presente em sete casos dos 125 e em dois casos dos 36. Ela foi protegida e incluída no **piloto estrito**, embora sua função primária seja o instrumento oficial da área geográfica.
- O arquivo `ids_ativos_piloto_estrito.txt` preserva **todos** os IDs citados pelos dois gabaritos.
- Em `chunks.jsonl` não há campo explicitamente chamado `parent_id`, `previous_id` ou `next_id`. A hierarquia decorre de `caminho_estrutural` e, em parte do corpus, de `fragmentos_contexto` embutidos no `texto_recuperacao`. Não presumir que eliminar linhas automaticamente mantenha relações semânticas.
- Se um chunk for editado, dividido ou fundido, gerar novos IDs **somente na versão nova**, preservando tabela de mapeamento antigo→novo; nunca reatribuir silenciosamente um ID existente a outro conteúdo.

## Plano seguro de ação

**0. Não alterar nada ainda.** Congelar um snapshot com hash, os dois PDFs, corpus, gabaritos e resultados das A1/A2. Manter intactos os experimentos anteriores.

**1. Revisar a triagem caso a caso** no CSV/JSONL, sobretudo chunks marcados como apoio indireto e trechos longos, confirmando relevância ao uso restrito do IGuia. O manifesto é **proposta** e requer aprovação.

**2. Criar um índice novo/coleção nova, sem apagar registros**, aplicando a lista permitida de IDs ou filtros por metadados. Guardar origem, caminho, página, contexto hierárquico e ID original.

**3. Executar o avaliador de integridade** antes de comparar resultados: todos os 36 `reference_context_ids` devem existir e estar ativos. Caso se retire uma referência, revisar o gabarito com justificativa antes de rodar.

**4. Comparar A1 e A2** com a mesma versão nova do índice e mesmo conjunto de casos, sob configuração controlada. O corte foi sugerido com base em resultados anteriores; portanto usar esses casos como piloto de desenvolvimento e reservar casos independentes para o teste final. O antigo Recall não pode ser comparado diretamente com o novo como se apenas a arquitetura tivesse mudado.

**5. Testar variantes controladas:** (i) índice integral 272; (ii) núcleo + apoio direto + referências protegidas 56; (iii) opcional, índice com os 88 potenciais chunks de contexto. Isso permite medir a influência da curadoria, isolada de mudanças no prompt HyDE.

## Limites da auditoria

A análise cobre os 272 registros e metadados disponibilizados e usa seu conteúdo, tipo, seção, resumo e amostras de texto. As decisões por segmento foram pré-classificadas por **função documental**; não representam revisão jurídica minuciosa de cada dispositivo nem atribuição de relevância graduada por caso. **Não aplicar exclusões automaticamente apenas com base neste relatório.**
