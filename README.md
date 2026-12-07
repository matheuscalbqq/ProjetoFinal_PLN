# Quantificação corrigida na análise temporal de literatura

Código e dados do projeto final de **INF 791 — Processamento de Linguagem
Natural** (PPGCC/UFV, 2º semestre de 2026).

Estudos cientométricos costumam classificar *abstracts* automaticamente e
contar as predições por ano. Essa contagem é um estimador enviesado da
proporção verdadeira, e o viés **comprime a tendência medida**. Este trabalho
compara cinco configurações de classificador, de três famílias distintas,
sobre as mesmas partições de um corpus de 39.348 *abstracts* do OpenAlex
(2000–2025), corrige cada uma pela sua própria matriz de confusão e mostra que
as curvas corrigidas concordam entre si — enquanto a contagem crua recupera
apenas 40% da tendência real.

O trabalho também reporta um resultado negativo medido: a migração
metodológica da área é **inobservável** neste corpus por classificação de
*abstracts*, com prevalência de trabalhos de aprendizado de máquina abaixo de
2,4%.

Autor: Matheus Cavalcanti de Albuquerque — Departamento de Informática, UFV.

## Estrutura

```
codigo/      scripts do pipeline, na ordem de execução
dados/       amostra anotada, guia de anotação, manifestos e saídas
```

Os scripts usam caminhos relativos ao diretório corrente. **Execute-os a partir
da raiz do repositório:**

```bash
python codigo/treinar.py --alvo binario
```

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-scibert.txt   # só para treinar_scibert.py
```

O modelo de linguagem roda localmente via [Ollama](https://ollama.com):

```bash
ollama pull qwen2.5:7b-instruct
export LLM_BACKEND=ollama
```

## Pipeline

O único acoplamento não sequencial é a matriz de confusão estimada na
avaliação, que alimenta a correção da contagem na etapa final.

### 1. `coletar_openalex.py` — coleta

Consulta a API do OpenAlex pelo campo `title_and_abstract.search` e reconstrói
os *abstracts* a partir do índice invertido. Subcomandos: `contar` (conta sem
baixar), `coletar` (por cursor), `coletar-ano` (paginação por ano, usada no
artigo) e `limpar` (filtros e deduplicação).

A consulta adotada é a `H`: `peptide AND (toxic OR cytotoxic OR hemolytic OR
haemolytic OR toxin)`, restrita a 2000–2025, artigos em inglês com *abstract*.
O funil de construção está em `dados/funil_H.json`:

| Etapa | Registros |
|---|---|
| Baixados | 39.916 |
| Com *abstract* reconstruído | 39.916 |
| *Abstract* com ≥ 300 caracteres | 39.737 |
| Após deduplicação por DOI | 39.735 |
| Após deduplicação por título | 39.348 |

```bash
export OPENALEX_MAILTO=seu.email@instituicao.br
python codigo/coletar_openalex.py coletar-ano --id H
python codigo/coletar_openalex.py limpar --id H
```

### 2. `amostrar.py` — amostragem

Sorteia a amostra a anotar e grava `dados/para_anotar.csv` e
`dados/manifesto_amostra.json`, que registra a semente e a composição.

A amostra tem duas partes de funções distintas: **150 itens de avaliação**,
sorteio aleatório estratificado em quatro períodos com alocação igual, e **100
de reforço**, recuperados por palavra-chave para alcançar as classes raras. O
reforço entra em todos os conjuntos de treino e em nenhum de teste — só a
amostra aleatória é base válida para estimar proporções. A estratificação por
período existe para permitir o teste de estabilidade do passo 7.

```bash
python codigo/amostrar.py --id H --n 150 --reforco 100
```

### 3. `treinar.py` — TF-IDF + regressão logística

Validação cruzada estratificada de 5 partições. **Grava as atribuições de
partição em `dados/resultados/folds_<alvo>.csv`**, que todos os demais
classificadores leem — é o que garante a comparação item a item. Execute-o
antes dos outros.

```bash
python codigo/treinar.py --alvo binario
```

Alvos: `binario` (in/ofs), `comp` (exp/comp/out/ofs) e `classe` (cinco classes).

### 4. `treinar_scibert.py` — SciBERT ajustado

Ajuste fino de `scibert_scivocab_uncased` sob o mesmo protocolo, com o modelo
reinicializado em cada partição. Com `--aplicar`, classifica um conjunto novo.

```bash
python codigo/treinar_scibert.py --alvo binario
```

### 5. `classificar_llm.py` — modelo de linguagem instruído

Qwen2.5 7B Instruct, temperatura 0 e semente fixa, em `zero` e em `few` com 2
ou 6 exemplos por classe. Lê as partições já gravadas; no modo `few`, os
exemplos de cada item vêm apenas de partições distintas da sua. As respostas
brutas ficam em `dados/resultados/cache_llm_*.jsonl`.

```bash
python codigo/classificar_llm.py --alvo binario --modo zero
python codigo/classificar_llm.py --alvo binario --modo few --exemplos 6
python codigo/classificar_llm.py --alvo binario --modo zero \
    --entrada dados/subcorpus.csv --sem-metricas
```

Os códigos de rótulo pedidos ao modelo diferem dos internos (`inc` por `in`,
`rev` por `out`) porque `in` e `out` são palavras comuns do inglês e casariam
com respostas prolixas, produzindo rótulo silenciosamente incorreto. Com
códigos ausentes da prosa, respostas fora de formato tornam-se inválidas e
contáveis — a taxa observada foi de 0%.

### 6. `curvas.py` — quantificação e séries temporais

| Subcomando | O que faz |
|---|---|
| `subcorpus` | Amostra estratificada por ano, para o modelo de linguagem |
| `aplicar` | Treina em todos os anotados e prediz o corpus completo |
| `curvas` | Calcula CC e ACC com intervalos por *bootstrap* |

```bash
python codigo/curvas.py aplicar --alvo binario --id H
python codigo/curvas.py curvas --janela 5 \
    --pred dados/resultados/pred_corpus_tfidf_binario.csv \
    --confusao dados/resultados/confusao_tfidf_binario.csv
```

### 7. `diagnostico.py` — verificações

Estabilidade das taxas de erro por estrato (premissa da correção), McNemar
pareado, desacordo por classe verdadeira e voto majoritário.

```bash
python codigo/diagnostico.py
```

## Dados

| Arquivo | Conteúdo |
|---|---|
| `dados/para_anotar.csv` | Amostra de 250 itens com os rótulos atribuídos |
| `dados/guia-anotacao.md` | Guia com as oito regras de decisão |
| `dados/manifesto_amostra.json` | Semente e composição da amostra |
| `dados/manifesto_H.json` | Query, filtros e data da coleta |
| `dados/funil_H.json` | Funil de construção do corpus |
| `dados/subcorpus.csv` | 2.001 itens estratificados por ano, para o LLM |
| `dados/resultados/folds_*.csv` | Partições compartilhadas por todos |
| `dados/resultados/pred_*.csv` | Predições item a item |
| `dados/resultados/confusao_*.csv` | Matrizes de confusão agregadas |
| `dados/resultados/metricas_*.json` | F1-macro, acurácia, MCC |
| `dados/resultados/curva_*.{csv,json}` | Curvas CC e ACC com intervalos |
| `dados/resultados/cache_llm_*.jsonl` | Respostas brutas do modelo de linguagem |

Colunas de `para_anotar.csv`: `ordem`, `id` (identificador OpenAlex), `ano`,
`estrato`, `conjunto` (`avaliacao` ou `reforco`), `classe`, `incerto`, `notas`,
`recheck`, `titulo`, `abstract`.

### Esquema de classes

| Rótulo | Contribuição que produz o resultado principal |
|---|---|
| `exp` | Experimental: ensaio de bancada |
| `sil` | *In silico* sem modelo treinado (ex.: *docking*) |
| `apr` | Modelo treinado em dados |
| `out` | Sem contribuição metodológica própria (ex.: revisões) |
| `ofs` | Fora de escopo: não investiga toxicidade de peptídeos |

A tarefa principal é binária, por colapso deste esquema: `ofs` contra `in`
(todo o resto), o que na amostra de avaliação produz 74 `in` e 76 `ofs`.

### Não versionado

O corpus completo fica fora do repositório por tamanho:
`dados/bruto_H.jsonl` (95 MB), `dados/corpus_H.parquet` (48 MB) e
`dados/corpus_H.csv` (90 MB). Regenere com os passos 1 e 2. Os dados do
OpenAlex são distribuídos sob CC0 e a API não exige credencial.

Como a amostra anotada e as predições estão versionadas, o pipeline pode ser
executado do passo 3 em diante sem refazer a coleta.

## Uso de modelos generativos

Dois papéis distintos. **Como objeto de estudo**, o Qwen2.5 7B Instruct é um
dos classificadores avaliados: seu desempenho e seus perfis de erro são
resultados do trabalho. **Como assistente**, o modelo Claude (Anthropic) foi
usado na redação do texto do artigo, na redação bruta dos scripts a partir de
especificações do autor, e na coleta de referências e conceitos.

A anotação dos 150 itens de avaliação foi integralmente manual e anterior a
qualquer uso de modelo generativo sobre esses itens. A restrição é condição de
validade: se um modelo tivesse sugerido rótulos, a independência entre o rótulo
de referência e o classificador avaliado estaria comprometida.

## Licença

Código sob licença MIT (`LICENSE`). Metadados do OpenAlex sob CC0.
