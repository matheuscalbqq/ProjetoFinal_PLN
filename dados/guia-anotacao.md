# Guia de anotação — projeto final INF 791

**Corpus:** abstracts sobre toxicidade de peptídeos bioativos, 2000–2025
**Amostra:** 200 abstracts, estratificados por período
**Classes:** 5 · **Unidade de rotulagem:** título + abstract apenas

---

## 1. O recorte

Está no escopo todo trabalho que investiga **toxicidade de peptídeos bioativos** — hemólise, citotoxicidade, neurotoxicidade, imunotoxicidade, toxinas peptídicas — seja por via **experimental**, seja por via **in silico**.

Está fora tudo o que apenas menciona peptídeos e toxicidade de passagem, sem que nenhum dos dois seja objeto do trabalho.

---

## 2. A ordem das perguntas

Sempre nesta ordem. A segunda só se faz depois de a primeira dar positivo.

**Pergunta 1 — está no escopo?**
O trabalho investiga toxicidade de peptídeos? Se não, `ofs`, qualquer que seja o método que ele use. Um artigo excelente de aprendizado profundo sobre outra coisa é `ofs`.

**Pergunta 2 — qual a natureza da contribuição principal?**
O que produz o resultado central do trabalho: bancada, computação sem aprendizado, ou um modelo aprendido? Se o trabalho não produz resultado próprio — revisão, banco de dados —, é `out`.

---

## 3. As cinco classes

### `exp` — Experimental

A contribuição central é empírica: síntese, ensaio celular, hemólise, cultura, modelo animal, estudo clínico com pacientes. Nenhum método computacional aprendido ou simulado produz o resultado principal.

Inclui estudos clínicos. Inclui trabalhos que usam ferramentas computacionais apenas como apoio à interpretação dos ensaios.

### `sil` — In silico sem aprendizado

A contribuição central é computacional, mas **sem modelo treinado em dados**: docking molecular, dinâmica molecular, QSAR clássico, modelagem por homologia, análise de sequência, predição de epitopos por regra, cálculo de descritores físico-químicos, varredura de bancos por similaridade.

O critério operacional: houve **computação que gerou o resultado**, mas ninguém **treinou** nada.

### `apr` — Aprendizado de máquina

A contribuição central envolve um modelo **treinado em dados**: SVM, random forest, boosting, regressão logística, redes neurais de qualquer profundidade, GNNs, transformers, modelos de linguagem de proteínas, LLMs.

As três gerações — ML clássico, aprendizado profundo e PLMs — entram **juntas** nesta classe. Elas são raras demais neste corpus para sustentar classes separadas; a composição interna se reporta em prosa, não em rótulo.

### `out` — Sem contribuição metodológica própria

Revisões narrativas e sistemáticas, perspectivas, editoriais, descrições de banco de dados, monografias de fármaco, protocolos. O trabalho fala sobre toxicidade de peptídeos, mas não produz resultado novo por via alguma.

### `ofs` — Fora de escopo

O trabalho não investiga toxicidade de peptídeos. Rótulo terminal: não classifique o método depois.

---

## 4. Regras de decisão

Estas são as fronteiras onde você vai hesitar. Decididas de antemão, uma vez.

**1 · Bancada e computação no mesmo artigo.**
Rotule pelo que produz o **resultado principal**. Se a computação triou candidatos que depois foram testados, e o resultado é o ensaio, é `exp`. Se o ensaio validou um modelo, e o resultado é o modelo, é `sil` ou `apr`.

**2 · A fronteira `sil` / `apr`: alguém treinou?**
Docking, dinâmica molecular e QSAR por regressão simples são `sil`. Qualquer coisa que aprenda parâmetros a partir de um conjunto de treino é `apr`. Em caso de dúvida, pergunte: existe conjunto de treino e conjunto de teste? Se sim, `apr`.

**3 · Híbrido com representação aprendida.**
ESM-2 ou ProtBERT gerando embeddings, com XGBoost em cima: `apr`. A representação vem de modelo treinado.

**4 · Revisão sobre métodos computacionais.** → `out`.
A classe descreve o que o trabalho **faz**, não sobre o que ele fala.

**5 · Toxina como objeto biológico, sem questão de toxicidade.**
Um trabalho sobre o mecanismo de uma toxina peptídica está no escopo. Um trabalho que usa uma toxina como ferramenta para estudar outra coisa — bloquear um canal iônico para investigar fisiologia, por exemplo — é `ofs`.

**6 · Peptídeo presente, toxicidade ausente.**
Artigos de atividade antimicrobiana que não medem nem discutem toxicidade: `ofs`. O recorte é toxicidade.

**7 · "Predição" sem modelo.**
A palavra *predict* aparece muito em sentido frouxo. Predizer por regra ou por similaridade é `sil`; predizer com modelo treinado é `apr`.

**8 · Abstract insuficiente.** → `out`, com `incerto=1` e uma linha na nota.

---

## 5. Casos resolvidos

Títulos reais do seu corpus, já decididos. Use-os como calibração.

| Título | Classe | Por quê |
|---|---|---|
| *Development of a Novel In Silico Docking Simulation Model for the Fine HIV-1 Cytotoxic T Lymphocyte Epitope* | `sil` | Docking; computacional, sem treino |
| *Botulinum Toxin: Mechanisms of Action* | `out` | Revisão |
| *Antimicrobial peptides: A promising alternative to traditional antibiotics* | `out` | Revisão |
| *Heavy Metal Tolerance in Aquatic Plants: Physiological Adaptations and Detoxification Strategies* | `ofs` | Não trata de peptídeos |
| *There is no evidence that vitamin D supplementation drives the progression of Alzheimer's disease* | `ofs` | Nem peptídeo, nem toxicidade peptídica |
| *Structural Differences of Bacterial and Mammalian K⁺ Channels* | `ofs` | Toxina como ferramenta, não como objeto |
| *Target-Driven Evolution of Scorpion Toxins* | `exp` | Caracterização de bancada |
| *Nesiritide* | `out` | Monografia de fármaco |

---

## 6. `incerto` e `notas`

**`incerto`** recebe `1` quando você não ficou seguro, e fica vazio quando ficou. Não é desabafo, é medida: permite reportar quantos casos foram ambíguos, recalcular métricas sem eles e concentrar a reanotação onde ela rende.

Marque quando o abstract não deixa claro o que produz o resultado principal, quando o trabalho combina abordagens sem hierarquia evidente, ou quando o texto é curto demais.

**`notas`** só se preenche quando há regra a registrar. Escreva qual você aplicou: *"usa ESM-2 só para embedding, classificador é XGBoost — apr pela regra 3"*. Essas notas são a matéria-prima das regras que vão para o artigo, e o que permite verificar a sua autoconsistência na reanotação.

---

## 7. Fluxo prático

Use os códigos exatos — `exp`, `sil`, `apr`, `out`, `ofs` — e configure validação de dados na planilha com essa lista. Texto livre produz `DL`, `dl` e `Deep Learning` como três categorias.

**Não delibere.** Caso difícil: marque `incerto=1`, escreva uma linha e siga. Vinte minutos num abstract ambíguo raramente produzem decisão melhor que a primeira impressão mais a regra escrita.

**Se descobrir uma regra melhor no meio**, não troque em silêncio: anote, siga com a regra nova até o fim, e registre qual foi. A deriva dentro do próprio anotador é o risco real quando a anotação se estende por dias.

**Os 50 marcados com `recheck=1`** são reanotados ao final, sem olhar o que você pôs antes. O kappa de Cohen consigo mesmo é o que transforma "anotei sozinho" em "anotei com confiabilidade medida".

---

## 8. O que esperar

Com base na sondagem dos 393 abstracts já amostrados:

| Classe | Prevalência estimada | Em 200 |
|---|---|---|
| `exp` | ~55% | ~110 |
| `out` | ~15% | ~30 |
| `ofs` | ~15% | ~30 |
| `sil` | ~8% | ~16 |
| `apr` | ~1,5% | ~3 |

Se a sua contagem divergir muito disso depois dos primeiros 50, pare e verifique se está aplicando as regras como escritas — em especial a fronteira `sil` / `out`, que é onde a primeira rodada se perdeu.

**`apr` com três exemplos não treina nem avalia nada.** Por isso a amostra vem com conjunto de reforço: candidatos buscados por palavra-chave, anotados à parte, usados **somente no treino**. A amostra aleatória continua sendo o conjunto de avaliação e a base das estimativas de proporção.
