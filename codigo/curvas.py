#!/usr/bin/env python3
"""Aplicação ao corpus e curvas temporais CC e ACC.

    python codigo/curvas.py subcorpus --n 2000
    python codigo/curvas.py aplicar --alvo binario
    python codigo/curvas.py curvas --janela 5 \
        --pred dados/resultados/pred_corpus_tfidf_binario.csv \
        --confusao dados/resultados/confusao_tfidf_binario.csv

A matriz de correção é lida do arquivo de confusão, nunca escrita à mão, de
modo que o mesmo código serve a qualquer classificador.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

DIR_DADOS = "dados"
DIR_RES = os.path.join("dados", "resultados")
SEMENTE = 42
N_BOOT = 1000

COR_CC = "#257de0"
COR_ACC = "#f47230"
COR_TEXTO = "#191919"
COR_TEXTO2 = "#666666"


def carregar_corpus(qid="H"):
    """Lê o corpus limpo, preferindo parquet a csv."""
    for ext, fn in (("parquet", pd.read_parquet), ("csv", pd.read_csv)):
        caminho = os.path.join(DIR_DADOS, f"corpus_{qid}.{ext}")
        if os.path.exists(caminho):
            d = fn(caminho)
            print(f"Corpus: {len(d):,} registros ({caminho})")
            return d
    sys.exit(f"Corpus não encontrado em {DIR_DADOS}/corpus_{qid}.[parquet|csv]")


def carregar_anotacao(caminho=os.path.join(DIR_DADOS, "para_anotar.csv")):
    """Lê a amostra anotada e deriva os alvos binario e comp."""
    d = pd.read_csv(caminho)
    d.columns = [c.split(" (")[0].strip() for c in d.columns]
    d["classe"] = d["classe"].astype(str).str.strip().str.lower()
    d = d[d["classe"].ne("") & d["classe"].ne("nan")].copy()
    d["texto"] = (d["titulo"].fillna("") + " " + d["abstract"].fillna("")).str.strip()
    d["binario"] = np.where(d["classe"].eq("ofs"), "ofs", "in")
    d["comp"] = d["classe"].replace({"sil": "comp", "apr": "comp"})
    return d


def etapa_subcorpus(n, qid, saida):
    """Amostra estratificada por ano, para o modelo de linguagem classificar."""
    corpus = carregar_corpus(qid)
    anot = carregar_anotacao()
    corpus = corpus[~corpus["id"].isin(anot["id"])]

    # Alocação proporcional ao ano: aqui o objetivo é refletir a composição do
    # corpus, o oposto da alocação igual de amostrar.py.
    frac = n / len(corpus)
    sub = pd.concat([g.sample(n=max(1, round(len(g) * frac)), random_state=SEMENTE)
                     for _, g in corpus.groupby("ano")], ignore_index=True)

    os.makedirs(DIR_DADOS, exist_ok=True)
    caminho = os.path.join(DIR_DADOS, saida)
    sub.to_csv(caminho, index=False)
    print(f"\nSubcorpus: {len(sub):,} registros -> {caminho}")
    return sub


def etapa_aplicar(alvo, qid):
    """Treina o TF-IDF em todos os anotados, sem folds, e prediz o corpus inteiro."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    anot = carregar_anotacao()
    corpus = carregar_corpus(qid)
    corpus["texto"] = (corpus["titulo"].fillna("") + " "
                       + corpus["abstract"].fillna("")).str.strip()

    print(f"\nTreino final: {len(anot)} anotados (avaliação + reforço), sem folds")
    print(anot[alvo].value_counts().to_string())

    modelo = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9,
                                  sublinear_tf=True, stop_words="english")),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                   random_state=SEMENTE)),
    ])
    modelo.fit(anot["texto"], anot[alvo])

    corpus["predito"] = modelo.predict(corpus["texto"])
    corpus["prob_max"] = modelo.predict_proba(corpus["texto"]).max(axis=1)

    os.makedirs(DIR_RES, exist_ok=True)
    caminho = os.path.join(DIR_RES, f"pred_corpus_tfidf_{alvo}.csv")
    corpus[["id", "ano", "predito", "prob_max"]].to_csv(caminho, index=False)
    print((corpus["predito"].value_counts(normalize=True) * 100).round(1).to_string())
    print(f"\n-> {caminho}")
    return corpus


def matriz_condicional(caminho_confusao):
    """Monta M[i,j] = P(predito=i | real=j) a partir da matriz de confusão."""
    cm = pd.read_csv(caminho_confusao, index_col=0)
    reais = [i.replace("real_", "") for i in cm.index]
    preditos = [c.replace("pred_", "") for c in cm.columns]

    rotulos = sorted(set(reais) | set(preditos))
    bruta = pd.DataFrame(0.0, index=rotulos, columns=rotulos)
    for i, r in enumerate(reais):
        for j, p in enumerate(preditos):
            bruta.loc[r, p] = cm.iloc[i, j]

    linhas = bruta.sum(axis=1)
    if (linhas == 0).any():
        faltando = list(linhas[linhas == 0].index)
        print(f"  Aviso: sem item real das classes {faltando}; a correção não "
              f"as estima.", file=sys.stderr)
    return bruta.div(linhas.replace(0, np.nan), axis=0).fillna(0.0).T, rotulos


def acc(p_obs, M):
    """Resolve p_obs = M @ p_real, truncando ao simplex quando a inversão sai dele."""
    p, *_ = np.linalg.lstsq(M, p_obs, rcond=None)
    fora = bool((p < -1e-9).any() or (p > 1 + 1e-9).any())
    p = np.clip(p, 0, 1)
    s = p.sum()
    return (p / s if s > 0 else p), fora


def wilson(k, n, z=1.96):
    """Intervalo de Wilson para uma proporção, usado na contagem crua."""
    if n == 0:
        return (np.nan, np.nan)
    f = k / n
    d = 1 + z**2 / n
    c = (f + z**2 / (2 * n)) / d
    h = z * np.sqrt(f * (1 - f) / n + z**2 / (4 * n**2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def etapa_curvas(caminho_pred, caminho_confusao, classe, janela, rotulo_saida):
    pred = pd.read_csv(caminho_pred)
    M, rotulos = matriz_condicional(caminho_confusao)
    M = M.loc[rotulos, rotulos].values
    idx = {r: i for i, r in enumerate(rotulos)}

    cond = np.linalg.cond(M)
    print(f"\nClasses: {rotulos}")
    print(f"Condicionamento da matriz de correção: {cond:.1f}"
          + ("  <- alto: a ACC amplifica ruído." if cond > 10 else ""))

    if classe is None:
        classe = "in" if "in" in rotulos else rotulos[0]
    if classe not in idx:
        sys.exit(f"Classe '{classe}' não existe. Disponíveis: {rotulos}")

    # Itens com rótulo fora do conjunto (ex.: `invalido`) não entram na contagem.
    desconhecidos = ~pred["predito"].isin(rotulos)
    if desconhecidos.any():
        print(f"  Aviso: {int(desconhecidos.sum())} predições fora de {rotulos} "
              f"foram descartadas.", file=sys.stderr)
        pred = pred[~desconhecidos]

    pred["periodo"] = (pred["ano"] // janela) * janela if janela > 1 else pred["ano"]

    rng = np.random.default_rng(SEMENTE)
    linhas, n_fora = [], 0

    for per, g in pred.groupby("periodo"):
        n = len(g)
        cont = g["predito"].value_counts()
        p_obs = np.array([cont.get(r, 0) for r in rotulos], dtype=float) / n

        p_cc = p_obs[idx[classe]]
        lo_cc, hi_cc = wilson(int(cont.get(classe, 0)), n)

        p_acc_vec, fora = acc(p_obs, M)
        n_fora += int(fora)

        # Bootstrap: propaga o erro de contagem pela correção, onde ele é amplificado.
        codigos = g["predito"].map(idx).values
        reps = np.empty(N_BOOT)
        for b in range(N_BOOT):
            s = rng.choice(codigos, size=n, replace=True)
            obs = np.bincount(s, minlength=len(rotulos)) / n
            reps[b] = acc(obs, M)[0][idx[classe]]
        lo_acc, hi_acc = np.percentile(reps, [2.5, 97.5])

        linhas.append({"periodo": int(per), "n": n,
                       "cc": p_cc, "cc_lo": lo_cc, "cc_hi": hi_cc,
                       "acc": p_acc_vec[idx[classe]],
                       "acc_lo": lo_acc, "acc_hi": hi_acc,
                       "fora_do_simplex": fora})

    curva = pd.DataFrame(linhas)
    os.makedirs(DIR_RES, exist_ok=True)
    base = os.path.join(DIR_RES, f"curva_{rotulo_saida}_{classe}")
    curva.to_csv(f"{base}.csv", index=False)

    print(f"\nProporção de '{classe}' por período:\n")
    mostrar = curva.copy()
    for c in ["cc", "cc_lo", "cc_hi", "acc", "acc_lo", "acc_hi"]:
        mostrar[c] = (mostrar[c] * 100).round(1)
    print(mostrar.to_string(index=False))

    if n_fora:
        print(f"\n{n_fora} período(s) com solução fora do simplex, truncada.")

    largura = (curva["acc_hi"] - curva["acc_lo"]).mean()
    largura_cc = (curva["cc_hi"] - curva["cc_lo"]).mean()
    print(f"\nLargura média do IC 95%: CC {largura_cc*100:.1f} pp | "
          f"ACC {largura*100:.1f} pp  (razão {largura/largura_cc:.1f}×)")

    figura(curva, classe, base, janela)
    with open(f"{base}.json", "w", encoding="utf-8") as f:
        json.dump({"classe": classe, "rotulos": rotulos, "janela": janela,
                   "condicionamento": float(cond),
                   "periodos_fora_do_simplex": n_fora,
                   "ic_medio_cc_pp": float(largura_cc * 100),
                   "ic_medio_acc_pp": float(largura * 100),
                   "pred": caminho_pred, "confusao": caminho_confusao},
                  f, ensure_ascii=False, indent=2)
    print(f"\n-> {base}.csv  {base}.png  {base}.json\n")
    return curva


def figura(curva, classe, base, janela):
    """Desenha as duas curvas, com a faixa de incerteza da ACC."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    x = curva["periodo"]

    ax.fill_between(x, curva["acc_lo"] * 100, curva["acc_hi"] * 100,
                    color=COR_ACC, alpha=0.15, linewidth=0)
    ax.plot(x, curva["cc"] * 100, color=COR_CC, linewidth=2, marker="o",
            markersize=5, label="CC (contagem crua)")
    ax.plot(x, curva["acc"] * 100, color=COR_ACC, linewidth=2, marker="o",
            markersize=5, label="ACC (corrigida)")

    ax.set_ylabel(f"Proporção de '{classe}' (%)", color=COR_TEXTO2, fontsize=9)
    ax.set_xlabel("Ano" if janela == 1 else f"Período de {janela} anos",
                  color=COR_TEXTO2, fontsize=9)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#d4d4d4")
    ax.tick_params(colors=COR_TEXTO2, labelsize=8, length=0)
    for t in ax.legend(frameon=False, fontsize=9, loc="upper left").get_texts():
        t.set_color(COR_TEXTO)
    fig.tight_layout()
    fig.savefig(f"{base}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="etapa", required=True)

    a = sub.add_parser("subcorpus", help="amostra estratificada para o LLM")
    a.add_argument("--n", type=int, default=2000)
    a.add_argument("--id", default="H")
    a.add_argument("--saida", default="subcorpus.csv")

    b = sub.add_parser("aplicar", help="modelo final sobre o corpus inteiro")
    b.add_argument("--alvo", choices=["binario", "comp", "classe"],
                   default="binario")
    b.add_argument("--id", default="H")

    c = sub.add_parser("curvas", help="CC, ACC, intervalos e figura")
    c.add_argument("--pred", required=True)
    c.add_argument("--confusao", required=True)
    c.add_argument("--classe", default=None, help="padrão 'in' se existir")
    c.add_argument("--janela", type=int, default=1, help="janelas de N anos")
    c.add_argument("--rotulo", default="tfidf", help="nome para o arquivo de saída")

    args = p.parse_args()
    if args.etapa == "subcorpus":
        etapa_subcorpus(args.n, args.id, args.saida)
    elif args.etapa == "aplicar":
        etapa_aplicar(args.alvo, args.id)
    else:
        etapa_curvas(args.pred, args.confusao, args.classe, args.janela,
                     args.rotulo)


if __name__ == "__main__":
    main()
