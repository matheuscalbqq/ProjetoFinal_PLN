#!/usr/bin/env python3
"""Quatro verificações sobre as predições já gravadas.

    python codigo/diagnostico.py

1. Estabilidade das taxas de erro por estrato de período — premissa da ACC.
2. McNemar pareado entre classificadores, nos mesmos itens.
3. Desacordo por classe verdadeira, que localiza o viés contra revisões.
4. Voto majoritário e concordância como medida de confiança.
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

DIR_RES = os.path.join("dados", "resultados")


def _ler(nome):
    caminho = os.path.join(DIR_RES, nome)
    return pd.read_csv(caminho) if os.path.exists(caminho) else None


def estabilidade_por_estrato(arquivo="pred_tfidf_binario.csv", nome="TF-IDF"):
    """Qui-quadrado de independência entre estrato e acerto, por taxa."""
    print("=" * 72)
    print(f"1 · ESTABILIDADE DAS TAXAS DE ERRO POR ESTRATO — {nome}")
    print("=" * 72)
    d = _ler(arquivo)
    if d is None:
        print(f"  faltando {arquivo}\n")
        return

    linhas = []
    for est, g in d.groupby("estrato"):
        pos, neg = g[g["binario"].eq("in")], g[g["binario"].eq("ofs")]
        tpr = pos["predito"].eq("in").mean() if len(pos) else np.nan
        fpr = neg["predito"].eq("in").mean() if len(neg) else np.nan
        linhas.append({"estrato": est, "n": len(g), "n_in": len(pos),
                       "n_ofs": len(neg), "tpr": tpr, "fpr": fpr,
                       "j": tpr - fpr,
                       "acuracia": g["predito"].eq(g["binario"]).mean()})
    t = pd.DataFrame(linhas)
    print(t.round(3).to_string(index=False))

    for rotulo, filtro in [("sensibilidade", "in"), ("falso positivo", "ofs")]:
        tab = np.array([[g["predito"].eq("in").sum(),
                         len(g) - g["predito"].eq("in").sum()]
                        for _, g in d[d["binario"].eq(filtro)].groupby("estrato")])
        if tab.shape[0] > 1 and (tab.sum(axis=1) > 0).all():
            chi2, p, *_ = stats.chi2_contingency(tab)
            veredito = "ESTÁVEL" if p >= 0.05 else "VARIA ENTRE ÉPOCAS"
            print(f"\n  {rotulo:15} varia por estrato?  chi2={chi2:.2f}  "
                  f"p={p:.3f}  -> {veredito}")
    print()
    return t


def mcnemar(a="pred_tfidf_binario.csv", b="pred_llm_binario_zero.csv",
            nome_a="TF-IDF", nome_b="LLM zero"):
    """Teste binomial exato sobre os itens em que os dois discordam."""
    print("=" * 72)
    print(f"2 · McNEMAR — {nome_a} contra {nome_b}")
    print("=" * 72)
    da, db = _ler(a), _ler(b)
    if da is None or db is None:
        print(f"  faltando {a if da is None else b}\n")
        return

    j = da[["id", "binario", "predito"]].merge(
        db[["id", "predito"]], on="id", suffixes=("_a", "_b"))
    j = j[j["predito_a"].ne("invalido") & j["predito_b"].ne("invalido")]
    ok_a = j["predito_a"].eq(j["binario"])
    ok_b = j["predito_b"].eq(j["binario"])

    n01 = int((~ok_a & ok_b).sum())
    n10 = int((ok_a & ~ok_b).sum())

    print(f"  pareados: {len(j)}")
    print(f"  ambos acertam ............ {int((ok_a & ok_b).sum())}")
    print(f"  só {nome_a} acerta ....... {n10}")
    print(f"  só {nome_b} acerta ....... {n01}")
    print(f"  ambos erram .............. {int((~ok_a & ~ok_b).sum())}")
    print(f"  acurácia: {nome_a} {ok_a.mean():.3f} | {nome_b} {ok_b.mean():.3f}")
    print(f"  teto por combinação: {(ok_a | ok_b).mean():.3f}")

    if n01 + n10 == 0:
        print("\n  discordância zero.\n")
        return
    p = stats.binomtest(n10, n01 + n10, 0.5).pvalue
    print(f"\n  binomial exato nos {n01+n10} discordantes: p = {p:.4f}")
    print("  -> significativa\n" if p < 0.05
          else "  -> NÃO significativa: desempenho indistinguível.\n")


def desacordo_por_classe(arquivos):
    """Tabula predição contra classe verdadeira original, por classificador."""
    print("=" * 72)
    print("3 · DESACORDO POR CLASSE VERDADEIRA")
    print("=" * 72)
    for nome, arq in arquivos:
        d = _ler(arq)
        if d is None or "classe" not in d.columns:
            continue
        print(f"\n  {nome}")
        tab = pd.crosstab(d["classe"], d["predito"])
        print(tab.to_string().replace("\n", "\n  "))
        if {"exp", "out"} <= set(tab.index) and "in" in tab.columns:
            r_exp = tab.loc["exp", "in"] / tab.loc["exp"].sum()
            r_out = tab.loc["out", "in"] / tab.loc["out"].sum()
            print(f"\n    recall exp {r_exp:.2f} | recall out {r_out:.2f} | "
                  f"razão {r_out/r_exp:.2f}")
    print()


def voto_majoritario(arquivos):
    """Voto entre três classificadores e acurácia sob consenso."""
    print("=" * 72)
    print("4 · VOTO MAJORITÁRIO E CONCORDÂNCIA")
    print("=" * 72)
    base, nomes = None, []
    for nome, arq in arquivos:
        d = _ler(arq)
        if d is None:
            print(f"  faltando {arq}\n")
            return
        col = d[["id", "predito"]].rename(columns={"predito": nome})
        base = (d[["id", "binario"]].merge(col, on="id") if base is None
                else base.merge(col, on="id"))
        nomes.append(nome)

    acertos = {n: base[n].eq(base["binario"]) for n in nomes}
    print(f"  pareados: {len(base)}\n")
    for n in nomes:
        print(f"  {n:10} acurácia {acertos[n].mean():.3f}")

    votos = base[nomes].apply(lambda r: r.value_counts().idxmax(), axis=1)
    conc = base[nomes].nunique(axis=1).eq(1)
    print(f"\n  voto majoritário .......... {votos.eq(base['binario']).mean():.3f}")
    print(f"  teto por combinação ....... "
          f"{np.logical_or.reduce([acertos[n] for n in nomes]).mean():.3f}")
    print(f"\n  os três concordam em {int(conc.sum())}/{len(base)} itens "
          f"({conc.mean():.0%}); nesses, acurácia "
          f"{votos[conc].eq(base.loc[conc, 'binario']).mean():.3f}")
    print(f"  nos {int((~conc).sum())} restantes, acurácia do voto "
          f"{votos[~conc].eq(base.loc[~conc, 'binario']).mean():.3f}\n")


if __name__ == "__main__":
    if not os.path.isdir(DIR_RES):
        sys.exit(f"Rode da raiz do repositório: não achei {DIR_RES}")

    estabilidade_por_estrato("pred_tfidf_binario.csv", "TF-IDF")
    estabilidade_por_estrato("pred_scibert_binario.csv", "SciBERT")

    mcnemar(b="pred_llm_binario_zero.csv", nome_b="LLM zero")
    mcnemar(b="pred_llm_binario_few6.csv", nome_b="LLM few-6")
    mcnemar(b="pred_scibert_binario.csv", nome_b="SciBERT")

    desacordo_por_classe([("LLM zero-shot", "pred_llm_binario_zero.csv"),
                          ("LLM few-shot 6", "pred_llm_binario_few6.csv"),
                          ("SciBERT", "pred_scibert_binario.csv"),
                          ("TF-IDF", "pred_tfidf_binario.csv")])

    voto_majoritario([("TF-IDF", "pred_tfidf_binario.csv"),
                      ("SciBERT", "pred_scibert_binario.csv"),
                      ("LLM few", "pred_llm_binario_few6.csv")])
