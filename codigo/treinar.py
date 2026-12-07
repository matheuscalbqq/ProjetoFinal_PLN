#!/usr/bin/env python3
"""TF-IDF com regressão logística, em validação cruzada de 5 partições.

Grava as atribuições de partição que todos os outros classificadores leem,
de modo que a comparação seja item a item. Rode este antes dos demais.

    python codigo/treinar.py --alvo binario
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

SEMENTE = 42
N_FOLDS = 5
DIR_RES = os.path.join("dados", "resultados")


def carregar(caminho):
    """Lê a amostra anotada e deriva os alvos binario e comp a partir de classe."""
    d = pd.read_csv(caminho)
    d.columns = [c.split(" (")[0].strip() for c in d.columns]

    faltando = {"classe", "conjunto", "ano", "estrato", "titulo", "abstract"} - set(d.columns)
    if faltando:
        raise ValueError(f"Colunas ausentes: {sorted(faltando)}")

    d["classe"] = d["classe"].astype(str).str.strip().str.lower()
    d["texto"] = (d["titulo"].fillna("") + " " + d["abstract"].fillna("")).str.strip()
    d = d[d["classe"].ne("") & d["classe"].ne("nan")].copy()

    d["binario"] = np.where(d["classe"].eq("ofs"), "ofs", "in")
    d["comp"] = d["classe"].replace({"sil": "comp", "apr": "comp"})
    return d


def montar_folds(aval, alvo):
    """Partições estratificadas; classes raras são agrupadas só para estratificar."""
    y = aval[alvo]
    cont = y.value_counts()
    raras = cont[cont < N_FOLDS].index.tolist()
    y_strat = y.where(~y.isin(raras), "__raras__") if raras else y
    if raras:
        print(f"  Aviso: classes com menos de {N_FOLDS} exemplos agrupadas "
              f"só para o sorteio: {raras}", file=sys.stderr)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEMENTE)
    fold = np.empty(len(aval), dtype=int)
    for k, (_, i_te) in enumerate(skf.split(aval, y_strat), 1):
        fold[i_te] = k
    return fold


def construir_modelo():
    """Vetorização TF-IDF seguida de regressão logística balanceada."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9,
                                  sublinear_tf=True, stop_words="english")),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                   random_state=SEMENTE)),
    ])


def executar(caminho_csv, alvo):
    d = carregar(caminho_csv)
    aval = d[d["conjunto"].eq("avaliacao")].reset_index(drop=True)
    ref = d[d["conjunto"].eq("reforco")].reset_index(drop=True)

    print(f"\nAlvo: {alvo}")
    print(f"Amostra aleatória (avaliação): {len(aval)}")
    print(f"Reforço (só treino):           {len(ref)}\n")
    print(aval[alvo].value_counts().to_string())

    os.makedirs(DIR_RES, exist_ok=True)
    colunas = ["ordem", "id", "ano", "estrato", "classe", "binario", "comp", "fold"]

    aval["fold"] = montar_folds(aval, alvo)
    aval[colunas].to_csv(os.path.join(DIR_RES, f"folds_{alvo}.csv"), index=False)

    pred = pd.Series(index=aval.index, dtype=object)
    f1s = []

    for k in range(1, N_FOLDS + 1):
        i_te = aval.index[aval["fold"].eq(k)]
        i_tr = aval.index[~aval["fold"].eq(k)]

        # O reforço inteiro entra em todo treino e em nenhum teste.
        X_tr = pd.concat([aval.loc[i_tr, "texto"], ref["texto"]], ignore_index=True)
        y_tr = pd.concat([aval.loc[i_tr, alvo], ref[alvo]], ignore_index=True)

        modelo = construir_modelo()
        modelo.fit(X_tr, y_tr)
        pred.loc[i_te] = modelo.predict(aval.loc[i_te, "texto"])

        f1s.append(f1_score(aval.loc[i_te, alvo], pred.loc[i_te],
                            average="macro", zero_division=0))
        print(f"  fold {k}: treino {len(X_tr):>3} | teste {len(i_te):>3} | "
              f"F1-macro {f1s[-1]:.3f}")

    aval["predito"] = pred
    y_true, y_pred = aval[alvo], aval["predito"]
    rotulos = sorted(aval[alvo].unique())

    metricas = {
        "alvo": alvo,
        "n_avaliacao": int(len(aval)),
        "n_reforco": int(len(ref)),
        "n_folds": N_FOLDS,
        "semente": SEMENTE,
        "f1_macro_agregado": float(f1_score(y_true, y_pred, average="macro",
                                            zero_division=0)),
        "f1_macro_por_fold": [float(x) for x in f1s],
        "f1_macro_media": float(np.mean(f1s)),
        "f1_macro_desvio": float(np.std(f1s, ddof=1)),
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "relatorio": classification_report(y_true, y_pred, zero_division=0,
                                           output_dict=True),
    }

    print(f"\nF1-macro: {metricas['f1_macro_media']:.3f} "
          f"± {metricas['f1_macro_desvio']:.3f}  (média ± dp entre folds)")
    print(f"Acurácia: {metricas['acuracia']:.3f} | MCC: {metricas['mcc']:.3f}\n")
    print(classification_report(y_true, y_pred, zero_division=0))

    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=rotulos),
                      index=[f"real_{r}" for r in rotulos],
                      columns=[f"pred_{r}" for r in rotulos])
    print("Matriz de confusão (agregada sobre os folds):")
    print(cm.to_string())

    aval[colunas + ["predito"]].to_csv(
        os.path.join(DIR_RES, f"pred_tfidf_{alvo}.csv"), index=False)
    cm.to_csv(os.path.join(DIR_RES, f"confusao_tfidf_{alvo}.csv"))
    with open(os.path.join(DIR_RES, f"metricas_tfidf_{alvo}.json"), "w",
              encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)

    print(f"\nGravado em {DIR_RES}/\n")
    return aval, metricas


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="dados/para_anotar.csv")
    p.add_argument("--alvo", choices=["binario", "comp", "classe"],
                   default="binario")
    a = p.parse_args()
    executar(a.csv, a.alvo)


if __name__ == "__main__":
    main()
