#!/usr/bin/env python3
"""Ajuste fino do SciBERT, nas mesmas partições gravadas por treinar.py.

    pip install torch transformers
    python codigo/treinar_scibert.py --alvo binario
    python codigo/treinar_scibert.py --alvo binario --aplicar dados/subcorpus.csv
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef)

DIR_RES = os.path.join("dados", "resultados")
SEMENTE = 42
MODELO = "allenai/scibert_scivocab_uncased"
MAX_LEN = 384
EPOCAS = 4
LOTE = 8
LR = 2e-5


def carregar(caminho):
    """Lê a amostra anotada e deriva os alvos binario e comp."""
    d = pd.read_csv(caminho)
    d.columns = [c.split(" (")[0].strip() for c in d.columns]
    d["classe"] = d["classe"].astype(str).str.strip().str.lower()
    d = d[d["classe"].ne("") & d["classe"].ne("nan")].copy()
    d["texto"] = (d["titulo"].fillna("") + " " + d["abstract"].fillna("")).str.strip()
    d["binario"] = np.where(d["classe"].eq("ofs"), "ofs", "in")
    d["comp"] = d["classe"].replace({"sil": "comp", "apr": "comp"})
    return d


def treinar_um(textos, rotulos, n_classes, pesos, dispositivo, tok, semente):
    """Treina um SciBERT do zero, com perda ponderada por classe."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification

    torch.manual_seed(semente)
    enc = tok(list(textos), truncation=True, padding="max_length",
              max_length=MAX_LEN, return_tensors="pt")
    dl = DataLoader(TensorDataset(enc["input_ids"], enc["attention_mask"],
                                  torch.tensor(rotulos)),
                    batch_size=LOTE, shuffle=True)

    modelo = AutoModelForSequenceClassification.from_pretrained(
        MODELO, num_labels=n_classes).to(dispositivo)
    otim = torch.optim.AdamW(modelo.parameters(), lr=LR)
    perda_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(pesos, dtype=torch.float).to(dispositivo))

    modelo.train()
    for ep in range(EPOCAS):
        total = 0.0
        for ids, mask, y in dl:
            otim.zero_grad()
            saida = modelo(input_ids=ids.to(dispositivo),
                           attention_mask=mask.to(dispositivo))
            perda = perda_fn(saida.logits, y.to(dispositivo))
            perda.backward()
            otim.step()
            total += perda.item()
        print(f"    época {ep+1}/{EPOCAS}  perda média {total/len(dl):.4f}")
    return modelo


def prever(modelo, textos, dispositivo, tok):
    """Devolve as probabilidades por classe para cada texto."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    enc = tok(list(textos), truncation=True, padding="max_length",
              max_length=MAX_LEN, return_tensors="pt")
    dl = DataLoader(TensorDataset(enc["input_ids"], enc["attention_mask"]),
                    batch_size=32)
    modelo.eval()
    saidas = []
    with torch.no_grad():
        for ids, mask in dl:
            lg = modelo(input_ids=ids.to(dispositivo),
                        attention_mask=mask.to(dispositivo)).logits
            saidas.append(torch.softmax(lg, dim=-1).cpu().numpy())
    return np.vstack(saidas)


def _pesos_de_classe(y, n_classes):
    """Pesos inversamente proporcionais à frequência, como class_weight='balanced'."""
    cont = np.bincount(y, minlength=n_classes)
    return len(y) / (n_classes * np.maximum(cont, 1))


def executar(caminho_csv, alvo, aplicar):
    import torch
    from transformers import AutoTokenizer

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {dispositivo}")
    if dispositivo == "cpu":
        print("  Sem GPU: 5 folds levam uns 30-60 min.")

    d = carregar(caminho_csv)
    aval = d[d["conjunto"].eq("avaliacao")].reset_index(drop=True)
    ref = d[d["conjunto"].eq("reforco")].reset_index(drop=True)

    caminho_folds = os.path.join(DIR_RES, f"folds_{alvo}.csv")
    if not os.path.exists(caminho_folds):
        sys.exit(f"Rode treinar.py --alvo {alvo} antes: falta {caminho_folds}")
    aval = aval.merge(pd.read_csv(caminho_folds)[["id", "fold"]], on="id",
                      how="inner")
    print(f"Avaliação: {len(aval)} nos mesmos folds | reforço: {len(ref)}")

    rotulos = sorted(d[alvo].unique())
    cod = {r: i for i, r in enumerate(rotulos)}
    tok = AutoTokenizer.from_pretrained(MODELO)

    pred = pd.Series(index=aval.index, dtype=object)
    f1s = []

    for k in sorted(aval["fold"].unique()):
        print(f"\n  fold {k}")
        i_te = aval.index[aval["fold"].eq(k)]
        i_tr = aval.index[~aval["fold"].eq(k)]

        X_tr = pd.concat([aval.loc[i_tr, "texto"], ref["texto"]], ignore_index=True)
        y_tr = pd.concat([aval.loc[i_tr, alvo], ref[alvo]],
                         ignore_index=True).map(cod).values

        # Modelo reinicializado a cada partição; a semente varia com o fold.
        modelo = treinar_um(X_tr, y_tr, len(rotulos),
                            _pesos_de_classe(y_tr, len(rotulos)), dispositivo,
                            tok, SEMENTE + k)
        p = prever(modelo, aval.loc[i_te, "texto"], dispositivo, tok)
        pred.loc[i_te] = [rotulos[i] for i in p.argmax(axis=1)]
        f1s.append(f1_score(aval.loc[i_te, alvo], pred.loc[i_te],
                            average="macro", zero_division=0))
        print(f"    F1-macro {f1s[-1]:.3f}")
        del modelo
        if dispositivo == "cuda":
            torch.cuda.empty_cache()

    aval["predito"] = pred
    y_true, y_pred = aval[alvo], aval["predito"]

    metricas = {
        "alvo": alvo, "modelo": MODELO, "epocas": EPOCAS, "lr": LR,
        "max_len": MAX_LEN, "semente": SEMENTE,
        "n_avaliacao": int(len(aval)), "n_reforco": int(len(ref)),
        "f1_macro_por_fold": [float(x) for x in f1s],
        "f1_macro_media": float(np.mean(f1s)),
        "f1_macro_desvio": float(np.std(f1s, ddof=1)),
        "f1_macro_agregado": float(f1_score(y_true, y_pred, average="macro",
                                            zero_division=0)),
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "relatorio": classification_report(y_true, y_pred, zero_division=0,
                                           output_dict=True),
    }
    print(f"\nF1-macro: {metricas['f1_macro_media']:.3f} "
          f"± {metricas['f1_macro_desvio']:.3f}")
    print(f"Acurácia: {metricas['acuracia']:.3f} | MCC: {metricas['mcc']:.3f}\n")
    print(classification_report(y_true, y_pred, zero_division=0))

    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=rotulos),
                      index=[f"real_{r}" for r in rotulos],
                      columns=[f"pred_{r}" for r in rotulos])
    print("Matriz de confusão:")
    print(cm.to_string())

    os.makedirs(DIR_RES, exist_ok=True)
    cols = ["ordem", "id", "ano", "estrato", "classe", "binario", "comp",
            "fold", "predito"]
    aval[[c for c in cols if c in aval.columns]].to_csv(
        os.path.join(DIR_RES, f"pred_scibert_{alvo}.csv"), index=False)
    cm.to_csv(os.path.join(DIR_RES, f"confusao_scibert_{alvo}.csv"))
    with open(os.path.join(DIR_RES, f"metricas_scibert_{alvo}.json"), "w",
              encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)
    print(f"\nGravado em {DIR_RES}/")

    if not aplicar:
        return aval, metricas

    # Modelo final sobre todos os anotados, aplicado a um conjunto novo.
    print(f"\nModelo final sobre os {len(d)} anotados, sem folds")
    y_all = d[alvo].map(cod).values
    modelo = treinar_um(d["texto"], y_all, len(rotulos),
                        _pesos_de_classe(y_all, len(rotulos)), dispositivo,
                        tok, SEMENTE)

    novo = (pd.read_parquet(aplicar) if aplicar.endswith(".parquet")
            else pd.read_csv(aplicar))
    novo.columns = [c.split(" (")[0].strip() for c in novo.columns]
    novo["texto"] = (novo["titulo"].fillna("") + " "
                     + novo["abstract"].fillna("")).str.strip()
    print(f"Classificando {len(novo)} registros de {aplicar}")
    p = prever(modelo, novo["texto"], dispositivo, tok)
    novo["predito"] = [rotulos[i] for i in p.argmax(axis=1)]
    novo["prob_max"] = p.max(axis=1)

    base = os.path.splitext(os.path.basename(aplicar))[0]
    saida = os.path.join(DIR_RES, f"pred_scibert_{alvo}_{base}.csv")
    novo[["id", "ano", "predito", "prob_max"]].to_csv(saida, index=False)
    print((novo["predito"].value_counts(normalize=True) * 100).round(1).to_string())
    print(f"-> {saida}")
    return aval, metricas


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="dados/para_anotar.csv")
    p.add_argument("--alvo", choices=["binario", "comp", "classe"],
                   default="binario")
    p.add_argument("--aplicar", default=None,
                   help="CSV ou parquet a classificar com o modelo final")
    a = p.parse_args()
    executar(a.csv, a.alvo, a.aplicar)


if __name__ == "__main__":
    main()
