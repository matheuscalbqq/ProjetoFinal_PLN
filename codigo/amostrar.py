#!/usr/bin/env python3
"""Sorteio da amostra a anotar.

    python codigo/amostrar.py --id H --n 150 --reforco 100
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd

SEMENTE = 20261130

# Estratos de período: existem para permitir o teste de estabilidade das taxas
# de erro, do qual depende a validade da correção ACC.
ESTRATOS = {
    "2000-2007": (2000, 2007),
    "2008-2014": (2008, 2014),
    "2015-2020": (2015, 2020),
    "2021-2025": (2021, 2025),
}

# Usados só para encontrar candidatos do conjunto de reforço, nunca para rotular.
TERMOS_RAROS = [
    "machine learning", "deep learning", "neural network", "random forest",
    "support vector", "XGBoost", "gradient boosting", "classifier",
    "protein language model", "ESM-2", "ESM2", "ProtBERT", "ProtT5",
    "transformer", "BERT", "large language model", "embedding",
    "training set", "cross-validation",
    "in silico", "docking", "molecular dynamics", "QSAR",
    "homology modeling", "homology modelling", "molecular simulation",
    "computational model", "bioinformatic",
]

COLUNAS_SAIDA = ["ordem", "id", "ano", "estrato", "conjunto",
                 "classe", "incerto", "notas", "recheck", "titulo", "abstract"]


def carregar_corpus(diretorio, qid):
    """Lê o corpus limpo, preferindo parquet a csv."""
    parquet = os.path.join(diretorio, f"corpus_{qid}.parquet")
    csv = os.path.join(diretorio, f"corpus_{qid}.csv")
    if os.path.exists(parquet):
        try:
            return pd.read_parquet(parquet), parquet
        except Exception as e:
            print(f"Aviso: parquet ilegível ({e}); tentando CSV.", file=sys.stderr)
    if os.path.exists(csv):
        return pd.read_csv(csv), csv
    raise FileNotFoundError(
        f"Esperado corpus_{qid}.parquet ou corpus_{qid}.csv em {diretorio}")


def amostrar(diretorio="dados", qid="H", n=None, frac=None, n_reforco=0,
             saida="para_anotar.csv"):
    corpus, origem = carregar_corpus(diretorio, qid)
    print(f"Corpus: {len(corpus):,} registros  ({origem})\n")

    faltando = {"id", "ano", "titulo", "abstract"} - set(corpus.columns)
    if faltando:
        raise ValueError(f"Colunas ausentes no corpus: {sorted(faltando)}")

    if frac is not None:
        n = round(len(corpus) * frac)
    elif n is None:
        n = 300
    print(f"Amostra de avaliação: {n} registros")
    if n < 200:
        print("  Aviso: abaixo de ~200 as classes raras ficam sem estimativa "
              "confiável.", file=sys.stderr)

    # Alocação igual por estrato, não proporcional: esta amostra serve para
    # treinar e avaliar, não para estimar a tendência.
    por_estrato, resto = divmod(n, len(ESTRATOS))
    partes = []
    print()
    for i, (nome, (ini, fim)) in enumerate(ESTRATOS.items()):
        bloco = corpus[corpus["ano"].between(ini, fim)]
        k = min(por_estrato + (1 if i < resto else 0), len(bloco))
        partes.append(bloco.sample(n=k, random_state=SEMENTE).assign(estrato=nome))
        print(f"  {nome}: {k:>4} de {len(bloco):,} disponíveis")

    aval = pd.concat(partes, ignore_index=True)
    aval["conjunto"] = "avaliacao"

    # Reforço: candidatos das classes raras, enviesados por construção e por
    # isso restritos ao treino.
    if n_reforco:
        texto = corpus["titulo"].fillna("") + " " + corpus["abstract"].fillna("")
        candidatos = corpus[texto.str.contains("|".join(TERMOS_RAROS),
                                               case=False, regex=True)]
        candidatos = candidatos[~candidatos["id"].isin(aval["id"])]
        k = min(n_reforco, len(candidatos))
        ref = candidatos.sample(n=k, random_state=SEMENTE + 1).assign(
            estrato="reforco", conjunto="reforco")
        print(f"\n  reforço: {k} de {len(candidatos):,} candidatos (só treino)")
        amostra = pd.concat([aval, ref], ignore_index=True)
    else:
        amostra = aval

    # Embaralhar evita efeito de ordem: anotar em ordem cronológica deixaria o
    # anotador enxergar a tendência antes de medi-la.
    amostra = amostra.sample(frac=1, random_state=SEMENTE + 2).reset_index(drop=True)
    amostra.insert(0, "ordem", range(1, len(amostra) + 1))
    amostra[["classe", "incerto", "notas"]] = ""

    # Subconjunto marcado para reanotação cega, base do kappa de autoconsistência.
    amostra["recheck"] = 0
    mascara_aval = amostra["conjunto"].eq("avaliacao")
    n_recheck = min(50, int(mascara_aval.sum()))
    if n_recheck:
        idx = amostra[mascara_aval].sample(n=n_recheck,
                                           random_state=SEMENTE + 3).index
        amostra.loc[idx, "recheck"] = 1

    os.makedirs(diretorio, exist_ok=True)
    caminho_saida = os.path.join(diretorio, saida)
    amostra[COLUNAS_SAIDA].to_csv(caminho_saida, index=False)

    manifesto = {
        "corpus_origem": origem,
        "tamanho_corpus": int(len(corpus)),
        "criterio_tamanho": (f"{frac:.4f} do corpus" if frac is not None
                             else "n absoluto"),
        "n_avaliacao": int(mascara_aval.sum()),
        "n_reforco": int(amostra["conjunto"].eq("reforco").sum()),
        "estratos": {k: list(v) for k, v in ESTRATOS.items()},
        "alocacao": "igual por estrato",
        "semente": SEMENTE,
        "n_recheck": int(amostra["recheck"].sum()),
        "distribuicao_por_ano": {str(a): int(c) for a, c in
                                 amostra["ano"].value_counts().sort_index().items()},
        "data_utc": datetime.now(timezone.utc).isoformat(),
    }
    caminho_manifesto = os.path.join(diretorio, "manifesto_amostra.json")
    with open(caminho_manifesto, "w", encoding="utf-8") as f:
        json.dump(manifesto, f, ensure_ascii=False, indent=2)

    print(f"\n{len(amostra)} registros -> {caminho_saida}")
    print(f"Manifesto         -> {caminho_manifesto}")
    print(f"Marcados para reanotação: {n_recheck}\n")
    return amostra


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="dados")
    p.add_argument("--id", default="H", help="identificador da query coletada")
    p.add_argument("--frac", type=float, help="fração do corpus; precede --n")
    p.add_argument("--n", type=int, help="tamanho absoluto da amostra")
    p.add_argument("--reforco", type=int, default=0,
                   help="candidatos de classes raras, só para treino")
    p.add_argument("--saida", default="para_anotar.csv")
    a = p.parse_args()

    if a.frac is not None and not (0 < a.frac <= 1):
        p.error("--frac deve estar entre 0 e 1")
    amostrar(a.dir, a.id, a.n, a.frac, a.reforco, a.saida)


if __name__ == "__main__":
    main()
