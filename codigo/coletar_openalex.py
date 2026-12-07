#!/usr/bin/env python3
"""Coleta de abstracts no OpenAlex.

    python codigo/coletar_openalex.py contar --id H
    python codigo/coletar_openalex.py coletar-ano --id H
    python codigo/coletar_openalex.py limpar --id H
"""

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

MAILTO = os.environ.get("OPENALEX_MAILTO", "")
API_KEY = os.environ.get("OPENALEX_API_KEY", "")
ANO_INICIO = 2000
ANO_FIM = 2025
BASE = "https://api.openalex.org/works"
DIR_DADOS = "dados"

SELECT = ",".join([
    "id", "doi", "title", "publication_year", "abstract_inverted_index",
    "primary_location", "cited_by_count", "type", "language",
])

# Queries candidatas; H é a adotada no artigo.
QUERIES = {
    "A": ('"peptide toxicity" OR "toxic peptide" OR "toxic peptides" OR '
          '"peptide cytotoxicity" OR "cytotoxic peptide" OR "cytotoxic peptides" OR '
          '"hemolytic peptide" OR "hemolytic peptides" OR '
          '"haemolytic peptide" OR "haemolytic peptides" OR '
          '"peptide hemolysis" OR "toxicity prediction"'),
    "B": ('(peptide OR peptides OR "antimicrobial peptide" OR "antimicrobial peptides") '
          'AND (toxicity OR toxic OR cytotoxicity OR cytotoxic OR hemolytic OR '
          'hemolysis OR haemolytic OR haemolysis OR toxin OR toxins)'),
    "C": ('(peptide OR peptides) AND ("toxicity prediction" OR "cytotoxicity" OR '
          '"hemolytic activity" OR "haemolytic activity" OR "toxic effect" OR '
          '"safety profile")'),
    "D": ('"antimicrobial peptide" OR "antimicrobial peptides" OR '
          '"bioactive peptide" OR "bioactive peptides" OR '
          '"cell-penetrating peptide" OR "cell penetrating peptides" OR '
          '"anticancer peptide" OR "anticancer peptides" OR '
          '"therapeutic peptide" OR "therapeutic peptides" OR "peptide toxicity"'),
    "E": "peptide AND toxic",
    "F": "peptide AND (toxic OR cytotoxic OR hemolytic)",
    "G": "peptides AND toxicity",
    "H": "peptide AND (toxic OR cytotoxic OR hemolytic OR haemolytic OR toxin)",
    "I": "peptide AND toxin",
}

FILTROS_FIXOS = ["type:article", "language:en", "has_abstract:true"]


# --- requisição -------------------------------------------------------------

def _montar_url(query, ano=None, cursor=None, so_contar=False, per_page=200):
    """URL da API para contagem, paginação por cursor ou um único ano."""
    periodo = (f"publication_year:{ano}" if ano is not None
               else f"publication_year:{ANO_INICIO}-{ANO_FIM}")
    filtros = ",".join([f"title_and_abstract.search:{query}", periodo,
                        *FILTROS_FIXOS])
    params = {"filter": filtros, "per-page": 1 if so_contar else per_page}
    if MAILTO:
        params["mailto"] = MAILTO
    if not so_contar:
        params["select"] = SELECT
        params["cursor"] = cursor or "*"
    if API_KEY:
        params["api_key"] = API_KEY
    return f"{BASE}?{urllib.parse.urlencode(params)}"


def _montar_url_pagina(query, ano, pagina, per_page=200, so_contar=False):
    """URL da API para paginação básica por número de página, dentro de um ano."""
    filtros = ",".join([f"title_and_abstract.search:{query}",
                        f"publication_year:{ano}", *FILTROS_FIXOS])
    params = {"filter": filtros, "per-page": 1 if so_contar else per_page}
    if MAILTO:
        params["mailto"] = MAILTO
    if not so_contar:
        params["page"] = pagina
        params["select"] = SELECT
    if API_KEY:
        params["api_key"] = API_KEY
    return f"{BASE}?{urllib.parse.urlencode(params)}"


def _buscar(url, tentativas=6):
    """GET com backoff exponencial, respeitando Retry-After."""
    for t in range(tentativas):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": f"INF791-corpus ({MAILTO or 'sem-email'})"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            corpo = ""
            try:
                corpo = e.read(300).decode("utf-8", "replace")
            except Exception:
                pass
            if t == tentativas - 1:
                print(f"    ! HTTP {e.code} definitivo: {corpo}", file=sys.stderr)
                raise
            espera = int(e.headers.get("Retry-After") or 0) or (3 * 2 ** t)
            print(f"    ! HTTP {e.code} — aguardando {espera}s", file=sys.stderr)
            time.sleep(espera)
        except Exception:
            if t == tentativas - 1:
                raise
            time.sleep(2 ** t)


def reconstruir_abstract(indice_invertido):
    """O OpenAlex entrega o abstract como {palavra: [posições]}; isto remonta o texto."""
    if not indice_invertido:
        return None
    posicoes = [(p, palavra)
                for palavra, ps in indice_invertido.items() for p in ps]
    posicoes.sort()
    return " ".join(palavra for _, palavra in posicoes)


def _registro(r):
    """Extrai do JSON da API apenas os campos usados adiante."""
    loc = r.get("primary_location") or {}
    return {
        "id": r.get("id"),
        "doi": r.get("doi"),
        "titulo": r.get("title"),
        "abstract": reconstruir_abstract(r.get("abstract_inverted_index")),
        "ano": r.get("publication_year"),
        "fonte": (loc.get("source") or {}).get("display_name"),
        "citacoes": r.get("cited_by_count"),
        "tipo": r.get("type"),
    }


# --- comandos ---------------------------------------------------------------

def contar(ids=None, por_ano=False):
    """Conta registros de cada query sem baixar nada."""
    alvos = ids or list(QUERIES)
    print(f"\nPeríodo {ANO_INICIO}–{ANO_FIM} | artigos em inglês, com abstract\n")
    print(f"{'ID':<4} {'registros':>10}   query")
    print("-" * 78)

    resultados = {}
    for qid in alvos:
        total = _buscar(_montar_url(QUERIES[qid], so_contar=True))["meta"]["count"]
        resultados[qid] = total
        print(f"{qid:<4} {total:>10,}   {QUERIES[qid][:52]}...")
        time.sleep(0.2)

    if por_ano and len(alvos) == 1:
        qid = alvos[0]
        print(f"\nSérie anual da query {qid}:\n")
        for ano in range(ANO_INICIO, ANO_FIM + 1):
            n = _buscar(_montar_url(QUERIES[qid], ano=ano,
                                    so_contar=True))["meta"]["count"]
            print(f"  {ano}  {n:>7,}")
            time.sleep(0.2)
    return resultados


def coletar(qid):
    """Baixa o corpus inteiro por cursor, em dados/bruto_<qid>.jsonl."""
    query = QUERIES[qid]
    os.makedirs(DIR_DADOS, exist_ok=True)
    caminho = os.path.join(DIR_DADOS, f"bruto_{qid}.jsonl")

    total = _buscar(_montar_url(query, so_contar=True))["meta"]["count"]
    print(f"\nQuery {qid}: {total:,} registros a baixar.")

    cursor, baixados, pagina = "*", 0, 0
    inicio = time.time()
    with open(caminho, "w", encoding="utf-8") as f:
        while cursor:
            dados = _buscar(_montar_url(query, cursor=cursor))
            registros = dados.get("results", [])
            if not registros:
                break
            for r in registros:
                f.write(json.dumps(_registro(r), ensure_ascii=False) + "\n")
            baixados += len(registros)
            pagina += 1
            cursor = dados["meta"].get("next_cursor")
            if pagina % 5 == 0 or not cursor:
                print(f"  {baixados:,}/{total:,}  ({time.time()-inicio:.0f}s)")
            time.sleep(0.12)

    _gravar_manifesto(qid, query, {"estrategia_paginacao": "cursor",
                                   "total_informado_pela_api": total,
                                   "total_baixado": baixados})
    print(f"\nSalvo: {caminho}  ({baixados:,} registros)\n")


def coletar_por_ano(qid):
    """Baixa ano a ano por paginação básica; foi o modo usado no artigo."""
    query = QUERIES[qid]
    os.makedirs(DIR_DADOS, exist_ok=True)
    caminho = os.path.join(DIR_DADOS, f"bruto_{qid}.jsonl")
    vistos, por_ano = set(), {}

    with open(caminho, "w", encoding="utf-8") as f:
        for ano in range(ANO_INICIO, ANO_FIM + 1):
            total = _buscar(_montar_url_pagina(query, ano, 1,
                                               so_contar=True))["meta"]["count"]
            if total > 10_000:
                print(f"  {ano}: {total:,} > 10.000 — este ano precisa de cursor.")
            novos = 0
            for p in range(1, math.ceil(total / 200) + 1):
                dados = _buscar(_montar_url_pagina(query, ano, p))
                for r in dados.get("results", []):
                    if r.get("id") in vistos:
                        continue
                    vistos.add(r.get("id"))
                    novos += 1
                    f.write(json.dumps(_registro(r), ensure_ascii=False) + "\n")
                time.sleep(0.15)
            por_ano[ano] = novos
            print(f"  {ano}  {novos:>6,}/{total:,}")

    print(f"\nTotal único: {len(vistos):,}  ->  {caminho}")
    _gravar_manifesto(qid, query, {
        "estrategia_paginacao": "basica por ano (page=), sem cursor",
        "registros_por_ano": por_ano, "total_unico": len(vistos)})


def _gravar_manifesto(qid, query, extra):
    """Registra query, filtros e data da coleta; sem isto ela não é reproduzível."""
    caminho = os.path.join(DIR_DADOS, f"manifesto_{qid}.json")
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump({"query_id": qid, "query": query,
                   "periodo": [ANO_INICIO, ANO_FIM],
                   "filtros": FILTROS_FIXOS, "endpoint": BASE,
                   "data_coleta_utc": datetime.now(timezone.utc).isoformat(),
                   **extra}, f, ensure_ascii=False, indent=2)
    print(f"Manifesto: {caminho}")


def _normalizar_titulo(t):
    """Minúsculas sem pontuação, para deduplicar títulos equivalentes."""
    if not t:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", t.lower())).strip()


def limpar(qid, min_chars=300):
    """Aplica filtros e deduplicação, gravando o corpus final e o funil."""
    import pandas as pd

    df = pd.read_json(os.path.join(DIR_DADOS, f"bruto_{qid}.jsonl"), lines=True)
    funil = [("registros baixados", len(df))]

    df = df[df["abstract"].notna()]
    funil.append(("com abstract reconstruído", len(df)))

    df = df[df["abstract"].str.len() >= min_chars]
    funil.append((f"abstract com >= {min_chars} caracteres", len(df)))

    df = df[df["doi"].isna() | ~df["doi"].duplicated(keep="first")]
    funil.append(("após deduplicação por DOI", len(df)))

    df["_norm"] = df["titulo"].map(_normalizar_titulo)
    df = df[~df["_norm"].duplicated(keep="first") | (df["_norm"] == "")]
    df = df.drop(columns=["_norm"])
    funil.append(("após deduplicação por título", len(df)))

    df = df[df["ano"].between(ANO_INICIO, ANO_FIM)]
    funil.append(("dentro do período", len(df)))

    print("\nFunil de construção do corpus:\n")
    for etapa, n in funil:
        print(f"  {etapa:<42} {n:>8,}")

    saida = os.path.join(DIR_DADOS, f"corpus_{qid}.parquet")
    df.to_parquet(saida, index=False)
    with open(os.path.join(DIR_DADOS, f"funil_{qid}.json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(funil), f, ensure_ascii=False, indent=2)

    print(f"\nCorpus final: {saida}  ({len(df):,} registros)\n")
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("contar", help="conta registros sem baixar")
    c.add_argument("--id", dest="ids", nargs="*", choices=list(QUERIES))
    c.add_argument("--ano", action="store_true", help="série anual (um único --id)")

    for nome, ajuda in [("coletar", "baixa por cursor"),
                        ("coletar-ano", "baixa ano a ano")]:
        s = sub.add_parser(nome, help=ajuda)
        s.add_argument("--id", required=True, choices=list(QUERIES))

    l = sub.add_parser("limpar", help="filtros e deduplicação")
    l.add_argument("--id", required=True, choices=list(QUERIES))
    l.add_argument("--min-chars", type=int, default=300)

    a = p.parse_args()
    if not MAILTO:
        print("Aviso: defina OPENALEX_MAILTO para usar o pool rápido da API.\n",
              file=sys.stderr)

    if a.cmd == "contar":
        contar(a.ids, por_ano=a.ano)
    elif a.cmd == "coletar":
        coletar(a.id)
    elif a.cmd == "coletar-ano":
        coletar_por_ano(a.id)
    elif a.cmd == "limpar":
        limpar(a.id, a.min_chars)


if __name__ == "__main__":
    main()
