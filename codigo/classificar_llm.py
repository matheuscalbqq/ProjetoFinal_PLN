#!/usr/bin/env python3
"""Classificação por modelo de linguagem instruído, nas mesmas partições.

    python codigo/classificar_llm.py --alvo binario --modo zero
    python codigo/classificar_llm.py --alvo binario --modo few --exemplos 6
    python codigo/classificar_llm.py --alvo binario --modo zero \
        --entrada dados/subcorpus.csv --sem-metricas

Backend em LLM_BACKEND (ollama | openai | anthropic); modelo em LLM_MODELO
ou em --modelo. Para ollama o host sai de OLLAMA_HOST.
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef)

DIR_RES = os.path.join("dados", "resultados")
SEMENTE = 42

ROTULOS = {
    "binario": ["in", "ofs"],
    "comp": ["exp", "comp", "out", "ofs"],
    "classe": ["exp", "sil", "apr", "out", "ofs"],
}

# Códigos pedidos ao modelo. Diferem dos internos onde o rótulo interno é
# palavra comum do inglês: "in" e "out" casariam com qualquer resposta prolixa.
SAIDA = {
    "binario": {"inc": "in", "ofs": "ofs"},
    "comp": {"exp": "exp", "comp": "comp", "rev": "out", "ofs": "ofs"},
    "classe": {"exp": "exp", "sil": "sil", "apr": "apr", "rev": "out",
               "ofs": "ofs"},
}
CODIGO = {a: {v: k for k, v in m.items()} for a, m in SAIDA.items()}

DEFINICOES = {
    "binario": """\
- inc : o trabalho investiga toxicidade de peptídeos bioativos (hemólise,
        citotoxicidade, neurotoxicidade, imunotoxicidade, toxinas peptídicas),
        por via experimental ou computacional, OU é uma revisão/banco de dados
        sobre esse tema.
- ofs : o trabalho não investiga toxicidade de peptídeos. Inclui trabalhos que
        apenas mencionam peptídeos e toxicidade de passagem, que usam uma
        toxina como ferramenta para estudar outra coisa, ou que tratam de
        peptídeos sem abordar toxicidade.""",
    "comp": """\
- exp  : no escopo; contribuição central empírica (síntese, ensaio celular,
         hemólise, modelo animal, estudo clínico).
- comp : no escopo; contribuição central computacional, com ou sem modelo
         treinado (docking, dinâmica molecular, QSAR, modelagem por
         homologia, análise de sequência, aprendizado de máquina, redes
         neurais, modelos de linguagem de proteínas).
- rev  : no escopo, mas sem contribuição metodológica própria (revisões,
         perspectivas, descrições de banco de dados, monografias de fármaco).
- ofs  : fora de escopo; não investiga toxicidade de peptídeos.""",
    "classe": """\
- exp : no escopo; contribuição central empírica (síntese, ensaio celular,
        hemólise, modelo animal, estudo clínico).
- sil : no escopo; contribuição central computacional SEM modelo treinado
        (docking, dinâmica molecular, QSAR clássico, modelagem por homologia,
        análise de sequência, predição por regra).
- apr : no escopo; contribuição central envolve modelo TREINADO em dados
        (SVM, random forest, redes neurais, transformers, modelos de
        linguagem de proteínas, LLMs).
- rev : no escopo, mas sem contribuição metodológica própria (revisões,
        perspectivas, descrições de banco de dados, monografias de fármaco).
- ofs : fora de escopo; não investiga toxicidade de peptídeos.""",
}

INSTRUCAO = """\
Você classifica abstracts científicos para um estudo cientométrico sobre
toxicidade de peptídeos bioativos.

Categorias:
{definicoes}

Regras de decisão:
1. Decida primeiro o escopo. Fora do escopo é rótulo terminal.
2. Classifique pela contribuição que produz o RESULTADO PRINCIPAL, não por
   métodos auxiliares mencionados de passagem.
3. A fronteira entre computacional sem aprendizado e com aprendizado é a
   existência de um conjunto de treino.
4. Revisão sobre um método não é aquele método: é revisão.

Responda APENAS com um dos códigos: {rotulos}.
Sem explicação, sem pontuação, sem aspas."""


def chamar_llm(prompt, modelo, temperatura=0.0):
    """Envia o prompt ao backend configurado e devolve a resposta bruta."""
    backend = os.environ.get("LLM_BACKEND", "ollama").lower()

    if backend == "ollama":
        import requests
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        r = requests.post(f"{host}/api/chat", timeout=300, json={
            "model": modelo, "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": temperatura, "num_predict": 10,
                        "seed": SEMENTE},
        })
        r.raise_for_status()
        return r.json()["message"]["content"]

    if backend == "openai":
        from openai import OpenAI
        r = OpenAI().chat.completions.create(
            model=modelo, messages=[{"role": "user", "content": prompt}],
            temperature=temperatura, max_tokens=10)
        return r.choices[0].message.content

    if backend == "anthropic":
        import anthropic
        r = anthropic.Anthropic().messages.create(
            model=modelo, max_tokens=10, temperature=temperatura,
            messages=[{"role": "user", "content": prompt}])
        return r.content[0].text

    raise ValueError(f"LLM_BACKEND desconhecido: {backend}")


def carregar(caminho):
    """Lê um CSV de itens, derivando os alvos quando houver coluna classe."""
    d = pd.read_csv(caminho)
    d.columns = [c.split(" (")[0].strip() for c in d.columns]
    if "classe" in d.columns:
        d["classe"] = d["classe"].astype(str).str.strip().str.lower()
        d["binario"] = np.where(d["classe"].eq("ofs"), "ofs", "in")
        d["comp"] = d["classe"].replace({"sil": "comp", "apr": "comp"})
    d["texto"] = (d["titulo"].fillna("") + "\n\n"
                  + d["abstract"].fillna("")).str.strip()
    return d


def montar_prompt(texto, alvo, exemplos=None):
    """Monta instruções, bloco de exemplos opcional e o item a classificar."""
    partes = [INSTRUCAO.format(definicoes=DEFINICOES[alvo],
                               rotulos=", ".join(SAIDA[alvo]))]
    if exemplos:
        partes.append("\nExemplos:\n")
        for t, r in exemplos:
            partes.append(f"---\n{t[:900]}\nResposta: {r}\n")
    partes.append(f"\n---\nAbstract a classificar:\n{texto[:4000]}\nResposta:")
    return "\n".join(partes)


def escolher_exemplos(treino, alvo, por_classe):
    """Sorteia exemplos equilibrados por classe, a partir das outras partições."""
    ex = []
    for r in ROTULOS[alvo]:
        sub = treino[treino[alvo].eq(r)]
        if len(sub):
            for _, linha in sub.sample(n=min(por_classe, len(sub)),
                                       random_state=SEMENTE).iterrows():
                ex.append((linha["texto"], CODIGO[alvo][r]))
    rng = np.random.default_rng(SEMENTE)
    return [ex[i] for i in rng.permutation(len(ex))]


def extrair_rotulo(resposta, alvo):
    """Converte a resposta bruta em rótulo; ambiguidade vira `invalido`."""
    if not resposta:
        return "invalido"
    mapa = SAIDA[alvo]
    t = resposta.strip().lower().strip("`\"'*.,:;!?-() \n\t")
    if t in mapa:
        return mapa[t]
    achados = {mapa[f] for f in re.findall(r"[a-z]+", t) if f in mapa}
    return achados.pop() if len(achados) == 1 else "invalido"


def executar(csv_anot, alvo, modo, modelo, exemplos_por_classe=2, entrada=None,
             sem_metricas=False, pausa=0.1):
    os.makedirs(DIR_RES, exist_ok=True)
    anot = carregar(csv_anot)
    caminho_folds = os.path.join(DIR_RES, f"folds_{alvo}.csv")

    if entrada:
        alvos = carregar(entrada)
        alvos["fold"] = 0
        rotulado = False
    else:
        if not os.path.exists(caminho_folds):
            sys.exit(f"Rode treinar.py --alvo {alvo} antes: falta {caminho_folds}")
        folds = pd.read_csv(caminho_folds)[["id", "fold"]]
        alvos = anot.merge(folds, on="id", how="inner")
        rotulado = True
        print(f"Avaliando {len(alvos)} itens nos folds de {caminho_folds}")

    treino_pool = None
    if modo == "few":
        treino_pool = anot[anot["conjunto"].eq("avaliacao")].merge(
            pd.read_csv(caminho_folds)[["id", "fold"]], on="id", how="left")

    # O sufixo carrega o número de exemplos: sem isso a rodada de 6 sobrescreve
    # a de 2 e o cache da primeira seria reusado pela segunda.
    sufixo = f"{alvo}_{modo}"
    if modo == "few":
        sufixo += str(exemplos_por_classe)
    if entrada:
        sufixo += "_" + os.path.splitext(os.path.basename(entrada))[0]

    cache_path = os.path.join(DIR_RES, f"cache_llm_{sufixo}.jsonl")
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for linha in f:
                r = json.loads(linha)
                if r["resposta"]:
                    cache[r["id"]] = r["resposta"]
        print(f"Cache: {len(cache)} respostas já gravadas")

    respostas, invalidos, falhas = [], 0, 0
    with open(cache_path, "a", encoding="utf-8") as cf:
        for i, (_, linha) in enumerate(alvos.iterrows(), 1):
            rid = linha["id"]
            if rid in cache:
                bruta = cache[rid]
            else:
                exemplos = None
                if modo == "few":
                    outros = treino_pool[treino_pool["fold"].ne(linha.get("fold", 0))]
                    exemplos = escolher_exemplos(outros, alvo, exemplos_por_classe)
                try:
                    bruta = chamar_llm(montar_prompt(linha["texto"], alvo, exemplos),
                                       modelo)
                except Exception as e:
                    print(f"  ! erro em {rid}: {type(e).__name__} — {e}",
                          file=sys.stderr)
                    bruta, falhas = "", falhas + 1
                # Falha não vai para o cache, para que a nova execução a repita.
                if bruta:
                    cf.write(json.dumps({"id": rid, "resposta": bruta},
                                        ensure_ascii=False) + "\n")
                    cf.flush()
                time.sleep(pausa)

            rot = extrair_rotulo(bruta, alvo)
            invalidos += rot == "invalido"
            respostas.append(rot)
            if i % 25 == 0:
                print(f"  {i}/{len(alvos)}")

    alvos["predito"] = respostas
    print(f"\nSaídas inválidas: {invalidos} ({invalidos/len(alvos):.1%})")
    if falhas:
        print(f"Chamadas que falharam: {falhas} — rode de novo para repeti-las.")

    cols = [c for c in ["ordem", "id", "ano", "estrato", "classe", "binario",
                        "comp", "fold", "predito"] if c in alvos.columns]
    alvos[cols].to_csv(os.path.join(DIR_RES, f"pred_llm_{sufixo}.csv"), index=False)

    if sem_metricas or not rotulado:
        print(f"Gravado em {DIR_RES}/pred_llm_{sufixo}.csv\n")
        return alvos

    # Inválidos saem do cálculo das métricas, mas são reportados.
    val = alvos[alvos["predito"].ne("invalido")]
    y_true, y_pred = val[alvo], val["predito"]
    rotulos = sorted(set(alvos[alvo]))
    por_fold = [float(f1_score(g[alvo], g["predito"], average="macro",
                               zero_division=0))
                for _, g in val.groupby("fold")]

    metricas = {
        "alvo": alvo, "modo": modo, "modelo": modelo,
        "exemplos_por_classe": exemplos_por_classe if modo == "few" else 0,
        "n": int(len(alvos)), "n_validos": int(len(val)),
        "invalidos": int(invalidos),
        "f1_macro_agregado": float(f1_score(y_true, y_pred, average="macro",
                                            zero_division=0)),
        "f1_macro_por_fold": por_fold,
        "f1_macro_media": float(np.mean(por_fold)),
        "f1_macro_desvio": float(np.std(por_fold, ddof=1)),
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "relatorio": classification_report(y_true, y_pred, zero_division=0,
                                           output_dict=True),
    }

    print(f"F1-macro: {metricas['f1_macro_media']:.3f} "
          f"± {metricas['f1_macro_desvio']:.3f}")
    print(f"Acurácia: {metricas['acuracia']:.3f} | MCC: {metricas['mcc']:.3f}\n")
    print(classification_report(y_true, y_pred, zero_division=0))

    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=rotulos),
                      index=[f"real_{r}" for r in rotulos],
                      columns=[f"pred_{r}" for r in rotulos])
    print("Matriz de confusão:")
    print(cm.to_string())
    cm.to_csv(os.path.join(DIR_RES, f"confusao_llm_{sufixo}.csv"))
    with open(os.path.join(DIR_RES, f"metricas_llm_{sufixo}.json"), "w",
              encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)

    print(f"\nGravado em {DIR_RES}/\n")
    return alvos


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="dados/para_anotar.csv")
    p.add_argument("--alvo", choices=["binario", "comp", "classe"],
                   default="binario")
    p.add_argument("--modo", choices=["zero", "few"], default="zero")
    p.add_argument("--exemplos", type=int, default=2,
                   help="exemplos por classe no modo few")
    padrao = {"ollama": "qwen2.5:7b-instruct", "openai": "gpt-4o-mini"}.get(
        os.environ.get("LLM_BACKEND", "ollama").lower())
    p.add_argument("--modelo", default=os.environ.get("LLM_MODELO", padrao))
    p.add_argument("--entrada", help="CSV externo a classificar")
    p.add_argument("--sem-metricas", action="store_true")
    p.add_argument("--pausa", type=float, default=0.1)
    a = p.parse_args()

    if not a.modelo:
        p.error("informe --modelo (ou LLM_MODELO)")
    executar(a.csv, a.alvo, a.modo, a.modelo, a.exemplos, a.entrada,
             a.sem_metricas, a.pausa)


if __name__ == "__main__":
    main()
