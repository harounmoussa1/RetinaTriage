"""
Comparaison « CNN seul » / « neuro-flou » sur l'ensemble de test.

Priorité de référence, déduite du vrai grade :
    grade 0-1 -> Contrôle annuel | grade 2 -> Contrôle rapproché | grade 3-4 -> Consultation urgente
CNN seul   : même correspondance appliquée au grade prédit (argmax).
Neuro-flou : priorité du système flou à partir de S, C et de l'ancienneté A.
             A n'existe pas dans APTOS : on évalue pour plusieurs valeurs fixées.

Usage : python src/evaluate.py   (depuis la racine du projet)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from fuzzy_system import FuzzyPriority, ANNUEL, RAPPROCHE, URGENT

ROOT = Path(__file__).resolve().parents[1]
LEVELS = [ANNUEL, RAPPROCHE, URGENT]
RANK = {p: i for i, p in enumerate(LEVELS)}


def grade_to_priority(g: int) -> str:
    return ANNUEL if g <= 1 else RAPPROCHE if g == 2 else URGENT


def triage_stats(ref, pred) -> dict:
    r = np.array([RANK[p] for p in ref])
    p = np.array([RANK[p] for p in pred])
    return {
        "Priorité exacte": np.mean(r == p),
        "Sous-triage (priorité trop basse)": int(np.sum(p < r)),
        "dont urgent -> annuel": int(np.sum((r == 2) & (p == 0))),
        "Sur-triage (priorité trop haute)": int(np.sum(p > r)),
    }


def main(ages=(3, 10, 20)):
    df = pd.read_csv(ROOT / "results" / "test_predictions.csv")
    system = FuzzyPriority()
    ref = df["grade_reel"].map(grade_to_priority)

    rows = {"CNN seul": triage_stats(ref, df["grade_predit"].map(grade_to_priority))}
    for A in ages:
        fuzzy = [system.infer(s, c, A).label for s, c in zip(df["S"], df["C"])]
        rows[f"Neuro-flou (A = {A} ans)"] = triage_stats(ref, fuzzy)
        df[f"flou_A{A}"] = fuzzy

    table = pd.DataFrame(rows).T
    table["Priorité exacte"] = (table["Priorité exacte"] * 100).round(1).astype(str) + " %"
    print(f"Ensemble de test : {len(df)} images\n")
    print(table.to_string())

    # Matrices de confusion des priorités (A = 10 ans pour le flou)
    for name, pred in [("CNN seul", df["grade_predit"].map(grade_to_priority)), ("Neuro-flou, A = 10 ans", df["flou_A10"])]:
        cm = pd.DataFrame(confusion_matrix(ref, pred, labels=LEVELS),
                          index=[f"réel : {l}" for l in LEVELS], columns=[f"prédit : {l}" for l in LEVELS])
        print(f"\n{name}\n{cm.to_string()}")

    # Cas où le flou corrige un sous-triage du CNN
    cnn = df["grade_predit"].map(grade_to_priority)
    saved = df[(cnn.map(RANK) < ref.map(RANK)) & (df["flou_A10"].map(RANK) >= ref.map(RANK))]
    print(f"\nSous-triages du CNN corrigés par le flou (A = 10 ans) : {len(saved)}")
    print(saved[["id_code", "grade_reel", "grade_predit", "S", "C", "flou_A10"]].head(8).to_string(index=False))

    out = ROOT / "results" / "comparaison_cnn_flou.csv"
    df.to_csv(out, index=False)
    table.to_csv(ROOT / "results" / "comparaison_resume.csv")
    print(f"\nDétails : {out}")


if __name__ == "__main__":
    main()
