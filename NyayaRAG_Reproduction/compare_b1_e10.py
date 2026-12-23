"""Paired same-cohort comparison of Stage B1 OOF and repaired E10 predictions."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

import run_methodology as methodology
import eswa_p0_fixes as exact_methodology

ROOT = Path(__file__).resolve().parent


def exact_mcnemar_p(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def metric_pair(y: np.ndarray, pred: np.ndarray) -> dict:
    return methodology.compute_metrics(y, pred)


def main() -> None:
    os.chdir(ROOT)
    df = exact_methodology.load_all_data_cached()
    df = df[df["y_raw"].astype(str).isin(("0", "1"))].copy().reset_index(drop=True)
    df["y_true"] = df["y_raw"].astype(int)
    case = df["summarized_text"].fillna("").astype(str).tolist()
    sec = (df["sec_titles"].fillna("") + " " + df["sec_body"].fillna("")).astype(str).tolist()

    y = df["y_true"].to_numpy(dtype=int)
    years = df["year"].to_numpy()
    pretok = {
        "case": [methodology.Counter(methodology.tokenize(t, 2)) for t in case],
        "sec": [methodology.Counter(methodology.tokenize(t, 2)) for t in sec],
        "facts": [methodology.Counter(methodology.tokenize(t, 2)) for t in df["facts"].fillna("").astype(str).tolist()],
    }
    b1_prob = np.zeros(len(df), dtype=np.float32)
    folds = list(methodology.stratified_kfold_indices(y, k=5, seed=methodology.SEED))
    for fold_i, (tr, va) in enumerate(folds, 1):
        X_tr, X_va = exact_methodology.build_fold_features(
            pretok, y, years, tr, va, {"case", "sec"}, "case", False, True, "llm"
        )
        b1_prob[va], _ = exact_methodology.fit_predict_lr_f64(X_tr, y[tr], X_va, l2=3.0)
        print(f"  [Stage B1 float64] fold {fold_i}/5 done", flush=True)
    stage = pd.DataFrame({
        "document_id": df["document_id"].astype(str),
        "y_true": df["y_true"].astype(int),
        "b1_prob": b1_prob,
        "b1_pred": (b1_prob >= 0.5).astype(int),
    })

    # Matched pre-ruling comparison: the NyayaRAG E10 Facts Only outputs
    # against the same converged TF-IDF/logistic recipe trained only on facts.
    facts_prob = np.zeros(len(df), dtype=np.float32)
    for fold_i, (tr, va) in enumerate(folds, 1):
        X_tr, X_va = exact_methodology.build_fold_features(
            pretok, y, years, tr, va, {"case"}, "facts", False, True, "llm"
        )
        facts_prob[va], _ = exact_methodology.fit_predict_lr_f64(X_tr, y[tr], X_va, l2=3.0)
        print(f"  [Facts-only TF-IDF] fold {fold_i}/5 done", flush=True)
    stage["facts_prob"] = facts_prob
    stage["facts_pred"] = (facts_prob >= 0.5).astype(int)

    e10_path = ROOT / "outputs" / "e10_casetext_statutes_predictions.csv"
    e10 = pd.read_csv(e10_path, dtype=str, keep_default_na=False)
    e10["e10_recovered"] = e10["llama31_pred"].map(methodology.parse_recovered)
    e10["e10_pred"] = e10["e10_recovered"].map(lambda x: int(x) if x in ("0", "1") else 0)
    merged = stage.merge(e10[["document_id", "e10_pred"]], on="document_id", how="inner", validate="one_to_one")
    if len(merged) != 4770 or not np.array_equal(merged["y_true"].to_numpy(), df["y_true"].to_numpy()):
        raise RuntimeError(f"Unexpected matched cohort: n={len(merged)}")

    y = merged["y_true"].to_numpy(dtype=int)
    b1 = merged["b1_pred"].to_numpy(dtype=int)
    e10_pred = merged["e10_pred"].to_numpy(dtype=int)
    e10_facts = pd.read_csv(ROOT / "outputs" / "e10_facts_only_predictions.csv", dtype=str, keep_default_na=False)
    e10_facts["facts_recovered"] = e10_facts["llama31_pred"].map(methodology.parse_recovered)
    e10_facts["facts_pred"] = e10_facts["facts_recovered"].map(lambda x: int(x) if x in ("0", "1") else 0)
    facts_merged = merged.merge(e10_facts[["document_id", "facts_pred"]].rename(columns={"facts_pred":"e10_facts_pred"}), on="document_id", validate="one_to_one")
    own_facts = facts_merged["facts_pred"].to_numpy(dtype=int)
    e10_facts_pred = facts_merged["e10_facts_pred"].to_numpy(dtype=int)
    own_facts_correct = own_facts == y
    e10_facts_correct = e10_facts_pred == y
    facts_rng = np.random.default_rng(43)
    facts_acc_deltas, facts_f1_deltas = [], []
    for _ in range(2000):
        idx = facts_rng.integers(0, len(y), size=len(y))
        facts_acc_deltas.append(100.0 * float(np.mean(own_facts_correct[idx]) - np.mean(e10_facts_correct[idx])))
        facts_f1_deltas.append(metric_pair(y[idx], own_facts[idx])["macro_f1"] - metric_pair(y[idx], e10_facts_pred[idx])["macro_f1"])
    facts_own_only = int(np.sum(own_facts_correct & ~e10_facts_correct))
    facts_e10_only = int(np.sum(e10_facts_correct & ~own_facts_correct))
    b1_correct = b1 == y
    e10_correct = e10_pred == y
    b1_only = int(np.sum(b1_correct & ~e10_correct))
    e10_only = int(np.sum(e10_correct & ~b1_correct))
    rng = np.random.default_rng(42)
    acc_deltas = []
    f1_deltas = []
    for _ in range(2000):
        idx = rng.integers(0, len(y), size=len(y))
        acc_deltas.append(100.0 * float(np.mean(b1_correct[idx]) - np.mean(e10_correct[idx])))
        f1_b1 = metric_pair(y[idx], b1[idx])["macro_f1"]
        f1_e10 = metric_pair(y[idx], e10_pred[idx])["macro_f1"]
        f1_deltas.append(f1_b1 - f1_e10)

    report = {
        "n": int(len(merged)),
        "stage_b1": metric_pair(y, b1),
        "e10_repaired_prompted_llama_case_text_statutes": metric_pair(y, e10_pred),
        "difference_b1_minus_e10_pp": round(metric_pair(y, b1)["acc"] - metric_pair(y, e10_pred)["acc"], 2),
        "paired_bootstrap_95_ci_accuracy_difference_pp": [round(float(x), 2) for x in np.percentile(acc_deltas, [2.5, 97.5])],
        "paired_bootstrap_95_ci_macro_f1_difference_pp": [round(float(x), 2) for x in np.percentile(f1_deltas, [2.5, 97.5])],
        "mcnemar_b1_only_correct": b1_only,
        "mcnemar_e10_only_correct": e10_only,
        "mcnemar_exact_two_sided_p": exact_mcnemar_p(b1_only, e10_only),
        "comparison_note": "Same 4,770 cases and CaseText + Statutes task. Stage B1 uses the paper's converged float64 5-fold OOF TF-IDF/logistic implementation; E10 is repaired prompted 4-bit Llama inference with recovered tags and NA assigned to class 0. This is a paired same-cohort method comparison, not a reproduction of NyayaRAG's published evaluation protocol.",
        "published_nyayarag_case_text_statutes_accuracy_pct": 67.07,
        "published_paper_note": "The source paper's published row is not used for a head-to-head claim because the audit found its label-space/evaluation setup is not comparable to the released 4,770-case binary subset.",
        "matched_pre_ruling_facts_only": {
            "n": int(len(facts_merged)),
            "our_facts_only_tfidf_logistic_5fold_oof": metric_pair(y, own_facts),
            "nyayarag_repaired_e10_facts_only": metric_pair(y, e10_facts_pred),
            "accuracy_difference_pp": round(metric_pair(y, own_facts)["acc"] - metric_pair(y, e10_facts_pred)["acc"], 2),
            "macro_f1_difference_pp": round(metric_pair(y, own_facts)["macro_f1"] - metric_pair(y, e10_facts_pred)["macro_f1"], 2),
            "paired_bootstrap_95_ci_accuracy_difference_pp": [round(float(x), 2) for x in np.percentile(facts_acc_deltas, [2.5, 97.5])],
            "paired_bootstrap_95_ci_macro_f1_difference_pp": [round(float(x), 2) for x in np.percentile(facts_f1_deltas, [2.5, 97.5])],
            "our_method_only_correct": facts_own_only,
            "e10_only_correct": facts_e10_only,
            "mcnemar_exact_two_sided_p": exact_mcnemar_p(facts_own_only, facts_e10_only),
            "note": "Both methods use the exact same 4,770 cases and the facts field only. E10 predictions are fixed repaired prompted Llama outputs; the proposed classifier uses stratified 5-fold out-of-fold predictions. Facts have a documented residual outcome-cue rate, so this is pre-ruling-field-only, not guaranteed leakage-free.",
        },
    }
    out_dir = ROOT / "outputs"
    (out_dir / "stage_b1_vs_e10_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    facts_merged.to_csv(out_dir / "stage_b1_vs_e10_paired_predictions.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
