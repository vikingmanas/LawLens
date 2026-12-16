"""
extra_experiments.py  --  supplementary experiments for the NyayaRAG reproduction + extension.

Put this file next to run_methodology.py and run it from the project root:
    python extra_experiments.py            # full run (bootstrap 2000 resamples)
    python extra_experiments.py --boot 500 # faster

It IMPORTS your existing functions (FastTfidf, temporal k-NN, torch L-BFGS logistic regression,
stratified folds, metrics), so every number comes from the same code path as Tables II-IV.

What it adds
  0. Audit    : how many summarized_text entries contain each section header (Ruling, Conclusion, ...).
  1. Baseline : plain supervised TF-IDF of summarized_text only (no statutes / polarity / retrieval).
  2. Leak control: Stage B1 re-run with the decision text removed from summarized_text
       M1 = drop "Ruling by Present Court (Decision)" + "Conclusion"
       M2 = keep only Facts + Issues + Statute (also drops "Ratio of the decision")
  3. Ablation : Stage B2 with one feature block removed at a time.
  4. Statistics: 95% bootstrap CIs and exact McNemar tests on pooled out-of-fold predictions.
Outputs: outputs/extra_experiments.json and outputs/extra_experiments_predictions.csv
"""
import argparse
import json
import math
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

import run_methodology as rm

SEED = rm.SEED
HEADERS = [
    "Facts", "Issues", "Statute", "Ratio of the decision",
    "Ruling by Present Court (Decision)", "Conclusion",
]
HEADER_RE = re.compile(r"\b(" + "|".join(re.escape(h) for h in HEADERS) + r"):")


def split_sections(text: str) -> dict:
    parts = HEADER_RE.split(text)  # [preamble, header1, body1, header2, body2, ...]
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def mask_summary(text: str, keep: set) -> str:
    secs = split_sections(text)
    if not secs:  # headers not found: leave unchanged (counted in the audit)
        return text
    return " ".join(f"{k}: {v}" for k, v in secs.items() if k in keep)


def run_cv_blocks(df_bin, pretok, blocks: set, l2: float, case_key: str = "case"):
    """5-fold CV with an arbitrary subset of feature blocks.
    blocks may contain: llm, hand, case, sec, cit, knn  (knn needs the case+sec embedding)."""
    y = df_bin["y_true"].astype(int).to_numpy()
    years = df_bin["year"].to_numpy()
    oof = np.zeros(len(df_bin), dtype=np.float32)
    for f, (tr, va) in enumerate(rm.stratified_kfold_indices(y, k=5, seed=SEED), 1):
        tr_m, va_m = {}, {}

        def fit(name, key, max_features):
            vec = rm.FastTfidf(max_features=max_features, min_df=3, ngram_max=2)
            tr_m[name] = vec.fit_transform([pretok[key][i] for i in tr])
            va_m[name] = vec.transform([pretok[key][i] for i in va])

        if "llm" in blocks:
            fit("llm", "llm", 800)
        if {"case", "knn"} & blocks:
            fit("case", case_key, 1800)
        if {"sec", "knn"} & blocks:
            fit("sec", "sec", 900)
        if "cit" in blocks:
            fit("cit", "cited", 700)

        ftr, fva = [], []
        if "llm" in blocks:
            ftr.append(tr_m["llm"]); fva.append(va_m["llm"])
        if "hand" in blocks:
            ftr.append(pretok["llm_hand"][tr]); fva.append(pretok["llm_hand"][va])
        if "case" in blocks:
            ftr.append(tr_m["case"]); fva.append(va_m["case"])
        if "sec" in blocks:
            ftr.append(tr_m["sec"]); fva.append(va_m["sec"])
        if "cit" in blocks:
            ftr.append(tr_m["cit"]); fva.append(va_m["cit"])
        if "knn" in blocks:
            emb_tr = np.hstack([tr_m["case"] * 0.7, tr_m["sec"] * 0.3])
            emb_va = np.hstack([va_m["case"] * 0.7, va_m["sec"] * 0.3])
            emb_tr /= np.maximum(np.linalg.norm(emb_tr, axis=1, keepdims=True), 1e-6)
            emb_va /= np.maximum(np.linalg.norm(emb_va, axis=1, keepdims=True), 1e-6)
            ftr.append(rm.compute_temporal_knn_features(
                emb_tr, y[tr], years[tr], emb_tr, years[tr], is_train_self=True))
            fva.append(rm.compute_temporal_knn_features(
                emb_tr, y[tr], years[tr], emb_va, years[va], is_train_self=False))
        X_tr = np.hstack(ftr).astype(np.float32)
        X_va = np.hstack(fva).astype(np.float32)
        oof[va] = rm.fit_predict_logreg_torch(X_tr, y[tr], X_va, l2=l2)
        print(f"    fold {f}/5 done", flush=True)
    return oof


def bootstrap_ci(y, pred, n_boot, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = rm.compute_metrics(y[idx], pred[idx])
        accs.append(m["acc"]); f1s.append(m["macro_f1"])
    return (np.percentile(accs, [2.5, 97.5]).round(2).tolist(),
            np.percentile(f1s, [2.5, 97.5]).round(2).tolist())


def mcnemar_exact(y, pred_a, pred_b):
    a_ok, b_ok = pred_a == y, pred_b == y
    only_a = int(np.sum(a_ok & ~b_ok))
    only_b = int(np.sum(~a_ok & b_ok))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    log_half_n = -n * math.log(2.0)
    log_fact_n = math.lgamma(n + 1)
    p = 2.0 * sum(
        math.exp(log_fact_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n)
        for i in range(k + 1)
    )
    return only_a, only_b, min(1.0, p)


def run_chronological_holdout(df_bin, pretok, cutoff_year: int = 2008, n_boot: int = 2000):
    """Train on cases <= cutoff_year and test on strictly future cases > cutoff_year."""
    y = df_bin["y_true"].astype(int).to_numpy()
    years = df_bin["year"].to_numpy()
    tr = np.where(years <= cutoff_year)[0]
    va = np.where(years > cutoff_year)[0]

    configs = [
        ("B0 summary only", {"case"}, "case", 3.0),
        ("B1: summary + sections", {"case", "sec"}, "case", 3.0),
        ("B2: full hybrid", {"llm", "hand", "case", "sec", "cit", "knn"}, "case", 4.0),
        ("B1-M2 (facts+issues+statute only)", {"case", "sec"}, "case_m2", 3.0),
        ("C0: facts only", {"case"}, "facts", 3.0),
        ("C: pre-ruling full", {"case", "sec", "cit", "knn_facts"}, "facts", 3.0),
    ]

    print(f"\n=== Chronological Hold-Out (train <= {cutoff_year}: n={len(tr)}, test > {cutoff_year}: n={len(va)}) ===")
    rows = []
    for name, blocks, case_key, l2 in configs:
        tr_m, va_m = {}, {}

        def fit(bname, key, max_features):
            vec = rm.FastTfidf(max_features=max_features, min_df=3, ngram_max=2)
            tr_m[bname] = vec.fit_transform([pretok[key][i] for i in tr])
            va_m[bname] = vec.transform([pretok[key][i] for i in va])

        if "llm" in blocks:
            fit("llm", "llm", 800)
        if {"case", "knn", "knn_facts"} & blocks:
            fit("case", case_key, 1800)
        if {"sec", "knn"} & blocks:
            fit("sec", "sec", 900)
        if "cit" in blocks:
            fit("cit", "cited", 700)

        ftr, fva = [], []
        for b in ("llm", "case", "sec", "cit"):
            if b in blocks:
                ftr.append(tr_m[b]); fva.append(va_m[b])
        if "hand" in blocks:
            ftr.append(pretok["llm_hand"][tr]); fva.append(pretok["llm_hand"][va])
        if "knn" in blocks:
            emb_tr = np.hstack([tr_m["case"] * 0.7, tr_m["sec"] * 0.3])
            emb_va = np.hstack([va_m["case"] * 0.7, va_m["sec"] * 0.3])
            emb_tr /= np.maximum(np.linalg.norm(emb_tr, axis=1, keepdims=True), 1e-6)
            emb_va /= np.maximum(np.linalg.norm(emb_va, axis=1, keepdims=True), 1e-6)
            ftr.append(rm.compute_temporal_knn_features(emb_tr, y[tr], years[tr], emb_tr, years[tr], is_train_self=True))
            fva.append(rm.compute_temporal_knn_features(emb_tr, y[tr], years[tr], emb_va, years[va], is_train_self=False))
        if "knn_facts" in blocks:
            ftr.append(rm.compute_temporal_knn_features(tr_m["case"], y[tr], years[tr], tr_m["case"], years[tr], is_train_self=True))
            fva.append(rm.compute_temporal_knn_features(tr_m["case"], y[tr], years[tr], va_m["case"], years[va], is_train_self=False))

        probs_va = rm.fit_predict_logreg_torch(
            np.hstack(ftr).astype(np.float32), y[tr], np.hstack(fva).astype(np.float32), l2=l2
        )
        pred_va = (probs_va >= 0.5).astype(int)
        m = rm.compute_metrics(y[va], pred_va)
        ci_acc, ci_f1 = bootstrap_ci(y[va], pred_va, n_boot)
        rows.append({"system": name, "n_train": int(len(tr)), "n_test": int(len(va)), **m, "acc_ci95": ci_acc, "macro_f1_ci95": ci_f1})
        print(f"  {name:<42} {m['acc']:6.2f} {str(ci_acc):>16} {m['macro_f1']:8.2f}")

    return {"cutoff_year": cutoff_year, "n_train": int(len(tr)), "n_test": int(len(va)), "results": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    df = rm.load_all_data()
    df_bin = df[df["y_raw"].isin(["0", "1"])].copy().reset_index(drop=True)
    df_bin["y_true"] = df_bin["y_raw"].astype(int)
    y = df_bin["y_true"].to_numpy()
    print(f"Binary cases: {len(df_bin)}")

    # ---- 0. audit of summarized_text sections ----
    secs = [split_sections(t) for t in df_bin["summarized_text"]]
    empty_cnt = sum(1 for t in df_bin["summarized_text"] if len(t.strip()) <= 5)
    no_hdr_cnt = sum(1 for s in secs if not s)
    audit = {
        "n_binary": len(df_bin),
        "no_headers_parsed": no_hdr_cnt,
        "empty_placeholder_summaries": empty_cnt,
        "nonempty_unheadered_summaries": no_hdr_cnt - empty_cnt,
        "missing_year_count": int((df_bin["year"] == 9999).sum()),
    }
    for h in HEADERS:
        audit[h] = sum(1 for s in secs if h in s)
    print("\n=== Section audit (binary cases) ===")
    for k, v in audit.items():
        print(f"  {k:<40} {v:>6}  ({100.0 * v / len(df_bin):.1f}%)" if k != "n_binary" else f"  {k:<40} {v:>6}")

    # ---- pre-tokenise (identical to run_methodology.main, plus masked summaries) ----
    tok = lambda texts: [Counter(rm.tokenize(t, 2)) for t in texts]
    texts_m1 = [mask_summary(t, {"Facts", "Issues", "Statute", "Ratio of the decision"})
                for t in df_bin["summarized_text"]]
    texts_m2 = [mask_summary(t, {"Facts", "Issues", "Statute"}) for t in df_bin["summarized_text"]]
    pretok = {
        "case": tok(df_bin["summarized_text"].tolist()),
        "case_m1": tok(texts_m1),
        "case_m2": tok(texts_m2),
        "sec": tok((df_bin["sec_titles"] + " " + df_bin["sec_body"]).tolist()),
        "cited": tok(df_bin["cited_text"].tolist()),
        "facts": tok(df_bin["facts"].tolist()),
        "llm": tok(df_bin["llama3.1_8B_pred"].tolist()),
        "llm_hand": rm.extract_llm_handcrafted_features(df_bin["llama3.1_8B_pred"].tolist()),
    }

    probs = {}

    # ---- reproduce the four main stages (same code path as run_methodology.py) ----
    for name, mode, l2 in [("A", "llm_calib", 3.0), ("B1", "casetext_statutes", 3.0),
                           ("B2", "full_proposed", 4.0), ("C", "facts_statutes_precedents", 3.0)]:
        print(f"\n[main] Stage {name}")
        _, p = rm.run_cv_experiment(df_bin, pretok=pretok, mode=mode, l2=l2)
        probs[name] = p

    # ---- 1 + 2: baseline and leak-controlled variants ----
    extra = [
        ("B0 summary only", {"case"}, "case", 3.0),
        ("B0-M2 summary (facts+issues+statute only)", {"case"}, "case_m2", 3.0),
        ("B1-M1 (ruling+conclusion removed)", {"case", "sec"}, "case_m1", 3.0),
        ("B1-M2 (facts+issues+statute only)", {"case", "sec"}, "case_m2", 3.0),
        ("C0: facts only", {"case"}, "facts", 3.0),
        ("C1: facts + sections", {"case", "sec"}, "facts", 3.0),
        ("C2: facts + sections + cited", {"case", "sec", "cit"}, "facts", 3.0),
    ]
    for name, blocks, case_key, l2 in extra:
        print(f"\n[extra] {name}")
        probs[name] = run_cv_blocks(df_bin, pretok, blocks, l2, case_key)

    # ---- 3: ablation of Stage B2 (one block removed) ----
    full = {"llm", "hand", "case", "sec", "cit", "knn"}
    print("\n[ablation] B2 re-run through the block runner (consistency check)")
    probs["B2 (block runner)"] = run_cv_blocks(df_bin, pretok, full, 4.0)
    for b in ["llm", "hand", "case", "sec", "cit", "knn"]:
        label = f"B2 minus {b}"
        if b in ("case", "sec"):
            label += " (still used inside k-NN embedding)"
        print(f"\n[ablation] {label}")
        probs[label] = run_cv_blocks(df_bin, pretok, full - {b}, 4.0)

    # ---- 4: metrics, bootstrap CIs, McNemar ----
    preds = {k: (v >= 0.5).astype(int) for k, v in probs.items()}
    table = []
    print(f"\n=== Results (pooled out-of-fold, {len(y)} cases) ===")
    print(f"{'System':<60} {'Acc':>6} {'[95% CI]':>16} {'MacroF1':>8} {'[95% CI]':>16}")
    for k in probs:
        m = rm.compute_metrics(y, preds[k])
        ci_acc, ci_f1 = bootstrap_ci(y, preds[k], args.boot)
        table.append({"system": k, **m, "acc_ci95": ci_acc, "macro_f1_ci95": ci_f1})
        print(f"{k:<60} {m['acc']:6.2f} {str(ci_acc):>16} {m['macro_f1']:8.2f} {str(ci_f1):>16}")

    diff = abs(rm.compute_metrics(y, preds["B2"])["acc"] - rm.compute_metrics(y, preds["B2 (block runner)"])["acc"])
    print(f"\nConsistency check: |B2 acc (main) - B2 acc (block runner)| = {diff:.3f} pp"
          + ("  OK" if diff < 0.05 else "  <-- CHECK: block runner differs from run_methodology"))

    pairs = [("B1", "B2"), ("A", "B1"), ("B0 summary only", "B1"),
             ("B1", "B1-M1 (ruling+conclusion removed)"), ("B1", "B1-M2 (facts+issues+statute only)"),
             ("B1-M2 (facts+issues+statute only)", "C"),
             ("C0: facts only", "C"), ("C1: facts + sections", "C")]
    tests = []
    print("\n=== Exact McNemar tests (two-sided) ===")
    for a, b in pairs:
        only_a, only_b, p = mcnemar_exact(y, preds[a], preds[b])
        tests.append({"a": a, "b": b, "only_a_correct": only_a, "only_b_correct": only_b, "p_value": p})
        print(f"  {a}  vs  {b}:  only-first-correct={only_a}, only-second-correct={only_b}, p={p:.4g}")

    # ---- 5: chronological temporal hold-out (train <= 2008, test >= 2009) ----
    chrono = run_chronological_holdout(df_bin, pretok, cutoff_year=2008, n_boot=args.boot)

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/extra_experiments.json", "w", encoding="utf-8") as f:
        json.dump({"audit": audit, "results": table, "mcnemar": tests, "chronological_holdout": chrono}, f, indent=2)
    out = df_bin[["document_id", "y_true"]].copy()
    for k in probs:
        out[f"prob::{k}"] = probs[k]
    out.to_csv("outputs/extra_experiments_predictions.csv", index=False)
    print("\nSaved outputs/extra_experiments.json and outputs/extra_experiments_predictions.csv")


if __name__ == "__main__":
    main()
