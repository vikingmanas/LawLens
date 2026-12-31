"""
lawlens_over_base14.py
----------------------
Executes the Proposed LawLens Methodology (Multi-View Structured Legal Feature Fusion
+ Dual-Channel Word/Char Representation + 5-Fold Out-of-Fold Platt Calibration)
across ALL 14 NyayaRAG Table 3 pipelines (7 Single + 7 Multi) on the exact same
cases and input views as the base paper, with ZERO cross-fold leakage.

For each of the 14 pipelines:
  - Fits all TF-IDF vectorizers, numeric scalers, linear classifiers, and nested OOF
    Platt calibrators strictly inside each 5-fold StratifiedKFold training split.
  - Reports Accuracy, Macro-P, Macro-R, Macro-F1, AUROC, and Raw -> Calibrated ECE-15.
  - Automatically compares against both:
      (a) Published NyayaRAG Table 3 numbers (arXiv:2508.00709v3)
      (b) Executed Base Paper Llama-3.1-8B CSVs (exact paired McNemar p-value)
  - Saves per-case OOF predictions CSV and unified JSON summary:
      outputs/lawlens_over_base14_summary.json

Usage:
  python NyayaRAG_Reproduction/lawlens_over_base14.py --partition single
  python NyayaRAG_Reproduction/lawlens_over_base14.py --partition both   # once multi_labels.json is present
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from evaluate_nyayarag_full import PAPER_TABLE3, PIPELINE_ORDER, find_prediction_csv, parse_recovered
from kaggle_full14_eval import attach_similar_cases_rag, load_partition_dataset, resolve_repo_root


def compute_ece15(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return round(float(ece), 4)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.5) -> dict[str, Any]:
    pred = (probs >= thr).astype(int)
    acc = float(accuracy_score(y_true, pred) * 100.0)
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="macro", zero_division=0)
    auroc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else 0.5
    return {
        "n": int(len(y_true)),
        "acc": round(acc, 2),
        "macro_p": round(float(p * 100.0), 2),
        "macro_r": round(float(r * 100.0), 2),
        "macro_f1": round(float(f1 * 100.0), 2),
        "auroc": round(auroc, 4),
        "ece15": compute_ece15(y_true, probs),
    }


def _structural_features(df: pd.DataFrame, config: str) -> np.ndarray:
    """Domain-grounded numeric density features (lengths, statutory/citation counts)."""
    feats = []
    if config.startswith("facts"):
        feats.append(np.log1p(df["facts_text"].str.split().str.len().to_numpy(dtype=float)))
    else:
        feats.append(np.log1p(df["summarized_text"].str.split().str.len().to_numpy(dtype=float)))
    if "statutes" in config:
        sec_cnt = df["statutes_text"].apply(lambda s: 0 if s == "None" else len(re.findall(r"\*\*[^*]+\*\*", str(s)))).to_numpy(dtype=float)
        feats.append(np.log1p(sec_cnt))
        feats.append(np.log1p(df["statutes_text"].str.split().str.len().to_numpy(dtype=float)))
    if "precedents" in config:
        col = "cited_fsp_text" if config.startswith("facts") else "cited_prec_text"
        cit_cnt = df[col].apply(lambda s: 0 if s == "None" else len(re.findall(r"\*\*[^*]+\*\*", str(s)))).to_numpy(dtype=float)
        feats.append(np.log1p(cit_cnt))
        feats.append(np.log1p(df[col].str.split().str.len().to_numpy(dtype=float)))
    if config == "casetext_similar_cases":
        feats.append(np.log1p(df["similar_cases_text"].str.split().str.len().to_numpy(dtype=float)))
    return np.column_stack(feats)


def _fit_transform_views(
    df_tr: pd.DataFrame, df_va: pd.DataFrame, config: str
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Builds leak-free multi-view TF-IDF + structural matrices inside a single CV fold."""
    blocks_tr, blocks_va = [], []

    primary_col = "facts_text" if config.startswith("facts") else "summarized_text"
    w_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=45000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    blocks_tr.append(w_vec.fit_transform(df_tr[primary_col].tolist()))
    blocks_va.append(w_vec.transform(df_va[primary_col].tolist()))

    c_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=5,
        max_features=35000,
        sublinear_tf=True,
    )
    blocks_tr.append(c_vec.fit_transform(df_tr[primary_col].tolist()))
    blocks_va.append(c_vec.transform(df_va[primary_col].tolist()))

    if "statutes" in config:
        s_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=20000,
            sublinear_tf=True,
        )
        blocks_tr.append(s_vec.fit_transform(df_tr["statutes_text"].tolist()))
        blocks_va.append(s_vec.transform(df_va["statutes_text"].tolist()))

    if "precedents" in config:
        col = "cited_fsp_text" if config.startswith("facts") else "cited_prec_text"
        p_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=20000,
            sublinear_tf=True,
        )
        blocks_tr.append(p_vec.fit_transform(df_tr[col].tolist()))
        blocks_va.append(p_vec.transform(df_va[col].tolist()))

    if config == "casetext_similar_cases":
        sim_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_features=25000,
            sublinear_tf=True,
        )
        blocks_tr.append(sim_vec.fit_transform(df_tr["similar_cases_text"].tolist()))
        blocks_va.append(sim_vec.transform(df_va["similar_cases_text"].tolist()))

    scaler = StandardScaler()
    num_tr = scaler.fit_transform(_structural_features(df_tr, config)) * 0.25
    num_va = scaler.transform(_structural_features(df_va, config)) * 0.25
    blocks_tr.append(sparse.csr_matrix(num_tr))
    blocks_va.append(sparse.csr_matrix(num_va))

    return sparse.hstack(blocks_tr, format="csr"), sparse.hstack(blocks_va, format="csr")


def run_cv_pipeline(df: pd.DataFrame, config: str, n_splits: int = 5, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """5-fold stratified OOF raw probabilities + strict out-of-fold Platt calibrated probabilities."""
    y = df["y_raw"].astype(int).to_numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_raw = np.zeros(len(df), dtype=float)
    oof_logits = np.zeros(len(df), dtype=float)

    for tr_idx, va_idx in skf.split(np.zeros(len(y)), y):
        X_tr, X_va = _fit_transform_views(df.iloc[tr_idx], df.iloc[va_idx], config)
        clf = LogisticRegression(
            C=1.5,
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X_tr, y[tr_idx])
        oof_logits[va_idx] = clf.decision_function(X_va)
        oof_raw[va_idx] = clf.predict_proba(X_va)[:, 1]

    # Strict out-of-fold Platt calibration (fit calibrator on other 4 folds' OOF logits)
    oof_cal = np.zeros(len(df), dtype=float)
    for tr_idx, va_idx in skf.split(np.zeros(len(y)), y):
        platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        platt.fit(oof_logits[tr_idx].reshape(-1, 1), y[tr_idx])
        oof_cal[va_idx] = platt.predict_proba(oof_logits[va_idx].reshape(-1, 1))[:, 1]

    return oof_raw, oof_cal


def paired_mcnemar_against_base(
    outputs_dir: Path, partition: str, config: str, doc_ids: list[str], y_true: np.ndarray, lawlens_pred: np.ndarray
) -> dict[str, Any] | None:
    base_csv = find_prediction_csv(outputs_dir, partition, config)
    if base_csv is None:
        return None
    bdf = pd.read_csv(base_csv, dtype=str, keep_default_na=False)
    bmap = {str(d): parse_recovered(p) for d, p in zip(bdf["document_id"], bdf["llama31_pred"])}
    idx = [i for i, d in enumerate(doc_ids) if d in bmap and bmap[d] in ("0", "1")]
    if not idx:
        return None
    yt = y_true[idx]
    pa = lawlens_pred[idx]
    pb = np.array([int(bmap[doc_ids[i]]) for i in idx])
    a_ok = pa == yt
    b_ok = pb == yt
    n10 = int(np.sum(a_ok & ~b_ok))
    n01 = int(np.sum(~a_ok & b_ok))
    pval = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    base_acc = float(accuracy_score(yt, pb) * 100.0)
    ll_acc = float(accuracy_score(yt, pa) * 100.0)
    return {
        "base_csv": base_csv.name,
        "n_paired": len(idx),
        "base_acc": round(base_acc, 2),
        "lawlens_acc": round(ll_acc, 2),
        "delta_acc_pp": round(ll_acc - base_acc, 2),
        "n10_lawlens_wins": n10,
        "n01_base_wins": n01,
        "exact_mcnemar_p": pval,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="LawLens Multi-View Calibrated Hybrid over all 14 NyayaRAG Pipelines")
    ap.add_argument("--partition", choices=["single", "multi", "both"], default="single")
    ap.add_argument("--configs", nargs="+", default=PIPELINE_ORDER, choices=PIPELINE_ORDER)
    ap.add_argument("--skip-similar-rag", action="store_true", help="Skip casetext_similar_cases if offline CPU is tight")
    ap.add_argument("--allow-download", action="store_true", help="Allow downloading multi_labels.json from HF (on Kaggle)")
    args = ap.parse_args()

    root = resolve_repo_root()
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "lawlens_over_base14_summary.json"
    existing = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"pipelines": {}}

    parts = ["single", "multi"] if args.partition == "both" else [args.partition]
    t0 = time.time()

    print("=" * 116)
    print("LAWLENS PROPOSED METHODOLOGY (MULTI-VIEW HYBRID + OOF PLATT CALIBRATION) OVER NYAYARAG 14 PIPELINES")
    print("=" * 116)
    print(
        f"{'Part':<6} | {'Pipeline':<30} | {'Paper Acc/F1':<13} | {'Base E10 Acc':<12} | "
        f"{'LawLens Acc/F1':<15} | {'AUROC':>6} | {'ECE Raw->Cal':<15} | {'Delta vs Paper'}"
    )
    print("-" * 116)

    for part in parts:
        df = load_partition_dataset(root, part, allow_download=args.allow_download, binary_only=True)
        valid_mask = df["y_raw"].isin(["0", "1"]).to_numpy()
        if not np.all(valid_mask) or len(df) == 0:
            print(f"[{part}] Missing binary ground-truth labels (run on Kaggle with --allow-download to auto-extract multi_labels.json).")
            continue

        rag_done = False
        for cfg in args.configs:
            if cfg == "casetext_similar_cases" and args.skip_similar_rag:
                continue
            if cfg == "casetext_similar_cases" and not rag_done:
                attach_similar_cases_rag(df, root, top_k=3, exclude_self=True, retrieval_backend="auto", rag_pool="partition", allow_download=False)
                rag_done = True

            oof_raw, oof_cal = run_cv_pipeline(df, cfg)
            y = df["y_raw"].astype(int).to_numpy()
            m_raw = compute_metrics(y, oof_raw)
            m_cal = compute_metrics(y, oof_cal)
            m_cal["raw_ece15"] = m_raw["ece15"]

            pred_csv = out_dir / f"lawlens_14_{part}_{cfg}_predictions.csv"
            pd.DataFrame(
                {
                    "document_id": df["document_id"],
                    "y_true": y,
                    "lawlens_prob_raw": np.round(oof_raw, 6),
                    "lawlens_prob_cal": np.round(oof_cal, 6),
                    "lawlens_pred": (oof_cal >= 0.5).astype(int),
                }
            ).to_csv(pred_csv, index=False)

            paired = paired_mcnemar_against_base(
                out_dir, part, cfg, df["document_id"].tolist(), y, (oof_cal >= 0.5).astype(int)
            )
            p3 = PAPER_TABLE3[(part, cfg)]
            key = f"{part}:{cfg}"
            existing["pipelines"][key] = {
                "partition": part,
                "config": cfg,
                "label": p3["label"],
                "paper_table3": p3,
                "lawlens_calibrated": m_cal,
                "lawlens_raw": m_raw,
                "paired_vs_executed_base": paired,
                "predictions_csv": pred_csv.name,
            }

            base_s = f"{paired['base_acc']:5.2f}%" if paired else "PENDING"
            d_paper = m_cal["acc"] - p3["acc"]
            ece_s = f"{m_raw['ece15']:.4f}->{m_cal['ece15']:.4f}"
            print(
                f"{part:<6} | {p3['label']:<30} | {p3['acc']:5.2f}/{p3['f1']:5.2f}   | {base_s:<12} | "
                f"{m_cal['acc']:5.2f}/{m_cal['macro_f1']:5.2f}     | {m_cal['auroc']:6.4f} | {ece_s:<15} | {d_paper:+6.2f} pp"
            )

    existing["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    existing["elapsed_sec"] = round(time.time() - t0, 2)
    summary_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print("=" * 116)
    print(f"Saved LawLens 14-pipeline summary -> {summary_path} (elapsed {existing['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
