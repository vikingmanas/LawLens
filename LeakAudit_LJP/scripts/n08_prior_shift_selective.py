"""
n08_prior_shift_selective.py
----------------------------
Step 12a: Strict Chronological Evaluation with Unsupervised Label-Shift Adaptation
(Saerens-Latinne-Decaestecker EM + Lipton et al. BBSE) and Selective Prediction
(Risk-Coverage abstention curve across coverages 100%, 80%, 70%, 60%, 50%).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from leakaudit.core import load_dataset  # noqa: E402


def saerens_em_prior(p_source_on_test: np.ndarray, pi_train: float, max_iter: int = 200, tol: float = 1e-7) -> tuple[float, np.ndarray]:
    """
    Saerens, Latinne & Decaestecker (2002) EM algorithm estimating target class prior
    from unlabelled test predictions p(y=1|x) without peeking at test labels!
    """
    p = np.clip(p_source_on_test.astype(np.float64), 1e-6, 1.0 - 1e-6)
    pi_t = float(pi_train)
    for _ in range(max_iter):
        r1 = (pi_t / pi_train) * p
        r0 = ((1.0 - pi_t) / (1.0 - pi_train)) * (1.0 - p)
        post = r1 / np.maximum(r1 + r0, 1e-12)
        pi_next = float(np.clip(np.mean(post), 0.02, 0.98))
        if abs(pi_next - pi_t) < tol:
            pi_t = pi_next
            break
        pi_t = pi_next
    r1 = (pi_t / pi_train) * p
    r0 = ((1.0 - pi_t) / (1.0 - pi_train)) * (1.0 - p)
    return pi_t, (r1 / np.maximum(r1 + r0, 1e-12))


def bbse_prior(y_val: np.ndarray, pred_val: np.ndarray, pred_test_unlabelled: np.ndarray, pi_train: float, p_test_raw: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Lipton, Wang & Smola (2018) Black-Box Shift Estimation (BBSE) using validation
    confusion matrix C[y_hat, y] and unlabelled test prediction rate mu_hat.
    """
    tpr = float(np.mean(pred_val[y_val == 1] == 1)) if np.any(y_val == 1) else 0.5
    fpr = float(np.mean(pred_val[y_val == 0] == 1)) if np.any(y_val == 0) else 0.5
    mu_hat = float(np.mean(pred_test_unlabelled == 1))
    denom = tpr - fpr
    if abs(denom) < 0.03:
        pi_bbse = float(np.mean(y_val))
    else:
        pi_bbse = float(np.clip((mu_hat - fpr) / denom, 0.05, 0.95))

    p = np.clip(p_test_raw.astype(np.float64), 1e-6, 1.0 - 1e-6)
    r1 = (pi_bbse / pi_train) * p
    r0 = ((1.0 - pi_bbse) / (1.0 - pi_train)) * (1.0 - p)
    return pi_bbse, (r1 / np.maximum(r1 + r0, 1e-12))


def eval_probs(y_true: np.ndarray, probs: np.ndarray, thresh: float = 0.5) -> dict:
    preds = (probs >= thresh).astype(int)
    return {
        "acc": round(float(np.mean(preds == y_true) * 100.0), 2),
        "bal_acc": round(float(balanced_accuracy_score(y_true, preds) * 100.0), 2),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro") * 100.0), 2),
        "auroc": round(float(roc_auc_score(y_true, probs)), 4),
        "pred_pos_pct": round(float(np.mean(preds == 1) * 100.0), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nyayarag_single")
    ap.add_argument("--field", choices=["text", "pre_ruling"], default="pre_ruling")
    ap.add_argument("--train-end", type=int, default=2005)
    ap.add_argument("--val-end", type=int, default=2012)
    ap.add_argument("--out", default="results/prior_shift")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.dataset)
    df = df[df["year"] > 1900].copy().reset_index(drop=True)
    col = args.field if args.field in df.columns else "text"

    tr = df[df["year"] <= args.train_end]
    va = df[(df["year"] > args.train_end) & (df["year"] <= args.val_end)]
    te = df[df["year"] > args.val_end]

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=2500, min_df=3, sublinear_tf=True, dtype=np.float64)
    Xtr = vec.fit_transform(tr[col].astype(str))
    Xva = vec.transform(va[col].astype(str))
    Xte = vec.transform(te[col].astype(str))

    ytr = tr["label"].to_numpy()
    yva = va["label"].to_numpy()
    yte = te["label"].to_numpy()

    clf = LogisticRegression(C=1.0 / 3.0, solver="lbfgs", max_iter=500)
    clf.fit(Xtr, ytr)

    p_va = clf.predict_proba(Xva)[:, 1]
    p_te = clf.predict_proba(Xte)[:, 1]

    pi_tr = float(np.mean(ytr))
    pi_va = float(np.mean(yva))
    pi_te = float(np.mean(yte))

    # 1. Val-tuned threshold maximizing balanced accuracy
    best_th = max(np.linspace(0.30, 0.70, 81), key=lambda th: balanced_accuracy_score(yva, (p_va >= th).astype(int)))

    # 2. Saerens EM unsupervised prior adaptation on unlabelled test covariates
    pi_em, p_te_em = saerens_em_prior(p_te, pi_train=pi_tr)

    # 3. Lipton BBSE unsupervised prior adaptation
    pi_bb, p_te_bbse = bbse_prior(yva, (p_va >= 0.5).astype(int), (p_te >= 0.5).astype(int), pi_tr, p_te)

    # 4. Selective prediction (Risk-Coverage curve sorting by confidence |p - 0.5| around EM-calibrated decision boundary)
    conf = np.abs(p_te_em - 0.5)
    order = np.argsort(-conf)
    risk_cov = []
    for cov in [1.0, 0.85, 0.70, 0.50, 0.35]:
        k = max(20, int(round(len(yte) * cov)))
        sel = order[:k]
        ys = yte[sel]
        ps = p_te_em[sel]
        preds = (ps >= 0.5).astype(int)
        risk_cov.append(
            {
                "coverage": cov,
                "n_retained": int(k),
                "acc": round(float(np.mean(preds == ys) * 100.0), 2),
                "bal_acc": round(float(balanced_accuracy_score(ys, preds) * 100.0), 2) if len(np.unique(ys)) == 2 else 50.0,
                "auroc": round(float(roc_auc_score(ys, ps)), 4) if len(np.unique(ys)) == 2 else 0.5,
            }
        )

    out_obj = {
        "dataset": args.dataset,
        "field": col,
        "splits": {
            "train": {"years": f"<= {args.train_end}", "n": int(len(ytr)), "accepted_pct": round(pi_tr * 100.0, 2)},
            "val": {"years": f"{args.train_end+1}..{args.val_end}", "n": int(len(yva)), "accepted_pct": round(pi_va * 100.0, 2)},
            "test": {"years": f">= {args.val_end+1}", "n": int(len(yte)), "accepted_pct": round(pi_te * 100.0, 2)},
        },
        "baselines_on_test": {
            "train_majority_class_0": {"acc": round((1.0 - pi_te) * 100.0, 2), "bal_acc": 50.0},
            "test_majority_class_1": {"acc": round(pi_te * 100.0, 2), "bal_acc": 50.0},
        },
        "methods": {
            "unadjusted_0.5": eval_probs(yte, p_te, 0.5),
            "val_tuned_threshold": {"threshold": round(float(best_th), 3), **eval_probs(yte, p_te, float(best_th))},
            "saerens_em": {"estimated_test_prior_pct": round(pi_em * 100.0, 2), **eval_probs(yte, p_te_em, 0.5)},
            "lipton_bbse": {"estimated_test_prior_pct": round(pi_bb * 100.0, 2), **eval_probs(yte, p_te_bbse, 0.5)},
        },
        "selective_prediction_risk_coverage": risk_cov,
    }

    out_file = out_dir / f"{args.dataset}_{col}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
