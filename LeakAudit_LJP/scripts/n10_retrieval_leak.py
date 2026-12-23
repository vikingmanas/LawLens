"""
n10_retrieval_leak.py
---------------------
Step 12b: Audit Retrieval-Augmented LJP Pipelines for Retrieval Leakage:
  Compares three RAG retrieval regimes at top-k:
    1. Unfiltered Post-Ruling Retrieval (as in NyayaRAG's ChromaDB script: no self-exclusion,
       no temporal filter, unmasked summaries in index!)
    2. Self-Excluded Post-Ruling Retrieval (no temporal filter -> still leaks future precedents
       and post-ruling verdict clusters!)
    3. Strictly-Earlier Pre-Decision Retrieval (excludes self, enforces year(j) < year(i),
       and indexes OSD-masked / pre-ruling text!)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from leakaudit.core import DispositionKB, OutcomeSentenceDetector, load_dataset, mask_documents_batch  # noqa: E402


def eval_knn_regime(
    sims: np.ndarray,
    y: np.ndarray,
    years: np.ndarray,
    k: int,
    exclude_self: bool,
    strict_temporal: bool,
) -> dict:
    n = len(y)
    s = sims.copy()
    self_hits = 0
    future_neighbor_cnt = 0
    same_year_neighbor_cnt = 0
    total_neighbors = 0

    if not exclude_self:
        # Check how often top-1 in unfiltered index is the query case itself
        top1 = np.argmax(s, axis=1)
        self_hits = int(np.sum(top1 == np.arange(n)))
    else:
        np.fill_diagonal(s, -1.0)

    if strict_temporal:
        bad = years[None, :] >= years[:, None]
        s[bad] = -1.0

    prior = float(np.mean(y))
    probs = np.zeros(n, dtype=np.float64)
    for i in range(n):
        row = s[i]
        top_idx = np.argpartition(-row, kth=min(k, n - 1))[:k]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        valid = [j for j in top_idx if row[j] > 0.0]
        if not valid:
            probs[i] = prior
            continue
        if not strict_temporal:
            for j in valid:
                if j == i:
                    continue
                total_neighbors += 1
                if years[j] > years[i]:
                    future_neighbor_cnt += 1
                elif years[j] == years[i]:
                    same_year_neighbor_cnt += 1
        else:
            total_neighbors += len(valid)
        w = np.maximum(row[valid], 1e-6)
        probs[i] = float(np.sum(w * y[valid]) / np.sum(w))

    preds = (probs >= 0.5).astype(int)
    return {
        "k": k,
        "self_hit_top1_pct": round(self_hits / n * 100.0, 2),
        "future_neighbor_pct": round(future_neighbor_cnt / max(1, total_neighbors) * 100.0, 2),
        "same_year_neighbor_pct": round(same_year_neighbor_cnt / max(1, total_neighbors) * 100.0, 2),
        "knn_vote_acc": round(float(np.mean(preds == y) * 100.0), 2),
        "knn_vote_bal_acc": round(float(balanced_accuracy_score(y, preds) * 100.0), 2),
        "knn_vote_auroc": round(float(roc_auc_score(y, probs)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nyayarag_single")
    ap.add_argument("--field", default="text")
    ap.add_argument("--scorer", choices=["rules", "tfidf", "bert"], default="tfidf")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="results/retrieval")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(args.dataset)
    y = df["label"].to_numpy()
    years = df["year"].to_numpy() if "year" in df.columns else np.arange(len(df))
    raw_texts = df[args.field].astype(str).tolist()

    det = OutcomeSentenceDetector(mode=args.scorer, kb=DispositionKB())
    strat = "osd" if args.dataset.startswith("nyayarag") else "osd_sent"
    masked_texts = [r["masked_text"] for r in mask_documents_batch(raw_texts, detector=det, strategy=strat)]

    vec_raw = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=3, sublinear_tf=True, dtype=np.float32)
    X_raw = vec_raw.fit_transform(raw_texts)
    sims_raw = (X_raw @ X_raw.T).toarray()

    vec_msk = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=3, sublinear_tf=True, dtype=np.float32)
    X_msk = vec_msk.fit_transform(masked_texts)
    sims_msk = (X_msk @ X_msk.T).toarray()

    report = {
        "dataset": args.dataset,
        "n": int(len(df)),
        "k": args.k,
        "1_unfiltered_leaked_index": eval_knn_regime(sims_raw, y, years, args.k, exclude_self=False, strict_temporal=False),
        "2_self_excluded_leaked_index_no_time_filter": eval_knn_regime(sims_raw, y, years, args.k, exclude_self=True, strict_temporal=False),
        "3_self_excluded_leaked_index_strict_earlier": eval_knn_regime(sims_raw, y, years, args.k, exclude_self=True, strict_temporal=True),
        "4_clean_osd_masked_index_strict_earlier": eval_knn_regime(sims_msk, y, years, args.k, exclude_self=True, strict_temporal=True),
    }

    out_path = out_dir / f"{args.dataset}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
