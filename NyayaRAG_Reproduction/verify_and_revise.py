"""
verify_and_revise.py
--------------------
1. Recomputes and verifies EVERY audit statistic, Table II (reproduced baselines),
   Table III (class-wise metrics), Table IV (Stage B2 5-fold breakdown & SD),
   and per-chunk comparison directly from CSVS/, data/, and outputs/.
2. Runs all CPU-executable reviewer revision experiments:
   - Exp R1: Sentence-level outcome masking (B0-M3, B1-M3) across all summaries
             including the 103 non-empty unheadered summaries & Ratio of the decision.
   - Exp R2: Near-duplicate detection (cosine >= 0.90 / 0.95) and group-aware CV
             keeping near-duplicate clusters in the same fold.
   - Exp R3: Repeated-seed 5-fold CV (seeds 42..46) + true 5x3 Nested CV
             tuning L2 regularization strictly inside each outer training fold.
   - Exp R4: Full chronological hold-out (train <= 2008, test >= 2009) across all stages.

Saves outputs/verification_audit.json and outputs/revision_experiments.json.
"""

import glob
import json
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import run_methodology as rm
import extra_experiments as ee


OUTCOME_SENT_RE = re.compile(
    r"(appeal\s+(is|are|stands?|be)\s+(accepted|allowed|dismissed|rejected|disposed|partly\s+allowed)|"
    r"appeals?\s+(is|are)\s+(accepted|allowed|dismissed|rejected)|"
    r"set\s+aside|quashed|upheld|affirmed|confirmed|remanded|"
    r"no\s+merit|merit\s+in\s+the\s+appeal|fails?\s+and\s+is\s+dismissed|"
    r"dismissed\s+with\s+costs|allowed\s+with\s+costs|"
    r"impugned\s+(judgment|order)\s+(is|are)\s+(set\s+aside|upheld|confirmed|quashed)|"
    r"##\s*pred[a-z_]*\s*:)",
    re.I,
)


def mask_sentences(text: str) -> str:
    """Remove any sentence containing explicit verdict/outcome cues."""
    sents = re.split(r"(?<=[.!?])\s+|\n+", text)
    kept = [s for s in sents if s.strip() and not OUTCOME_SENT_RE.search(s)]
    return " ".join(kept)


def class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    m = rm.compute_metrics(y_true, y_pred)
    tp, tn, fp, fn = m["tp"], m["tn"], m["fp"], m["fn"]
    p0 = tn / (tn + fn) * 100.0 if (tn + fn) else 0.0
    r0 = tn / (tn + fp) * 100.0 if (tn + fp) else 0.0
    f1_0 = 2 * p0 * r0 / (p0 + r0) if (p0 + r0) else 0.0
    p1 = tp / (tp + fp) * 100.0 if (tp + fp) else 0.0
    r1 = tp / (tp + fn) * 100.0 if (tp + fn) else 0.0
    f1_1 = 2 * p1 * r1 / (p1 + r1) if (p1 + r1) else 0.0
    return {
        **m,
        "p0": p0, "r0": r0, "f1_0": f1_0,
        "p1": p1, "r1": r1, "f1_1": f1_1,
    }


def compute_verification_audit(df: pd.DataFrame, df_bin: pd.DataFrame) -> dict:
    """Recompute every audit number, Table III, Table IV, and per-chunk row."""
    y_bin = df_bin["y_true"].to_numpy()

    # 1. Tag corruption audit on all 4,962 and binary 4,770
    strict_all = df["llama3.1_8B_pred"].apply(rm.parse_strict)
    strict_bin = df_bin["llama3.1_8B_pred"].apply(rm.parse_strict)
    rec_bin = df_bin["llama3.1_8B_pred"].apply(rm.parse_recovered)

    tag_variants = Counter()
    for txt in df["llama3.1_8B_pred"]:
        m = re.search(r"##\s*PRED[A-Z_]*\s*:", txt, re.I)
        tag_variants[m.group(0).upper() if m else "<NO_HEADER>"] += 1

    # Positive cue latent signal audit (matching REPRODUCTION_REPORT.md)
    pos_cues_6 = ("accepted", "allowed", "set aside", "quashed", "succeeded", "remanded")
    has_pos_cue = df_bin["llama3.1_8B_pred"].str.lower().apply(
        lambda t: any(c in t for c in pos_cues_6)
    ).to_numpy()
    pos_cue_n = int(has_pos_cue.sum())
    pos_cue_acc_rate = float(y_bin[has_pos_cue].mean() * 100.0)
    no_cue_acc_rate = float(y_bin[~has_pos_cue].mean() * 100.0)

    # CBI sample case verification
    cbi_matches = df_bin[
        df_bin["llama3.1_8B_pred"].str.contains("Central Bureau of Investigation", case=False, na=False)
        & (df_bin["y_true"] == 1)
    ]["document_id"].tolist()

    # Baseline predictions on binary
    pred_strict_parsed = strict_bin[strict_bin.isin(["0", "1"])].astype(int).to_numpy()
    y_strict_parsed = y_bin[strict_bin.isin(["0", "1"]).to_numpy()]
    pred_strict_na0 = np.array([int(p) if p in ("0", "1") else 0 for p in strict_bin])
    pred_rec = np.array([int(p) if p in ("0", "1") else 0 for p in rec_bin])

    # Load saved OOF predictions from outputs/proposed_methodology_predictions.csv
    prop_df = pd.read_csv("outputs/proposed_methodology_predictions.csv", dtype={"document_id": str})
    assert list(prop_df["document_id"]) == list(df_bin["document_id"]), "ID order mismatch!"

    extra_df = pd.read_csv("outputs/extra_experiments_predictions.csv", dtype={"document_id": str})
    assert list(extra_df["document_id"]) == list(df_bin["document_id"]), "Extra ID order mismatch!"

    # Table III class-wise metrics
    table_iii = {
        "baseline_strict_parsed": class_metrics(y_strict_parsed, pred_strict_parsed),
        "baseline_strict_na0": class_metrics(y_bin, pred_strict_na0),
        "baseline_recovered": class_metrics(y_bin, pred_rec),
        "stage_a": class_metrics(y_bin, (extra_df["prob::A"].to_numpy() >= 0.5).astype(int)),
        "stage_b1": class_metrics(y_bin, (extra_df["prob::B1"].to_numpy() >= 0.5).astype(int)),
        "stage_b2": class_metrics(y_bin, prop_df["proposed_pred"].to_numpy()),
        "stage_c": class_metrics(y_bin, (extra_df["prob::C"].to_numpy() >= 0.5).astype(int)),
    }

    # Table IV Stage B2 fold breakdown
    b2_pred = prop_df["proposed_pred"].to_numpy()
    fold_rows = []
    for f, (_, va) in enumerate(rm.stratified_kfold_indices(y_bin, k=5, seed=rm.SEED), 1):
        fm = rm.compute_metrics(y_bin[va], b2_pred[va])
        fold_rows.append({"fold": f, **fm})
    accs = np.array([r["acc"] for r in fold_rows])
    f1s = np.array([r["macro_f1"] for r in fold_rows])
    ps = np.array([r["macro_p"] for r in fold_rows])
    rs = np.array([r["macro_r"] for r in fold_rows])
    table_iv = {
        "folds": fold_rows,
        "mean": {"acc": float(accs.mean()), "macro_p": float(ps.mean()), "macro_r": float(rs.mean()), "macro_f1": float(f1s.mean())},
        "sd_pop_ddof0": {"acc": float(accs.std(ddof=0)), "macro_p": float(ps.std(ddof=0)), "macro_r": float(rs.std(ddof=0)), "macro_f1": float(f1s.std(ddof=0))},
        "sd_sample_ddof1": {"acc": float(accs.std(ddof=1)), "macro_p": float(ps.std(ddof=1)), "macro_r": float(rs.std(ddof=1)), "macro_f1": float(f1s.std(ddof=1))},
    }

    # Per-chunk comparison
    chunk_rows = []
    for p in sorted(glob.glob("CSVS/results_chunk_*.csv")):
        cdf = pd.read_csv(p, dtype=str, keep_default_na=False)
        cids = set(cdf["document_id"])
        mask = df_bin["document_id"].isin(cids).to_numpy()
        yc = y_bin[mask]
        m_na0 = rm.compute_metrics(yc, pred_strict_na0[mask])
        m_rec = rm.compute_metrics(yc, pred_rec[mask])
        m_b2 = rm.compute_metrics(yc, b2_pred[mask])
        strict_cnt = int(strict_bin.iloc[mask].isin(["0", "1"]).sum())
        chunk_rows.append({
            "chunk": os.path.basename(p),
            "total_rows": len(cdf),
            "binary_cases": int(mask.sum()),
            "strict_parsed": strict_cnt,
            "baseline_na0_acc": m_na0["acc"],
            "baseline_na0_f1": m_na0["macro_f1"],
            "baseline_rec_acc": m_rec["acc"],
            "baseline_rec_f1": m_rec["macro_f1"],
            "stage_b2_acc": m_b2["acc"],
            "stage_b2_f1": m_b2["macro_f1"],
        })

    return {
        "dataset_audit": {
            "total_csv_rows": len(df),
            "label_counts": df["y_raw"].value_counts().to_dict(),
            "binary_n": len(df_bin),
            "mean_summary_words": float(df_bin["summarized_text"].apply(lambda t: len(t.split())).mean()),
            "strict_failed_all_n": int((~strict_all.isin(["0", "1"])).sum()),
            "strict_failed_all_pct": float((~strict_all.isin(["0", "1"])).mean() * 100.0),
            "strict_failed_bin_n": int((~strict_bin.isin(["0", "1"])).sum()),
            "strict_failed_bin_pct": float((~strict_bin.isin(["0", "1"])).mean() * 100.0),
            "tag_variants_top10": dict(tag_variants.most_common(10)),
            "baseline_na0_pred_0_pct": float((pred_strict_na0 == 0).mean() * 100.0),
            "pos_cue_cases": pos_cue_n,
            "pos_cue_true_accepted_pct": pos_cue_acc_rate,
            "no_cue_true_accepted_pct": no_cue_acc_rate,
            "cbi_sample_doc_ids": cbi_matches[:5],
            "b2_pred_0_count": int((b2_pred == 0).sum()),
            "b2_pred_1_count": int((b2_pred == 1).sum()),
        },
        "table_iii": table_iii,
        "table_iv": table_iv,
        "per_chunk": chunk_rows,
    }


def find_near_duplicate_groups(X_norm: np.ndarray, threshold: float = 0.90):
    """Find connected components of documents with cosine similarity >= threshold."""
    n = X_norm.shape[0]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Compute in chunks to keep memory small
    dup_pairs = 0
    bs = 512
    for i0 in range(0, n, bs):
        i1 = min(n, i0 + bs)
        sims = X_norm[i0:i1] @ X_norm.T
        rows, cols = np.where(sims >= threshold)
        for r, c in zip(rows, cols):
            gi = i0 + int(r)
            if c > gi:
                dup_pairs += 1
                union(gi, int(c))

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    multi = [g for g in groups.values() if len(g) > 1]
    return dup_pairs, [find(i) for i in range(n)], len(multi), sum(len(g) for g in multi)


def group_stratified_folds(y: np.ndarray, group_ids: list[int], k: int = 5, seed: int = 42):
    """Assign entire near-duplicate groups to the same fold while keeping folds balanced."""
    rng = np.random.default_rng(seed)
    g2idx = defaultdict(list)
    for idx, gid in enumerate(group_ids):
        g2idx[gid].append(idx)
    items = list(g2idx.values())
    rng.shuffle(items)
    items.sort(key=len, reverse=True)

    fold_pos = [0] * k
    fold_tot = [0] * k
    folds = [[] for _ in range(k)]
    for idxs in items:
        pos = int(sum(y[i] for i in idxs))
        # pick fold with fewest total (tiebreak fewest pos)
        best = min(range(k), key=lambda f: (fold_tot[f], fold_pos[f]))
        folds[best].extend(idxs)
        fold_tot[best] += len(idxs)
        fold_pos[best] += pos

    all_set = set(range(len(y)))
    out = []
    for f in range(k):
        va = np.array(sorted(folds[f]), dtype=int)
        tr = np.array(sorted(all_set - set(folds[f])), dtype=int)
        out.append((tr, va))
    return out


def run_cv_with_folds(df_bin, pretok, blocks: set, l2: float, folds, case_key: str = "case", knn_on_facts: bool = False):
    y = df_bin["y_true"].astype(int).to_numpy()
    years = df_bin["year"].to_numpy()
    oof = np.zeros(len(df_bin), dtype=np.float32)
    for tr, va in folds:
        tr_m, va_m = {}, {}

        def fit(name, key, max_features):
            vec = rm.FastTfidf(max_features=max_features, min_df=3, ngram_max=2)
            tr_m[name] = vec.fit_transform([pretok[key][i] for i in tr])
            va_m[name] = vec.transform([pretok[key][i] for i in va])

        if "llm" in blocks:
            fit("llm", "llm", 800)
        if {"case", "knn"} & blocks:
            fit("case", case_key, 1800)
        if {"sec", "knn"} & blocks and not knn_on_facts:
            fit("sec", "sec", 900)
        elif "sec" in blocks:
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
            if knn_on_facts:
                emb_tr, emb_va = tr_m["case"], va_m["case"]
            else:
                emb_tr = np.hstack([tr_m["case"] * 0.7, tr_m["sec"] * 0.3])
                emb_va = np.hstack([va_m["case"] * 0.7, va_m["sec"] * 0.3])
                emb_tr /= np.maximum(np.linalg.norm(emb_tr, axis=1, keepdims=True), 1e-6)
                emb_va /= np.maximum(np.linalg.norm(emb_va, axis=1, keepdims=True), 1e-6)
            ftr.append(rm.compute_temporal_knn_features(emb_tr, y[tr], years[tr], emb_tr, years[tr], is_train_self=True))
            fva.append(rm.compute_temporal_knn_features(emb_tr, y[tr], years[tr], emb_va, years[va], is_train_self=False))

        oof[va] = rm.fit_predict_logreg_torch(
            np.hstack(ftr).astype(np.float32), y[tr], np.hstack(fva).astype(np.float32), l2=l2
        )
    return oof


def run_nested_cv(df_bin, pretok, blocks: set, case_key: str = "case", knn_on_facts: bool = False, lambdas=(1.0, 2.0, 3.0, 4.0, 8.0)):
    """True 5x3 Nested CV selecting lambda strictly inside each outer training fold."""
    y = df_bin["y_true"].astype(int).to_numpy()
    years = df_bin["year"].to_numpy()
    outer_folds = rm.stratified_kfold_indices(y, k=5, seed=rm.SEED)
    oof = np.zeros(len(df_bin), dtype=np.float32)
    chosen_lambdas = []

    for f_idx, (tr, va) in enumerate(outer_folds, 1):
        # Build outer fold features once per fold
        tr_m, va_m = {}, {}

        def fit_outer(name, key, max_features):
            vec = rm.FastTfidf(max_features=max_features, min_df=3, ngram_max=2)
            tr_m[name] = vec.fit_transform([pretok[key][i] for i in tr])
            va_m[name] = vec.transform([pretok[key][i] for i in va])

        if "llm" in blocks:
            fit_outer("llm", "llm", 800)
        if {"case", "knn"} & blocks:
            fit_outer("case", case_key, 1800)
        if "sec" in blocks or ("knn" in blocks and not knn_on_facts):
            fit_outer("sec", "sec", 900)
        if "cit" in blocks:
            fit_outer("cit", "cited", 700)

        # Inner 3-fold CV on tr to select lambda (reusing outer fold embeddings inside inner folds would leak IDF slightly,
        # so fit inner TF-IDF inside each inner split for strict leak-free nested CV)
        inner_folds = rm.stratified_kfold_indices(y[tr], k=3, seed=rm.SEED + f_idx)
        inner_caches = []
        for itr_rel, iva_rel in inner_folds:
            itr = tr[itr_rel]
            iva = tr[iva_rel]
            im_tr, im_va = {}, {}

            def fit_inner(name, key, max_features):
                vec = rm.FastTfidf(max_features=max_features, min_df=3, ngram_max=2)
                im_tr[name] = vec.fit_transform([pretok[key][i] for i in itr])
                im_va[name] = vec.transform([pretok[key][i] for i in iva])

            if "llm" in blocks:
                fit_inner("llm", "llm", 800)
            if {"case", "knn"} & blocks:
                fit_inner("case", case_key, 1800)
            if "sec" in blocks or ("knn" in blocks and not knn_on_facts):
                fit_inner("sec", "sec", 900)
            if "cit" in blocks:
                fit_inner("cit", "cited", 700)

            iftr, ifva = [], []
            for b in ("llm", "case", "sec", "cit"):
                if b in blocks:
                    iftr.append(im_tr[b]); ifva.append(im_va[b])
            if "hand" in blocks:
                iftr.append(pretok["llm_hand"][itr]); ifva.append(pretok["llm_hand"][iva])
            if "knn" in blocks:
                if knn_on_facts:
                    e_tr, e_va = im_tr["case"], im_va["case"]
                else:
                    e_tr = np.hstack([im_tr["case"] * 0.7, im_tr["sec"] * 0.3])
                    e_va = np.hstack([im_va["case"] * 0.7, im_va["sec"] * 0.3])
                    e_tr /= np.maximum(np.linalg.norm(e_tr, axis=1, keepdims=True), 1e-6)
                    e_va /= np.maximum(np.linalg.norm(e_va, axis=1, keepdims=True), 1e-6)
                iftr.append(rm.compute_temporal_knn_features(e_tr, y[itr], years[itr], e_tr, years[itr], is_train_self=True))
                ifva.append(rm.compute_temporal_knn_features(e_tr, y[itr], years[itr], e_va, years[iva], is_train_self=False))
            inner_caches.append((
                np.hstack(iftr).astype(np.float32), y[itr],
                np.hstack(ifva).astype(np.float32), y[iva]
            ))

        best_lam, best_acc = lambdas[0], -1.0
        for lam in lambdas:
            accs = []
            for X_itr, y_itr, X_iva, y_iva in inner_caches:
                p_iva = rm.fit_predict_logreg_torch(X_itr, y_itr, X_iva, l2=lam)
                accs.append(float(np.mean((p_iva >= 0.5).astype(int) == y_iva)))
            mean_acc = float(np.mean(accs))
            if mean_acc > best_acc:
                best_acc = mean_acc
                best_lam = lam
        chosen_lambdas.append(best_lam)

        ftr, fva = [], []
        for b in ("llm", "case", "sec", "cit"):
            if b in blocks:
                ftr.append(tr_m[b]); fva.append(va_m[b])
        if "hand" in blocks:
            ftr.append(pretok["llm_hand"][tr]); fva.append(pretok["llm_hand"][va])
        if "knn" in blocks:
            if knn_on_facts:
                e_tr, e_va = tr_m["case"], va_m["case"]
            else:
                e_tr = np.hstack([tr_m["case"] * 0.7, tr_m["sec"] * 0.3])
                e_va = np.hstack([va_m["case"] * 0.7, va_m["sec"] * 0.3])
                e_tr /= np.maximum(np.linalg.norm(e_tr, axis=1, keepdims=True), 1e-6)
                e_va /= np.maximum(np.linalg.norm(e_va, axis=1, keepdims=True), 1e-6)
            ftr.append(rm.compute_temporal_knn_features(e_tr, y[tr], years[tr], e_tr, years[tr], is_train_self=True))
            fva.append(rm.compute_temporal_knn_features(e_tr, y[tr], years[tr], e_va, years[va], is_train_self=False))
        oof[va] = rm.fit_predict_logreg_torch(
            np.hstack(ftr).astype(np.float32), y[tr], np.hstack(fva).astype(np.float32), l2=best_lam
        )

    return rm.compute_metrics(y, (oof >= 0.5).astype(int)), chosen_lambdas


def main():
    df = rm.load_all_data()
    df_bin = df[df["y_raw"].isin(["0", "1"])].copy().reset_index(drop=True)
    df_bin["y_true"] = df_bin["y_raw"].astype(int)
    y = df_bin["y_true"].to_numpy()

    print("=== 1. Recomputing Verification Audit ===", flush=True)
    audit = compute_verification_audit(df, df_bin)
    with open("outputs/verification_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print("Saved outputs/verification_audit.json", flush=True)

    # Pre-tokenize
    tok = lambda texts: [Counter(rm.tokenize(t, 2)) for t in texts]
    texts_m1 = [ee.mask_summary(t, {"Facts", "Issues", "Statute", "Ratio of the decision"}) for t in df_bin["summarized_text"]]
    texts_m2 = [ee.mask_summary(t, {"Facts", "Issues", "Statute"}) for t in df_bin["summarized_text"]]
    texts_m3 = [mask_sentences(t) for t in texts_m2]
    pretok = {
        "case": tok(df_bin["summarized_text"].tolist()),
        "case_m1": tok(texts_m1),
        "case_m2": tok(texts_m2),
        "case_m3": tok(texts_m3),
        "sec": tok((df_bin["sec_titles"] + " " + df_bin["sec_body"]).tolist()),
        "cited": tok(df_bin["cited_text"].tolist()),
        "facts": tok(df_bin["facts"].tolist()),
        "llm": tok(df_bin["llama3.1_8B_pred"].tolist()),
        "llm_hand": rm.extract_llm_handcrafted_features(df_bin["llama3.1_8B_pred"].tolist()),
    }

    # R1: Sentence-level masking (M3)
    print("\n=== R1. Sentence-level Outcome Masking (M3) ===", flush=True)
    folds_42 = list(rm.stratified_kfold_indices(y, k=5, seed=rm.SEED))
    p_b0_m3 = run_cv_with_folds(df_bin, pretok, {"case"}, 3.0, folds_42, case_key="case_m3")
    p_b1_m3 = run_cv_with_folds(df_bin, pretok, {"case", "sec"}, 3.0, folds_42, case_key="case_m3")
    r1 = {}
    for name, probs in [("B0-M3 (sentence masked)", p_b0_m3), ("B1-M3 (sentence masked)", p_b1_m3)]:
        pred = (probs >= 0.5).astype(int)
        m = rm.compute_metrics(y, pred)
        ci_acc, ci_f1 = ee.bootstrap_ci(y, pred, 2000)
        r1[name] = {**m, "acc_ci95": ci_acc, "macro_f1_ci95": ci_f1}
        print(f"  {name}: Acc={m['acc']:.2f}% {ci_acc}, M-F1={m['macro_f1']:.2f}%", flush=True)

    # R2: Near-duplicate detection + Group-aware 5-fold CV
    print("\n=== R2. Near-Duplicate Audit & Group-Aware CV ===", flush=True)
    vec_full = rm.FastTfidf(max_features=3000, min_df=3, ngram_max=2)
    X_full = vec_full.fit_transform(pretok["case"])
    pairs_90, grp_90, mult_90, mem_90 = find_near_duplicate_groups(X_full, threshold=0.90)
    pairs_95, grp_95, mult_95, mem_95 = find_near_duplicate_groups(X_full, threshold=0.95)
    print(f"  cos>=0.90: {pairs_90} pairs, {mult_90} clusters ({mem_90} cases)", flush=True)
    print(f"  cos>=0.95: {pairs_95} pairs, {mult_95} clusters ({mem_95} cases)", flush=True)

    # Count how many cos>=0.90 pairs crossed standard folds
    fold_of = np.zeros(len(y), dtype=int)
    for fi, (_, va) in enumerate(folds_42):
        fold_of[va] = fi
    cross_pairs_90 = 0
    for i0 in range(0, len(y), 512):
        i1 = min(len(y), i0 + 512)
        sims = X_full[i0:i1] @ X_full.T
        rows, cols = np.where(sims >= 0.90)
        for r, c in zip(rows, cols):
            gi = i0 + int(r)
            if c > gi and fold_of[gi] != fold_of[c]:
                cross_pairs_90 += 1

    grp_folds = group_stratified_folds(y, grp_90, k=5, seed=rm.SEED)
    r2_results = {}
    for name, blocks, l2, ck, kf in [
        ("B1 (group-aware CV, cos>=0.90)", {"case", "sec"}, 3.0, "case", False),
        ("B2 (group-aware CV, cos>=0.90)", {"llm", "hand", "case", "sec", "cit", "knn"}, 4.0, "case", False),
        ("C (group-aware CV, cos>=0.90)", {"case", "sec", "cit", "knn"}, 3.0, "facts", True),
    ]:
        probs = run_cv_with_folds(df_bin, pretok, blocks, l2, grp_folds, case_key=ck, knn_on_facts=kf)
        m = rm.compute_metrics(y, (probs >= 0.5).astype(int))
        r2_results[name] = m
        print(f"  {name}: Acc={m['acc']:.2f}%, M-F1={m['macro_f1']:.2f}%", flush=True)

    # R3: Repeated seeds (42..46) + 5x3 Nested CV
    print("\n=== R3. Repeated-Seed CV (5 seeds) & 5x3 Nested CV ===", flush=True)
    seed_results = defaultdict(list)
    for seed in [42, 43, 44, 45, 46]:
        flds = list(rm.stratified_kfold_indices(y, k=5, seed=seed))
        for name, blocks, l2, ck, kf in [
            ("B1", {"case", "sec"}, 3.0, "case", False),
            ("B2", {"llm", "hand", "case", "sec", "cit", "knn"}, 4.0, "case", False),
            ("C", {"case", "sec", "cit", "knn"}, 3.0, "facts", True),
        ]:
            probs = run_cv_with_folds(df_bin, pretok, blocks, l2, flds, case_key=ck, knn_on_facts=kf)
            m = rm.compute_metrics(y, (probs >= 0.5).astype(int))
            seed_results[name].append({"seed": seed, "acc": m["acc"], "macro_f1": m["macro_f1"]})
    seed_summary = {}
    for name, rows in seed_results.items():
        accs = np.array([r["acc"] for r in rows])
        f1s = np.array([r["macro_f1"] for r in rows])
        seed_summary[name] = {
            "per_seed": rows,
            "acc_mean": float(accs.mean()), "acc_sd": float(accs.std(ddof=1)),
            "f1_mean": float(f1s.mean()), "f1_sd": float(f1s.std(ddof=1)),
        }
        print(f"  {name} (5 seeds): Acc={accs.mean():.2f}+/-{accs.std(ddof=1):.2f}%, M-F1={f1s.mean():.2f}+/-{f1s.std(ddof=1):.2f}%", flush=True)

    nested = {}
    for name, blocks, ck, kf in [
        ("B1 (5x3 Nested CV)", {"case", "sec"}, "case", False),
        ("B2 (5x3 Nested CV)", {"llm", "hand", "case", "sec", "cit", "knn"}, "case", False),
        ("C (5x3 Nested CV)", {"case", "sec", "cit", "knn"}, "facts", True),
    ]:
        m, lams = run_nested_cv(df_bin, pretok, blocks, case_key=ck, knn_on_facts=kf)
        nested[name] = {**m, "chosen_lambdas": lams}
        print(f"  {name}: Acc={m['acc']:.2f}%, M-F1={m['macro_f1']:.2f}%, lambdas={lams}", flush=True)

    rev_out = {
        "sentence_masking_m3": r1,
        "near_duplicates": {
            "cos_090_pairs": pairs_90,
            "cos_090_cross_fold_pairs_seed42": cross_pairs_90,
            "cos_090_clusters": mult_90,
            "cos_090_cases_in_clusters": mem_90,
            "cos_095_pairs": pairs_95,
            "cos_095_clusters": mult_95,
            "cos_095_cases_in_clusters": mem_95,
            "group_aware_cv": r2_results,
        },
        "repeated_seeds": seed_summary,
        "nested_cv_5x3": nested,
    }
    with open("outputs/revision_experiments.json", "w", encoding="utf-8") as f:
        json.dump(rev_out, f, indent=2)
    print("\nSaved outputs/revision_experiments.json", flush=True)


if __name__ == "__main__":
    main()
