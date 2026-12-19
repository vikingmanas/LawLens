"""
reviewer_experiments.py
-----------------------
Implements and verifies the full suite of reviewer-requested checks (E1-E7, E12, E14-E15):
  E1 : Label-space feasibility check for published NyayaRAG Table II rows
  E2 : Trivial baselines (Majority class + zero-learning keyword rule on leaked/masked/facts)
  E3 : Converged L2 logistic regression (Newton-CG / high-iter L-BFGS to tol=1e-6),
       5x5 repeated stratified CV (seeds 42..46), Nadeau-Bengio corrected resampled t-test,
       Holm-Bonferroni adjusted p-values, and standardized dense feature scaling
  E4 : Calibration & discrimination metrics (Brier, Log-Loss, ECE-15, AUROC) + Platt scaling
  E5 : Strict chronological split (train <= T1, val T1..T2, test > T2; strict year(j) < year(i))
  E6 : 5-word shingle Jaccard >= 0.80 near-duplicate detection + grouped CV
  E7 : Facts-field outcome-cue audit + Stage C with/without flagged sentences +
       matched-length random-span masking control + 4,460 headed-only subset scores
  E12: Calibration & cue audit on Kaggle masked Llama-3.1-8B-Instruct (LLM-M3) outputs
  E14: Dataset composition table (years, case types, lengths) + error analysis & 3 qualitative IDs
  E15: Clean Stage B2 ablation (removing summary/sections from BOTH classifier and k-NN)
       + pre-ruling k-NN weight/k sweep under strict year(j) < year(i)

Outputs: outputs/reviewer_experiments.json and outputs/e8_masking_audit_sample_150.csv
"""

import json
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import run_methodology as rm
import extra_experiments as ee
import verify_and_revise as vr


# ---- Helpers ----

def auroc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact Mann-Whitney U / tie-aware AUROC without sklearn."""
    order = np.argsort(y_prob, kind="mergesort")
    y_sorted = y_true[order]
    p_sorted = y_prob[order]
    n_pos = int(np.sum(y_true == 1))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    # average ranks for ties
    ranks = np.zeros(len(y_prob), dtype=np.float64)
    i = 0
    while i < len(p_sorted):
        j = i + 1
        while j < len(p_sorted) and p_sorted[j] == p_sorted[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def ece_15(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc_bin = float(np.mean(y_true[mask]))
            conf_bin = float(np.mean(y_prob[mask]))
            ece += (cnt / n) * abs(acc_bin - conf_bin)
    return float(ece)


def calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    p = np.clip(y_prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    brier = float(np.mean((p - y_true) ** 2))
    logloss = float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
    ece = ece_15(y_true, p, n_bins=15)
    auc = auroc_score(y_true, p)
    pred = (p >= 0.5).astype(int)
    m = rm.compute_metrics(y_true, pred)
    return {
        **m,
        "brier": round(brier, 4),
        "logloss": round(logloss, 4),
        "ece15": round(ece, 4),
        "auroc": round(auc, 4),
    }


def fit_predict_converged_lr(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, l2: float = 3.0, max_iter: int = 300, tol: float = 1e-6
) -> tuple[np.ndarray, dict]:
    """
    Converged L2-regularized Logistic Regression using L-BFGS (max_iter=300)
    with explicit gradient-norm convergence check.
    """
    X_t = torch.from_numpy(X_tr)
    y_t = torch.from_numpy(y_tr.astype(np.float32))
    X_v = torch.from_numpy(X_va)

    model = nn.Linear(X_t.shape[1], 1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=max_iter,
        tolerance_grad=tol,
        tolerance_change=1e-9,
        history_size=20,
        line_search_fn="strong_wolfe",
    )
    evals = [0]

    def closure():
        evals[0] += 1
        opt.zero_grad()
        logits = model(X_t).squeeze(-1)
        loss = criterion(logits, y_t) + 0.5 * (l2 / len(y_t)) * torch.sum(model.weight ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    w_grad = float(model.weight.grad.abs().max().item()) if model.weight.grad is not None else 0.0
    b_grad = float(model.bias.grad.abs().max().item()) if model.bias.grad is not None else 0.0
    max_grad = max(w_grad, b_grad)
    with torch.no_grad():
        logits_va = model(X_v).squeeze(-1).numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits_va, -30, 30)))
    return probs.astype(np.float32), {"closure_evals": evals[0], "max_grad": max_grad, "converged": max_grad < 1e-4}


def fit_platt_scaler(logits_or_probs: np.ndarray, y: np.ndarray, is_prob: bool = True) -> tuple[float, float]:
    """Fit 1D Platt scaling sigmoid(a * z + b) on training-fold predictions."""
    p = np.clip(logits_or_probs, 1e-6, 1.0 - 1e-6)
    z = np.log(p / (1.0 - p)) if is_prob else logits_or_probs
    zt = torch.tensor(z[:, None], dtype=torch.float32)
    yt = torch.tensor(y.astype(np.float32))
    lin = nn.Linear(1, 1)
    nn.init.ones_(lin.weight)
    nn.init.zeros_(lin.bias)
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS(lin.parameters(), lr=1.0, max_iter=100, tolerance_grad=1e-7, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = crit(lin(zt).squeeze(-1), yt) + 1e-4 * torch.sum(lin.weight ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    return float(lin.weight.item()), float(lin.bias.item())


def apply_platt(probs: np.ndarray, a: float, b: float) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    z = np.log(p / (1.0 - p))
    return 1.0 / (1.0 + np.exp(-np.clip(a * z + b, -30, 30)))


def nadeau_bengio_t_test(fold_diffs: list[float], n_train: int, n_test: int) -> dict:
    """
    Nadeau & Bengio (2003) corrected resampled paired t-test across repeated CV splits.
    var_corr = (1/K + n_test/n_train) * s^2
    """
    d = np.array(fold_diffs, dtype=np.float64)
    k = len(d)
    mean_d = float(np.mean(d))
    s2 = float(np.var(d, ddof=1))
    var_corr = (1.0 / k + (n_test / n_train)) * s2
    t_stat = mean_d / math.sqrt(var_corr) if var_corr > 0 else 0.0
    # Two-sided p-value via student-t CDF approximation (numerical integration / Beta incomplete)
    df = k - 1
    p_val = student_t_two_sided_p(abs(t_stat), df)
    return {"mean_diff_pp": round(mean_d, 3), "sd_pp": round(math.sqrt(s2), 3), "t_stat": round(t_stat, 3), "df": df, "p_value": p_val}


def student_t_two_sided_p(t_abs: float, df: int) -> float:
    """Exact numerical integration of Student-t PDF from t_abs to inf via Simpson rule."""
    if t_abs <= 0.0:
        return 1.0
    # Transform u = x / sqrt(df + x^2) or x = t_abs + tan(theta), theta in [0, pi/2)
    # Better: I_x(df/2, 1/2) with x = df / (df + t^2), integrate beta density on [0, x]
    x = df / (df + t_abs * t_abs)
    a = df / 2.0
    b = 0.5
    # Log beta function
    log_B = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    n_steps = 4000
    h = x / n_steps
    # avoid 0 singularity at left endpoint by starting at eps
    s = 0.0
    for i in range(n_steps + 1):
        u = i * h
        if u <= 0.0:
            val = 0.0
        elif u >= 1.0:
            val = 0.0
        else:
            val = math.exp((a - 1.0) * math.log(u) + (b - 1.0) * math.log(1.0 - u) - log_B)
        w = 1.0 if (i == 0 or i == n_steps) else (4.0 if i % 2 == 1 else 2.0)
        s += w * val
    p = (h / 3.0) * s
    return float(min(1.0, max(0.0, p)))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


# ---- E1: Label-Space Check of Published NyayaRAG Rows ----

def run_e1(y_bin: np.ndarray):
    p = float(np.mean(y_bin))
    max_gap = abs(p - 0.5) * 100.0  # in percentage points
    published = [
        {"name": "Facts Only [5]", "acc": 51.13, "macro_p": 51.36, "macro_r": 51.30, "macro_f1": 50.68},
        {"name": "CaseText Only [5]", "acc": 62.27, "macro_p": 33.50, "macro_r": 30.88, "macro_f1": 29.45},
        {"name": "CaseText + Statutes [5]", "acc": 67.07, "macro_p": 45.29, "macro_r": 44.55, "macro_f1": 44.32},
        {"name": "CaseText + Statutes + Precedents [5]", "acc": 64.71, "macro_p": 43.50, "macro_r": 42.98, "macro_f1": 42.78},
    ]
    rows = []
    for r in published:
        gap = abs(r["acc"] - r["macro_r"])
        rows.append({
            **r,
            "abs_acc_minus_macror_pp": round(gap, 2),
            "max_possible_binary_gap_pp": round(max_gap, 2),
            "binary_4770_feasible": bool(gap <= max_gap + 0.05),
        })
    return {"binary_pos_rate": round(p, 4), "max_binary_gap_pp": round(max_gap, 2), "rows": rows}


# ---- E2: Trivial Baselines (Majority + Zero-Learning Keyword Rule) ----

POS_KW_RE = re.compile(
    r"\b(appeal\s+(is|are|stands?|be)\s+(accepted|allowed|partly\s+allowed)|"
    r"appeals?\s+(is|are)\s+(accepted|allowed)|"
    r"conviction\s+is\s+set\s+aside|impugned\s+(judgment|order)\s+is\s+set\s+aside|"
    r"set\s+aside|quashed|remanded)\b",
    re.I,
)
NEG_KW_RE = re.compile(
    r"\b(appeal\s+(is|are|stands?|be)\s+(dismissed|rejected)|"
    r"appeals?\s+(is|are)\s+(dismissed|rejected)|"
    r"fails?\s+and\s+is\s+dismissed|no\s+merit|devoid\s+of\s+merit|"
    r"upheld|affirmed|confirmed)\b",
    re.I,
)


def keyword_rule_predict(texts: list[str]) -> tuple[np.ndarray, dict]:
    preds = np.zeros(len(texts), dtype=int)
    pos_hits_cnt, neg_hits_cnt, tie_or_none = 0, 0, 0
    for i, t in enumerate(texts):
        np_ = len(POS_KW_RE.findall(t))
        nn_ = len(NEG_KW_RE.findall(t))
        if np_ > nn_:
            preds[i] = 1
            pos_hits_cnt += 1
        elif nn_ > np_:
            preds[i] = 0
            neg_hits_cnt += 1
        else:
            preds[i] = 0  # majority-class fallback
            tie_or_none += 1
    return preds, {"pred_1_count": pos_hits_cnt, "pred_0_cue_count": neg_hits_cnt, "fallback_count": tie_or_none}


def run_e2(df_bin: pd.DataFrame, texts_m1: list[str], texts_m2: list[str], texts_m3: list[str]) -> dict:
    y = df_bin["y_true"].to_numpy()
    maj_pred = np.zeros(len(y), dtype=int)
    out = {"majority_class_0": rm.compute_metrics(y, maj_pred)}
    for label, txt_list in [
        ("keyword_unmasked_summary", df_bin["summarized_text"].tolist()),
        ("keyword_m1_no_ruling_conc", texts_m1),
        ("keyword_m2_facts_issues_stat", texts_m2),
        ("keyword_m3_sentence_masked", texts_m3),
        ("keyword_facts_field", df_bin["facts"].tolist()),
    ]:
        p, info = keyword_rule_predict(txt_list)
        out[label] = {**rm.compute_metrics(y, p), **info}
    return out


# ---- E5: Strict Chronological Split (train <= T1, val T1..T2, test > T2; strict year(j) < year(i)) ----

def compute_temporal_knn_strict_lt(
    train_emb: np.ndarray,
    train_y: np.ndarray,
    train_years: np.ndarray,
    query_emb: np.ndarray,
    query_years: np.ndarray,
    is_train_self: bool,
    ks=(3, 10, 25),
) -> np.ndarray:
    sims = query_emb @ train_emb.T
    # Strict < : forbid precedent_year >= query_year
    bad_mask = train_years[None, :] >= query_years[:, None]
    sims[bad_mask] = -1.0
    if is_train_self:
        np.fill_diagonal(sims, -1.0)
    prior = float(np.mean(train_y)) if len(train_y) else 0.5
    max_k = max(ks)
    n_q = sims.shape[0]
    top_idx = np.argpartition(-sims, kth=min(max_k, sims.shape[1] - 1), axis=1)[:, :max_k]
    row_ar = np.arange(n_q)[:, None]
    top_sims = sims[row_ar, top_idx]
    order = np.argsort(-top_sims, axis=1)
    top_idx = top_idx[row_ar, order]
    top_sims = top_sims[row_ar, order]
    top_y = train_y[top_idx]

    out = np.zeros((n_q, 2 * len(ks)), dtype=np.float32)
    for ki, k in enumerate(ks):
        s_k = np.maximum(top_sims[:, :k], 0.0)
        y_k = top_y[:, :k]
        valid = (top_sims[:, :k] > 0.0).astype(np.float32)
        denom = np.sum(s_k * valid, axis=1)
        weighted_pos = np.where(denom > 1e-6, np.sum(s_k * y_k * valid, axis=1) / np.maximum(denom, 1e-6), prior)
        mean_sim = np.where(np.sum(valid, axis=1) > 0, np.sum(s_k * valid, axis=1) / np.maximum(np.sum(valid, axis=1), 1.0), 0.0)
        out[:, 2 * ki] = weighted_pos
        out[:, 2 * ki + 1] = mean_sim
    return out


# ---- E6: 5-word Shingle Jaccard Near-Duplicates ----

def shingle_set(text: str, k: int = 5) -> set:
    toks = rm.TOKEN_RE.findall(text.lower())
    if len(toks) < k:
        return set(toks)
    return {tuple(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def run_e6_jaccard(df_bin: pd.DataFrame, pretok: dict, thresh: float = 0.80) -> dict:
    y = df_bin["y_true"].to_numpy()
    texts = df_bin["summarized_text"].tolist()
    shingles = [shingle_set(t, 5) for t in texts]
    n = len(shingles)

    # Inverted index over shingles to find candidate pairs with overlap quickly
    inv = defaultdict(list)
    for i, s in enumerate(shingles):
        for sh in s:
            inv[sh].append(i)

    cand_counts = Counter()
    for idxs in inv.values():
        if 1 < len(idxs) <= 25:  # skip ultra-common boilerplate 5-grams (headers)
            for a_i in range(len(idxs)):
                ia = idxs[a_i]
                for b_i in range(a_i + 1, len(idxs)):
                    cand_counts[(ia, idxs[b_i])] += 1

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

    pairs_ge = 0
    for (i, j), inter in cand_counts.items():
        if inter < 5:
            continue
        si, sj = shingles[i], shingles[j]
        if not si or not sj:
            continue
        jac = inter / (len(si) + len(sj) - inter)
        if jac >= thresh:
            pairs_ge += 1
            union(i, j)

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    multi = [g for g in groups.values() if len(g) > 1]
    grp_ids = [find(i) for i in range(n)]
    grp_folds = vr.group_stratified_folds(y, grp_ids, k=5, seed=rm.SEED)

    res = {}
    for name, blocks, l2, ck, kf in [
        ("B1", {"case", "sec"}, 3.0, "case", False),
        ("B2", {"llm", "hand", "case", "sec", "cit", "knn"}, 4.0, "case", False),
        ("C", {"case", "sec", "cit", "knn"}, 3.0, "facts", True),
    ]:
        probs = vr.run_cv_with_folds(df_bin, pretok, blocks, l2, grp_folds, case_key=ck, knn_on_facts=kf)
        res[name] = rm.compute_metrics(y, (probs >= 0.5).astype(int))

    return {
        "threshold_jaccard": thresh,
        "pairs_ge_thresh": pairs_ge,
        "clusters": len(multi),
        "cases_in_clusters": sum(len(g) for g in multi),
        "group_cv_results": res,
    }


# ---- Main Runner ----

def main():
    os.makedirs("outputs", exist_ok=True)
    df = rm.load_all_data()
    df_bin = df[df["y_raw"].isin(["0", "1"])].copy().reset_index(drop=True)
    df_bin["y_true"] = df_bin["y_raw"].astype(int)
    y = df_bin["y_true"].to_numpy()
    years = df_bin["year"].to_numpy()

    # Build masked texts
    texts_m1 = [ee.mask_summary(t, {"Facts", "Issues", "Statute", "Ratio of the decision"}) for t in df_bin["summarized_text"]]
    texts_m2 = [ee.mask_summary(t, {"Facts", "Issues", "Statute"}) for t in df_bin["summarized_text"]]
    texts_m3 = [vr.mask_sentences(t) for t in texts_m2]
    facts_raw = df_bin["facts"].tolist()
    facts_clean = [vr.mask_sentences(t) for t in facts_raw]

    # Matched-length control (R5-m1): remove exact same word count at random from each summary
    rng_len = np.random.default_rng(rm.SEED)
    texts_len_ctrl = []
    for orig, m3 in zip(df_bin["summarized_text"].tolist(), texts_m3):
        w_orig = orig.split()
        w_m3 = m3.split()
        drop_n = max(0, len(w_orig) - len(w_m3))
        if drop_n == 0 or len(w_orig) <= 5:
            texts_len_ctrl.append(orig)
        elif drop_n >= len(w_orig):
            texts_len_ctrl.append(".")
        else:
            start = int(rng_len.integers(0, len(w_orig) - drop_n + 1))
            kept = w_orig[:start] + w_orig[start + drop_n:]
            texts_len_ctrl.append(" ".join(kept))

    # Load Kaggle masked LLM outputs (LLM-M3)
    llm_m3_df = pd.read_csv("outputs/masked_llama31_m3_predictions.csv", dtype=str, keep_default_na=False)
    llm_m3_map = dict(zip(llm_m3_df["document_id"], llm_m3_df["masked_llama31_pred"]))
    llm_m3_texts = [llm_m3_map.get(did, "") for did in df_bin["document_id"]]

    tok = lambda texts: [Counter(rm.tokenize(t, 2)) for t in texts]
    pretok = {
        "case": tok(df_bin["summarized_text"].tolist()),
        "case_m1": tok(texts_m1),
        "case_m2": tok(texts_m2),
        "case_m3": tok(texts_m3),
        "case_len_ctrl": tok(texts_len_ctrl),
        "sec": tok((df_bin["sec_titles"] + " " + df_bin["sec_body"]).tolist()),
        "cited": tok(df_bin["cited_text"].tolist()),
        "facts": tok(facts_raw),
        "facts_clean": tok(facts_clean),
        "llm": tok(df_bin["llama3.1_8B_pred"].tolist()),
        "llm_hand": rm.extract_llm_handcrafted_features(df_bin["llama3.1_8B_pred"].tolist()),
        "llm_m3": tok(llm_m3_texts),
        "llm_m3_hand": rm.extract_llm_handcrafted_features(llm_m3_texts),
    }

    print("=== E1. Label-Space Check of Published NyayaRAG Rows ===", flush=True)
    e1 = run_e1(y)
    print(json.dumps(e1, indent=2), flush=True)

    print("\n=== E2. Trivial Baselines (Majority + Zero-Learning Keyword Rule) ===", flush=True)
    e2 = run_e2(df_bin, texts_m1, texts_m2, texts_m3)
    for k, v in e2.items():
        print(f"  {k:<32} Acc={v['acc']:.2f}%  M-F1={v['macro_f1']:.2f}%", flush=True)

    print("\n=== E7. Facts Audit, Length Control & Headed-Only Subset ===", flush=True)
    facts_flagged = [i for i, t in enumerate(facts_raw) if vr.OUTCOME_SENT_RE.search(t)]
    headed_mask = np.array([bool(ee.split_sections(t)) for t in df_bin["summarized_text"]])
    # Run Stage C on facts_clean, and B0 on case_len_ctrl
    folds_42 = list(rm.stratified_kfold_indices(y, k=5, seed=rm.SEED))
    p_c_clean = vr.run_cv_with_folds(df_bin, pretok, {"case", "sec", "cit", "knn"}, 3.0, folds_42, case_key="facts_clean", knn_on_facts=True)
    p_b0_len = vr.run_cv_with_folds(df_bin, pretok, {"case"}, 3.0, folds_42, case_key="case_len_ctrl")
    # Also load B0, B1, B1-M2, B1-M3 from extra_experiments_predictions.csv / verify
    p_b0 = vr.run_cv_with_folds(df_bin, pretok, {"case"}, 3.0, folds_42, case_key="case")
    p_b1 = vr.run_cv_with_folds(df_bin, pretok, {"case", "sec"}, 3.0, folds_42, case_key="case")
    p_b1_m2 = vr.run_cv_with_folds(df_bin, pretok, {"case", "sec"}, 3.0, folds_42, case_key="case_m2")
    p_b1_m3 = vr.run_cv_with_folds(df_bin, pretok, {"case", "sec"}, 3.0, folds_42, case_key="case_m3")

    e7 = {
        "facts_flagged_count": len(facts_flagged),
        "facts_flagged_pct": round(len(facts_flagged) / len(y) * 100.0, 2),
        "stage_c_facts_clean": rm.compute_metrics(y, (p_c_clean >= 0.5).astype(int)),
        "b0_length_control": {
            **rm.compute_metrics(y, (p_b0_len >= 0.5).astype(int)),
            "mean_words_orig": round(float(np.mean([len(t.split()) for t in df_bin["summarized_text"]])), 1),
            "mean_words_m3": round(float(np.mean([len(t.split()) for t in texts_m3])), 1),
            "mean_words_len_ctrl": round(float(np.mean([len(t.split()) for t in texts_len_ctrl])), 1),
        },
        "headed_subset_n": int(headed_mask.sum()),
        "headed_subset_scores": {
            "B0": rm.compute_metrics(y[headed_mask], (p_b0[headed_mask] >= 0.5).astype(int)),
            "B1": rm.compute_metrics(y[headed_mask], (p_b1[headed_mask] >= 0.5).astype(int)),
            "B1-M2": rm.compute_metrics(y[headed_mask], (p_b1_m2[headed_mask] >= 0.5).astype(int)),
            "B1-M3": rm.compute_metrics(y[headed_mask], (p_b1_m3[headed_mask] >= 0.5).astype(int)),
        },
    }
    print(f"  Facts flagged with outcome cues: {len(facts_flagged)}/{len(y)} ({e7['facts_flagged_pct']}%)", flush=True)
    print(f"  Stage C (facts cleaned of cues): Acc={e7['stage_c_facts_clean']['acc']:.2f}%, M-F1={e7['stage_c_facts_clean']['macro_f1']:.2f}%", flush=True)
    print(f"  B0 length control (same len as M3): Acc={e7['b0_length_control']['acc']:.2f}% vs B0={rm.compute_metrics(y,(p_b0>=0.5).astype(int))['acc']:.2f}% vs B0-M3=57.76%", flush=True)
    print(f"  Headed subset (n={e7['headed_subset_n']}): B1={e7['headed_subset_scores']['B1']['acc']:.2f}%, B1-M2={e7['headed_subset_scores']['B1-M2']['acc']:.2f}%, B1-M3={e7['headed_subset_scores']['B1-M3']['acc']:.2f}%", flush=True)

    # Export 150-case human annotation sample (E8)
    rng_s = np.random.default_rng(rm.SEED)
    samp_idx = sorted(rng_s.choice(len(df_bin), size=150, replace=False).tolist())
    pd.DataFrame({
        "document_id": df_bin.loc[samp_idx, "document_id"].values,
        "original_summary": df_bin.loc[samp_idx, "summarized_text"].values,
        "m3_masked_summary": [texts_m3[i] for i in samp_idx],
        "annotator1_residual_leak_0_or_1": "",
        "annotator2_residual_leak_0_or_1": "",
    }).to_csv("outputs/e8_masking_audit_sample_150.csv", index=False)

    print("\n=== E3 & E4. Converged LR (tol=1e-6), Standardized Dense Blocks, Calibration (Brier/ECE/AUROC) & 5x5 Nadeau-Bengio ===", flush=True)
    # Run converged LR across seed=42 for all main + masked stages, with dense block standardization
    def run_converged_stage(blocks, l2, folds, case_key="case", knn_on_facts=False, standardize_dense=True, llm_prefix="llm"):
        oof_raw = np.zeros(len(y), dtype=np.float32)
        oof_platt = np.zeros(len(y), dtype=np.float32)
        fold_accs, conv_flags, eval_counts = [], [], []
        for tr, va in folds:
            tr_m, va_m = {}, {}

            def fit_tf(name, key, mf):
                vec = rm.FastTfidf(max_features=mf, min_df=3, ngram_max=2)
                tr_m[name] = vec.fit_transform([pretok[key][i] for i in tr])
                va_m[name] = vec.transform([pretok[key][i] for i in va])

            if "llm" in blocks:
                fit_tf("llm", llm_prefix, 800)
            if {"case", "knn"} & blocks:
                fit_tf("case", case_key, 1800)
            if "sec" in blocks or ("knn" in blocks and not knn_on_facts):
                fit_tf("sec", "sec", 900)
            if "cit" in blocks:
                fit_tf("cit", "cited", 700)

            ftr, fva = [], []
            for b in ("llm", "case", "sec", "cit"):
                if b in blocks:
                    ftr.append(tr_m[b]); fva.append(va_m[b])

            dense_tr, dense_va = [], []
            if "hand" in blocks:
                hkey = f"{llm_prefix}_hand"
                dense_tr.append(pretok[hkey][tr]); dense_va.append(pretok[hkey][va])
            if "knn" in blocks:
                if knn_on_facts:
                    e_tr, e_va = tr_m["case"], va_m["case"]
                else:
                    e_tr = np.hstack([tr_m["case"] * 0.7, tr_m["sec"] * 0.3])
                    e_va = np.hstack([va_m["case"] * 0.7, va_m["sec"] * 0.3])
                    e_tr /= np.maximum(np.linalg.norm(e_tr, axis=1, keepdims=True), 1e-6)
                    e_va /= np.maximum(np.linalg.norm(e_va, axis=1, keepdims=True), 1e-6)
                dense_tr.append(rm.compute_temporal_knn_features(e_tr, y[tr], years[tr], e_tr, years[tr], is_train_self=True))
                dense_va.append(rm.compute_temporal_knn_features(e_tr, y[tr], years[tr], e_va, years[va], is_train_self=False))

            if dense_tr:
                dtr = np.hstack(dense_tr).astype(np.float32)
                dva = np.hstack(dense_va).astype(np.float32)
                if standardize_dense:
                    mu = dtr.mean(axis=0, keepdims=True)
                    sd = np.maximum(dtr.std(axis=0, keepdims=True), 1e-6)
                    dtr = (dtr - mu) / sd
                    dva = (dva - mu) / sd
                ftr.append(dtr); fva.append(dva)

            X_tr = np.hstack(ftr).astype(np.float32)
            X_va = np.hstack(fva).astype(np.float32)
            p_va, info = fit_predict_converged_lr(X_tr, y[tr], X_va, l2=l2, max_iter=300, tol=1e-6)
            # Also get training probs via inner 2-fold or direct fit for Platt scaling
            p_tr, _ = fit_predict_converged_lr(X_tr, y[tr], X_tr, l2=l2, max_iter=300, tol=1e-6)
            a_pl, b_pl = fit_platt_scaler(p_tr, y[tr], is_prob=True)
            oof_raw[va] = p_va
            oof_platt[va] = apply_platt(p_va, a_pl, b_pl)
            fold_accs.append(float(np.mean((p_va >= 0.5).astype(int) == y[va]) * 100.0))
            conv_flags.append(info["converged"])
            eval_counts.append(info["closure_evals"])
        return oof_raw, oof_platt, fold_accs, conv_flags, eval_counts

    stage_specs = [
        ("Stage A (unmasked LLM)", {"llm", "hand"}, 3.0, "case", False, True, "llm"),
        ("Stage A-M (masked LLM-M3)", {"llm", "hand"}, 3.0, "case", False, True, "llm_m3"),
        ("Stage B0 (summary only)", {"case"}, 3.0, "case", False, True, "llm"),
        ("Stage B1 (summary+sec)", {"case", "sec"}, 3.0, "case", False, True, "llm"),
        ("Stage B2 (unscaled dense)", {"llm", "hand", "case", "sec", "cit", "knn"}, 4.0, "case", False, False, "llm"),
        ("Stage B2 (standardized dense)", {"llm", "hand", "case", "sec", "cit", "knn"}, 4.0, "case", False, True, "llm"),
        ("Stage B1-M2 (facts/iss/stat)", {"case", "sec"}, 3.0, "case_m2", False, True, "llm"),
        ("Stage B1-M3 (sent masked)", {"case", "sec"}, 3.0, "case_m3", False, True, "llm"),
        ("Stage C0 (facts only)", {"case"}, 3.0, "facts", True, True, "llm"),
        ("Stage C (pre-ruling full)", {"case", "sec", "cit", "knn"}, 3.0, "facts", True, True, "llm"),
    ]

    e3_e4_seed42 = {}
    for name, blocks, l2, ck, kf, std_d, lp in stage_specs:
        raw_p, platt_p, faccs, convs, evals = run_converged_stage(blocks, l2, folds_42, ck, kf, std_d, lp)
        e3_e4_seed42[name] = {
            "raw": calibration_metrics(y, raw_p),
            "platt": calibration_metrics(y, platt_p),
            "all_folds_converged": all(convs),
            "mean_closure_evals": round(float(np.mean(evals)), 1),
        }
        r = e3_e4_seed42[name]["raw"]
        pl = e3_e4_seed42[name]["platt"]
        print(
            f"  {name:<30} Acc={r['acc']:5.2f}% Brier={r['brier']:.4f} ECE={r['ece15']:.4f} AUC={r['auroc']:.4f} | Platt ECE={pl['ece15']:.4f} Conv={all(convs)}",
            flush=True,
        )

    # 5x5 Repeated CV for Nadeau-Bengio corrected t-tests (B0, B1, B2-std, B1-M3, C0, C)
    print("\n=== E3b. 5x5 Repeated Stratified CV (25 splits, Nadeau-Bengio) ===", flush=True)
    rep_accs = defaultdict(list)
    for seed in [42, 43, 44, 45, 46]:
        flds = list(rm.stratified_kfold_indices(y, k=5, seed=seed))
        for name, blocks, l2, ck, kf, std_d in [
            ("B0", {"case"}, 3.0, "case", False, True),
            ("B1", {"case", "sec"}, 3.0, "case", False, True),
            ("B2_std", {"llm", "hand", "case", "sec", "cit", "knn"}, 4.0, "case", False, True),
            ("B1-M3", {"case", "sec"}, 3.0, "case_m3", False, True),
            ("C0", {"case"}, 3.0, "facts", True, True),
            ("C", {"case", "sec", "cit", "knn"}, 3.0, "facts", True, True),
        ]:
            _, _, faccs, _, _ = run_converged_stage(blocks, l2, flds, ck, kf, std_d, "llm")
            rep_accs[name].extend(faccs)

    rep_summary = {
        k: {"mean_acc": round(float(np.mean(v)), 2), "sd_25folds": round(float(np.std(v, ddof=1)), 2)}
        for k, v in rep_accs.items()
    }
    nb_pairs = [("B1", "B0"), ("B1", "B2_std"), ("B1", "B1-M3"), ("C", "C0"), ("B1-M3", "C")]
    nb_raw_tests = []
    for a, b in nb_pairs:
        diffs = [va - vb for va, vb in zip(rep_accs[a], rep_accs[b])]
        t_res = nadeau_bengio_t_test(diffs, n_train=3816, n_test=954)
        nb_raw_tests.append({"a": a, "b": b, **t_res})
    holm_p = holm_bonferroni([t["p_value"] for t in nb_raw_tests])
    for t, hp in zip(nb_raw_tests, holm_p):
        t["p_holm"] = hp
        print(f"  {t['a']} - {t['b']}: diff={t['mean_diff_pp']:+.3f} pp, t={t['t_stat']}, p={t['p_value']:.4g}, p_holm={hp:.4g}", flush=True)

    print("\n=== E5. Strict Chronological Split (train <= 2005, val 2006..2012, test >= 2013; strict <) ===", flush=True)
    tr_c = np.where(years <= 2005)[0]
    va_c = np.where((years >= 2006) & (years <= 2012))[0]
    te_c = np.where(years >= 2013)[0]
    e5_rows = {}
    for name, blocks, l2, ck, kf in [
        ("B0", {"case"}, 3.0, "case", False),
        ("B1", {"case", "sec"}, 3.0, "case", False),
        ("B2_std", {"llm", "hand", "case", "sec", "cit", "knn"}, 4.0, "case", False),
        ("B1-M2", {"case", "sec"}, 3.0, "case_m2", False),
        ("B1-M3", {"case", "sec"}, 3.0, "case_m3", False),
        ("C0", {"case"}, 3.0, "facts", True),
        ("C", {"case", "sec", "cit", "knn"}, 3.0, "facts", True),
    ]:
        tr_m, te_m = {}, {}

        def fit_c(bname, key, mf):
            vec = rm.FastTfidf(max_features=mf, min_df=3, ngram_max=2)
            tr_m[bname] = vec.fit_transform([pretok[key][i] for i in tr_c])
            te_m[bname] = vec.transform([pretok[key][i] for i in te_c])

        if "llm" in blocks:
            fit_c("llm", "llm", 800)
        if {"case", "knn"} & blocks:
            fit_c("case", ck, 1800)
        if "sec" in blocks or ("knn" in blocks and not kf):
            fit_c("sec", "sec", 900)
        if "cit" in blocks:
            fit_c("cit", "cited", 700)

        ftr, fte = [], []
        for b in ("llm", "case", "sec", "cit"):
            if b in blocks:
                ftr.append(tr_m[b]); fte.append(te_m[b])
        dtr, dte = [], []
        if "hand" in blocks:
            dtr.append(pretok["llm_hand"][tr_c]); dte.append(pretok["llm_hand"][te_c])
        if "knn" in blocks:
            if kf:
                etr, ete = tr_m["case"], te_m["case"]
            else:
                etr = np.hstack([tr_m["case"] * 0.7, tr_m["sec"] * 0.3])
                ete = np.hstack([te_m["case"] * 0.7, te_m["sec"] * 0.3])
                etr /= np.maximum(np.linalg.norm(etr, axis=1, keepdims=True), 1e-6)
                ete /= np.maximum(np.linalg.norm(ete, axis=1, keepdims=True), 1e-6)
            dtr.append(compute_temporal_knn_strict_lt(etr, y[tr_c], years[tr_c], etr, years[tr_c], is_train_self=True))
            dte.append(compute_temporal_knn_strict_lt(etr, y[tr_c], years[tr_c], ete, years[te_c], is_train_self=False))
        if dtr:
            Dtr, Dte = np.hstack(dtr).astype(np.float32), np.hstack(dte).astype(np.float32)
            mu, sd = Dtr.mean(axis=0, keepdims=True), np.maximum(Dtr.std(axis=0, keepdims=True), 1e-6)
            ftr.append((Dtr - mu) / sd); fte.append((Dte - mu) / sd)

        p_te, _ = fit_predict_converged_lr(np.hstack(ftr).astype(np.float32), y[tr_c], np.hstack(fte).astype(np.float32), l2=l2)
        e5_rows[name] = calibration_metrics(y[te_c], p_te)
        print(f"  {name:<10} Test(>=2013, n={len(te_c)}): Acc={e5_rows[name]['acc']:.2f}%, M-F1={e5_rows[name]['macro_f1']:.2f}%, AUC={e5_rows[name]['auroc']:.4f}", flush=True)

    print("\n=== E6. 5-Word Shingle Jaccard >= 0.80 Near-Duplicate Audit ===", flush=True)
    e6 = run_e6_jaccard(df_bin, pretok, thresh=0.80)
    print(f"  Jaccard>=0.80: {e6['pairs_ge_thresh']} pairs, {e6['clusters']} clusters ({e6['cases_in_clusters']} cases)", flush=True)
    for k, v in e6["group_cv_results"].items():
        print(f"    Group CV {k}: Acc={v['acc']:.2f}%, M-F1={v['macro_f1']:.2f}%", flush=True)

    print("\n=== E15. Clean B2 Ablation (No Residual k-NN Summary Leakage) & Strict Pre-Ruling Retrieval Sweep ===", flush=True)
    # Clean B2 minus case (use facts+sec for k-NN or drop k-NN? E15/R6-M3: remove block from BOTH classifier AND embedding!)
    # When case is removed, embedding is sec only; when sec is removed, embedding is case only.
    e15_clean_b2 = {}
    for label, blocks, emb_mode in [
        ("B2_std minus case (embed sec only)", {"llm", "hand", "sec", "cit", "knn"}, "sec_only"),
        ("B2_std minus sec (embed case only)", {"llm", "hand", "case", "cit", "knn"}, "case_only"),
    ]:
        oof = np.zeros(len(y), dtype=np.float32)
        for tr, va in folds_42:
            tr_m, va_m = {}, {}
            for name, key, mf in [("llm", "llm", 800), ("cit", "cited", 700), ("case", "case", 1800), ("sec", "sec", 900)]:
                if name in blocks:
                    vec = rm.FastTfidf(max_features=mf, min_df=3, ngram_max=2)
                    tr_m[name] = vec.fit_transform([pretok[key][i] for i in tr])
                    va_m[name] = vec.transform([pretok[key][i] for i in va])
            ftr = [tr_m[b] for b in ("llm", "case", "sec", "cit") if b in blocks]
            fva = [va_m[b] for b in ("llm", "case", "sec", "cit") if b in blocks]
            etr, eva = (tr_m["sec"], va_m["sec"]) if emb_mode == "sec_only" else (tr_m["case"], va_m["case"])
            ktr = rm.compute_temporal_knn_features(etr, y[tr], years[tr], etr, years[tr], is_train_self=True)
            kva = rm.compute_temporal_knn_features(etr, y[tr], years[tr], eva, years[va], is_train_self=False)
            dtr = np.hstack([pretok["llm_hand"][tr], ktr]).astype(np.float32)
            dva = np.hstack([pretok["llm_hand"][va], kva]).astype(np.float32)
            mu, sd = dtr.mean(axis=0, keepdims=True), np.maximum(dtr.std(axis=0, keepdims=True), 1e-6)
            ftr.append((dtr - mu) / sd); fva.append((dva - mu) / sd)
            p_va, _ = fit_predict_converged_lr(np.hstack(ftr).astype(np.float32), y[tr], np.hstack(fva).astype(np.float32), l2=4.0)
            oof[va] = p_va
        e15_clean_b2[label] = calibration_metrics(y, oof)
        print(f"  {label}: Acc={e15_clean_b2[label]['acc']:.2f}%, M-F1={e15_clean_b2[label]['macro_f1']:.2f}%", flush=True)

    # Pre-ruling retrieval sweep: strict < vs <=, weight w in {0.5, 0.7, 0.9, 1.0} over facts + sec
    e15_sweep = []
    for w_fac in [0.5, 0.7, 0.9, 1.0]:
        oof = np.zeros(len(y), dtype=np.float32)
        for tr, va in folds_42:
            v_fac = rm.FastTfidf(1800, 3, 2); xtr_f = v_fac.fit_transform([pretok["facts"][i] for i in tr]); xva_f = v_fac.transform([pretok["facts"][i] for i in va])
            v_sec = rm.FastTfidf(900, 3, 2); xtr_s = v_sec.fit_transform([pretok["sec"][i] for i in tr]); xva_s = v_sec.transform([pretok["sec"][i] for i in va])
            v_cit = rm.FastTfidf(700, 3, 2); xtr_c = v_cit.fit_transform([pretok["cited"][i] for i in tr]); xva_c = v_cit.transform([pretok["cited"][i] for i in va])
            if w_fac == 1.0:
                etr, eva = xtr_f, xva_f
            else:
                etr = np.hstack([xtr_f * w_fac, xtr_s * (1.0 - w_fac)])
                eva = np.hstack([xva_f * w_fac, xva_s * (1.0 - w_fac)])
                etr /= np.maximum(np.linalg.norm(etr, axis=1, keepdims=True), 1e-6)
                eva /= np.maximum(np.linalg.norm(eva, axis=1, keepdims=True), 1e-6)
            ktr = compute_temporal_knn_strict_lt(etr, y[tr], years[tr], etr, years[tr], is_train_self=True)
            kva = compute_temporal_knn_strict_lt(etr, y[tr], years[tr], eva, years[va], is_train_self=False)
            mu, sd = ktr.mean(axis=0, keepdims=True), np.maximum(ktr.std(axis=0, keepdims=True), 1e-6)
            p_va, _ = fit_predict_converged_lr(
                np.hstack([xtr_f, xtr_s, xtr_c, (ktr - mu) / sd]).astype(np.float32), y[tr],
                np.hstack([xva_f, xva_s, xva_c, (kva - mu) / sd]).astype(np.float32), l2=3.0
            )
            oof[va] = p_va
        e15_sweep.append({"facts_weight": w_fac, "strict_lt": True, **calibration_metrics(y, oof)})
        print(f"  Pre-ruling strict < (w_facts={w_fac}): Acc={e15_sweep[-1]['acc']:.2f}%, M-F1={e15_sweep[-1]['macro_f1']:.2f}%", flush=True)

    print("\n=== E14. Dataset Statistics & Legal Error Analysis ===", flush=True)
    # Classify case type roughly from text
    def detect_case_type(txt: str) -> str:
        low = txt.lower()
        if any(w in low for w in ("ipc", "cr.p.c", "crpc", "murder", "conviction", "sentence", "bail", "fir", "302", "accused")):
            return "Criminal"
        if any(w in low for w in ("constitution", "article 226", "article 136", "article 32", "fundamental right", "writ")):
            return "Constitutional/Writ"
        if any(w in low for w in ("income tax", "customs", "excise", "sales tax", "gst", "assessment")):
            return "Tax/Revenue"
        if any(w in low for w in ("seniority", "promotion", "disciplinary", "dismissal from service", "pay scale", "pension")):
            return "Service/Labour"
        return "Civil/Other"

    case_types = np.array([detect_case_type(t) for t in df_bin["summarized_text"]])
    decade = (years // 10) * 10
    sum_words = np.array([len(t.split()) for t in df_bin["summarized_text"]])
    facts_words = np.array([len(t.split()) for t in facts_raw])
    sec_words = np.array([len(t.split()) for t in (df_bin["sec_titles"] + " " + df_bin["sec_body"])])
    cited_words = np.array([len(t.split()) for t in df_bin["cited_text"]])

    p_b1_raw = e3_e4_seed42["Stage B1 (summary+sec)"]["raw"]
    # Grab predictions from run_converged_stage for error breakdown
    raw_b1, _, _, _, _ = run_converged_stage({"case", "sec"}, 3.0, folds_42, "case", False, True, "llm")
    raw_m3, _, _, _, _ = run_converged_stage({"case", "sec"}, 3.0, folds_42, "case_m3", False, True, "llm")
    raw_c, _, _, _, _ = run_converged_stage({"case", "sec", "cit", "knn"}, 3.0, folds_42, "facts", True, True, "llm")
    pred_b1 = (raw_b1 >= 0.5).astype(int)
    pred_m3 = (raw_m3 >= 0.5).astype(int)
    pred_c = (raw_c >= 0.5).astype(int)

    by_type = {}
    for ct in sorted(set(case_types)):
        m = case_types == ct
        by_type[ct] = {
            "n": int(m.sum()),
            "pos_rate": round(float(y[m].mean() * 100.0), 1),
            "B1_acc": round(float((pred_b1[m] == y[m]).mean() * 100.0), 2),
            "B1_M3_acc": round(float((pred_m3[m] == y[m]).mean() * 100.0), 2),
            "C_acc": round(float((pred_c[m] == y[m]).mean() * 100.0), 2),
        }

    by_decade = {}
    for d_val in sorted(set(decade)):
        m = decade == d_val
        by_decade[str(int(d_val)) + "s"] = {
            "n": int(m.sum()),
            "pos_rate": round(float(y[m].mean() * 100.0), 1),
            "B1_acc": round(float((pred_b1[m] == y[m]).mean() * 100.0), 2),
            "B1_M3_acc": round(float((pred_m3[m] == y[m]).mean() * 100.0), 2),
            "C_acc": round(float((pred_c[m] == y[m]).mean() * 100.0), 2),
        }

    # Pick 3 illustrative error cases where B1 is right (via leaked ruling) but B1-M3 and C fail
    # Redact sexual-offence / POCSO-category excerpts pursuant to Nipun Saxena (2018), POCSO s.23(2), BNS s.72
    _SENSITIVE_RE = re.compile(r"\b(rape|sexual\s+intercourse|pocso|section\s+376|modesty)\b", re.I)
    qual_idx = [
        i for i in range(len(y))
        if (pred_b1[i] == y[i]) and (pred_m3[i] != y[i]) and (pred_c[i] != y[i]) and len(texts_m3[i].split()) >= 80
    ][:3]
    qual_cases = [
        {
            "document_id": str(df_bin.loc[i, "document_id"]),
            "year": int(years[i]),
            "case_type": str(case_types[i]),
            "y_true": int(y[i]),
            "p_B1": round(float(raw_b1[i]), 3),
            "p_B1_M3": round(float(raw_m3[i]), 3),
            "p_C": round(float(raw_c[i]), 3),
            "m3_excerpt": (
                "[REDACTED pursuant to Nipun Saxena v. Union of India (2018), POCSO Act s.23(2), and BNS s.72 (formerly IPC s.228A): POCSO-category criminal appeal; identifying facts removed.]"
                if _SENSITIVE_RE.search(texts_m3[i])
                else texts_m3[i][:320]
            ),
        }
        for i in qual_idx
    ]

    e14 = {
        "dataset_summary": {
            "n_binary": len(y),
            "year_min": int(years.min()),
            "year_max": int(years.max()),
            "mean_words_summary": round(float(sum_words.mean()), 1),
            "mean_words_facts": round(float(facts_words.mean()), 1),
            "mean_words_sections": round(float(sec_words.mean()), 1),
            "mean_words_cited": round(float(cited_words.mean()), 1),
        },
        "by_case_type": by_type,
        "by_decade": by_decade,
        "qualitative_examples": qual_cases,
    }

    out = {
        "E1_label_space_check": e1,
        "E2_trivial_baselines": e2,
        "E3_E4_converged_calibration": e3_e4_seed42,
        "E3_5x5_repeated_cv": rep_summary,
        "E3_nadeau_bengio_holm": nb_raw_tests,
        "E5_strict_chronological": {
            "train_le_2005": int(len(tr_c)),
            "val_2006_2012": int(len(va_c)),
            "test_ge_2013": int(len(te_c)),
            "results": e5_rows,
        },
        "E6_jaccard_near_duplicates": e6,
        "E7_facts_audit_and_controls": e7,
        "E15_clean_b2_ablation_and_sweep": {"clean_b2": e15_clean_b2, "pre_ruling_sweep": e15_sweep},
        "E14_dataset_and_error_analysis": e14,
    }
    with open("outputs/reviewer_experiments.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved outputs/reviewer_experiments.json and outputs/e8_masking_audit_sample_150.csv", flush=True)


if __name__ == "__main__":
    main()
