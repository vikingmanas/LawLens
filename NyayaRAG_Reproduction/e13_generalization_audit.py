"""
e13_generalization_audit.py
---------------------------
Implements Reviewer 7's E13 (R7-M1) generalization & external replication suite on CPU:
  E13-A: 3-Class evaluation on NyayaRAG single-document partition (n = 4,962; classes 0, 1, 2)
         including Majority class, reproduced Llama-3.1-8B 3-class scoring, and 5-fold Stratified CV
         Multinomial L2 Logistic Regression across Unmasked, M1, M2, and M3 summaries.
  E13-B: NyayaRAG Multi-Document partition audit (n = 4,930 summaries from 2.CaseText_only.zip),
         quantifying explicit post-ruling section prevalence (Ruling by Present Court, Conclusion)
         and sentence-level verdict-cue leakage across multi-petition cases.
  E13-C: External Indian LJP dataset replication on PredEx (Nigam et al., Findings ACL 2024;
         L-NLProc/PredEx test.csv), comparing Post-Ruling (Input + Decision rationale without label tag),
         M3 Sentence-Masked Post-Ruling, Matched-Length Random-Truncation Control, Expert Human
         Pre-Ruling (PredEx Input), and M3-Cleaned PredEx Input across zero-learning keyword rules
         and 5-fold Stratified CV converged L2 Logistic Regression.

Saves:
  outputs/e13_generalization_audit.json
  ../Professor_Submission/e13_generalization_audit.json
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import run_methodology as rm
import extra_experiments as ee
import verify_and_revise as vr
import reviewer_experiments as rexp


SEED = 42


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes=(0, 1, 2)) -> dict:
    n = len(y_true)
    acc = float(np.mean(y_true == y_pred) * 100.0)
    precs, recs, f1s = [], [], []
    per_class = {}
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        p = (100.0 * tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        r = (100.0 * tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f1)
        per_class[str(c)] = {
            "support": int(np.sum(y_true == c)),
            "pred_count": int(np.sum(y_pred == c)),
            "precision": round(p, 2),
            "recall": round(r, 2),
            "f1": round(f1, 2),
        }
    return {
        "n": int(n),
        "acc": round(acc, 2),
        "macro_p": round(float(np.mean(precs)), 2),
        "macro_r": round(float(np.mean(recs)), 2),
        "macro_f1": round(float(np.mean(f1s)), 2),
        "per_class": per_class,
    }


def fit_predict_multinomial_lr(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    n_classes: int = 3,
    l2: float = 3.0,
    max_iter: int = 250,
    tol: float = 1e-6,
) -> tuple[np.ndarray, dict]:
    X_t = torch.from_numpy(X_tr)
    y_t = torch.from_numpy(y_tr.astype(np.int64))
    X_v = torch.from_numpy(X_va)

    model = nn.Linear(X_t.shape[1], n_classes)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    criterion = nn.CrossEntropyLoss()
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
        logits = model(X_t)
        loss = criterion(logits, y_t) + 0.5 * (l2 / len(y_t)) * torch.sum(model.weight ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    max_grad = float(model.weight.grad.abs().max().item()) if model.weight.grad is not None else 0.0
    with torch.no_grad():
        logits_va = model(X_v)
        probs = torch.softmax(logits_va, dim=-1).numpy()
    return probs.astype(np.float32), {"closure_evals": evals[0], "max_grad": max_grad, "converged": max_grad < 1e-4}


def run_3class_cv(texts: list[str], y: np.ndarray, max_features: int = 1800, l2: float = 3.0) -> dict:
    pretok = [Counter(rm.tokenize(t, ngram_max=2)) for t in texts]
    folds = list(rm.stratified_kfold_indices(y, k=5, seed=SEED))
    oof_probs = np.zeros((len(y), 3), dtype=np.float32)
    conv_flags = []
    for tr, va in folds:
        vec = rm.FastTfidf(max_features=max_features, min_df=3, ngram_max=2)
        X_tr = vec.fit_transform([pretok[i] for i in tr]).astype(np.float32)
        X_va = vec.transform([pretok[i] for i in va]).astype(np.float32)
        probs, info = fit_predict_multinomial_lr(X_tr, y[tr], X_va, n_classes=3, l2=l2)
        oof_probs[va] = probs
        conv_flags.append(info["converged"])
    preds = np.argmax(oof_probs, axis=1)
    m = multiclass_metrics(y, preds, classes=(0, 1, 2))
    m["all_folds_converged"] = bool(all(conv_flags))
    return m


def run_binary_text_cv(texts: list[str], y: np.ndarray, max_features: int = 2500, l2: float = 3.0) -> dict:
    pretok = [Counter(rm.tokenize(t, ngram_max=2)) for t in texts]
    folds = list(rm.stratified_kfold_indices(y, k=5, seed=SEED))
    oof_probs = np.zeros(len(y), dtype=np.float32)
    conv_flags = []
    for tr, va in folds:
        vec = rm.FastTfidf(max_features=max_features, min_df=3, ngram_max=2)
        X_tr = vec.fit_transform([pretok[i] for i in tr]).astype(np.float32)
        X_va = vec.transform([pretok[i] for i in va]).astype(np.float32)
        probs, info = rexp.fit_predict_converged_lr(X_tr, y[tr], X_va, l2=l2, max_iter=300, tol=1e-6)
        oof_probs[va] = probs
        conv_flags.append(info["converged"])
    m = rexp.calibration_metrics(y, oof_probs)
    return {
        "n": m["n"],
        "acc": round(m["acc"], 2),
        "macro_p": round(m["macro_p"], 2),
        "macro_r": round(m["macro_r"], 2),
        "macro_f1": round(m["macro_f1"], 2),
        "brier": m["brier"],
        "ece15": m["ece15"],
        "auroc": m["auroc"],
        "all_folds_converged": bool(all(conv_flags)),
    }


def random_span_truncate(texts: list[str], target_texts: list[str], seed: int = SEED) -> list[str]:
    """Remove a random contiguous span of words matching the exact word reduction of target_texts."""
    rng = np.random.default_rng(seed)
    out = []
    for orig, masked in zip(texts, target_texts):
        words = orig.split()
        target_len = min(len(words), len(masked.split()))
        drop_n = len(words) - target_len
        if drop_n <= 0 or target_len == 0:
            out.append(" ".join(words[:target_len]))
            continue
        start = int(rng.integers(0, len(words) - drop_n + 1))
        kept = words[:start] + words[start + drop_n :]
        out.append(" ".join(kept))
    return out


# ---- E13-A: 3-Class NyayaRAG Single-Document Evaluation (n = 4,962) ----

def run_e13_a() -> dict:
    print("\n[E13-A] Running 3-class evaluation on all n = 4,962 NyayaRAG single cases...")
    with open("data/single_labels.json", encoding="utf-8") as f:
        labels_map = json.load(f)

    dfs = [
        pd.read_csv(p, dtype=str, keep_default_na=False)
        for p in sorted(glob.glob("CSVS/results_chunk_*.csv"))
    ]
    df_all = pd.concat(dfs, ignore_index=True)
    df_all["y_3class"] = [int(labels_map[d]) for d in df_all["document_id"]]
    y3 = df_all["y_3class"].to_numpy()
    summaries = df_all["summarized_text"].tolist()

    # Majority class (0)
    maj_preds = np.zeros_like(y3)
    maj_metrics = multiclass_metrics(y3, maj_preds)

    # Zero-learning keyword rule (predicts 0 or 1; class 2 recall = 0)
    kw_unmasked, _ = rexp.keyword_rule_predict(summaries)
    m1_texts = [
        ee.mask_summary(t, {"Facts", "Issues", "Statute", "Ratio of the decision"})
        for t in summaries
    ]
    m2_texts = [ee.mask_summary(t, {"Facts", "Issues", "Statute"}) for t in summaries]
    m3_texts = [vr.mask_sentences(t) for t in m2_texts]
    kw_m3, _ = rexp.keyword_rule_predict(m3_texts)

    # Reproduced Llama-3.1-8B baseline on all 4,962 in 3-class space
    strict_raw = [rm.parse_strict(t) for t in df_all["llama3.1_8B_pred"]]
    rec_raw = [rm.parse_recovered(t) for t in df_all["llama3.1_8B_pred"]]
    strict_na0 = np.array([int(p) if p in ("0", "1", "2") else 0 for p in strict_raw])
    rec_preds = np.array([int(p) if p in ("0", "1", "2") else 0 for p in rec_raw])

    # 3-class Multinomial LR (5-fold CV)
    b0_3c = run_3class_cv(summaries, y3)
    m1_3c = run_3class_cv(m1_texts, y3)
    m2_3c = run_3class_cv(m2_texts, y3)
    m3_3c = run_3class_cv(m3_texts, y3)

    return {
        "n_total": int(len(y3)),
        "label_distribution": {str(k): int(v) for k, v in sorted(Counter(y3).items())},
        "majority_class_0": maj_metrics,
        "keyword_unmasked_3class": multiclass_metrics(y3, kw_unmasked),
        "keyword_m3_3class": multiclass_metrics(y3, kw_m3),
        "llama31_reproduced_strict_na0_3class": multiclass_metrics(y3, strict_na0),
        "llama31_reproduced_recovered_3class": multiclass_metrics(y3, rec_preds),
        "tfidf_lr_unmasked_3class": b0_3c,
        "tfidf_lr_m1_3class": m1_3c,
        "tfidf_lr_m2_3class": m2_3c,
        "tfidf_lr_m3_3class": m3_3c,
        "leaked_minus_m3_acc_gap_pp": round(b0_3c["acc"] - m3_3c["acc"], 2),
        "leaked_minus_m3_macro_f1_gap_pp": round(b0_3c["macro_f1"] - m3_3c["macro_f1"], 2),
    }


# ---- E13-B: NyayaRAG Multi-Document Partition Audit (n = 4,930) ----

def run_e13_b() -> dict:
    print("\n[E13-B] Auditing NyayaRAG multi-document partition (2.CaseText_only.zip)...")
    zip_path = Path("data/.cache/2.CaseText_only.zip")
    if not zip_path.exists():
        alt = Path(r"C:\Users\manas\Desktop\NyayaRAG\data\2.CaseText_only.zip")
        if alt.exists():
            zip_path = alt

    with zipfile.ZipFile(zip_path) as z:
        multi_records = json.loads(
            z.read("1.CaseText_only/SCI_56k_multi_5k_summarised.json").decode("utf-8")
        )

    n_multi = len(multi_records)
    header_counts = Counter()
    no_headers = 0
    empty_placeholders = 0
    unheadered_prose = 0
    outcome_cue_docs = 0
    word_counts = []

    for rec in multi_records:
        txt = str(rec.get("summarized_text", "") or "")
        word_counts.append(len(txt.split()))
        secs = ee.split_sections(txt)
        if not secs:
            no_headers += 1
            if len(txt.strip()) <= 5:
                empty_placeholders += 1
            else:
                unheadered_prose += 1
        else:
            for h in ee.HEADERS:
                if h in secs:
                    header_counts[h] += 1
        if vr.OUTCOME_SENT_RE.search(txt):
            outcome_cue_docs += 1

    sec_summary = {
        h: {
            "count": int(header_counts[h]),
            "pct": round(100.0 * header_counts[h] / n_multi, 2),
        }
        for h in ee.HEADERS
    }
    return {
        "n_multi_docs": n_multi,
        "mean_words": round(float(np.mean(word_counts)), 1),
        "sections": sec_summary,
        "no_parseable_headers_count": no_headers,
        "no_parseable_headers_pct": round(100.0 * no_headers / n_multi, 2),
        "empty_placeholder_count": empty_placeholders,
        "unheadered_prose_count": unheadered_prose,
        "docs_with_outcome_cue_regex_count": outcome_cue_docs,
        "docs_with_outcome_cue_regex_pct": round(100.0 * outcome_cue_docs / n_multi, 2),
    }


# ---- E13-C: External Indian LJP Dataset Replication (L-NLProc/PredEx test.csv) ----

def run_e13_c() -> dict:
    print("\n[E13-C] Running external replication on L-NLProc/PredEx (test.csv)...")
    csv_path = Path("data/.cache/predex_test.csv")
    df = pd.read_csv(csv_path)
    df_valid = df.dropna(subset=["Input", "Output", "Label"]).copy()
    df_valid = df_valid[df_valid["Label"].isin([0, 1])].reset_index(drop=True)

    y = df_valid["Label"].astype(int).to_numpy()
    inputs_pre = df_valid["Input"].astype(str).tolist()

    # Strip the leading '0[ds]' or '1[ds]' label prefix from Output to recover pure decision rationale text
    decision_texts = []
    for raw_out in df_valid["Output"].astype(str):
        cleaned = re.sub(r"^\s*[01]\s*\[ds\]\s*", "", raw_out)
        decision_texts.append(cleaned)

    # Reconstruct post-ruling text = expert pre-ruling Input + court Decision rationale (no label tag)
    post_ruling_texts = [f"{inp}\n{dec}" for inp, dec in zip(inputs_pre, decision_texts)]
    m3_post_texts = [vr.mask_sentences(t) for t in post_ruling_texts]
    len_ctrl_post_texts = random_span_truncate(post_ruling_texts, m3_post_texts, seed=SEED)
    m3_pre_texts = [vr.mask_sentences(t) for t in inputs_pre]

    # Cue audits
    post_cue_cnt = sum(1 for t in post_ruling_texts if vr.OUTCOME_SENT_RE.search(t))
    pre_cue_cnt = sum(1 for t in inputs_pre if vr.OUTCOME_SENT_RE.search(t))
    dec_cue_cnt = sum(1 for t in decision_texts if vr.OUTCOME_SENT_RE.search(t))

    # Majority class & Zero-learning keyword rule
    maj_class = 0 if np.sum(y == 0) >= np.sum(y == 1) else 1
    maj_m = rm.compute_metrics(y, np.full_like(y, maj_class))

    kw_post, _ = rexp.keyword_rule_predict(post_ruling_texts)
    kw_m3_post, _ = rexp.keyword_rule_predict(m3_post_texts)
    kw_pre, _ = rexp.keyword_rule_predict(inputs_pre)

    # 5-fold Stratified CV converged L2 Logistic Regression
    print("  Fitting 5-fold CV on PredEx Post-Ruling (Input + Decision text)...")
    lr_post = run_binary_text_cv(post_ruling_texts, y)
    print("  Fitting 5-fold CV on PredEx Matched-Length Random-Truncation Control...")
    lr_len_ctrl = run_binary_text_cv(len_ctrl_post_texts, y)
    print("  Fitting 5-fold CV on PredEx M3 Sentence-Masked Post-Ruling...")
    lr_m3_post = run_binary_text_cv(m3_post_texts, y)
    print("  Fitting 5-fold CV on PredEx Expert Pre-Ruling Input...")
    lr_expert_pre = run_binary_text_cv(inputs_pre, y)
    print("  Fitting 5-fold CV on PredEx M3-Cleaned Expert Pre-Ruling Input...")
    lr_m3_pre = run_binary_text_cv(m3_pre_texts, y)

    def brief_bin(m: dict) -> dict:
        return {
            "n": int(m["n"]),
            "acc": round(m["acc"], 2),
            "macro_f1": round(m["macro_f1"], 2),
        }

    return {
        "dataset": "L-NLProc/PredEx (test.csv, Findings ACL 2024)",
        "n_total_csv": int(len(df)),
        "n_valid_paired": int(len(df_valid)),
        "pos_rate_pct": round(float(np.mean(y) * 100.0), 2),
        "mean_words": {
            "expert_pre_input": round(float(np.mean([len(t.split()) for t in inputs_pre])), 1),
            "decision_rationale": round(float(np.mean([len(t.split()) for t in decision_texts])), 1),
            "post_ruling_combined": round(float(np.mean([len(t.split()) for t in post_ruling_texts])), 1),
            "m3_masked_post_ruling": round(float(np.mean([len(t.split()) for t in m3_post_texts])), 1),
            "length_control_post_ruling": round(float(np.mean([len(t.split()) for t in len_ctrl_post_texts])), 1),
        },
        "outcome_cue_prevalence": {
            "decision_rationale_pct": round(100.0 * dec_cue_cnt / len(df_valid), 2),
            "post_ruling_combined_pct": round(100.0 * post_cue_cnt / len(df_valid), 2),
            "expert_pre_input_pct": round(100.0 * pre_cue_cnt / len(df_valid), 2),
        },
        "majority_baseline": brief_bin(maj_m),
        "keyword_rule": {
            "post_ruling_combined": brief_bin(rm.compute_metrics(y, kw_post)),
            "m3_masked_post_ruling": brief_bin(rm.compute_metrics(y, kw_m3_post)),
            "expert_pre_input": brief_bin(rm.compute_metrics(y, kw_pre)),
        },
        "tfidf_converged_lr_5fold": {
            "post_ruling_combined": lr_post,
            "length_control_post_ruling": lr_len_ctrl,
            "m3_masked_post_ruling": lr_m3_post,
            "expert_pre_input": lr_expert_pre,
            "m3_cleaned_expert_pre_input": lr_m3_pre,
        },
        "gaps_pp": {
            "post_minus_expert_pre_acc": round(lr_post["acc"] - lr_expert_pre["acc"], 2),
            "post_minus_m3_post_acc": round(lr_post["acc"] - lr_m3_post["acc"], 2),
            "expert_pre_minus_m3_pre_acc": round(lr_expert_pre["acc"] - lr_m3_pre["acc"], 2),
        },
    }


def main() -> None:
    os.chdir(Path(__file__).resolve().parent)
    results = {
        "E13_A_nyayarag_3class_4962": run_e13_a(),
        "E13_B_nyayarag_multidoc_4930": run_e13_b(),
        "E13_C_external_predex_replication": run_e13_c(),
    }

    out_path = Path("outputs/e13_generalization_audit.json")
    prof_path = Path("../Professor_Submission/e13_generalization_audit.json")
    payload = json.dumps(results, indent=2, ensure_ascii=False)
    out_path.write_text(payload, encoding="utf-8")
    shutil.copy2(out_path, prof_path)

    print("\n=== E13 COMPLETE ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
