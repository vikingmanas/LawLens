"""
NyayaRAG Reproduction Evaluation & CPU-Compatible Hybrid Methodology
---------------------------------------------------------------------
1. Evaluates the existing 4-bit Llama-3.1-8B-Instruct predictions in CSVS/
   against ground-truth labels from L-NLProc/NyayaRAG (data/single_labels.json).
2. Implements and evaluates our proposed zero-LLM-rerun methodology under strict
   5-fold Stratified Cross-Validation (all vectorizers, retrieval indices, and
   classifiers are fit exclusively on each fold's training split):
   - Stage A: 4-Bit LLM Output Recovery & Explanation Calibration
   - Stage B: Multi-Source Legal Fusion (CaseText + Statutes + Temporal Precedent
              k-NN Retrieval + 4-Bit LLM Signals)
   - Stage C: Pre-Ruling Variant (Facts + Statutes + Cited Cases + Temporal k-NN)
"""

import csv
import glob
import json
import math
import os
import re
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


def load_all_data():
    labels = json.load(open("data/single_labels.json", encoding="utf-8"))
    csv_files = sorted(glob.glob("CSVS/results_chunk_*.csv"))
    dfs = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in csv_files]
    df = pd.concat(dfs, ignore_index=True)

    # Load statutory sections from 3.CaseText_Statutes.zip
    statutes_map = {}
    with zipfile.ZipFile("data/3.CaseText_Statutes.zip") as z:
        sdata = json.load(z.open("2.CaseText_Statutes/SCI_56k_single_5k_summarised_w_sections.json"))
        for row in sdata:
            secs = row.get("sections", {})
            if isinstance(secs, dict):
                sec_titles = " ; ".join(secs.keys())
                sec_body = " ".join(f"{k} {v}" for k, v in secs.items())
            else:
                sec_titles = str(secs)
                sec_body = str(secs)
            statutes_map[str(row["document_id"])] = (sec_titles, sec_body)

    # Load facts + cited_cases from 8.Facts_Statutes_Precedents.zip & 7.Facts Only.zip
    facts_map = {}
    cited_map = {}
    with zipfile.ZipFile("data/7.Facts Only.zip") as z:
        fdata = json.load(z.open("6.Facts/5k_single_summarised_facts.json"))
        for row in fdata:
            facts_map[str(row["document_id"])] = row.get("facts", "")

    with zipfile.ZipFile("data/8.Facts_Statutes_Precedents.zip") as z:
        pdata = json.load(z.open("7.Facts_Statutes_Precedents/5k_single_summarised_CitedPlusFacts.json"))
        for row in pdata:
            doc_id = str(row["document_id"])
            titles = row.get("cited_cases", []) or []
            cdata = row.get("cited_cases_data", {}) or {}
            cited_text = " ".join(str(t) for t in titles) + " " + " ".join(str(v) for v in cdata.values())
            cited_map[doc_id] = cited_text.strip()

    df["y_raw"] = df["document_id"].map(labels)
    df["sec_titles"] = df["document_id"].map(lambda x: statutes_map.get(x, ("", ""))[0])
    df["sec_body"] = df["document_id"].map(lambda x: statutes_map.get(x, ("", ""))[1])
    df["facts"] = df["document_id"].map(lambda x: facts_map.get(x, ""))
    df["cited_text"] = df["document_id"].map(lambda x: cited_map.get(x, ""))
    df["year"] = df["document_id"].apply(parse_year)
    return df


def parse_year(doc_id: str) -> int:
    m = re.match(r"(\d{4})_", str(doc_id))
    return int(m.group(1)) if m else 9999


def parse_strict(txt: str) -> str:
    m = re.search(r"##PREDICTION:\s*([01])", txt)
    return m.group(1) if m else "NA"


def parse_recovered(txt: str) -> str:
    m = re.search(r"##PRED[A-Z_]*:\s*([01])", txt, re.I)
    if m:
        return m.group(1)
    low = txt.lower()
    if "appeal is accepted" in low or "appeal is allowed" in low:
        return "1"
    if "appeal is rejected" in low or "appeal is dismissed" in low:
        return "0"
    return "NA"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / len(y_true) * 100.0
    p1 = tp / (tp + fp) if (tp + fp) else 0.0
    r1 = tp / (tp + fn) if (tp + fn) else 0.0
    f1_1 = 2 * p1 * r1 / (p1 + r1) if (p1 + r1) else 0.0
    p0 = tn / (tn + fn) if (tn + fn) else 0.0
    r0 = tn / (tn + fp) if (tn + fp) else 0.0
    f1_0 = 2 * p0 * r0 / (p0 + r0) if (p0 + r0) else 0.0
    return {
        "n": len(y_true),
        "acc": acc,
        "macro_p": (p0 + p1) / 2 * 100.0,
        "macro_r": (r0 + r1) / 2 * 100.0,
        "macro_f1": (f1_0 + f1_1) / 2 * 100.0,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str, ngram_max: int = 2) -> list[str]:
    toks = TOKEN_RE.findall(text.lower())
    if ngram_max == 1:
        return toks
    out = list(toks)
    if len(toks) >= 2:
        out.extend(f"{toks[i]}_{toks[i+1]}" for i in range(len(toks) - 1))
    return out


class FastTfidf:
    """Pure-NumPy TF-IDF vectorizer with sublinear TF and L2 normalization."""

    def __init__(self, max_features: int = 2500, min_df: int = 3, ngram_max: int = 2):
        self.max_features = max_features
        self.min_df = min_df
        self.ngram_max = ngram_max
        self.vocab = {}
        self.idf = None

    def fit_transform(self, doc_tfs: list[Counter]) -> np.ndarray:
        n_docs = len(doc_tfs)
        df_counts = Counter()
        for c in doc_tfs:
            for term in c.keys():
                df_counts[term] += 1

        candidates = [(term, cnt) for term, cnt in df_counts.items() if cnt >= self.min_df]
        candidates.sort(key=lambda x: x[1], reverse=True)
        candidates = candidates[:self.max_features]

        self.vocab = {term: idx for idx, (term, _) in enumerate(candidates)}
        self.idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + cnt)) + 1.0 for _, cnt in candidates],
            dtype=np.float32,
        )
        return self._encode(doc_tfs)

    def transform(self, doc_tfs: list[Counter]) -> np.ndarray:
        return self._encode(doc_tfs)

    def _encode(self, doc_tfs: list[Counter]) -> np.ndarray:
        mat = np.zeros((len(doc_tfs), len(self.vocab)), dtype=np.float32)
        for i, c in enumerate(doc_tfs):
            for term, freq in c.items():
                j = self.vocab.get(term)
                if j is not None:
                    mat[i, j] = (1.0 + math.log(freq)) * self.idf[j]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat /= norms
        return mat


def extract_llm_handcrafted_features(texts: list[str]) -> np.ndarray:
    pos_cues = [
        "appeal is accepted", "appeal is allowed", "set aside", "quashed",
        "conviction is set aside", "impugned judgment", "remanded", "in favour of",
        "succeeded", "merit in the appeal", "##prediction: 1", "##predication: 1",
    ]
    neg_cues = [
        "appeal is rejected", "appeal is dismissed", "dismissed", "no merit",
        "upheld", "affirmed", "fails", "no interference", "no infirmity",
        "##prediction: 0", "##predication: 0",
    ]
    feats = np.zeros((len(texts), 5 + len(pos_cues) + len(neg_cues)), dtype=np.float32)
    for i, t in enumerate(texts):
        low = t.lower()
        pred = parse_recovered(t)
        feats[i, 0] = 1.0 if pred == "1" else 0.0
        feats[i, 1] = 1.0 if pred == "0" else 0.0
        feats[i, 2] = 1.0 if parse_strict(t) in ("0", "1") else 0.0
        pos_hits = sum(1 for w in pos_cues if w in low)
        neg_hits = sum(1 for w in neg_cues if w in low)
        feats[i, 3] = float(pos_hits)
        feats[i, 4] = float(neg_hits)
        idx = 5
        for w in pos_cues:
            feats[i, idx] = 1.0 if w in low else 0.0
            idx += 1
        for w in neg_cues:
            feats[i, idx] = 1.0 if w in low else 0.0
            idx += 1
    return feats


def compute_temporal_knn_features(
    train_emb: np.ndarray,
    train_y: np.ndarray,
    train_years: np.ndarray,
    query_emb: np.ndarray,
    query_years: np.ndarray,
    is_train_self: bool,
    ks=(3, 10, 25),
) -> np.ndarray:
    """
    Temporal-aware cosine k-NN retrieval strictly from training fold cases
    with precedent_year <= query_year (and excluding self when evaluating train).
    """
    sims = query_emb @ train_emb.T  # L2-normalized cosine similarity
    # Mask future cases (precedent_year > query_year)
    future_mask = train_years[None, :] > query_years[:, None]
    sims[future_mask] = -1.0
    if is_train_self:
        np.fill_diagonal(sims, -1.0)

    n_q = len(query_emb)
    out = np.zeros((n_q, len(ks) * 2), dtype=np.float32)
    prior = float(train_y.mean())

    max_k = max(ks)
    top_idx = np.argpartition(-sims, kth=min(max_k, sims.shape[1] - 1), axis=1)[:, :max_k]
    row_indices = np.arange(n_q)[:, None]
    top_sims = sims[row_indices, top_idx]
    order = np.argsort(-top_sims, axis=1)
    top_idx = top_idx[row_indices, order]
    top_sims = top_sims[row_indices, order]
    top_y = train_y[top_idx].astype(np.float32)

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


def fit_predict_logreg_torch(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, l2: float = 2.0, epochs: int = 35) -> np.ndarray:
    """Convex L2-regularized Logistic Regression solved cleanly with L-BFGS on CPU."""
    X_t = torch.from_numpy(X_tr)
    y_t = torch.from_numpy(y_tr.astype(np.float32))
    X_v = torch.from_numpy(X_va)

    model = nn.Linear(X_t.shape[1], 1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=epochs, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = model(X_t).squeeze(-1)
        loss = criterion(logits, y_t) + 0.5 * (l2 / len(y_t)) * torch.sum(model.weight ** 2)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        probs = torch.sigmoid(model(X_v).squeeze(-1)).numpy()
    return probs


def stratified_kfold_indices(y: np.ndarray, k: int = 5, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    folds = [[] for _ in range(k)]
    for i, idx in enumerate(idx0):
        folds[i % k].append(idx)
    for i, idx in enumerate(idx1):
        folds[i % k].append(idx)
    folds = [np.array(sorted(f)) for f in folds]
    for f in range(k):
        val_idx = folds[f]
        tr_idx = np.concatenate([folds[j] for j in range(k) if j != f])
        yield tr_idx, val_idx


def run_cv_experiment(df_bin: pd.DataFrame, pretok: dict, mode: str, l2: float = 3.0) -> tuple[dict, np.ndarray]:
    y = df_bin["y_true"].astype(int).to_numpy()
    years = df_bin["year"].to_numpy()
    oof_probs = np.zeros(len(df_bin), dtype=np.float32)

    texts_case = pretok["case"]
    texts_sec = pretok["sec"]
    texts_cited = pretok["cited"]
    texts_facts = pretok["facts"]
    texts_llm = pretok["llm"]
    llm_hand = pretok["llm_hand"]

    for fold_idx, (tr_idx, va_idx) in enumerate(stratified_kfold_indices(y, k=5, seed=SEED), 1):
        feats_tr = []
        feats_va = []

        if mode in ("llm_calib", "full_proposed"):
            vec_llm = FastTfidf(max_features=800, min_df=3, ngram_max=2)
            X_llm_tr = vec_llm.fit_transform([texts_llm[i] for i in tr_idx])
            X_llm_va = vec_llm.transform([texts_llm[i] for i in va_idx])
            feats_tr.extend([X_llm_tr, llm_hand[tr_idx]])
            feats_va.extend([X_llm_va, llm_hand[va_idx]])

        if mode in ("casetext_statutes", "full_proposed"):
            vec_case = FastTfidf(max_features=1800, min_df=3, ngram_max=2)
            X_case_tr = vec_case.fit_transform([texts_case[i] for i in tr_idx])
            X_case_va = vec_case.transform([texts_case[i] for i in va_idx])

            vec_sec = FastTfidf(max_features=900, min_df=3, ngram_max=2)
            X_sec_tr = vec_sec.fit_transform([texts_sec[i] for i in tr_idx])
            X_sec_va = vec_sec.transform([texts_sec[i] for i in va_idx])

            feats_tr.extend([X_case_tr, X_sec_tr])
            feats_va.extend([X_case_va, X_sec_va])

        if mode in ("full_proposed", "facts_statutes_precedents"):
            vec_cit = FastTfidf(max_features=700, min_df=3, ngram_max=2)
            X_cit_tr = vec_cit.fit_transform([texts_cited[i] for i in tr_idx])
            X_cit_va = vec_cit.transform([texts_cited[i] for i in va_idx])
            feats_tr.append(X_cit_tr)
            feats_va.append(X_cit_va)

        if mode == "facts_statutes_precedents":
            vec_fac = FastTfidf(max_features=1800, min_df=3, ngram_max=2)
            X_fac_tr = vec_fac.fit_transform([texts_facts[i] for i in tr_idx])
            X_fac_va = vec_fac.transform([texts_facts[i] for i in va_idx])

            vec_sec = FastTfidf(max_features=900, min_df=3, ngram_max=2)
            X_sec_tr = vec_sec.fit_transform([texts_sec[i] for i in tr_idx])
            X_sec_va = vec_sec.transform([texts_sec[i] for i in va_idx])

            knn_tr = compute_temporal_knn_features(
                X_fac_tr, y[tr_idx], years[tr_idx], X_fac_tr, years[tr_idx], is_train_self=True
            )
            knn_va = compute_temporal_knn_features(
                X_fac_tr, y[tr_idx], years[tr_idx], X_fac_va, years[va_idx], is_train_self=False
            )
            feats_tr.extend([X_fac_tr, X_sec_tr, knn_tr])
            feats_va.extend([X_fac_va, X_sec_va, knn_va])

        if mode == "full_proposed":
            # Temporal-aware k-NN similarity over combined CaseText + Statutes embedding
            emb_tr = np.hstack([X_case_tr * 0.7, X_sec_tr * 0.3])
            emb_va = np.hstack([X_case_va * 0.7, X_sec_va * 0.3])
            emb_tr /= np.maximum(np.linalg.norm(emb_tr, axis=1, keepdims=True), 1e-6)
            emb_va /= np.maximum(np.linalg.norm(emb_va, axis=1, keepdims=True), 1e-6)
            knn_tr = compute_temporal_knn_features(
                emb_tr, y[tr_idx], years[tr_idx], emb_tr, years[tr_idx], is_train_self=True
            )
            knn_va = compute_temporal_knn_features(
                emb_tr, y[tr_idx], years[tr_idx], emb_va, years[va_idx], is_train_self=False
            )
            feats_tr.append(knn_tr)
            feats_va.append(knn_va)

        X_tr = np.hstack(feats_tr).astype(np.float32)
        X_va = np.hstack(feats_va).astype(np.float32)

        oof_probs[va_idx] = fit_predict_logreg_torch(X_tr, y[tr_idx], X_va, l2=l2)
        print(f"  [{mode}] fold {fold_idx}/5 done", flush=True)

    oof_preds = (oof_probs >= 0.5).astype(int)
    metrics = compute_metrics(y, oof_preds)
    return metrics, oof_probs


def main():
    df = load_all_data()
    print(f"Total cases in CSVS: {len(df)}")
    print("Label distribution:", df["y_raw"].value_counts(dropna=False).to_dict())

    df_bin = df[df["y_raw"].isin(["0", "1"])].copy().reset_index(drop=True)
    df_bin["y_true"] = df_bin["y_raw"].astype(int)
    y_bin = df_bin["y_true"].to_numpy()

    # Baselines on existing 4-bit CSVS
    p_strict_raw = df_bin["llama3.1_8B_pred"].apply(parse_strict)
    parsed_mask = p_strict_raw.isin(["0", "1"]).to_numpy()
    m_strict_parsed = compute_metrics(y_bin[parsed_mask], p_strict_raw[parsed_mask].astype(int).to_numpy())
    m_strict_na0 = compute_metrics(y_bin, np.array([int(p) if p in ("0", "1") else 0 for p in p_strict_raw]))
    p_rec = df_bin["llama3.1_8B_pred"].apply(parse_recovered)
    m_rec = compute_metrics(y_bin, np.array([int(p) if p in ("0", "1") else 0 for p in p_rec]))

    results = [
        (f"4-bit CaseText Only (Strict Parsed, n={int(parsed_mask.sum())})", m_strict_parsed),
        ("4-bit CaseText Only (Strict + NA->0, n=4770)", m_strict_na0),
        ("4-bit CaseText Only (Tag+Expl Recovered, n=4770)", m_rec),
    ]

    print("Pre-tokenizing corpora...", flush=True)
    pretok = {
        "case": [Counter(tokenize(t, 2)) for t in df_bin["summarized_text"].tolist()],
        "sec": [Counter(tokenize(t, 2)) for t in (df_bin["sec_titles"] + " " + df_bin["sec_body"]).tolist()],
        "cited": [Counter(tokenize(t, 2)) for t in df_bin["cited_text"].tolist()],
        "facts": [Counter(tokenize(t, 2)) for t in df_bin["facts"].tolist()],
        "llm": [Counter(tokenize(t, 2)) for t in df_bin["llama3.1_8B_pred"].tolist()],
        "llm_hand": extract_llm_handcrafted_features(df_bin["llama3.1_8B_pred"].tolist()),
    }

    for label_name, mode, l2 in [
        ("Stage A: 4-bit LLM Explanation Calibration (5-fold CV)", "llm_calib", 3.0),
        ("Stage B1: CaseText + Statutes Fusion (5-fold CV)", "casetext_statutes", 3.0),
        ("Stage B2: Proposed Hybrid (CaseText+Statutes+Temporal k-NN+4bit LLM, 5-fold CV)", "full_proposed", 4.0),
        ("Stage C: Pre-Ruling Variant (Facts+Statutes+Cited+Temporal k-NN, 5-fold CV)", "facts_statutes_precedents", 3.0),
    ]:
        m, probs = run_cv_experiment(df_bin, pretok=pretok, mode=mode, l2=l2)
        results.append((label_name, m))
        if mode == "full_proposed":
            df_bin["proposed_prob"] = probs
            df_bin["proposed_pred"] = (probs >= 0.5).astype(int)

    os.makedirs("outputs", exist_ok=True)
    out_csv = "outputs/proposed_methodology_predictions.csv"
    df_bin[["document_id", "y_true", "proposed_prob", "proposed_pred"]].to_csv(out_csv, index=False)

    print("\n=== EVALUATION SUMMARY (4,770 Binary Cases) ===")
    print(f"{'Method':<76} | {'Acc(%)':>6} | {'MacroP':>6} | {'MacroR':>6} | {'MacroF1':>7}")
    print("-" * 112)
    for name, m in results:
        print(f"{name:<76} | {m['acc']:6.2f} | {m['macro_p']:6.2f} | {m['macro_r']:6.2f} | {m['macro_f1']:7.2f}")

    # Save JSON summary for reporting
    summary_json = "outputs/methodology_eval_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump([{"method": name, **m} for name, m in results], f, indent=2)
    print(f"\nSaved predictions -> {out_csv}")
    print(f"Saved metrics -> {summary_json}")


if __name__ == "__main__":
    main()
