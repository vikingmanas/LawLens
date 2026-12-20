"""
icail_v4_fixes.py
-----------------
CPU experiments answering the ICAIL 2027 Seven-Reviewer Pre-Submission Review (19 Dec 2026).

  R4/R5  fallback : Per-configuration tolerant-parser fallback counts and accuracy with
                    unparsed outputs excluded (fixed-code Llama-3.1-8B runs).
  R5     retrieval: Self-hit and future-case rate of the upstream CT + Previous Similar Cases
                    retrieval design (ChromaDB default all-MiniLM-L6-v2, top-3, no self-exclusion,
                    no temporal filter), approximated on the 4,770 released single summaries.
  R2     trunc    : Share of inputs exceeding InLegalBERT's 512-token window per field.
  R6     era      : Robinson (2013) alternative explanations -- Accepted rate by era with vs
                    without a Ruling header, placeholder share by era.
  R6     disp     : Remand / partial-allowance exclusion sensitivity (automatic regex proxy on
                    the summary's own Ruling/Conclusion text; pending legal annotation).
  R5     strata   : Leakage-stratified accuracy (B0 TF-IDF and InLegalBERT) by presence of an
                    explicit outcome sentence, plus a leakage-text-only model (Watson et al. 2026).
  R3     bound    : Generalised label-space bound (prevalence needed for each published row).
  R1/R5/R6 sheets : Blank legal-annotation workbooks (300 M3 cases, 100 facts-cue sentences,
                    200 disposition types) with sexual-offence cases excluded.

Writes outputs/icail_v4_fixes.json (+ mirror in ../Professor_Submission/).
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_methodology as rm
import reviewer_experiments as rexp
import eswa_p0_fixes as ep0
from kaggle_e10_eval import HEADER_RE, OUTCOME_SENT_RE, load_binary_dataset, mask_m3

SEED = 42
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / ".cache"
OUT = ROOT / "outputs"
ANN = ROOT.parent / "Professor_Submission" / "annotation_sheets"
SENS_RE = re.compile(r"\b(pocso|rape|section\s+376|sexual|outrag\w*\s+(the\s+)?modesty|minor\s+girl)\b", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def sections(text: str) -> dict:
    parts = HEADER_RE.split(text)
    return {parts[i].strip().lower(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def tfidf_cv_probs(texts: list[str], y: np.ndarray, max_features: int = 1800, l2: float = 3.0) -> np.ndarray:
    from collections import Counter as C

    pretok = [C(rm.tokenize(t, ngram_max=2)) for t in texts]
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in rm.stratified_kfold_indices(y, k=5, seed=SEED):
        vec = rm.FastTfidf(max_features=max_features, min_df=3, ngram_max=2)
        Xtr = vec.fit_transform([pretok[i] for i in tr]).astype(np.float64)
        Xva = vec.transform([pretok[i] for i in va]).astype(np.float64)
        p, _ = ep0.fit_predict_lr_f64(Xtr, y[tr], Xva, l2=l2, max_iter=500)
        oof[va] = p
    return oof


def summ(y: np.ndarray, p: np.ndarray) -> dict:
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    r1 = tp / max(1, (y == 1).sum()); r0 = tn / max(1, (y == 0).sum())
    return {
        "n": int(len(y)),
        "acc": round(float((pred == y).mean() * 100), 2),
        "bal_acc": round(float((r0 + r1) / 2 * 100), 2),
        "auroc": round(float(rexp.auroc_score(y, p)), 4) if len(np.unique(y)) == 2 else None,
    }


# ------------------------------------------------------------------ fallback
HDR_DIGIT = re.compile(r"##\s*PRED[A-Z_]*\s*:\s*\**\s*\[?\s*([01])", re.I)
STRICT = re.compile(r"##PREDICTION:\s*\[?([01])")
POS_W = re.compile(r"appeal\s+(is|should\s+be|will\s+be)\s+(accepted|allowed)", re.I)
NEG_W = re.compile(r"appeal\s+(is|should\s+be|will\s+be)\s+(rejected|dismissed)", re.I)


def fallback_stats() -> dict:
    out = {}
    files = sorted(OUT.glob("e10_*_predictions.csv"))
    for fp in files:
        df = pd.read_csv(fp, dtype=str, keep_default_na=False)
        for (cfg, mode), g in df.groupby(["config", "input_mode"]):
            y = g["y_true"].astype(int).to_numpy()
            txt = g["llama31_pred"].astype(str).tolist()
            src, pred = [], []
            for t in txt:
                m = HDR_DIGIT.search(t)
                if m:
                    src.append("header_digit"); pred.append(int(m.group(1)))
                elif POS_W.search(t) and not NEG_W.search(t):
                    src.append("verdict_words"); pred.append(1)
                elif NEG_W.search(t):
                    src.append("verdict_words"); pred.append(0)
                else:
                    src.append("default_0"); pred.append(0)
            src = np.array(src); pred = np.array(pred)
            strict_ok = np.array([bool(STRICT.search(t)) for t in txt])
            hd = src == "header_digit"
            out[f"{cfg}|{mode}"] = {
                "n": int(len(y)),
                "counts": dict(Counter(src.tolist())),
                "strict_canonical_n": int(strict_ok.sum()),
                "recovered_acc_recomputed": round(float((pred == y).mean() * 100), 2),
                "acc_header_digit_only": round(float((pred[hd] == y[hd]).mean() * 100), 2) if hd.any() else None,
                "n_header_digit": int(hd.sum()),
            }
    return out


# ------------------------------------------------------------------ retrieval
def minilm_embed(texts: list[str]) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer

    mdir = CACHE / "all_minilm_l6_v2"
    tok = AutoTokenizer.from_pretrained(str(mdir)); mod = AutoModel.from_pretrained(str(mdir)).eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt")
            h = mod(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            embs.append(torch.nn.functional.normalize(e, dim=-1).numpy())
    return np.concatenate(embs).astype(np.float32)


def retrieval_audit(df: pd.DataFrame) -> dict:
    texts = df["summarized_text"].astype(str).str.replace("\t", "").str.replace("\n", "").tolist()
    y = df["y_true"].to_numpy(); yr = df["year"].to_numpy()
    nonempty = np.array([len(t.strip()) > 5 for t in texts])
    E = minilm_embed(texts)
    S = E @ E.T
    n = len(y); k = 3
    top = np.argsort(-S, axis=1)[:, :k]
    self_in = np.array([i in top[i] for i in range(n)])
    self_r1 = top[:, 0] == np.arange(n)
    later, same, tot = 0, 0, 0
    vote_unf, vote_clean = [], []
    for i in range(n):
        nb = [j for j in top[i] if j != i]
        tot += len(nb); later += sum(yr[j] > yr[i] for j in nb); same += sum(yr[j] == yr[i] for j in nb)
        vote_unf.append(np.mean([y[j] for j in top[i]]))
        row = S[i].copy(); row[i] = -9; row[yr >= yr[i]] = -9
        cl = np.argsort(-row)[:k]
        cl = [j for j in cl if row[j] > -9]
        vote_clean.append(np.mean([y[j] for j in cl]) if cl else y.mean())
    any_later = np.array([any(yr[j] > yr[i] for j in top[i] if j != i) for i in range(n)])
    vu = np.array(vote_unf); vc = np.array(vote_clean)
    return {
        "embedder": "sentence-transformers/all-MiniLM-L6-v2 (ChromaDB default), cosine, top-3",
        "index": "4,770 released single-document summaries (upstream indexes 56k summaries incl. these)",
        "n": int(n), "n_nonempty": int(nonempty.sum()),
        "self_in_top3_pct": round(float(self_in.mean() * 100), 2),
        "self_in_top3_pct_nonempty": round(float(self_in[nonempty].mean() * 100), 2),
        "self_rank1_pct": round(float(self_r1.mean() * 100), 2),
        "queries_with_later_case_in_top3_pct": round(float(any_later.mean() * 100), 2),
        "later_year_share_of_nonself_neighbours_pct": round(100 * later / max(1, tot), 2),
        "same_year_share_of_nonself_neighbours_pct": round(100 * same / max(1, tot), 2),
        "label_vote_unfiltered_incl_self": summ(y, vu),
        "label_vote_self_excluded_strictly_earlier": summ(y, vc),
    }


# ------------------------------------------------------------------ truncation
def truncation_audit(df: pd.DataFrame) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(CACHE / "inlegalbert_tokenizer"))
    res = {}
    for name, col in [("summary", "summarized_text"), ("m3_summary", "m3"), ("facts", "facts_text"), ("sections", "statutes_text")]:
        lens = np.array([len(tok(t, add_special_tokens=True, truncation=False)["input_ids"]) for t in df[col].astype(str)])
        res[name] = {
            "mean_subword_tokens": round(float(lens.mean()), 1),
            "median": int(np.median(lens)),
            "pct_over_512": round(float((lens > 512).mean() * 100), 2),
        }
    return res


# ------------------------------------------------------------------ era test
def era_audit(df: pd.DataFrame) -> dict:
    has_rul = df["summarized_text"].str.contains(r"Ruling by Present Court \(Decision\)\s*:", case=False, regex=True)
    empty = df["summarized_text"].str.strip().str.len() <= 5
    eras = pd.cut(df["year"], bins=[1949, 1979, 2009, 2025], labels=["1950s-1970s", "1980s-2000s", "2010s-2020s"])
    out = {}
    for e in eras.cat.categories:
        m = eras == e
        out[e] = {
            "n": int(m.sum()),
            "accepted_pct": round(float(df.loc[m, "y_true"].mean() * 100), 2),
            "ruling_header_pct": round(float(has_rul[m].mean() * 100), 2),
            "accepted_pct_with_ruling_header": round(float(df.loc[m & has_rul, "y_true"].mean() * 100), 2),
            "accepted_pct_without_ruling_header": round(float(df.loc[m & ~has_rul, "y_true"].mean() * 100), 2) if (m & ~has_rul).sum() else None,
            "n_without_ruling_header": int((m & ~has_rul).sum()),
            "empty_placeholder_pct": round(float(empty[m].mean() * 100), 2),
        }
    return out


# ------------------------------------------------------------------ disposition sensitivity
REMAND_RE = re.compile(r"\b(remand\w*|remit\w*|sent\s+back|fresh\s+(consideration|decision|hearing)|de\s+novo|reconsider\w*)\b", re.I)
PARTIAL_RE = re.compile(r"\b(partly|partially|in\s+part|to\s+the\s+extent|modif\w+|reduc\w+|commut\w+|altered)\b", re.I)


def disposition_sensitivity(df: pd.DataFrame) -> dict:
    tail = [" ".join(v for k, v in sections(t).items() if k.startswith("ruling") or k == "conclusion") or t for t in df["summarized_text"]]
    rem = np.array([bool(REMAND_RE.search(t)) for t in tail]); par = np.array([bool(PARTIAL_RE.search(t)) for t in tail])
    y = df["y_true"].to_numpy()
    flagged = (rem | par) & (y == 1)
    keep = ~flagged
    res = {
        "proxy": "regex on the summary's own Ruling/Conclusion text (automatic; not legal annotation)",
        "accepted_flagged_remand": int((rem & (y == 1)).sum()),
        "accepted_flagged_partial": int((par & (y == 1)).sum()),
        "accepted_flagged_any": int(flagged.sum()),
        "n_after_exclusion": int(keep.sum()),
        "accepted_pct_after_exclusion": round(float(y[keep].mean() * 100), 2),
    }
    b0_probs = None
    for name, col in [("B0_unmasked", "summarized_text"), ("B0_M3", "m3"), ("C0_facts", "facts_text")]:
        txt = df[col].astype(str).tolist()
        p_all = tfidf_cv_probs(txt, y)
        if name == "B0_unmasked":
            b0_probs = p_all
        p_sub = tfidf_cv_probs([txt[i] for i in np.where(keep)[0]], y[keep])
        res[name] = {"all": summ(y, p_all), "excluding_remand_partial": summ(y[keep], p_sub)}
    res["gap_unmasked_minus_m3_all_pp"] = round(res["B0_unmasked"]["all"]["bal_acc"] - res["B0_M3"]["all"]["bal_acc"], 2)
    res["gap_unmasked_minus_m3_excl_pp"] = round(res["B0_unmasked"]["excluding_remand_partial"]["bal_acc"] - res["B0_M3"]["excluding_remand_partial"]["bal_acc"], 2)
    return res, b0_probs


# ------------------------------------------------------------------ leakage strata
def removed_text(full: str, kept: str) -> str:
    ks = set(s.strip() for s in SENT_SPLIT.split(kept) if s.strip())
    body = " ".join(sections(full).values()) or full
    return " ".join(s for s in SENT_SPLIT.split(body) if s.strip() and s.strip() not in ks) or "."


def leakage_strata(df: pd.DataFrame, b0_probs: np.ndarray) -> dict:
    y = df["y_true"].to_numpy()
    cue = np.array([any(OUTCOME_SENT_RE.search(s) for s in SENT_SPLIT.split(t) if s.strip()) for t in df["summarized_text"]])
    bert = pd.read_csv(OUT / "inlegalbert_e9_predictions.csv", dtype={"document_id": str})
    bmap = dict(zip(bert["document_id"], bert["prob_unmasked"]))
    pb = np.array([bmap.get(d, np.nan) for d in df["document_id"]], dtype=float)
    ok = ~np.isnan(pb)
    out = {"explicit_cue_present_pct": round(float(cue.mean() * 100), 2)}
    for name, p, msk in [("B0_tfidf", b0_probs, np.ones(len(y), bool)), ("InLegalBERT_unmasked", pb, ok)]:
        out[name] = {
            "cue_present": summ(y[msk & cue], p[msk & cue]),
            "cue_absent": summ(y[msk & ~cue], p[msk & ~cue]),
        }
    rem = [removed_text(f, k) for f, k in zip(df["summarized_text"], df["m3"])]
    out["mean_words_removed_text"] = round(float(np.mean([len(r.split()) for r in rem])), 1)
    out["leakage_text_only_model"] = summ(y, tfidf_cv_probs(rem, y))
    return out


# ------------------------------------------------------------------ label bound
def label_bound() -> list[dict]:
    rows = [("Facts Only", 51.13, 51.30), ("CaseText Only", 62.27, 30.88), ("CaseText + Statutes", 67.07, 44.55),
            ("CaseText + Precedents", 61.73, 41.35), ("CaseText + Statutes + Precedents", 64.71, 42.98),
            ("Facts + Statutes + Precedents", 50.58, 33.56)]
    out = []
    for nm, a, mr in rows:
        g = abs(a - mr) / 100
        out.append({"row": nm, "gap_pp": round(g * 100, 2),
                    "binary_prevalence_required": f"p <= {max(0, 0.5 - g) * 100:.1f}% or p >= {min(1, 0.5 + g) * 100:.1f}%",
                    "feasible_at_p_0.4916": g <= abs(0.4916 - 0.5) + 1e-12})
    return out


# ------------------------------------------------------------------ annotation sheets
def annotation_sheets(df: pd.DataFrame) -> dict:
    ANN.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    safe = ~df["summarized_text"].str.contains(SENS_RE) & ~df["facts_text"].str.contains(SENS_RE)
    info = {}

    src300 = OUT / "icail_masking_audit_300_stratified.csv"
    if src300.exists():
        s = pd.read_csv(src300, dtype=str, keep_default_na=False)
        for a in ("A", "B"):
            t = s.copy()
            t["residual_sc_outcome_cue"] = ""
            t["cue_type(explicit_disposition|entailing_reasoning|posthoc_fact_framing|none)"] = ""
            t["annotator_notes"] = ""
            t.to_csv(ANN / f"sheet1_m3_residual_300_annotator_{a}.csv", index=False)
        info["sheet1_rows"] = int(len(s))

    rows = []
    for _, r in df[safe].iterrows():
        for snt in SENT_SPLIT.split(str(r["facts_text"])):
            if snt.strip() and OUTCOME_SENT_RE.search(snt):
                rows.append({"item_id": "", "document_id": r["document_id"], "facts_sentence": snt.strip()})
    fc = pd.DataFrame(rows)
    fc = fc.iloc[rng.choice(len(fc), size=min(100, len(fc)), replace=False)].reset_index(drop=True)
    fc["item_id"] = [f"F{i + 1:03d}" for i in range(len(fc))]
    for a in ("A", "B"):
        t = fc.copy(); t["class(SC_disposition|lower_court_history|other)"] = ""; t["annotator_notes"] = ""
        t.to_csv(ANN / f"sheet2_facts_cue_100_annotator_{a}.csv", index=False)
    info["sheet2_rows"] = int(len(fc)); info["facts_cue_sentence_pool"] = int(len(rows))

    sub = df[safe]
    idx = np.concatenate([rng.choice(np.where(sub["y_true"] == c)[0], 100, replace=False) for c in (0, 1)])
    dd = sub.iloc[np.sort(idx)][["document_id", "y_true", "summarized_text"]].reset_index(drop=True)
    dd["ruling_and_conclusion"] = [" ".join(v for k, v in sections(t).items() if k.startswith("ruling") or k == "conclusion") or t[-1200:] for t in dd["summarized_text"]]
    dd = dd.drop(columns=["summarized_text"]).rename(columns={"y_true": "nyayarag_binary_label"})
    for a in ("A", "B"):
        t = dd.copy(); t["disposition(dismissed|allowed_full|partly_allowed|remanded|disposed_other)"] = ""; t["annotator_notes"] = ""
        t.to_csv(ANN / f"sheet3_disposition_200_annotator_{a}.csv", index=False)
    info["sheet3_rows"] = int(len(dd))
    info["sexual_offence_cases_excluded"] = int((~safe).sum())
    return info


def main() -> None:
    os.chdir(ROOT)
    df = load_binary_dataset(ROOT / "data")
    df["y_true"] = df["y_raw"].astype(int)
    df["year"] = df["document_id"].apply(rm.parse_year)
    df["m3"] = [mask_m3(t) for t in df["summarized_text"]]
    print("n =", len(df))

    res = {"upstream": json.load(open(CACHE / "upstream_repo_meta.json", encoding="utf-8"))}
    res["upstream"].pop("local_nyayarag_files", None)
    print("[1] fallback"); res["fallback"] = fallback_stats()
    print("[2] label bound"); res["label_bound"] = label_bound()
    print("[3] era"); res["era"] = era_audit(df)
    print("[4] truncation"); res["truncation_inlegalbert"] = truncation_audit(df)
    print("[5] disposition"); res["disposition_sensitivity"], b0 = disposition_sensitivity(df)
    print("[6] strata"); res["leakage_strata"] = leakage_strata(df, b0)
    print("[7] retrieval"); res["retrieval"] = retrieval_audit(df)
    print("[8] sheets"); res["annotation_sheets"] = annotation_sheets(df)

    OUT.mkdir(exist_ok=True)
    with open(OUT / "icail_v4_fixes.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=str)
    shutil.copyfile(OUT / "icail_v4_fixes.json", ROOT.parent / "Professor_Submission" / "icail_v4_fixes.json")
    print(json.dumps({k: v for k, v in res.items() if k != "upstream"}, indent=2, default=str))


if __name__ == "__main__":
    main()
