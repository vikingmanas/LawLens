"""
evaluate_nyayarag_full.py
-------------------------
Unified 100% NyayaRAG Reproduction Evaluator (Tables 3, 4, and 5 of arXiv:2508.00709v3).

Capabilities:
  1. Table 3 (14 pipelines: 7 Single + 7 Multi):
     Computes Accuracy, Macro Precision, Macro Recall, Macro F1 (both strict NA->0
     and typo-recovered), malformed %, and side-by-side comparison vs. paper Table 3.
  2. Table 4 (Explanation Generation Quality):
     - Lexical: ROUGE-L (exact Hunt-Szymanski LCS F1 or official rouge_score),
       BLEU-4 (Papineni et al. 2002 smoothed / nltk), METEOR (Banerjee & Lavie 2005 / nltk).
     - Semantic: Official BERTScore (--bertscore on Kaggle GPU with `bert_score` installed)
       plus transparent local MiniLM-L6-v2 cosine similarity (`SemSim_MiniLM`) if cached.
     - Reference-free: Official BLANC (--blanc on Kaggle GPU with `blanc` installed).
     - LLM-as-a-Judge: Official G-Eval 1-10 using GPT-4o-mini with the exact Appendix Table 9
       prompt from 2508.00709v3.pdf (--geval --geval-sample 100, requires OPENAI_API_KEY).
  3. Table 5 (Human Expert Evaluation & Inter-Annotator Agreement):
     - --export-iaa-sheet: Exports a 30-case stratified blind rating sheet CSV for 2-3 raters.
     - --compute-iaa <csv>: Computes Fleiss' kappa, Cohen's kappa, ICC(2,1),
       Krippendorff's alpha (ordinal), and Pearson r.

Usage (Local Laptop - Phase 1 & Live Demo):
  python NyayaRAG_Reproduction/evaluate_nyayarag_full.py --export-iaa-sheet

Usage (Kaggle GPU - Full Official Table 4 BERTScore + BLANC):
  pip install -q rouge-score nltk sacrebleu bert-score blanc
  python NyayaRAG_Reproduction/evaluate_nyayarag_full.py --bertscore --blanc --max-semantic-n 4770

Usage (Optional G-Eval with OpenAI API):
  OPENAI_API_KEY=sk-... python NyayaRAG_Reproduction/evaluate_nyayarag_full.py --geval --geval-sample 100
"""

from __future__ import annotations

import argparse
import bisect
import csv
import glob
import json
import math
import os
import re
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Exact published Table 3 numbers from ResearchPaper/2508.00709v3.pdf (page 7)
PAPER_TABLE3 = {
    ("single", "casetext_only"):                {"label": "CaseText Only",                   "acc": 62.27, "p": 33.50, "r": 30.88, "f1": 29.45},
    ("single", "casetext_statutes"):            {"label": "CaseText + Statutes",             "acc": 67.07, "p": 45.29, "r": 44.55, "f1": 44.32},
    ("single", "casetext_precedents"):          {"label": "CaseText + Precedents",           "acc": 61.73, "p": 41.92, "r": 41.35, "f1": 40.81},
    ("single", "casetext_similar_cases"):       {"label": "CaseText + Prev. Similar Cases",  "acc": 57.53, "p": 61.34, "r": 61.19, "f1": 57.53},
    ("single", "casetext_statutes_precedents"): {"label": "CaseText + Statutes + Precedents","acc": 64.71, "p": 43.50, "r": 42.98, "f1": 42.78},
    ("single", "facts_only"):                   {"label": "CaseFacts Only",                  "acc": 51.13, "p": 51.36, "r": 51.30, "f1": 50.68},
    ("single", "facts_statutes_precedents"):    {"label": "Facts + Statutes + Precedents",   "acc": 50.58, "p": 33.57, "r": 33.56, "f1": 33.24},
    ("multi", "casetext_only"):                 {"label": "CaseText Only",                   "acc": 53.10, "p": 25.26, "r": 23.95, "f1": 20.81},
    ("multi", "casetext_statutes"):             {"label": "CaseText + Statutes",             "acc": 60.36, "p": 64.22, "r": 64.04, "f1": 60.35},
    ("multi", "casetext_precedents"):           {"label": "CaseText + Precedents",           "acc": 57.53, "p": 61.34, "r": 61.19, "f1": 57.53},
    ("multi", "casetext_similar_cases"):        {"label": "CaseText + Prev. Similar Cases",  "acc": 61.73, "p": 41.92, "r": 41.35, "f1": 57.53},
    ("multi", "casetext_statutes_precedents"):  {"label": "CaseText + Statutes + Precedents","acc": 65.86, "p": 63.94, "r": 63.99, "f1": 63.96},
    ("multi", "facts_only"):                    {"label": "CaseFacts Only",                  "acc": 53.71, "p": 51.18, "r": 51.18, "f1": 51.18},
    ("multi", "facts_statutes_precedents"):     {"label": "Facts + Statutes + Precedents",   "acc": 52.57, "p": 52.01, "r": 52.01, "f1": 52.01},
}

# Exact published Table 4 numbers from ResearchPaper/2508.00709v3.pdf (page 8)
PAPER_TABLE4 = {
    ("single", "casetext_only"):                {"rl": 0.16, "bleu": 0.03, "meteor": 0.18, "bertscore": 0.52, "blanc": 0.08, "geval": 4.17, "expert": 5.2},
    ("single", "casetext_statutes"):            {"rl": 0.17, "bleu": 0.03, "meteor": 0.20, "bertscore": 0.53, "blanc": 0.09, "geval": 4.21, "expert": 5.5},
    ("single", "casetext_precedents"):          {"rl": 0.16, "bleu": 0.03, "meteor": 0.19, "bertscore": 0.51, "blanc": 0.08, "geval": 3.45, "expert": 4.6},
    ("single", "casetext_similar_cases"):       {"rl": 0.16, "bleu": 0.03, "meteor": 0.20, "bertscore": 0.52, "blanc": 0.08, "geval": 3.72, "expert": 4.9},
    ("single", "casetext_statutes_precedents"): {"rl": 0.16, "bleu": 0.03, "meteor": 0.19, "bertscore": 0.52, "blanc": 0.08, "geval": 4.11, "expert": 5.4},
    ("single", "facts_only"):                   {"rl": 0.16, "bleu": 0.02, "meteor": 0.18, "bertscore": 0.52, "blanc": 0.06, "geval": 3.53, "expert": 4.5},
    ("single", "facts_statutes_precedents"):    {"rl": 0.16, "bleu": 0.02, "meteor": 0.18, "bertscore": 0.51, "blanc": 0.06, "geval": 2.97, "expert": 3.9},
    ("multi", "casetext_only"):                 {"rl": 0.16, "bleu": 0.03, "meteor": 0.18, "bertscore": 0.52, "blanc": 0.08, "geval": 4.00, "expert": 5.0},
    ("multi", "casetext_statutes"):             {"rl": 0.17, "bleu": 0.03, "meteor": 0.20, "bertscore": 0.53, "blanc": 0.09, "geval": 4.10, "expert": 5.3},
    ("multi", "casetext_precedents"):           {"rl": 0.16, "bleu": 0.03, "meteor": 0.20, "bertscore": 0.53, "blanc": 0.09, "geval": 3.41, "expert": 4.4},
    ("multi", "casetext_similar_cases"):        {"rl": 0.16, "bleu": 0.03, "meteor": 0.19, "bertscore": 0.52, "blanc": 0.08, "geval": 3.67, "expert": 4.7},
    ("multi", "casetext_statutes_precedents"):  {"rl": 0.16, "bleu": 0.03, "meteor": 0.20, "bertscore": 0.53, "blanc": 0.09, "geval": 3.92, "expert": 5.2},
    ("multi", "facts_only"):                    {"rl": 0.15, "bleu": 0.02, "meteor": 0.17, "bertscore": 0.52, "blanc": 0.08, "geval": 3.74, "expert": 4.6},
    ("multi", "facts_statutes_precedents"):     {"rl": 0.15, "bleu": 0.02, "meteor": 0.19, "bertscore": 0.52, "blanc": 0.07, "geval": 3.08, "expert": 4.1},
}

PIPELINE_ORDER = [
    "casetext_only",
    "casetext_statutes",
    "casetext_precedents",
    "casetext_similar_cases",
    "casetext_statutes_precedents",
    "facts_only",
    "facts_statutes_precedents",
]

# Exact Appendix Table 9 G-Eval prompt from ResearchPaper/2508.00709v3.pdf (page 18)
GEVAL_PROMPT_TEMPLATE = """Instructions:
You are an expert in legal text evaluation. You will be given:
A document description that specifies the intended content of a generated legal explanation.
An actual legal explanation that serves as the reference. A generated legal explanation that
needs to be evaluated. Your task is to assess how well the generated explanation aligns with
the given description while using the actual document as a reference for correctness.
Evaluation Criteria (Unified Score: 1-10)
Your evaluation should be based on the following factors:
Factual Accuracy (50%) - Does the generated document correctly represent the key legal
facts, reasoning, and outcomes from the original document, as expected from the description?
Completeness & Coverage (30%) - Does it include all crucial legal arguments, case details,
and necessary context that the description implies?
Clarity & Coherence (20%) - Is the document well-structured, logically presented,
and legally sound?
Scoring Scale:
1-3 -> Highly inaccurate, major omissions or distortions, poorly structured.
4-6 -> Somewhat accurate but incomplete, missing key legal reasoning or context.
7-9 -> Mostly accurate, well-structured, with minor omissions or inconsistencies.
10 -> Fully aligned with the description, factually accurate, complete, and coherent.
Input Format:
Document Description:
{doc_des}
Original Legal Document (Reference):
{actual_doc}
Generated Legal Document (To Be Evaluated):
{generated_doc}
Output Format:
Strictly provide only a single integer score (1-10) as the response,
with no explanations, comments, or additional text."""

TOKEN_RE = re.compile(r"[a-z0-9]+")


def resolve_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    if (here / "outputs").exists() or (here / "data").exists():
        return here
    return Path("NyayaRAG_Reproduction").resolve()


def parse_strict(txt: str) -> str:
    m = re.search(r"##PREDICTION:\s*([01])", txt)
    return m.group(1) if m else "NA"


def parse_recovered(txt: str) -> str:
    m = re.search(r"##PRED[A-Z_]*:\s*([01])", txt, re.I)
    if m:
        return m.group(1)
    m2 = re.search(r"\bprediction\s*[:\-]\s*([01])\b", txt, re.I)
    if m2:
        return m2.group(1)
    low = txt.lower()
    if "appeal is accepted" in low or "appeal is allowed" in low or "verdict: 1" in low:
        return "1"
    if "appeal is rejected" in low or "appeal is dismissed" in low or "verdict: 0" in low:
        return "0"
    return "NA"


def extract_explanation(txt: str) -> str:
    if not txt:
        return ""
    m = re.search(r"##EXPLAN[A-Z_]*\s*:\s*(.*)", txt, re.I | re.S)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    m2 = re.search(r"explanation\s*:\s*(.*)", txt, re.I | re.S)
    if m2:
        return re.sub(r"\s+", " ", m2.group(1)).strip()
    # Fallback: strip prediction header if present
    cleaned = re.sub(r"##PRED[A-Z_]*\s*:\s*[01]?", "", txt, flags=re.I)
    return re.sub(r"\s+", " ", cleaned).strip()


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    n = len(y_true)
    acc = (tp + tn) / n * 100.0 if n else 0.0
    p1 = tp / (tp + fp) if (tp + fp) else 0.0
    r1 = tp / (tp + fn) if (tp + fn) else 0.0
    f1_1 = 2 * p1 * r1 / (p1 + r1) if (p1 + r1) else 0.0
    p0 = tn / (tn + fn) if (tn + fn) else 0.0
    r0 = tn / (tn + fp) if (tn + fp) else 0.0
    f1_0 = 2 * p0 * r0 / (p0 + r0) if (p0 + r0) else 0.0
    return {
        "n": int(n),
        "acc": round(acc, 2),
        "macro_p": round((p0 + p1) / 2.0 * 100.0, 2),
        "macro_r": round((r0 + r1) / 2.0 * 100.0, 2),
        "macro_f1": round((f1_0 + f1_1) / 2.0 * 100.0, 2),
        "r0": round(r0 * 100.0, 2),
        "r1": round(r1 * 100.0, 2),
    }


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def lcs_length_exact(ref_tokens: list[str], hyp_tokens: list[str]) -> int:
    """Exact LCS length via Hunt-Szymanski patience algorithm (O((n+m) log n) typical)."""
    if not ref_tokens or not hyp_tokens:
        return 0
    # Index positions of tokens in the shorter sequence for speed
    pos_map: dict[str, list[int]] = {}
    for idx, tok in enumerate(ref_tokens):
        pos_map.setdefault(tok, []).append(idx)
    tails: list[int] = []
    for tok in hyp_tokens:
        positions = pos_map.get(tok)
        if not positions:
            continue
        for pos in reversed(positions):
            i = bisect.bisect_left(tails, pos)
            if i == len(tails):
                tails.append(pos)
            else:
                tails[i] = pos
    return len(tails)


def rouge_l_f1(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    if not ref_tokens or not hyp_tokens:
        return 0.0
    lcs = lcs_length_exact(ref_tokens, hyp_tokens)
    if lcs == 0:
        return 0.0
    prec = lcs / len(hyp_tokens)
    rec = lcs / len(ref_tokens)
    return 2.0 * prec * rec / (prec + rec)


def bleu4_sentence(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    """Smoothed sentence BLEU-4 (Papineni et al. 2002 with Method-1 add-1 smoothing for n>=2)."""
    h_len = len(hyp_tokens)
    r_len = len(ref_tokens)
    if h_len == 0 or r_len == 0:
        return 0.0
    log_p_sum = 0.0
    for n in range(1, 5):
        if h_len < n:
            return 0.0
        hyp_ngrams = Counter(tuple(hyp_tokens[i : i + n]) for i in range(h_len - n + 1))
        ref_ngrams = Counter(tuple(ref_tokens[i : i + n]) for i in range(r_len - n + 1))
        overlap = sum(min(cnt, ref_ngrams[ng]) for ng, cnt in hyp_ngrams.items())
        total = h_len - n + 1
        if n == 1:
            if overlap == 0:
                return 0.0
            p_n = overlap / total
        else:
            p_n = (overlap + 1.0) / (total + 1.0)
        log_p_sum += 0.25 * math.log(p_n)
    bp = 1.0 if h_len >= r_len else math.exp(1.0 - r_len / h_len)
    return bp * math.exp(log_p_sum)


def meteor_exact_offline(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    """Banerjee & Lavie (2005) METEOR (exact unigram matching + chunk fragmentation penalty)."""
    if not ref_tokens or not hyp_tokens:
        return 0.0
    ref_positions: dict[str, list[int]] = {}
    for idx, tok in enumerate(ref_tokens):
        ref_positions.setdefault(tok, []).append(idx)
    used_ref: set[int] = set()
    aligned_pairs: list[tuple[int, int]] = []
    for h_idx, tok in enumerate(hyp_tokens):
        for r_idx in ref_positions.get(tok, ()):
            if r_idx not in used_ref:
                used_ref.add(r_idx)
                aligned_pairs.append((h_idx, r_idx))
                break
    m = len(aligned_pairs)
    if m == 0:
        return 0.0
    prec = m / len(hyp_tokens)
    rec = m / len(ref_tokens)
    f_mean = (10.0 * prec * rec) / (rec + 9.0 * prec)
    # Count contiguous chunks where both hyp and ref indices increment by 1
    chunks = 1
    for i in range(1, m):
        prev_h, prev_r = aligned_pairs[i - 1]
        cur_h, cur_r = aligned_pairs[i]
        if not (cur_h == prev_h + 1 and cur_r == prev_r + 1):
            chunks += 1
    penalty = 0.5 * ((chunks / m) ** 3)
    return f_mean * (1.0 - penalty)


def load_reference_summaries(root: Path) -> dict[str, dict[str, str]]:
    """Loads reference summaries (`summarized_text`) for Single and Multi partitions."""
    refs: dict[str, dict[str, str]] = {"single": {}, "multi": {}}

    zip_candidates = [
        root / "data" / "2.CaseText_only.zip",
        root / "data" / ".cache" / "2.CaseText_only.zip",
    ]
    zpath = next((p for p in zip_candidates if p.exists()), None)
    if zpath is not None:
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():
                if "single" in name.lower() and name.endswith(".json"):
                    for row in json.load(z.open(name)):
                        refs["single"][str(row["document_id"])] = str(row.get("summarized_text", ""))
                elif "multi" in name.lower() and name.endswith(".json"):
                    for row in json.load(z.open(name)):
                        refs["multi"][str(row["document_id"])] = str(row.get("summarized_text", ""))

    # Fallback for Single from CSVS/results_chunk_*.csv if zip missing
    if not refs["single"]:
        for p in sorted(glob.glob(str(root / "CSVS" / "results_chunk_*.csv"))):
            df = pd.read_csv(p, dtype=str, keep_default_na=False)
            for doc_id, txt in zip(df["document_id"], df["summarized_text"]):
                refs["single"][str(doc_id)] = str(txt)

    return refs


def find_prediction_csv(outputs_dir: Path, partition: str, config: str) -> Path | None:
    if partition == "single":
        candidates = [
            outputs_dir / f"full14_single_{config}_predictions.csv",
            outputs_dir / f"e10_{config}_predictions.csv",
            outputs_dir / f"e10_single_{config}_predictions.csv",
        ]
    else:
        candidates = [
            outputs_dir / f"full14_multi_{config}_predictions.csv",
            outputs_dir / f"e10_multi_{config}_predictions.csv",
        ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 100:
            return p
    return None


def compute_lexical_metrics(
    hyps: list[str], refs: list[str], use_official: bool = True
) -> dict[str, Any]:
    """Computes ROUGE-L, BLEU-4, METEOR using official libs if installed, else exact pure-Python."""
    backend_notes = []

    # 1. ROUGE-L
    rl_scores = []
    used_official_rouge = False
    if use_official:
        try:
            from rouge_score import rouge_scorer  # type: ignore

            scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
            for h, r in zip(hyps, refs):
                rl_scores.append(scorer.score(r, h)["rougeL"].fmeasure)
            used_official_rouge = True
            backend_notes.append("ROUGE-L:rouge_score")
        except ImportError:
            pass
    if not used_official_rouge:
        for h, r in zip(hyps, refs):
            rl_scores.append(rouge_l_f1(tokenize(r), tokenize(h)))
        backend_notes.append("ROUGE-L:exact_lcs_py")

    # 2. BLEU-4 & METEOR
    bleu_scores = []
    meteor_scores = []
    used_official_nltk = False
    if use_official:
        try:
            from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu  # type: ignore
            from nltk.translate.meteor_score import meteor_score  # type: ignore

            sm = SmoothingFunction().method1
            # Test WordNet availability once
            _ = meteor_score([["test"]], ["test"])
            for h, r in zip(hyps, refs):
                rt, ht = tokenize(r), tokenize(h)
                bleu_scores.append(sentence_bleu([rt], ht, smoothing_function=sm) if (rt and ht) else 0.0)
                meteor_scores.append(meteor_score([rt], ht) if (rt and ht) else 0.0)
            used_official_nltk = True
            backend_notes.append("BLEU/METEOR:nltk")
        except Exception:
            bleu_scores = []
            meteor_scores = []
    if not used_official_nltk:
        for h, r in zip(hyps, refs):
            rt, ht = tokenize(r), tokenize(h)
            bleu_scores.append(bleu4_sentence(rt, ht))
            meteor_scores.append(meteor_exact_offline(rt, ht))
        backend_notes.append("BLEU/METEOR:exact_py")

    return {
        "rouge_l": round(float(np.mean(rl_scores)), 4) if rl_scores else None,
        "bleu": round(float(np.mean(bleu_scores)), 4) if bleu_scores else None,
        "meteor": round(float(np.mean(meteor_scores)), 4) if meteor_scores else None,
        "lexical_backend": "+".join(backend_notes),
    }


def compute_local_minilm_cosine(
    hyps: list[str], refs: list[str], model_dir: Path, max_n: int = 4770
) -> float | None:
    """Computes mean cosine similarity via locally cached all-MiniLM-L6-v2 (transparently labeled)."""
    if not model_dir.exists():
        return None
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError:
        return None
    n = min(len(hyps), max_n)
    if n == 0:
        return None
    if not hasattr(compute_local_minilm_cosine, "_model"):
        compute_local_minilm_cosine._model = SentenceTransformer(str(model_dir), local_files_only=True)
        compute_local_minilm_cosine._ref_cache = {}
    model = compute_local_minilm_cosine._model
    ref_key = (n, refs[0][:64] if refs else "")
    if ref_key not in compute_local_minilm_cosine._ref_cache:
        compute_local_minilm_cosine._ref_cache[ref_key] = model.encode(
            refs[:n], batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
    emb_r = compute_local_minilm_cosine._ref_cache[ref_key]
    emb_h = model.encode(hyps[:n], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    sims = np.sum(emb_h * emb_r, axis=1)
    return round(float(np.mean(sims)), 4)


def compute_official_bertscore(hyps: list[str], refs: list[str], max_n: int = 4770) -> float | None:
    try:
        from bert_score import score as bert_score_fn  # type: ignore
    except ImportError:
        return None
    import torch

    n = min(len(hyps), max_n)
    if n == 0:
        return None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, f1 = bert_score_fn(
        hyps[:n],
        refs[:n],
        lang="en",
        device=device,
        batch_size=64 if device == "cuda" else 16,
        verbose=False,
    )
    return round(float(f1.mean().item()), 4)


def compute_official_blanc(hyps: list[str], refs: list[str], max_n: int = 500) -> float | None:
    try:
        from blanc import BlancHelp  # type: ignore
    except ImportError:
        return None
    import torch

    n = min(len(hyps), max_n)
    if n == 0:
        return None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    blanc = BlancHelp(device=device, inference_batch_size=64 if device == "cuda" else 16)
    scores = blanc.eval_pairs(refs[:n], hyps[:n])
    return round(float(np.mean(scores)), 4)


def compute_geval_openai(
    doc_ids: list[str],
    hyps: list[str],
    refs: list[str],
    pipeline_label: str,
    cache_path: Path,
    sample_n: int = 100,
    model_name: str = "gpt-4o-mini",
) -> dict[str, Any] | None:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        return None

    client = OpenAI(api_key=api_key)
    cache: dict[str, int] = {}
    if cache_path.exists():
        cdf = pd.read_csv(cache_path, dtype=str, keep_default_na=False)
        for d, s in zip(cdf["document_id"], cdf["geval_score"]):
            if s.isdigit():
                cache[d] = int(s)

    rng = np.random.default_rng(42)
    idx = np.arange(len(doc_ids))
    if len(idx) > sample_n:
        idx = np.sort(rng.choice(idx, size=sample_n, replace=False))

    doc_des = (
        f"A concise, legally grounded judicial explanation justifying the appellate verdict "
        f"(accepted or rejected) under the NyayaRAG '{pipeline_label}' context pipeline."
    )

    write_header = not cache_path.exists()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["document_id", "geval_score", "raw_response"])
        for i in idx:
            did = doc_ids[i]
            if did in cache:
                continue
            prompt = GEVAL_PROMPT_TEMPLATE.format(
                doc_des=doc_des,
                actual_doc=" ".join(refs[i].split()[:600]),
                generated_doc=" ".join(hyps[i].split()[:450]),
            )
            resp = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=8,
            )
            raw = (resp.choices[0].message.content or "").strip()
            m = re.search(r"\b(10|[1-9])\b", raw)
            if m:
                sc = int(m.group(1))
                cache[did] = sc
                writer.writerow([did, sc, raw])
                f.flush()

    used_scores = [cache[doc_ids[i]] for i in idx if doc_ids[i] in cache]
    if not used_scores:
        return None
    return {
        "mean": round(float(np.mean(used_scores)), 2),
        "std": round(float(np.std(used_scores, ddof=1)), 2) if len(used_scores) > 1 else 0.0,
        "n": len(used_scores),
        "model": model_name,
    }


def export_iaa_sheet(
    outputs_dir: Path, refs: dict[str, dict[str, str]], out_csv: Path, per_pipeline: int = 8
) -> int:
    """Exports a clean stratified 1-10 human rating sheet for Table 5 IAA computation."""
    rows = []
    rng = np.random.default_rng(42)
    idx_counter = 1
    for part in ("single", "multi"):
        for cfg in PIPELINE_ORDER:
            p = find_prediction_csv(outputs_dir, part, cfg)
            if p is None:
                continue
            df = pd.read_csv(p, dtype=str, keep_default_na=False)
            ref_map = refs.get(part, {})
            valid_idx = [
                idx for idx, did in enumerate(df["document_id"])
                if len(ref_map.get(str(did), "").split()) >= 30
            ]
            if not valid_idx:
                continue
            sample_k = min(per_pipeline, len(valid_idx))
            chosen = np.sort(rng.choice(valid_idx, size=sample_k, replace=False))
            for i in chosen:
                r = df.iloc[i]
                did = str(r["document_id"])
                rows.append(
                    {
                        "sample_id": idx_counter,
                        "partition": part,
                        "pipeline": cfg,
                        "document_id": did,
                        "y_true": r.get("y_true", ""),
                        "pred_recovered": parse_recovered(r.get("llama31_pred", "")),
                        "reference_summary": refs.get(part, {}).get(did, "")[:1500],
                        "generated_explanation": extract_explanation(r.get("llama31_pred", "")),
                        "rater1_score_1to10": "",
                        "rater2_score_1to10": "",
                        "rater3_score_1to10": "",
                    }
                )
                idx_counter += 1
    if not rows:
        return 0
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")
    return len(rows)


def compute_table5_iaa(iaa_csv: Path) -> dict[str, Any]:
    """Computes Fleiss' kappa, Cohen's kappa, ICC(2,1), Krippendorff's alpha, and Pearson r."""
    from scipy.stats import pearsonr
    from sklearn.metrics import cohen_kappa_score

    df = pd.read_csv(iaa_csv)
    rater_cols = [c for c in df.columns if c.startswith("rater") and "score" in c]
    if len(rater_cols) < 2:
        raise ValueError(f"Expected >= 2 rater score columns (rater*_score_*), found: {rater_cols}")

    results: dict[str, Any] = {}
    groups = [("ALL", df)] + [(f"{p}:{c}", g) for (p, c), g in df.groupby(["partition", "pipeline"])]

    for gname, gdf in groups:
        sub = gdf[rater_cols].apply(pd.to_numeric, errors="coerce").dropna()
        if len(sub) < 3:
            continue
        mat = sub.to_numpy(dtype=float)  # shape (N_items, k_raters)
        n_items, k = mat.shape

        # 1. Mean pairwise Cohen's kappa & Pearson r
        ck_list, pr_list = [], []
        for a in range(k):
            for b in range(a + 1, k):
                xa, xb = mat[:, a].astype(int), mat[:, b].astype(int)
                ck_list.append(float(cohen_kappa_score(xa, xb)))
                if np.std(xa) > 0 and np.std(xb) > 0:
                    pr_list.append(float(pearsonr(xa, xb)[0]))

        # 2. Fleiss' kappa on integer rating categories 1..10
        cats = sorted(set(mat.astype(int).flatten().tolist()))
        counts = np.zeros((n_items, len(cats)), dtype=float)
        for ci, cat in enumerate(cats):
            counts[:, ci] = np.sum(mat.astype(int) == cat, axis=1)
        p_j = np.sum(counts, axis=0) / (n_items * k)
        p_i = (np.sum(counts * counts, axis=1) - k) / (k * (k - 1))
        p_bar = float(np.mean(p_i))
        p_e = float(np.sum(p_j * p_j))
        fleiss_k = (p_bar - p_e) / (1.0 - p_e) if (1.0 - p_e) > 1e-12 else 0.0

        # 3. ICC(2,1) - two-way random effects, absolute agreement, single rater
        grand_mean = np.mean(mat)
        row_means = np.mean(mat, axis=1, keepdims=True)
        col_means = np.mean(mat, axis=0, keepdims=True)
        ssr = k * float(np.sum((row_means - grand_mean) ** 2))
        ssc = n_items * float(np.sum((col_means - grand_mean) ** 2))
        sse = float(np.sum((mat - row_means - col_means + grand_mean) ** 2))
        msr = ssr / (n_items - 1)
        msc = ssc / (k - 1)
        mse = sse / ((n_items - 1) * (k - 1))
        denom = msr + (k - 1) * mse + k * (msc - mse) / n_items
        icc_2_1 = (msr - mse) / denom if abs(denom) > 1e-12 else 0.0

        # 4. Krippendorff's alpha (interval metric on 1..10 ratings)
        do_num = 0.0
        for i in range(n_items):
            for a in range(k):
                for b in range(k):
                    if a != b:
                        do_num += (mat[i, a] - mat[i, b]) ** 2
        d_o = do_num / (n_items * k * (k - 1))
        vals = mat.flatten()
        n_tot = len(vals)
        d_e = float(2.0 * np.var(vals) * n_tot / max(1, n_tot - 1))
        kripp_alpha = 1.0 - (d_o / d_e) if d_e > 1e-12 else 0.0

        results[gname] = {
            "n_items": int(n_items),
            "n_raters": int(k),
            "mean_score": round(float(np.mean(mat)), 2),
            "fleiss_kappa": round(float(fleiss_k), 3),
            "cohen_kappa": round(float(np.mean(ck_list)), 3) if ck_list else None,
            "icc_2_1": round(float(icc_2_1), 3),
            "krippendorff_alpha": round(float(kripp_alpha), 3),
            "pearson_r": round(float(np.mean(pr_list)), 3) if pr_list else None,
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified NyayaRAG Table 3 + Table 4 + Table 5 Evaluator")
    ap.add_argument("--outputs-dir", default=None, help="Directory with prediction CSVs")
    ap.add_argument("--bertscore", action="store_true", help="Compute official BERTScore (requires bert_score)")
    ap.add_argument("--blanc", action="store_true", help="Compute official BLANC (requires blanc)")
    ap.add_argument("--no-local-semantic", action="store_true", help="Skip cached local MiniLM cosine similarity")
    ap.add_argument("--max-semantic-n", type=int, default=4770, help="Max cases for semantic/BERTScore/BLANC")
    ap.add_argument("--geval", action="store_true", help="Compute G-Eval via OpenAI gpt-4o-mini (Table 9 prompt)")
    ap.add_argument("--geval-sample", type=int, default=100, help="Stratified sample size per pipeline for G-Eval")
    ap.add_argument("--export-iaa-sheet", action="store_true", help="Export 30+ case blind human rating CSV")
    ap.add_argument("--compute-iaa", default=None, help="Compute Table 5 IAA from a completed rating CSV")
    ap.add_argument("--report-out", default=None, help="Path for JSON summary report")
    args = ap.parse_args()

    root = resolve_repo_root()
    outputs_dir = Path(args.outputs_dir) if args.outputs_dir else (root / "outputs")
    report_out = Path(args.report_out) if args.report_out else (outputs_dir / "nyayarag_full_table3_table4_report.json")

    if args.compute_iaa:
        iaa = compute_table5_iaa(Path(args.compute_iaa))
        print("\n=== TABLE 5: INTER-ANNOTATOR AGREEMENT (IAA) ===")
        print(json.dumps(iaa, indent=2))
        iaa_out = outputs_dir / "nyayarag_table5_iaa_report.json"
        iaa_out.write_text(json.dumps(iaa, indent=2), encoding="utf-8")
        print(f"Saved IAA report -> {iaa_out}")
        return

    t0 = time.time()
    refs = load_reference_summaries(root)
    minilm_dir = root / "data" / ".cache" / "all_minilm_l6_v2"

    if args.export_iaa_sheet:
        sheet_path = outputs_dir / "table5_human_rating_sheet.csv"
        n_rows = export_iaa_sheet(outputs_dir, refs, sheet_path, per_pipeline=8)
        print(f"[Table 5] Exported human rating sheet ({n_rows} samples) -> {sheet_path}")

    table3_rows = []
    table4_rows = []
    completed_count = 0

    for part in ("single", "multi"):
        for cfg in PIPELINE_ORDER:
            paper3 = PAPER_TABLE3[(part, cfg)]
            paper4 = PAPER_TABLE4[(part, cfg)]
            csv_path = find_prediction_csv(outputs_dir, part, cfg)

            if csv_path is None:
                table3_rows.append(
                    {
                        "partition": part,
                        "config": cfg,
                        "label": paper3["label"],
                        "status": "PENDING",
                        "csv": None,
                        "paper": paper3,
                        "reproduced_recovered": None,
                        "reproduced_strict_na0": None,
                    }
                )
                table4_rows.append(
                    {
                        "partition": part,
                        "config": cfg,
                        "label": paper3["label"],
                        "status": "PENDING",
                        "paper": paper4,
                        "reproduced": None,
                    }
                )
                continue

            completed_count += 1
            df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
            y_valid_mask = df["y_true"].isin(["0", "1"]).to_numpy()
            df_eval = df[y_valid_mask].copy().reset_index(drop=True)
            y_true = df_eval["y_true"].astype(int).to_numpy()

            p_strict = df_eval["llama31_pred"].apply(parse_strict)
            p_rec = df_eval["llama31_pred"].apply(parse_recovered)
            malformed_pct = round(float((~p_strict.isin(["0", "1"])).mean() * 100.0), 2)
            unrecovered_pct = round(float((~p_rec.isin(["0", "1"])).mean() * 100.0), 2)

            m_strict_na0 = compute_classification_metrics(
                y_true, np.array([int(x) if x in ("0", "1") else 0 for x in p_strict])
            )
            m_rec = compute_classification_metrics(
                y_true, np.array([int(x) if x in ("0", "1") else 0 for x in p_rec])
            )

            table3_rows.append(
                {
                    "partition": part,
                    "config": cfg,
                    "label": paper3["label"],
                    "status": "DONE",
                    "csv": csv_path.name,
                    "n_rows": int(len(df)),
                    "n_binary_eval": int(len(df_eval)),
                    "strict_malformed_pct": malformed_pct,
                    "unrecovered_pct": unrecovered_pct,
                    "paper": paper3,
                    "reproduced_recovered": m_rec,
                    "reproduced_strict_na0": m_strict_na0,
                }
            )

            # Table 4 explanation metrics on cases with matched reference summary
            ref_map = refs.get(part, {})
            doc_ids, hyps, ref_txts = [], [], []
            for did, raw_pred in zip(df["document_id"], df["llama31_pred"]):
                rtxt = ref_map.get(str(did), "")
                if not rtxt:
                    continue
                doc_ids.append(str(did))
                hyps.append(extract_explanation(raw_pred))
                ref_txts.append(rtxt)

            word_lens = [len(h.split()) for h in hyps]
            trunc_rate = round(
                float(np.mean([not bool(re.search(r"[.!?][\"'\)]?\s*$", h)) for h in hyps]) * 100.0), 1
            ) if hyps else 0.0

            lex = compute_lexical_metrics(hyps, ref_txts, use_official=True)
            minilm_cos = (
                None
                if args.no_local_semantic
                else compute_local_minilm_cosine(hyps, ref_txts, minilm_dir, max_n=args.max_semantic_n)
            )
            bscore = (
                compute_official_bertscore(hyps, ref_txts, max_n=args.max_semantic_n)
                if args.bertscore
                else None
            )
            blanc_sc = (
                compute_official_blanc(hyps, ref_txts, max_n=min(args.max_semantic_n, 1000))
                if args.blanc
                else None
            )
            geval_res = (
                compute_geval_openai(
                    doc_ids,
                    hyps,
                    ref_txts,
                    f"{part}/{paper3['label']}",
                    outputs_dir / f"geval_cache_{part}_{cfg}.csv",
                    sample_n=args.geval_sample,
                )
                if args.geval
                else None
            )

            table4_rows.append(
                {
                    "partition": part,
                    "config": cfg,
                    "label": paper3["label"],
                    "status": "DONE",
                    "n_matched_refs": len(hyps),
                    "avg_expl_words": round(float(np.mean(word_lens)), 1) if word_lens else 0.0,
                    "mid_sentence_trunc_pct": trunc_rate,
                    "paper": paper4,
                    "reproduced": {
                        "rouge_l": lex["rouge_l"],
                        "bleu": lex["bleu"],
                        "meteor": lex["meteor"],
                        "lexical_backend": lex["lexical_backend"],
                        "bertscore_official": bscore,
                        "semsim_minilm_l6_v2": minilm_cos,
                        "blanc_official": blanc_sc,
                        "geval_gpt4o_mini": geval_res,
                    },
                }
            )

    # Print crisp terminal tables for live Professor verification
    print("=" * 108)
    print(f"NYAYARAG 100% EXECUTION AUDIT -- TABLE 3 (COMPLETED: {completed_count}/14 PIPELINES)")
    print("=" * 108)
    print(
        f"{'Part':<6} | {'Pipeline':<32} | {'Status':<7} | {'Paper Acc/F1':<13} | "
        f"{'Our E10 Acc/F1':<15} | {'Mac-P / Mac-R':<14} | {'n':>5}"
    )
    print("-" * 108)
    for row in table3_rows:
        p3 = row["paper"]
        p_str = f"{p3['acc']:5.2f}/{p3['f1']:5.2f}"
        if row["status"] == "DONE":
            m = row["reproduced_recovered"]
            o_str = f"{m['acc']:5.2f}/{m['macro_f1']:5.2f}"
            pr_str = f"{m['macro_p']:5.2f}/{m['macro_r']:5.2f}"
            n_str = str(m["n"])
        else:
            o_str = "PENDING"
            pr_str = "-"
            n_str = "-"
        print(
            f"{row['partition']:<6} | {row['label']:<32} | {row['status']:<7} | "
            f"{p_str:<13} | {o_str:<15} | {pr_str:<14} | {n_str:>5}"
        )

    print("\n" + "=" * 114)
    print("NYAYARAG 100% EXECUTION AUDIT -- TABLE 4 (EXPLANATION QUALITY METRICS)")
    print("=" * 114)
    print(
        f"{'Part':<6} | {'Pipeline':<28} | {'Words':>5} | {'RL(P/O)':<11} | {'BLEU(P/O)':<11} | "
        f"{'MET(P/O)':<11} | {'MiniLM':>6} | {'BERTSc':>6} | {'BLANC':>6} | {'GEval':>5}"
    )
    print("-" * 114)
    for row in table4_rows:
        if row["status"] != "DONE":
            continue
        p4 = row["paper"]
        r4 = row["reproduced"]
        rl_s = f"{p4['rl']:.2f}/{r4['rouge_l']:.2f}"
        bl_s = f"{p4['bleu']:.2f}/{r4['bleu']:.2f}"
        me_s = f"{p4['meteor']:.2f}/{r4['meteor']:.2f}"
        ml_s = f"{r4['semsim_minilm_l6_v2']:.2f}" if r4["semsim_minilm_l6_v2"] is not None else "N/A"
        bs_s = f"{r4['bertscore_official']:.2f}" if r4["bertscore_official"] is not None else "GPU*"
        bn_s = f"{r4['blanc_official']:.2f}" if r4["blanc_official"] is not None else "GPU*"
        gv_s = f"{r4['geval_gpt4o_mini']['mean']:.2f}" if r4["geval_gpt4o_mini"] is not None else "API*"
        print(
            f"{row['partition']:<6} | {row['label'][:28]:<28} | {row['avg_expl_words']:5.1f} | "
            f"{rl_s:<11} | {bl_s:<11} | {me_s:<11} | {ml_s:>6} | {bs_s:>6} | {bn_s:>6} | {gv_s:>5}"
        )
    print("-" * 114)
    print("* GPU* = run with --bertscore --blanc on Kaggle GPU (pip install bert-score blanc).")
    print("* API* = run with --geval and OPENAI_API_KEY set (gpt-4o-mini, Appendix Table 9 prompt).")
    print("* MiniLM = transparent local all-MiniLM-L6-v2 cosine similarity (distinct from official BERTScore).")

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "completed_pipelines": completed_count,
        "total_pipelines": 14,
        "table3": table3_rows,
        "table4": table4_rows,
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full Table 3 + Table 4 report -> {report_out} (elapsed {report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
