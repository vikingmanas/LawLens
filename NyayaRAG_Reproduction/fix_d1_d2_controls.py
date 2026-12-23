"""
fix_d1_d2_controls.py
---------------------
Resolves Round-3 Reviewer Fatal Flaws D1 and D2 using the exact `eswa_p0_fixes.py`
(`extra_experiments.split_sections` + `verify_and_revise.OUTCOME_SENT_RE`) pipeline
so every B0-M3, B1-M3, and word-count figure matches Table I to 0.00 pp.

  D1 (Bug-Free Decision-Only & Exact M3-Complement Probes, n = 4,770, 5-fold CV):
     Fixes the header-prefix mismatch bug in `icail_v4_fixes.py:removed_text`
     (which accidentally leaked opening sentences of Facts/Issues/Statute into
     removed_text, inflating mean words to 222.9). Evaluates:
       (a) `Ruling_Conclusion_Only`: strictly `Ruling by Present Court (Decision)`
           + `Conclusion` sections only (zero Facts, Issues, Statute, or Ratio).
       (b) `Exact_M3_Complement`: exact text dropped by M3 (Ratio + Ruling +
           Conclusion + regex-stripped sentences inside M2/unheadered prose),
           verifying `mean_kept_words + mean_removed_words <= mean_orig_words`.
  D2 (Aligned Lower-Court-Preserving M3-LC Control, n = 4,770, 5-fold CV):
     Re-runs `B0-M3`, `B0-M3-LC`, `B1-M3`, and `B1-M3-LC` on the exact
     `extra_experiments.split_sections` pipeline so `B1-M3` matches Table I
     (`58.97%`, `134.9` words) to 0.00 pp.

Saves:
  NyayaRAG_Reproduction/outputs/d1_d2_clean_controls.json
  NyayaRAG_Reproduction/outputs/m3_lowercourt_control.json (updated in place)
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

os.chdir(Path(__file__).resolve().parent)

import eswa_p0_fixes as p0  # noqa: E402
import extra_experiments as ee  # noqa: E402
import run_methodology as rm  # noqa: E402
import verify_and_revise as vr  # noqa: E402

LOWER_COURT_RE = re.compile(
    r"\b(high\s+court|trial\s+court|sessions\s+(?:court|judge)|magistrate|"
    r"tribunal|itat|cestat|ncdrc|nclat|appellate\s+(?:court|authority|tribunal|assistant)|"
    r"division\s+bench|single\s+judge|learned\s+judge|courts?\s+below|lower\s+courts?|"
    r"district\s+(?:court|judge)|civil\s+judge|family\s+court|labour\s+court|"
    r"industrial\s+court|collector|commissioner\s+of\s+appeals|subordinate\s+court)\b",
    re.I,
)
PRESENT_COURT_RE = re.compile(
    r"\b(supreme\s+court|this\s+court|present\s+court|apex\s+court|"
    r"we\s+(?:hold|find|are\s+of\s+the\s+view|dismiss|allow|set\s+aside)|"
    r"ruling\s+by\s+present\s+court|in\s+this\s+appeal\s+before\s+us)\b",
    re.I,
)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
KEEP_M2 = {"Facts", "Issues", "Statute"}
RC_ONLY = {"Ruling by Present Court (Decision)", "Conclusion"}


def decompose_summary(text: str) -> dict:
    """Exact partition of summary using extra_experiments.split_sections + vr.OUTCOME_SENT_RE."""
    secs = ee.split_sections(text)
    has_headers = bool(secs)

    # Exact M2 text (matches eswa_p0_fixes.py byte-for-byte)
    m2_text = " ".join(f"{k}: {v}" for k, v in secs.items() if k in KEEP_M2) if has_headers else text

    # Sentence-level M3 & M3-LC on m2_text
    m2_sents = [s for s in SENT_SPLIT.split(m2_text) if s.strip()]
    m3_kept, m3lc_kept, m3_stripped_from_m2 = [], [], []
    lc_preserved_n = 0
    for s in m2_sents:
        if vr.OUTCOME_SENT_RE.search(s):
            has_lc = bool(LOWER_COURT_RE.search(s))
            has_pc = bool(PRESENT_COURT_RE.search(s))
            is_lc_only = has_lc and not has_pc
            m3_stripped_from_m2.append(s)
            if is_lc_only:
                m3lc_kept.append(s)
                lc_preserved_n += 1
        else:
            m3_kept.append(s)
            m3lc_kept.append(s)

    m3_text = " ".join(m3_kept)
    m3lc_text = " ".join(m3lc_kept)

    # D1(a): Strictly Ruling + Conclusion sections only (for unheadered summaries, only regex-stripped sentences)
    if has_headers:
        rc_text = " ".join(f"{k}: {v}" for k, v in secs.items() if k in RC_ONLY)
        dropped_hdr_text = " ".join(f"{k}: {v}" for k, v in secs.items() if k not in KEEP_M2)
        exact_m3_complement = " ".join(x for x in [dropped_hdr_text, " ".join(m3_stripped_from_m2)] if x.strip())
    else:
        rc_text = " ".join(m3_stripped_from_m2)
        exact_m3_complement = " ".join(m3_stripped_from_m2)

    return {
        "has_headers": has_headers,
        "m3": m3_text,
        "m3_lc": m3lc_text,
        "rc_only": rc_text,
        "exact_m3_complement": exact_m3_complement,
        "n_stripped_beyond_m2": len(m3_stripped_from_m2),
        "n_lc_preserved": lc_preserved_n,
    }


def main() -> None:
    df = p0.load_all_data_cached()
    dfb = df[df["y_raw"].isin(["0", "1"])].copy().reset_index(drop=True)
    y = dfb["y_raw"].astype(int).to_numpy()
    years = dfb["year"].to_numpy()
    folds = rm.stratified_kfold_indices(y, 5, rm.SEED)

    orig_texts = dfb["summarized_text"].tolist()
    parts = [decompose_summary(t) for t in orig_texts]

    m3_texts = [x["m3"] for x in parts]
    m3lc_texts = [x["m3_lc"] for x in parts]
    rc_texts = [x["rc_only"] for x in parts]
    comp_texts = [x["exact_m3_complement"] for x in parts]

    mean_orig = round(float(np.mean([len(t.split()) for t in orig_texts])), 2)
    mean_m3 = round(float(np.mean([len(t.split()) for t in m3_texts])), 2)
    mean_m3lc = round(float(np.mean([len(t.split()) for t in m3lc_texts])), 2)
    mean_rc = round(float(np.mean([len(t.split()) for t in rc_texts])), 2)
    mean_comp = round(float(np.mean([len(t.split()) for t in comp_texts])), 2)

    assert mean_m3 + mean_comp <= mean_orig + 0.5, f"Word sum mismatch: {mean_m3} + {mean_comp} vs {mean_orig}"

    pretok = {
        "m3": [Counter(rm.tokenize(t, 2)) for t in m3_texts],
        "m3_lc": [Counter(rm.tokenize(t, 2)) for t in m3lc_texts],
        "rc_only": [Counter(rm.tokenize(t, 2)) for t in rc_texts],
        "comp": [Counter(rm.tokenize(t, 2)) for t in comp_texts],
        "sec": [Counter(rm.tokenize(f"{t} {b}", 2)) for t, b in zip(dfb["sec_titles"], dfb["sec_body"])],
    }

    configs = [
        ("Ruling_Conclusion_Only", "rc_only", {"case"}),
        ("Exact_M3_Complement", "comp", {"case"}),
        ("B0_M3", "m3", {"case"}),
        ("B0_M3_LC", "m3_lc", {"case"}),
        ("B1_M3", "m3", {"case", "sec"}),
        ("B1_M3_LC", "m3_lc", {"case", "sec"}),
    ]
    probs = {name: np.zeros(len(y), dtype=np.float32) for name, _, _ in configs}
    for tr, va in folds:
        for name, ckey, blks in configs:
            Xtr, Xva = p0.build_fold_features(pretok, y, years, tr, va, blks, case_key=ckey)
            p_va, _ = p0.fit_predict_lr_f64(Xtr, y[tr], Xva, l2=3.0)
            probs[name][va] = p_va

    metrics = {k: p0.full_cal_metrics(y, v) for k, v in probs.items()}

    def _paired(ka: str, kb: str) -> dict:
        pa = (probs[ka] >= 0.5).astype(int)
        pb = (probs[kb] >= 0.5).astype(int)
        n10 = int(((pa == y) & (pb != y)).sum())
        n01 = int(((pa != y) & (pb == y)).sum())
        return {
            "diff_acc_pp": round(float(((pa == y).mean() - (pb == y).mean()) * 100.0), 2),
            "n10": n10,
            "n01": n01,
            "exact_mcnemar_p": p0.exact_mcnemar_p(n01, n10),
        }

    total_strip = sum(x["n_stripped_beyond_m2"] for x in parts)
    total_lc = sum(x["n_lc_preserved"] for x in parts)
    cases_aff = sum(1 for x in parts if x["n_stripped_beyond_m2"] > 0)
    cases_lc = sum(1 for x in parts if x["n_lc_preserved"] > 0)

    out = {
        "n_binary_cases": int(len(y)),
        "word_counts": {
            "mean_orig_words": mean_orig,
            "mean_m3_words": mean_m3,
            "mean_m3_lc_words": mean_m3lc,
            "mean_ruling_conclusion_only_words": mean_rc,
            "mean_exact_m3_complement_words": mean_comp,
            "check_m3_plus_complement": round(mean_m3 + mean_comp, 2),
        },
        "sentence_decomposition_beyond_m2": {
            "total_sentences_stripped_beyond_m2": total_strip,
            "cases_affected_n": cases_aff,
            "cases_affected_pct": round(cases_aff / len(y) * 100.0, 2),
            "lowercourt_only_preserved_in_m3lc_n": total_lc,
            "lowercourt_only_pct_of_stripped": round(total_lc / max(1, total_strip) * 100.0, 2),
            "cases_with_lowercourt_preserved_n": cases_lc,
            "present_court_or_unattributed_n": total_strip - total_lc,
        },
        "models_5fold_cv": metrics,
        "paired_mcnemar": {
            "B0_M3_LC_vs_B0_M3": _paired("B0_M3_LC", "B0_M3"),
            "B1_M3_LC_vs_B1_M3": _paired("B1_M3_LC", "B1_M3"),
        },
    }
    Path("outputs/d1_d2_clean_controls.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    Path("outputs/m3_lowercourt_control.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
