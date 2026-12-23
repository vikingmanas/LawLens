"""Strict chronological same-cohort comparison: Facts-only TF-IDF vs E10 Llama."""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import run_methodology as rm
import eswa_p0_fixes as exact

def mcnemar(a, b):
    n = a + b
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a,b)+1)) / 2**n)

def main():
    df = exact.load_all_data_cached()
    df = df[df.y_raw.astype(str).isin(("0", "1"))].copy().reset_index(drop=True)
    df["y_true"] = df.y_raw.astype(int)
    # Match the audited strict temporal protocol: train <=2005, validation 2006–2012, test >=2013.
    year = df.year.astype(int).to_numpy()
    tr = np.flatnonzero(year <= 2005)
    va = np.flatnonzero((year >= 2006) & (year <= 2012))
    te = np.flatnonzero(year >= 2013)
    y = df.y_true.to_numpy(dtype=int)
    facts = [rm.Counter(rm.tokenize(t, 2)) for t in df.facts.fillna("").astype(str).tolist()]
    pretok = {"facts": facts}
    Xtr, Xte = exact.build_fold_features(pretok, y, year, tr, te, {"case"}, "facts", False, True, "llm")
    prob, _ = exact.fit_predict_lr_f64(Xtr, y[tr], Xte, l2=3.0)
    own = (prob >= 0.5).astype(int)
    e10 = pd.read_csv(ROOT / "outputs/e10_facts_only_predictions.csv", dtype=str, keep_default_na=False)
    e10["pred"] = e10.llama31_pred.map(rm.parse_recovered).map(lambda v: int(v) if v in ("0", "1") else 0)
    subset = df.iloc[te][["document_id", "y_true"]].copy()
    subset["year"] = year[te]; subset["our_pred"] = own; subset["our_prob"] = prob
    subset = subset.merge(e10[["document_id", "pred"]].rename(columns={"pred":"e10_pred"}), on="document_id", validate="one_to_one")
    yt, p1, p0 = (subset[c].to_numpy(dtype=int) for c in ("y_true", "our_pred", "e10_pred"))
    met1, met0 = rm.compute_metrics(yt, p1), rm.compute_metrics(yt, p0)
    c1, c0 = p1 == yt, p0 == yt
    rng = np.random.default_rng(2026); da=[]; df1=[]
    for _ in range(10000):
        ix = rng.integers(0, len(yt), size=len(yt))
        da.append(100*(c1[ix].mean()-c0[ix].mean()))
        df1.append(rm.compute_metrics(yt[ix], p1[ix])["macro_f1"]-rm.compute_metrics(yt[ix], p0[ix])["macro_f1"])
    a, b = int(np.sum(c1 & ~c0)), int(np.sum(c0 & ~c1))
    report = {
      "protocol": "train years <=2005; validation years 2006-2012 unused for fitting/threshold; held-out test years >=2013; same binary cases, facts field only",
      "n_train": int(len(tr)), "n_validation_reserved": int(len(va)), "n_test": int(len(subset)),
      "test_year_min_max": [int(subset.year.min()), int(subset.year.max())],
      "test_accepted_prevalence_pct": round(100*float(yt.mean()),2),
      "our_facts_tfidf_logistic": met1,
      "nyayarag_repaired_e10_facts_only": met0,
      "accuracy_difference_pp": round(met1["acc"]-met0["acc"],2),
      "macro_f1_difference_pp": round(met1["macro_f1"]-met0["macro_f1"],2),
      "paired_bootstrap_95_ci_accuracy_difference_pp": [round(float(x),2) for x in np.percentile(da,[2.5,97.5])],
      "paired_bootstrap_95_ci_macro_f1_difference_pp": [round(float(x),2) for x in np.percentile(df1,[2.5,97.5])],
      "our_only_correct": a, "e10_only_correct": b, "mcnemar_exact_two_sided_p": mcnemar(a,b),
      "limitations": ["NyayaRAG baseline is our repaired greedy 4-bit E10 inference, not the paper's published number.", "Facts field contains documented residual outcome cues; this is not certified leakage-free.", "No hyperparameter or threshold tuning on the test cohort; fixed l2=3 and threshold=0.5."],
    }
    out=ROOT/"outputs/facts_temporal_fair_comparison.json"
    out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    subset.to_csv(ROOT/"outputs/facts_temporal_paired_predictions.csv",index=False)
    print(json.dumps(report,indent=2))
if __name__ == "__main__": main()
