"""
n05_census.py
-------------
Step 9: Multi-Benchmark Decision Leakage Index (DLI) Census across LJP corpora.
Computes DLI (with 95% bootstrap CIs), document leak prevalence, keyword and
converged probe drops, and Spearman/Pearson rank correlation across datasets,
exporting `census.csv`, `census.json`, and `census.tex`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from leakaudit.core import (  # noqa: E402
    DispositionKB,
    OutcomeSentenceDetector,
    compute_dli,
    load_dataset,
    mask_documents_batch,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--scorer", choices=["rules", "tfidf", "bert"], default="tfidf")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--mask-root", default=None, help="Optional folder containing mask_<dataset>/masked_texts.csv")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    kb = DispositionKB()
    det = OutcomeSentenceDetector(mode=args.scorer, kb=kb, model_dir=args.model_dir)

    rows = []
    for dname in args.datasets:
        try:
            df = load_dataset(dname)
        except Exception as exc:
            print(f"Skipping {dname}: {exc}")
            continue

        y = df["label"].to_numpy()
        raw_texts = df["text"].astype(str).tolist()

        # Reuse precomputed masked_texts.csv if available
        cached_csv = Path(args.mask_root) / f"mask_{dname}" / "masked_texts.csv" if args.mask_root else None
        col_name = f"text__OSD_{args.scorer}"
        flag_col = f"leak_flag__{args.scorer}"
        dens_col = f"leak_density__{args.scorer}"
        if cached_csv and cached_csv.exists():
            mdf = pd.read_csv(cached_csv, keep_default_na=False)
            if col_name in mdf.columns and dens_col in mdf.columns and len(mdf) == len(df):
                masked_texts = mdf[col_name].astype(str).tolist()
                any_flags = mdf[flag_col].astype(int).to_numpy() if flag_col in mdf.columns else np.zeros(len(df), dtype=int)
                doc_dens = mdf[dens_col].astype(float).to_numpy()
            else:
                cached_csv = None

        if not cached_csv or not cached_csv.exists():
            strat = "osd" if dname.startswith("nyayarag") else "osd_sent"
            m_res = mask_documents_batch(raw_texts, detector=det, strategy=strat)
            masked_texts = [r["masked_text"] for r in m_res]
            any_flags = np.array([1 if r["n_flagged_sents"] > 0 else 0 for r in m_res], dtype=int)
            doc_dens = np.array([float(r["leak_density"]) for r in m_res], dtype=np.float64)

        info = compute_dli(y, raw_texts, masked_texts, doc_dens, kb=kb, n_boot=args.n_boot, raw_any_flag=any_flags)
        row = {
            "dataset": dname,
            "regime": df.attrs.get("regime", ""),
            **info,
        }
        rows.append(row)
        print(
            f"  {dname:<18} n={info['n']:<5} DocLeak={info['c_doc_pct']:5.1f}%  "
            f"ProbeBalAcc: {info['probe_bal_acc_raw']:5.2f}% -> {info['probe_bal_acc_masked']:5.2f}% "
            f"({-info['probe_bal_acc_drop_pp']:+6.2f} pp)  DLI={info['dli']:.4f} [{info['dli_ci95'][0]:.3f},{info['dli_ci95'][1]:.3f}]",
            flush=True,
        )

    cdf = pd.DataFrame(rows)
    cdf.to_csv(out_dir / "census.csv", index=False)

    corr_info = {}
    if len(cdf) >= 4:
        rho, p_rho = spearmanr(cdf["dli"], cdf["probe_bal_acc_drop_pp"])
        pr, p_pr = pearsonr(cdf["dli"], cdf["probe_bal_acc_drop_pp"])
        corr_info = {
            "spearman_rho_dli_vs_balacc_drop": round(float(rho), 4),
            "spearman_p": float(p_rho),
            "pearson_r_dli_vs_balacc_drop": round(float(pr), 4),
            "pearson_p": float(p_pr),
        }
        print(f"\nSpearman(DLI, Probe BalAcc Drop pp) = {rho:.4f} (p = {p_rho:.4g}) | Pearson r = {pr:.4f}")

    summary = {"scorer": args.scorer, "correlations": corr_info, "datasets": rows}
    with open(out_dir / "census.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Export ready-to-include Elsevier LaTeX table (census.tex)
    tex = [
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Benchmark & Input Regime & $n$ & Doc-Leak (\%) & KW BalAcc (Raw$\rightarrow$Mask) & Probe BalAcc (Raw$\rightarrow$Mask) & $\Delta$AUROC & DLI [95\% CI] \\",
        r"\midrule",
    ]
    for r in rows:
        d_esc = r["dataset"].replace("_", r"\_")
        tex.append(
            f"{d_esc} & {r['regime']} & {r['n']:,} & {r['c_doc_pct']:.1f} & "
            f"{r['kw_bal_acc_raw']:.1f}$\\rightarrow${r['kw_bal_acc_masked']:.1f} & "
            f"{r['probe_bal_acc_raw']:.2f}$\\rightarrow${r['probe_bal_acc_masked']:.2f} & "
            f"{-r['probe_auroc_drop']:+.3f} & \\textbf{{{r['dli']:.3f}}} [{r['dli_ci95'][0]:.3f}, {r['dli_ci95'][1]:.3f}] \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "census.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"Saved {out_dir / 'census.csv'}, census.json, and census.tex")


if __name__ == "__main__":
    main()
