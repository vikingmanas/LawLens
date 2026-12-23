"""
leakaudit_cli.py
----------------
Step 14: End-to-end command-line interface for LeakAudit-LJP.
Usage:
  python leakaudit_cli.py audit --dataset nyayarag_single --scorer tfidf --out results/report_nyayarag_single
  python leakaudit_cli.py audit --dataset nyayarag_single --scorer tfidf --report-rows results/nyayarag_published_rows.csv --out results/report_validator
"""

from __future__ import annotations

import argparse
import json
import os
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from leakaudit.core import (
    DispositionKB,
    OutcomeSentenceDetector,
    compute_dli,
    load_dataset,
    mask_documents_batch,
    validate_reported_rows,
)


def cmd_audit(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    tracemalloc.start()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.dataset)
    if args.limit and len(df) > args.limit:
        df = df.iloc[: args.limit].copy().reset_index(drop=True)

    kb = DispositionKB()
    det = OutcomeSentenceDetector(mode=args.scorer, kb=kb, model_dir=args.model_dir)

    raw_texts = df["text"].astype(str).tolist()
    y = df["label"].to_numpy()
    strategy = "osd" if args.dataset.startswith("nyayarag") else "osd_sent"

    m_res = mask_documents_batch(raw_texts, detector=det, strategy=strategy)
    masked_texts = [r["masked_text"] for r in m_res]
    flagged_docs = np.array([1 if r["n_flagged_sents"] > 0 else 0 for r in m_res], dtype=int)
    doc_dens = np.array([float(r["leak_density"]) for r in m_res], dtype=np.float64)
    pre_rets = [r["pre_retention"] for r in m_res]

    dli_info = compute_dli(y, raw_texts, masked_texts, doc_dens, kb=kb, n_boot=args.n_boot, raw_any_flag=flagged_docs)
    dli_info["mean_pre_retention"] = round(float(np.mean(pre_rets)), 4)

    # Optional pre-ruling field audit
    pre_field_leak_pct = None
    if "pre_ruling" in df.columns and not df["pre_ruling"].eq(df["text"]).all():
        pre_txts = df["pre_ruling"].astype(str).tolist()
        pre_flags = [1 if r["n_flagged_sents"] > 0 else 0 for r in mask_documents_batch(pre_txts, detector=det, strategy="osd_sent")]
        pre_field_leak_pct = round(float(np.mean(pre_flags) * 100.0), 2)

    # Optional reported-rows algebraic validator
    row_checks = []
    if args.report_rows and os.path.exists(args.report_rows):
        rdf = pd.read_csv(args.report_rows)
        row_checks = validate_reported_rows(rdf, pos_rate=float(np.mean(y)))

    # Temporal drift check if valid years exist
    temporal_info = None
    if "year" in df.columns and (df["year"] > 1900).sum() >= 100:
        valid_y = df[df["year"] > 1900]
        q25, q75 = np.percentile(valid_y["year"], [25, 75])
        early_rate = float(valid_y[valid_y["year"] <= q25]["label"].mean() * 100.0)
        late_rate = float(valid_y[valid_y["year"] >= q75]["label"].mean() * 100.0)
        temporal_info = {
            "year_min": int(valid_y["year"].min()),
            "year_max": int(valid_y["year"].max()),
            "q25_year": int(q25),
            "q75_year": int(q75),
            "early_accepted_pct": round(early_rate, 2),
            "late_accepted_pct": round(late_rate, 2),
            "drift_pp": round(late_rate - early_rate, 2),
        }

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = round(time.perf_counter() - t0, 2)
    peak_mb = round(peak_bytes / (1024 * 1024), 1)

    checklist = [
        {
            "item": "1. Pre-decision input purity (DLI < 0.08 and doc-leak < 10%)",
            "status": "PASS" if (dli_info["dli"] < 0.08 and dli_info["c_doc_pct"] < 10.0) else "FAIL",
            "detail": f"DLI = {dli_info['dli']:.3f} ({dli_info['dli_ci95'][0]:.3f}..{dli_info['dli_ci95'][1]:.3f}), doc-leak = {dli_info['c_doc_pct']}%",
        },
        {
            "item": "2. Post-mask zero-learning keyword floor (|BalAcc_kw_masked - 50%| <= 2 pp)",
            "status": "PASS" if abs(dli_info["kw_bal_acc_masked"] - 50.0) <= 2.0 else "WARN",
            "detail": f"Keyword BalAcc: raw {dli_info['kw_bal_acc_raw']}% -> masked {dli_info['kw_bal_acc_masked']}%",
        },
        {
            "item": "3. Pre-ruling field contamination check",
            "status": "N/A" if pre_field_leak_pct is None else ("PASS" if pre_field_leak_pct <= 5.0 else "WARN"),
            "detail": "No separate pre_ruling column" if pre_field_leak_pct is None else f"{pre_field_leak_pct}% of pre_ruling records contain outcome cues",
        },
        {
            "item": "4. Temporal label-shift check (|late - early Accepted %| <= 10 pp)",
            "status": "N/A" if temporal_info is None else ("PASS" if abs(temporal_info["drift_pp"]) <= 10.0 else "WARN"),
            "detail": "No year metadata" if temporal_info is None else f"Early ({temporal_info['early_accepted_pct']}%) -> Late ({temporal_info['late_accepted_pct']}%), drift = {temporal_info['drift_pp']:+.2f} pp",
        },
        {
            "item": "5. Algebraic label-space feasibility of reported metrics",
            "status": "N/A" if not row_checks else ("PASS" if all(r["binary_feasible"] for r in row_checks) else "FAIL"),
            "detail": "No external rows provided" if not row_checks else f"{sum(1 for r in row_checks if r['binary_feasible'])}/{len(row_checks)} reported rows feasible on binary set",
        },
    ]

    report_obj = {
        "dataset": args.dataset,
        "regime": df.attrs.get("regime", ""),
        "scorer": args.scorer,
        "runtime_sec": elapsed,
        "peak_ram_mb": peak_mb,
        "dli_summary": dli_info,
        "pre_ruling_field_leak_pct": pre_field_leak_pct,
        "temporal_drift": temporal_info,
        "reported_rows_validation": row_checks,
        "checklist": checklist,
    }

    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report_obj, f, indent=2)

    # Render Markdown report
    md_lines = [
        f"# LeakAudit-LJP Automated Audit Report: `{args.dataset}`",
        "",
        f"- **Input Regime:** {df.attrs.get('regime', 'N/A')}",
        f"- **Evaluated Cases:** `n = {dli_info['n']}` (Accepted prevalence: `{dli_info['accepted_pct']}%`)",
        f"- **Detector Scorer:** `{args.scorer}` | **Runtime:** `{elapsed}s` | **Peak Memory:** `{peak_mb} MB`",
        f"- **Decision Leakage Index (DLI):** **`{dli_info['dli']:.4f}`** (95% CI `[{dli_info['dli_ci95'][0]:.4f}, {dli_info['dli_ci95'][1]:.4f}]`) — **{dli_info['tier']}**",
        "",
        "## 1. Leakage Decomposition",
        "",
        "| Metric | Unmasked (Raw) | OSD-Masked | Delta |",
        "|---|---:|---:|---:|",
        f"| Documents with OSD Outcome Sentence | `{dli_info['c_doc_pct']}%` | `0.00%` | `-{dli_info['c_doc_pct']} pp` |",
        f"| Zero-Learning Keyword Balanced Acc | `{dli_info['kw_bal_acc_raw']}%` | `{dli_info['kw_bal_acc_masked']}%` | `{dli_info['kw_bal_acc_masked'] - dli_info['kw_bal_acc_raw']:+.2f} pp` |",
        f"| Converged TF-IDF Probe Accuracy | `{dli_info['probe_acc_raw']}%` | `{dli_info['probe_acc_masked']}%` | `{-dli_info['probe_acc_drop_pp']:+.2f} pp` |",
        f"| Converged TF-IDF Probe Balanced Acc | `{dli_info['probe_bal_acc_raw']}%` | `{dli_info['probe_bal_acc_masked']}%` | `{-dli_info['probe_bal_acc_drop_pp']:+.2f} pp` |",
        f"| Converged TF-IDF Probe AUROC | `{dli_info['probe_auroc_raw']:.4f}` | `{dli_info['probe_auroc_masked']:.4f}` | `{-dli_info['probe_auroc_drop']:+.4f}` |",
        "",
        "## 2. Executable Five-Point Validity Checklist",
        "",
        "| Check | Verdict | Evidence |",
        "|---|---|---|",
    ]
    for c in checklist:
        md_lines.append(f"| {c['item']} | **{c['status']}** | {c['detail']} |")

    if row_checks:
        md_lines.extend(
            [
                "",
                "## 3. Algebraic Label-Space Validation of Reported Benchmark Rows",
                "",
                "| Reported Configuration | Acc (%) | Macro-Recall (%) | `|Acc - MacroR|` (pp) | Bound (pp) | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for r in row_checks:
            md_lines.append(
                f"| {r['name']} | {r['acc_pct']:.2f} | {r['macro_recall_pct']:.2f} | {r['abs_gap_pp']:.2f} | {r['binary_bound_pp']:.2f} | **{r['verdict']}** |"
            )

    (out_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[LeakAudit-LJP] Saved {out_dir / 'report.md'} and report.json ({elapsed}s, {peak_mb} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="LeakAudit-LJP Intelligent Audit System CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Run automated leakage & validity audit on a benchmark")
    p_aud.add_argument("--dataset", required=True)
    p_aud.add_argument("--scorer", choices=["rules", "tfidf", "bert"], default="tfidf")
    p_aud.add_argument("--model-dir", default=None)
    p_aud.add_argument("--report-rows", default=None, help="CSV of reported (name, acc, macro_recall) rows to validate")
    p_aud.add_argument("--n-boot", type=int, default=500)
    p_aud.add_argument("--limit", type=int, default=None)
    p_aud.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "audit":
        cmd_audit(args)


if __name__ == "__main__":
    main()
