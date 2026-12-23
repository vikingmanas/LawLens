"""
run_cpu_pipeline.py
-------------------
Executes the full CPU intelligent-system experimental suite (Steps 5, 7, 8, 9, 10, 11, 12, 13, 14)
across all seven prepared Indian LJP datasets, storing tracked summary artifacts in
`LeakAudit_LJP/results/` and large temporary files in gitignored `LeakAudit_LJP/work/`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

DATASETS = [
    "nyayarag_single",
    "nyayarag_multi",
    "sci_heldout_full",
    "predex_leaked",
    "ildc_single",
    "predex",
    "tathyanyaya",
]


def run_cmd(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.run(cmd, cwd=str(ROOT), check=True, env=env)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume-from-step", type=int, default=1, help="1..9 to resume from an intermediate step")
    args = ap.parse_args()

    t_start = time.perf_counter()
    work = ROOT / "work"
    res = ROOT / "results"
    work.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    if args.resume_from_step <= 1:
        for stale in [work / "pool.csv", work / "silver_labels.csv"]:
            if stale.exists():
                stale.unlink()

    avail = [d for d in DATASETS if (ROOT / "data" / f"{d}.csv").exists() and (ROOT / "data" / f"{d}.csv").stat().st_size > 200]
    print("Available datasets for census:", avail, flush=True)

    # 1. Step 5: Sentence pool + blinded 400-sentence gold sheet
    if args.resume_from_step <= 1:
        run_cmd(
            [
                PY,
                "scripts/n01_sentence_pool.py",
                "pool",
                "--datasets",
                *avail,
                "--docs-per-dataset",
                "500",
                "--n-gold",
                "400",
                "--out",
                "work/pool.csv",
                "--gold",
                "results/gold_sheet_400_blinded.csv",
            ]
        )

    # 2. Step 6 & 7: Silver teacher labelling + train hybrid TF-IDF OSD
    if args.resume_from_step <= 2:
        run_cmd(
            [
                PY,
                "scripts/n02_llm_label.py",
                "--pool",
                "work/pool.csv",
                "--out",
                "work/silver_labels.csv",
                "--teacher-mode",
                "structural_silver",
                "--max-n",
                "20000",
            ]
        )
        run_cmd(
            [
                PY,
                "scripts/n03_train_osd.py",
                "--pool",
                "work/pool.csv",
                "--llm",
                "work/silver_labels.csv",
                "--out",
                "results",
            ]
        )

    # 3. Step 8: Masking strategy comparison on nyayarag_single
    if args.resume_from_step <= 3:
        run_cmd(
            [
                PY,
                "scripts/n04_mask_eval.py",
                "--dataset",
                "nyayarag_single",
                "--scorers",
                "rules",
                "tfidf",
                "--out",
                "work/mask_nyayarag_single",
            ]
        )
        (res / "mask_nyayarag_single").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "mask_nyayarag_single" / "mask_comparison.csv", res / "mask_nyayarag_single" / "mask_comparison.csv")
        shutil.copyfile(work / "mask_nyayarag_single" / "mask_comparison.json", res / "mask_nyayarag_single" / "mask_comparison.json")

    # 4. Step 9: Multi-benchmark DLI Census across all available datasets
    run_cmd(
        [
            PY,
            "scripts/n05_census.py",
            "--datasets",
            *avail,
            "--scorer",
            "tfidf",
            "--mask-root",
            "work",
            "--n-boot",
            "400",
            "--out",
            "results/census",
        ]
    )

    # 5. Step 10: Leakage-Invariant Consistency Training (5 variants x 3 seeds + beta sweep)
    inv_rows = []
    for s in [0, 1, 2]:
        for v in ["leaked", "masked", "augment", "cf", "consistency"]:
            extra = ["--save-model"] if (s == 0 and v in ("leaked", "consistency")) else []
            run_cmd(
                [
                    PY,
                    "scripts/n07_leak_invariant.py",
                    "--data",
                    "work/mask_nyayarag_single/masked_texts.csv",
                    "--mask-col",
                    "text__OSD_tfidf",
                    "--variant",
                    v,
                    "--beta",
                    "1.0",
                    "--seed",
                    str(s),
                    "--arch",
                    "mlp",
                    "--out",
                    "work/inv",
                    *extra,
                ]
            )
            j = json.load(open(work / "inv" / f"{v}_b1.0_s{s}.json", encoding="utf-8"))
            inv_rows.append(j)

    beta_rows = []
    for b in [0.5, 1.0, 2.0]:
        if b != 1.0:
            run_cmd(
                [
                    PY,
                    "scripts/n07_leak_invariant.py",
                    "--data",
                    "work/mask_nyayarag_single/masked_texts.csv",
                    "--mask-col",
                    "text__OSD_tfidf",
                    "--variant",
                    "consistency",
                    "--beta",
                    str(b),
                    "--seed",
                    "0",
                    "--arch",
                    "mlp",
                    "--out",
                    "work/inv",
                ]
            )
        beta_rows.append(json.load(open(work / "inv" / f"consistency_b{b}_s0.json", encoding="utf-8")))

    inv_df = pd.DataFrame(inv_rows)
    agg = {}
    for v in ["leaked", "masked", "augment", "cf", "consistency"]:
        sub = inv_df[inv_df["variant"] == v]
        agg[v] = {
            col: {
                "mean": round(float(sub[col].mean()), 4 if "auroc" in col or "dp" in col else 2),
                "sd": round(float(sub[col].std(ddof=1)), 4 if "auroc" in col or "dp" in col else 2),
            }
            for col in [
                "unmasked_bal_acc",
                "masked_bal_acc",
                "masked_auroc",
                "counterfactual_bal_acc",
                "leak_sensitivity_abs_dp",
                "cf_flip_rate_pct",
            ]
        }
    with open(res / "invariant_training_summary.json", "w", encoding="utf-8") as f:
        json.dump({"arch": "mlp", "seeds": [0, 1, 2], "variants": agg, "beta_sweep_seed0": beta_rows}, f, indent=2)

    # 6. Step 11: Integrated-Gradients SAR Attribution (leaked vs consistency)
    for v in ["leaked", "consistency"]:
        run_cmd(
            [
                PY,
                "scripts/n06_attribution.py",
                "--model-dir",
                f"work/inv/model_{v}_s0",
                "--data",
                "work/mask_nyayarag_single/masked_texts.csv",
                "--scorer",
                "tfidf",
                "--n",
                "300",
                "--out",
                f"results/attr_{v}",
            ]
        )

    # 7. Step 12: Temporal Prior-Shift + Selective Prediction & Retrieval Leakage Audit
    run_cmd(
        [
            PY,
            "scripts/n08_prior_shift_selective.py",
            "--dataset",
            "nyayarag_single",
            "--field",
            "pre_ruling",
            "--train-end",
            "2005",
            "--val-end",
            "2012",
            "--out",
            "results/prior_shift",
        ]
    )
    run_cmd(
        [
            PY,
            "scripts/n10_retrieval_leak.py",
            "--dataset",
            "nyayarag_single",
            "--field",
            "text",
            "--scorer",
            "tfidf",
            "--k",
            "5",
            "--out",
            "results/retrieval",
        ]
    )

    # 8. Step 13: Summary Repair Pipeline & Post-Repair DLI Verification
    run_cmd(
        [
            PY,
            "scripts/n09_repair.py",
            "--dataset",
            "nyayarag_single",
            "--scorer",
            "tfidf",
            "--limit",
            "1500",
            "--out",
            "work/repair",
        ]
    )
    (res / "repair").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(work / "repair" / "nyayarag_single_repair_summary.json", res / "repair" / "nyayarag_single_repair_summary.json")

    # 9. Step 14: End-to-End CLI Audit + Label-Space Validator + System Runtime Table
    pub_rows = pd.DataFrame(
        [
            {"name": "Facts Only [NyayaRAG Table 3]", "acc": 0.5113, "macro_recall": 0.5130},
            {"name": "CaseText Only [NyayaRAG Table 3]", "acc": 0.6227, "macro_recall": 0.3088},
            {"name": "CaseText + Statutes [NyayaRAG Table 3]", "acc": 0.6707, "macro_recall": 0.4455},
            {"name": "CaseText + Precedents [NyayaRAG Table 3]", "acc": 0.6173, "macro_recall": 0.4135},
            {"name": "CaseText + Statutes + Precedents [NyayaRAG Table 3]", "acc": 0.6471, "macro_recall": 0.4298},
            {"name": "Facts + Statutes + Precedents [NyayaRAG Table 3]", "acc": 0.5058, "macro_recall": 0.3356},
        ]
    )
    pub_csv = res / "nyayarag_published_rows.csv"
    pub_rows.to_csv(pub_csv, index=False)

    timing_rows = []
    for d in avail:
        extra_r = ["--report-rows", str(pub_csv)] if d == "nyayarag_single" else []
        # Full-corpus CLI audit on summary/factual splits; standardized 1,000-doc benchmark on 3,500-word full judgments
        lim_r = ["--limit", "1000"] if d in ("ildc_single", "predex", "predex_leaked") else []
        out_r = res / "reports" / f"report_{d}"
        run_cmd(
            [
                PY,
                "leakaudit_cli.py",
                "audit",
                "--dataset",
                d,
                "--scorer",
                "tfidf",
                "--n-boot",
                "200",
                "--out",
                str(out_r),
                *extra_r,
                *lim_r,
            ]
        )
        rj = json.load(open(out_r / "report.json", encoding="utf-8"))
        timing_rows.append(
            {
                "dataset": d,
                "n": rj["dli_summary"]["n"],
                "dli": rj["dli_summary"]["dli"],
                "tier": rj["dli_summary"]["tier"],
                "runtime_sec": rj["runtime_sec"],
                "peak_ram_mb": rj["peak_ram_mb"],
                "checklist_Statuses": [c["status"] for c in rj["checklist"]],
            }
        )
    with open(res / "system_timing_summary.json", "w", encoding="utf-8") as f:
        json.dump({"total_pipeline_sec": round(time.perf_counter() - t_start, 2), "runs": timing_rows}, f, indent=2)

    print(f"\nALL CPU PIPELINE STEPS COMPLETED IN {time.perf_counter() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
