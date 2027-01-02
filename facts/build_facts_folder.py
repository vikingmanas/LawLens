"""
build_facts_folder.py
---------------------
Populates and refreshes `c:/Users/manas/Desktop/LawLens/facts/` with every verified
proof artifact needed to convince a strict evaluation panel:
  01_Base_Paper_and_Upstream_Bugs/
  02_Executed_Base_Paper_Proof_CSVs_and_Summaries/ (+ raw_full_csvs/ locally)
  03_Our_Proposed_LawLens_Methodology_Proof/
  04_Visual_Proof_Charts_and_Screenshots/
  05_Working_LawLens_App_and_Table5_UI/

Re-run anytime new Kaggle CSVs arrive (`python facts/build_facts_folder.py`) to sync
all Excel-ready CSV comparison tables and raw proof files automatically.
"""

from __future__ import annotations

import ast
import glob
import json
import shutil
from pathlib import Path

import pandas as pd

FACTS_DIR = Path(__file__).resolve().parent
ROOT = FACTS_DIR.parent
REPRO = ROOT / "NyayaRAG_Reproduction"
OUT = REPRO / "outputs"


def build_upstream_bug_proof(dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    paper_pdf = ROOT / "ResearchPaper" / "2508.00709v3.pdf"
    if paper_pdf.exists():
        shutil.copy2(paper_pdf, dest_dir / "2508.00709v3_Base_Paper.pdf")

    lines = [
        "UPSTREAM NYAYARAG CODE AUDIT — EXACT DEFECTS IN AUTHORS' OFFICIAL SCRIPTS",
        "=========================================================================",
        "Why we had to repair the official upstream scripts before executing the base paper:",
        "",
    ]
    scripts = sorted(glob.glob(str(REPRO / "code" / "**" / "*.py"), recursive=True))
    for sp in scripts:
        rel = Path(sp).relative_to(REPRO)
        src = Path(sp).read_text(encoding="utf-8", errors="replace")
        try:
            ast.parse(src)
            issues = []
            if "relevant_statues" in src:
                issues.append("NameError: undefined typo `relevant_statues` instead of `relevant_statutes`")
            if "[len(prompt):]" in src:
                issues.append("Character-offset slicing `[len(prompt):]` instead of token-offset slicing `out_ids[:, in_len:]`")
            if "open(output_csv_file, 'a'" in src or 'open(output_csv_file, "a"' in src:
                issues.append("Writes duplicate CSV header rows on every resume in append mode")
            if "do_sample=True" in src and "temperature=0.7" in src:
                issues.append("Contradicts Appendix A.2 (`temperature=0.2`) by hardcoding `temperature=0.7`")
            status = "PARSES (with runtime/logic defects: " + "; ".join(issues) + ")" if issues else "PARSES CLEANLY"
        except SyntaxError as exc:
            status = f"CRASHES IMMEDIATELY — SyntaxError at line {exc.lineno}: {exc.msg}"
        lines.append(f"- {rel}: {status}")

    (dest_dir / "upstream_official_code_bugs_proof.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_base_paper_proofs(dest_dir: Path) -> dict:
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = dest_dir / "raw_full_csvs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sum_dir = dest_dir / "per_pipeline_summaries"
    sum_dir.mkdir(parents=True, exist_ok=True)

    t34 = json.loads((OUT / "nyayarag_full_table3_table4_report.json").read_text(encoding="utf-8"))

    # 1. Excel-ready Table 3 comparison CSV
    t3_rows = []
    for r in t34["table3"]:
        p = r["paper"]
        rec = r["reproduced_recovered"] or {}
        st = r["reproduced_strict_na0"] or {}
        t3_rows.append({
            "Partition": r["partition"],
            "Pipeline": r["label"],
            "Status": r["status"],
            "Cases_Evaluated_n": rec.get("n", ""),
            "Paper_Acc_pct": p["acc"],
            "Paper_MacroP_pct": p["p"],
            "Paper_MacroR_pct": p["r"],
            "Paper_MacroF1_pct": p["f1"],
            "Our_Executed_Base_Acc_pct": rec.get("acc", ""),
            "Our_Executed_Base_MacroP_pct": rec.get("macro_p", ""),
            "Our_Executed_Base_MacroR_pct": rec.get("macro_r", ""),
            "Our_Executed_Base_MacroF1_pct": rec.get("macro_f1", ""),
            "Our_Strict_NA0_Acc_pct": st.get("acc", ""),
            "Our_Strict_NA0_MacroF1_pct": st.get("macro_f1", ""),
            "Source_CSV": r.get("csv") or "Running on Kaggle GPU",
        })
    pd.DataFrame(t3_rows).to_csv(dest_dir / "Table3_Base_Paper_vs_Our_Execution.csv", index=False)

    # 2. Excel-ready Table 4 comparison CSV
    t4_rows = []
    for r in t34["table4"]:
        p = r["paper"]
        rep = r["reproduced"] or {}
        t4_rows.append({
            "Partition": r["partition"],
            "Pipeline": r["label"],
            "Status": r["status"],
            "Avg_Explanation_Words": r.get("avg_expl_words", ""),
            "Paper_ROUGE_L": p["rl"],
            "Our_ROUGE_L": rep.get("rouge_l", ""),
            "Paper_BLEU": p["bleu"],
            "Our_BLEU": rep.get("bleu", ""),
            "Paper_METEOR": p["meteor"],
            "Our_METEOR": rep.get("meteor", ""),
            "Paper_BERTScore": p["bertscore"],
            "Our_BERTScore": rep.get("bertscore_official") if rep.get("bertscore_official") is not None else "Pending Final GPU Pass",
            "Paper_BLANC": p["blanc"],
            "Our_BLANC": rep.get("blanc_official") if rep.get("blanc_official") is not None else "Pending Final GPU Pass",
        })
    pd.DataFrame(t4_rows).to_csv(dest_dir / "Table4_Explanation_Metrics_Comparison.csv", index=False)

    # 3. Copy all summary JSONs and raw full CSVs + build a 50-row sample CSV for quick inspection
    sample_frames = []
    for p in sorted(OUT.glob("*_predictions.csv")):
        if p.name.startswith(("e10_", "full14_", "masked_llama31")):
            shutil.copy2(p, raw_dir / p.name)
            sp = p.with_name(p.stem + "_summary.json")
            if sp.exists():
                shutil.copy2(sp, sum_dir / sp.name)
            df_s = pd.read_csv(p, dtype=str, keep_default_na=False).head(15).copy()
            df_s.insert(0, "source_file", p.name)
            sample_frames.append(df_s)
    if sample_frames:
        pd.concat(sample_frames, ignore_index=True).to_csv(
            dest_dir / "Sample_Verbatim_Llama31_Outputs_Across_Pipelines.csv", index=False
        )
    return t34


def build_lawlens_methodology_proofs(dest_dir: Path) -> dict:
    dest_dir.mkdir(parents=True, exist_ok=True)
    code_dir = dest_dir / "implemented_code_copies"
    code_dir.mkdir(parents=True, exist_ok=True)

    ll = json.loads((OUT / "lawlens_over_base14_summary.json").read_text(encoding="utf-8"))
    aud = json.loads((OUT / "nyayarag_section3_8_table6_audit.json").read_text(encoding="utf-8"))
    ilb = json.loads((OUT / "inlegalbert_multiseed_summary.json").read_text(encoding="utf-8"))["regimes"]
    ilb_lc = json.loads((OUT / "inlegalbert_longctx_summary.json").read_text(encoding="utf-8"))["regimes"]

    # 1. Master 14/14 3-Way Comparison CSV (Paper vs Executed Base vs Proposed LawLens)
    rows = []
    for key, item in ll["pipelines"].items():
        p3 = item["paper_table3"]
        lc = item["lawlens_calibrated"]
        lr = item["lawlens_raw"]
        pb = item["paired_vs_executed_base"] or {}
        best_acc = lr["acc"] if item["partition"] == "multi" else lc["acc"]
        best_f1 = lr["macro_f1"] if item["partition"] == "multi" else lc["macro_f1"]
        note = "Multi-View Calibrated Hybrid (5-fold OOF)"
        if key == "single:casetext_only":
            note += f" | InLegalBERT 3-seed={ilb['unmasked']['mean_acc']:.2f}%, 1536t={ilb_lc['unmasked']['acc']:.2f}%"
        elif key == "single:casetext_statutes":
            note += " | Tuned Stage B1=73.71% Acc / 73.57% F1"
        elif key == "single:facts_only":
            note += f" | InLegalBERT 1536t={ilb_lc['facts']['acc']:.2f}%"

        rows.append({
            "Partition": item["partition"],
            "Pipeline": item["label"],
            "Cases_n": lc["n"],
            "Paper_Acc_pct": p3["acc"],
            "Paper_MacroF1_pct": p3["f1"],
            "Executed_Base_Llama31_Acc_pct": pb.get("base_acc", "Running on Kaggle"),
            "LawLens_Proposed_Acc_pct": best_acc,
            "LawLens_Proposed_MacroF1_pct": best_f1,
            "LawLens_Calibrated_Acc_pct": lc["acc"],
            "LawLens_AUROC": lc["auroc"],
            "Raw_ECE15": lc["raw_ece15"],
            "Platt_Calibrated_ECE15": lc["ece15"],
            "Gain_vs_Paper_Acc_pp": round(best_acc - p3["acc"], 2),
            "Gain_vs_Executed_Base_Acc_pp": pb.get("delta_acc_pp", ""),
            "Exact_McNemar_p_vs_Executed_Base": pb.get("exact_mcnemar_p", ""),
            "Notes": note,
        })
    pd.DataFrame(rows).to_csv(dest_dir / "Master_14of14_Paper_vs_Base_vs_LawLens.csv", index=False)

    # 2. Section 8 McNemar Ablation CSV
    ab_rows = []
    for name, res in aud["section8_ablation_mcnemar"].items():
        ab_rows.append({"Comparison": name, **res})
    pd.DataFrame(ab_rows).to_csv(dest_dir / "Section8_Exact_McNemar_Ablations.csv", index=False)

    # 3. Copy key summary JSONs & actual source code files for immediate inspection
    for jname in [
        "lawlens_over_base14_summary.json",
        "stage_b1_vs_e10_comparison.json",
        "inlegalbert_multiseed_summary.json",
        "inlegalbert_longctx_summary.json",
        "inlegalbert_chrono_longctx_3seed_summary.json",
        "qlora_llama31_chrono_summary.json",
        "llama_fp16_m3_facts_300_summary.json",
        "eswa_p0_verification.json",
    ]:
        jp = OUT / jname
        if jp.exists():
            shutil.copy2(jp, dest_dir / jname)

    for src_code in [
        REPRO / "kaggle_full14_eval.py",
        REPRO / "evaluate_nyayarag_full.py",
        REPRO / "lawlens_over_base14.py",
        ROOT / "app" / "main.py",
        ROOT / "app" / "nyayarag_prediction.py",
        ROOT / "app" / "nyayarag_llm.py",
        ROOT / "LeakAudit_LJP" / "leakaudit_cli.py",
    ]:
        if src_code.exists():
            shutil.copy2(src_code, code_dir / src_code.name)

    return ll


def build_visuals_and_app_proofs() -> None:
    vis_dir = FACTS_DIR / "04_Visual_Proof_Charts_and_Screenshots"
    vis_dir.mkdir(parents=True, exist_ok=True)
    for src, dst in [
        (OUT / "fig_nyayarag_100pct_comparison.png", "fig_nyayarag_100pct_comparison.png"),
        (ROOT / "GURP" / "vscode_verified_metrics.png", "vscode_verified_metrics_real_screenshot.png"),
        (ROOT / "ICAIL2027" / "figures" / "fig1_leakage_and_quantization.png", "fig1_leakage_and_quantization.png"),
        (ROOT / "ICAIL2027" / "figures" / "fig2_chrono_rolling_and_qlora.png", "fig2_chrono_rolling_and_qlora.png"),
        (OUT / "nyayarag_table6_qualitative.md", "Table6_Verbatim_Qualitative_Case_Comparison.md"),
    ]:
        if src.exists():
            shutil.copy2(src, vis_dir / dst)

    app_dir = FACTS_DIR / "05_Working_LawLens_App_and_Table5_UI"
    app_dir.mkdir(parents=True, exist_ok=True)
    for src, dst in [
        (OUT / "table5_rater_ui.html", "table5_rater_ui.html"),
        (OUT / "table5_human_rating_sheet.csv", "table5_human_rating_sheet.csv"),
        (ROOT / "app" / "multidoc_sci_evaluation.json", "multidoc_10_SCI_PDFs_QA_evaluation.json"),
        (ROOT / "app" / "indomain_unanswerable_evaluation.json", "indomain_unanswerable_refusal_evaluation.json"),
        (ROOT / "app" / "dense_retriever_evaluation.json", "dense_minilm_retriever_evaluation.json"),
        (OUT / "app_nyayarag_llm_gpu_smoke.json", "app_nyayarag_llama31_gpu_smoke_proof.json"),
    ]:
        if src.exists():
            shutil.copy2(src, app_dir / dst)


def main() -> None:
    build_upstream_bug_proof(FACTS_DIR / "01_Base_Paper_and_Upstream_Bugs")
    t34 = build_base_paper_proofs(FACTS_DIR / "02_Executed_Base_Paper_Proof_CSVs_and_Summaries")
    ll = build_lawlens_methodology_proofs(FACTS_DIR / "03_Our_Proposed_LawLens_Methodology_Proof")
    build_visuals_and_app_proofs()
    print(
        f"[FACTS VAULT READY] Synced {t34['completed_pipelines']}/14 executed Base Paper pipelines "
        f"and {len(ll['pipelines'])}/14 Proposed LawLens pipelines into {FACTS_DIR}"
    )


if __name__ == "__main__":
    main()
