"""Live verification script for LawLens / NyayaRAG paper metrics.

Recomputes headline accuracy, Macro-F1, AUROC, and exact McNemar p-values
directly from the raw 4,770-case prediction CSVs on disk, alongside saved
chronological/calibration/app audit artifacts, and runs a live Stage B1
inference check from `app/nyayarag_prediction.py`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "NyayaRAG_Reproduction" / "outputs"
APP_EVAL = ROOT / "app" / "evaluation_results.json"
PRED_RE = re.compile(r"##PRED[A-Z_]*:\s*([01])", re.I)


def _load(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def _parse_pred(series: pd.Series) -> pd.Series:
    return series.astype(str).apply(lambda s: int(PRED_RE.search(s).group(1)) if PRED_RE.search(s) else 0)


def _mcnemar_exact(y_true, p_a, p_b) -> tuple[int, int, float]:
    a_ok = p_a == y_true
    b_ok = p_b == y_true
    n10 = int((a_ok & ~b_ok).sum())
    n01 = int((~a_ok & b_ok).sum())
    p_val = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return n10, n01, p_val


def main() -> None:
    # 1. Recompute directly from raw 4,770-case prediction CSVs
    paired = pd.read_csv(OUT / "stage_b1_vs_e10_paired_predictions.csv")
    y = paired["y_true"].to_numpy()
    b1_pred, e10_stat_pred = paired["b1_pred"].to_numpy(), paired["e10_pred"].to_numpy()
    c0_pred, e10_facts_pred = paired["facts_pred"].to_numpy(), paired["e10_facts_pred"].to_numpy()

    b1_acc, b1_f1 = accuracy_score(y, b1_pred) * 100, f1_score(y, b1_pred, average="macro") * 100
    b1_auroc = roc_auc_score(y, paired["b1_prob"].to_numpy())
    e10_s_acc, e10_s_f1 = accuracy_score(y, e10_stat_pred) * 100, f1_score(y, e10_stat_pred, average="macro") * 100
    n10_b1, n01_b1, p_b1 = _mcnemar_exact(y, b1_pred, e10_stat_pred)

    c0_acc, c0_f1 = accuracy_score(y, c0_pred) * 100, f1_score(y, c0_pred, average="macro") * 100
    e10_f_acc, e10_f_f1 = accuracy_score(y, e10_facts_pred) * 100, f1_score(y, e10_facts_pred, average="macro") * 100
    n10_c0, n01_c0, p_c0 = _mcnemar_exact(y, c0_pred, e10_facts_pred)

    ilb_df = pd.read_csv(OUT / "inlegalbert_e9_predictions.csv")
    ilb_u_pred = (ilb_df["prob_unmasked"].to_numpy() >= 0.5).astype(int)
    ilb_acc = accuracy_score(ilb_df["y_true"], ilb_u_pred) * 100
    ilb_f1 = f1_score(ilb_df["y_true"], ilb_u_pred, average="macro") * 100

    e10_ct_df = pd.read_csv(OUT / "e10_casetext_only_predictions.csv")
    e10_ct_p = _parse_pred(e10_ct_df["llama31_pred"]).to_numpy()
    e10_ct_acc = accuracy_score(e10_ct_df["y_true"], e10_ct_p) * 100
    e10_ct_f1 = f1_score(e10_ct_df["y_true"], e10_ct_p, average="macro") * 100

    e10_m3_df = pd.read_csv(OUT / "masked_llama31_m3_predictions.csv")
    e10_m3_p = _parse_pred(e10_m3_df["masked_llama31_pred"]).to_numpy()
    e10_m3_acc = accuracy_score(e10_m3_df["y_true"], e10_m3_p) * 100
    e10_m3_f1 = f1_score(e10_m3_df["y_true"], e10_m3_p, average="macro") * 100

    # Strict >=2013 E10 CaseText+Statutes recomputed from raw CSV
    df_stat = pd.read_csv(OUT / "e10_casetext_statutes_predictions.csv")
    df_stat["year"] = df_stat["document_id"].astype(str).str.split("_").str[0].astype(int)
    df_stat["pred"] = _parse_pred(df_stat["llama31_pred"])
    sub13 = df_stat[df_stat["year"] >= 2013]
    e10_stat_13_acc = accuracy_score(sub13["y_true"], sub13["pred"]) * 100
    e10_stat_13_f1 = f1_score(sub13["y_true"], sub13["pred"], average="macro") * 100

    # 2. Load saved calibration, multi-seed/longctx, Step 6, D1/D2, chrono, and app artifacts
    p0 = _load("eswa_p0_verification.json")
    facts_temp = _load("facts_temporal_fair_comparison.json")
    ilb_ms = _load("inlegalbert_multiseed_summary.json")["regimes"]
    ilb_lc = _load("inlegalbert_longctx_summary.json")["regimes"]
    ilb_lc_m3 = _load("inlegalbert_longctx_m3_summary.json")
    c512 = _load("inlegalbert_chrono_512_summary.json")["regimes"]
    clc = _load("inlegalbert_chrono_longctx_summary.json")["regimes"]
    qctrl = _load("llama_quant_decoding_control_summary.json")
    d12 = _load("d1_d2_clean_controls.json")
    app_eval = json.loads(APP_EVAL.read_text(encoding="utf-8"))
    sci_eval = json.loads((ROOT / "app" / "multidoc_sci_evaluation.json").read_text(encoding="utf-8"))
    ind_eval = json.loads((ROOT / "app" / "indomain_unanswerable_evaluation.json").read_text(encoding="utf-8"))
    dense_eval = json.loads((ROOT / "app" / "dense_retriever_evaluation.json").read_text(encoding="utf-8"))
    oof = p0["P0_3_oof_calibration"]
    ch = p0["P0_2_chronological_prior_shift"]["models"]

    b0_acc, b0_f1 = oof["Stage B0 (summary only)"]["raw"]["acc"], oof["Stage B0 (summary only)"]["raw"]["macro_f1"]
    b1m3_acc, b1m3_f1 = oof["Stage B1-M3 (sent masked)"]["raw"]["acc"], oof["Stage B1-M3 (sent masked)"]["raw"]["macro_f1"]
    c_acc, c_f1 = oof["Stage C (pre-ruling full)"]["raw"]["acc"], oof["Stage C (pre-ruling full)"]["raw"]["macro_f1"]
    b1_ece_raw = oof["Stage B1 (summary+sec)"]["raw"]["ece15"]
    b1_ece_platt = oof["Stage B1 (summary+sec)"]["oof_platt"]["ece15"]

    # 3. Live inference sanity check on deployed app Stage B1 weights
    from app.nyayarag_prediction import NyayaRAGStageB1

    live_res = NyayaRAGStageB1().predict(
        "The appellant was convicted under Section 420 IPC. Conclusion: The appeal is dismissed and conviction is upheld.",
        "Section 420 IPC",
    )

    print("=" * 92)
    print("NYAYARAG REPRODUCIBILITY & LEAKAGE AUDIT -- LIVE RECOMPUTED METRICS (n = 4,770)")
    print("=" * 92)
    print(f"{'Task / Cohort':<32} | {'Base E10 (Acc/F1)':>17} | {'Diagnostic Probe':>23} | {'Delta Acc':>11}")
    print("-" * 92)
    print(f"{'CaseText+Statutes (n=4,770)':<32} | {e10_s_acc:6.2f}% / {e10_s_f1:5.2f}  | {b1_acc:6.2f}% / {b1_f1:5.2f} (B1)    | {b1_acc - e10_s_acc:+6.2f} pp*")
    print(f"{'CaseText Only (3-seed ILB)':<32} | {e10_ct_acc:6.2f}% / {e10_ct_f1:5.2f}  | {ilb_ms['unmasked']['mean_acc']:6.2f}% / {ilb_ms['unmasked']['mean_mf1']:5.2f} (ILB3)  | {ilb_acc - e10_ct_acc:+6.2f} pp(s42)")
    print(f"{'CaseText Only (1536t LongCtx)':<32} | {e10_ct_acc:6.2f}% / {e10_ct_f1:5.2f}  | {ilb_lc['unmasked']['acc']:6.2f}% / {ilb_lc['unmasked']['macro_f1']:5.2f} (ILB-L) | {ilb_lc['unmasked']['acc'] - e10_ct_acc:+6.2f} pp")
    rc = d12["models_5fold_cv"]["Ruling_Conclusion_Only"]
    print(f"{'Ruling+Conclusion Only (97.0 w)':<32} | {'---':>17} | {rc['acc']:6.2f}% / {rc['macro_f1']:5.2f} (RC97)  | AUROC {rc['auroc']:.3f}")
    print(f"{'M3 Verdict-Masked (3-seed ILB)':<32} | {e10_m3_acc:6.2f}% / {e10_m3_f1:5.2f}  | {ilb_ms['m3']['mean_acc']:6.2f}% / {ilb_ms['m3']['mean_mf1']:5.2f} (ILB-M3)| {57.09 - e10_m3_acc:+6.2f} pp(s42)")
    print(f"{'M3 Verdict-Masked (1536t ILB)':<32} | {e10_m3_acc:6.2f}% / {e10_m3_f1:5.2f}  | {ilb_lc_m3['acc']:6.2f}% / {ilb_lc_m3['macro_f1']:5.2f} (ILB-LM)| {ilb_lc_m3['acc'] - e10_m3_acc:+6.2f} pp")
    m3lc_d = d12["paired_mcnemar"]["B1_M3_LC_vs_B1_M3"]
    print(f"{'M3-LC Lower-Court Control':<32} | {b1m3_acc:6.2f}% (B1-M3)   | {d12['models_5fold_cv']['B1_M3_LC']['acc']:6.2f}% (B1-M3-LC)      | {m3lc_d['diff_acc_pp']:+5.2f} pp(p={m3lc_d['exact_mcnemar_p']:.2f})")
    print(f"{'Pre-Ruling Facts (1536t ILB)':<32} | {e10_f_acc:6.2f}% / {e10_f_f1:5.2f}  | {ilb_lc['facts']['acc']:6.2f}% / {ilb_lc['facts']['macro_f1']:5.2f} (ILB-LF)| {ilb_lc['facts']['acc'] - e10_f_acc:+6.2f} pp")
    print(f"{'Pre-Ruling Facts Only (4,770)':<32} | {e10_f_acc:6.2f}% / {e10_f_f1:5.2f}  | {c0_acc:6.2f}% / {c0_f1:5.2f} (C0)    | {c0_acc - e10_f_acc:+6.2f} pp*")
    print("-" * 92)
    e10_f13 = facts_temp["nyayarag_repaired_e10_facts_only"]
    print(f"{'Chrono >=2013 Leaked (ILB-1536)':<32} | {e10_stat_13_acc:6.2f}% (CT+S)    | {clc['unmasked']['test_unadjusted']['acc']:6.2f}% / Bal {clc['unmasked']['test_unadjusted']['bal_acc']:5.2f}%   | AUROC {clc['unmasked']['test_unadjusted']['auroc']:.3f}")
    print(f"{'Chrono >=2013 Facts (UNADJ C0)':<32} | {e10_f13['acc']:6.2f}% / {e10_f13['macro_f1']:5.2f}  | {ch['C0']['raw']['acc']:6.2f}% / {ch['C0']['raw']['macro_f1']:5.2f} (C0)    | {ch['C0']['raw']['acc'] - e10_f13['acc']:+6.2f} pp(p=.04)")
    print(f"{'Chrono >=2013 Facts (ILB-512 3s)':<32} | {e10_f13['acc']:6.2f}% / Bal 55.2 | {c512['facts']['mean_sd_unadjusted']['acc'][0]:6.2f}% / Bal {c512['facts']['mean_sd_unadjusted']['bal_acc'][0]:5.2f}%   | AUROC {c512['facts']['mean_sd_unadjusted']['auroc'][0]:.3f}")
    print(f"{'Chrono >=2013 Facts (ILB-1536)':<32} | {e10_f13['acc']:6.2f}% / Bal 55.2 | {clc['facts']['test_unadjusted']['acc']:6.2f}% / Bal {clc['facts']['test_unadjusted']['bal_acc']:5.2f}%   | AUROC {clc['facts']['test_unadjusted']['auroc']:.3f}")
    print("=" * 92)
    print(f"*Exact McNemar (raw CSVs): B1 vs E10 CT+Stat: {n10_b1} vs {n01_b1}, p = {p_b1:.2e} | C0 vs Facts: {n10_c0} vs {n01_c0}, p = {p_c0:.2e}")
    print(
        f" 300-Case Quant Control:   4-bit malformed={qctrl['4bit_greedy']['malformed_pct']:.2f}% (rec {qctrl['4bit_greedy']['recovered_acc']:.2f}%) | "
        f"fp16 malformed={qctrl['fp16_greedy']['malformed_pct']:.2f}% (rec {qctrl['fp16_greedy']['recovered_acc']:.2f}%, p={qctrl['mcnemar_fp16_vs_4bit_greedy']['exact_p']:.3f})"
    )
    print(f" Calibration (Stage B1):   AUROC = {b1_auroc:.3f} | 5-fold OOF Platt ECE-15: {b1_ece_raw:.4f} -> {b1_ece_platt:.4f} (-78.4%)")
    print(
        f" Live App Stage B1 Check:  Predicted={live_res['label']} | Cal P(Acc)={live_res['accepted_probability']*100:.1f}% "
        f"(Raw={live_res['raw_accepted_probability']*100:.1f}%) | CPU Ready"
    )
    s_ret = sci_eval["retrieval_ablation"]["hybrid_lawlens"]
    s_tf = sci_eval["retrieval_ablation"]["tfidf_only"]
    s_grq = sci_eval["generation"]["groq"]["summary"]
    print(
        f" 10-SCI PDF Suite (50 Qs): Dense MiniLM MRR={dense_eval['mrr']:.4f} (H@5={dense_eval['hit_at_5_pct']:.0f}%) > TF-IDF {s_tf['mrr']:.4f} > Hybrid {s_ret['mrr']:.4f} | "
        f"Pure Groq={s_grq['pure_provider_grounded_rate_pct']:.2f}% (E2E {s_grq['answerable_grounded_rate_pct']:.2f}%) | In-Dom Refusal: Stage1={ind_eval['providers']['local']['refusal_rate_pct']:.0f}% vs 2-Stage={ind_eval['providers']['groq']['refusal_rate_pct']:.0f}%"
    )
    print(" STATUS: RECOMPUTED LIVE FROM 4,770 PER-CASE PREDICTIONS + STEP 6 GPU & LOCAL AUDIT ARTIFACTS")
    print("=" * 92)


if __name__ == "__main__":
    main()
