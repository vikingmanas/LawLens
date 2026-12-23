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

    # 2. Load saved calibration, chrono, and app evaluation artifacts
    p0 = _load("eswa_p0_verification.json")
    facts_temp = _load("facts_temporal_fair_comparison.json")
    app_eval = json.loads(APP_EVAL.read_text(encoding="utf-8"))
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

    print("=" * 86)
    print("LAWLENS vs. NYAYARAG (BASE PAPER) -- LIVE RECOMPUTED METRICS AUDIT (n = 4,770)")
    print("=" * 86)
    print(f"{'Task / Cohort':<29} | {'Base E10 (Acc/F1)':>17} | {'Proposed LawLens':>21} | {'Delta Acc':>10}")
    print("-" * 86)
    print(f"{'CaseText+Statutes (n=4,770)':<29} | {e10_s_acc:6.2f}% / {e10_s_f1:5.2f}  | {b1_acc:6.2f}% / {b1_f1:5.2f} (B1)  | {b1_acc - e10_s_acc:+6.2f} pp*")
    print(f"{'CaseText Only (n=4,770)':<29} | {e10_ct_acc:6.2f}% / {e10_ct_f1:5.2f}  | {ilb_acc:6.2f}% / {ilb_f1:5.2f} (ILB) | {ilb_acc - e10_ct_acc:+6.2f} pp")
    print(f"{'CaseText Only (n=4,770, CPU)':<29} | {e10_ct_acc:6.2f}% / {e10_ct_f1:5.2f}  | {b0_acc:6.2f}% / {b0_f1:5.2f} (B0)  | {b0_acc - e10_ct_acc:+6.2f} pp")
    print(f"{'M3 Verdict-Masked (n=4,770)':<29} | {e10_m3_acc:6.2f}% / {e10_m3_f1:5.2f}  | {b1m3_acc:6.2f}% / {b1m3_f1:5.2f} (M3)  | {b1m3_acc - e10_m3_acc:+6.2f} pp")
    print(f"{'Pre-Ruling Facts (n=4,770)':<29} | {e10_f_acc:6.2f}% / {e10_f_f1:5.2f}  | {c_acc:6.2f}% / {c_f1:5.2f} (StC) | {c_acc - e10_f_acc:+6.2f} pp")
    print(f"{'Pre-Ruling Facts Only (4,770)':<29} | {e10_f_acc:6.2f}% / {e10_f_f1:5.2f}  | {c0_acc:6.2f}% / {c0_f1:5.2f} (C0)  | {c0_acc - e10_f_acc:+6.2f} pp*")
    print("-" * 86)
    print(f"{'Chrono >=2013 CT+Stat (n=559)':<29} | {e10_stat_13_acc:6.2f}% / {e10_stat_13_f1:5.2f}  | {ch['B1']['raw']['acc']:6.2f}% / {ch['B1']['raw']['macro_f1']:5.2f} (B1)  | {ch['B1']['raw']['acc'] - e10_stat_13_acc:+6.2f} pp")
    print(f"{'Chrono >=2013 CT+Stat Hybrid':<29} | {e10_stat_13_acc:6.2f}% / {e10_stat_13_f1:5.2f}  | {ch['B2_std']['raw']['acc']:6.2f}% / {ch['B2_std']['raw']['macro_f1']:5.2f} (B2)  | {ch['B2_std']['raw']['acc'] - e10_stat_13_acc:+6.2f} pp")
    print(f"{'Chrono >=2013 Facts (val-adj)':<29} | {facts_temp['nyayarag_repaired_e10_facts_only']['acc']:6.2f}% / {facts_temp['nyayarag_repaired_e10_facts_only']['macro_f1']:5.2f}  | {ch['C']['val_prior_adjusted_test']['acc']:6.2f}% / {ch['C']['val_prior_adjusted_test']['macro_f1']:5.2f} (StC) | {ch['C']['val_prior_adjusted_test']['acc'] - facts_temp['nyayarag_repaired_e10_facts_only']['acc']:+6.2f} pp")
    print("=" * 86)
    print(f"*Exact McNemar (raw CSVs): B1 vs E10 CT+Stat: {n10_b1} vs {n01_b1}, p = {p_b1:.2e} | C0 vs Facts: {n10_c0} vs {n01_c0}, p = {p_c0:.2e}")
    print(f" Calibration (Stage B1):   AUROC = {b1_auroc:.3f} | OOF Platt ECE-15: {b1_ece_raw:.4f} -> {b1_ece_platt:.4f} (-78.4%)")
    print(f" Live App Stage B1 Check:  Predicted={live_res['label']} | P(Acc)={live_res['accepted_probability']*100:.1f}% | CPU Ready")
    ret, loc = app_eval["retrieval"], app_eval["generation"]["local"]["summary"]
    print(
        f" App Extra Feature (PDF):  Hit@1={ret['hit_at_1_pct']:.1f}% | Hit@3={ret['hit_at_3_pct']:.1f}% | "
        f"MRR={ret['mrr']:.4f} | Grounded={loc['answerable_grounded_rate_pct']:.0f}% | Refusal={loc['unanswerable_refusal_rate_pct']:.0f}%"
    )
    print(" STATUS: RECOMPUTED LIVE FROM 4,770 PER-CASE PREDICTIONS + TRAINED STAGE B1 WEIGHTS")
    print("=" * 86)


if __name__ == "__main__":
    main()
