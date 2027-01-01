"""
generate_comparison_figure.py
-----------------------------
Generates a publication-grade 300-DPI 3-panel visual comparison figure directly
from verified JSON outputs on disk (zero hardcoded synthetic values):
  Panel A: Table 3 — Paper Reported vs Executed Llama-3.1-8B Baseline vs Proposed LawLens
  Panel B: Section 8 — Exact Paired McNemar Ablation Deltas (n = 4,770)
  Panel C: Table 4 — Explanation Quality (ROUGE-L, BLEU, METEOR, MiniLM SemSim)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def main() -> None:
    t34 = json.loads((OUT / "nyayarag_full_table3_table4_report.json").read_text(encoding="utf-8"))
    aud = json.loads((OUT / "nyayarag_section3_8_table6_audit.json").read_text(encoding="utf-8"))
    ilb_ms = json.loads((OUT / "inlegalbert_multiseed_summary.json").read_text(encoding="utf-8"))["regimes"]
    sec8 = aud["section8_ablation_mcnemar"]

    # Map completed Single Table 3 & Table 4 rows
    t3_done = {r["config"]: r for r in t34["table3"] if r["partition"] == "single" and r["status"] == "DONE"}
    t4_done = {r["config"]: r for r in t34["table4"] if r["partition"] == "single" and r["status"] == "DONE"}

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # --- Panel A: 3-Way Accuracy Comparison (ALL 7/7 Single Pipelines) ---
    ax = axes[0]
    labels_a = ["CT\nOnly", "CT +\nStat", "CT +\nPrec", "CT +\nSim(RAG)", "CT +\nSt+Pr", "Facts\nOnly", "Facts +\nSt+Pr"]
    cfgs_a = [
        "casetext_only",
        "casetext_statutes",
        "casetext_precedents",
        "casetext_similar_cases",
        "casetext_statutes_precedents",
        "facts_only",
        "facts_statutes_precedents",
    ]
    ll_14_path = OUT / "lawlens_over_base14_summary.json"
    ll_14 = json.loads(ll_14_path.read_text(encoding="utf-8"))["pipelines"] if ll_14_path.exists() else {}
    paper_acc = [t3_done[c]["paper"]["acc"] for c in cfgs_a]
    base_acc = [t3_done[c]["reproduced_recovered"]["acc"] for c in cfgs_a]
    lawlens_acc = [
        ilb_ms["unmasked"]["mean_acc"],
        sec8["lawlens_stage_b1_vs_e10_ct_stat"]["acc_a"],
        ll_14["single:casetext_precedents"]["lawlens_calibrated"]["acc"],
        ll_14["single:casetext_similar_cases"]["lawlens_calibrated"]["acc"],
        ll_14["single:casetext_statutes_precedents"]["lawlens_calibrated"]["acc"],
        sec8["lawlens_c0_facts_vs_e10_facts"]["acc_a"],
        ll_14["single:facts_statutes_precedents"]["lawlens_calibrated"]["acc"],
    ]

    x = np.arange(len(labels_a))
    w = 0.26
    b1 = ax.bar(x - w, paper_acc, width=w, label="Paper Table 3", color="#94a3b8")
    b2 = ax.bar(x, base_acc, width=w, label="Our Executed E10 (Llama-3.1-8B)", color="#2563eb")
    b3_x = [xi + w for xi, v in zip(x, lawlens_acc) if not np.isnan(v)]
    b3_v = [v for v in lawlens_acc if not np.isnan(v)]
    b3 = ax.bar(b3_x, b3_v, width=w, label="LawLens Proposed (B1 / ILB / C0)", color="#16a34a")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.axhline(50.0, color="#dc2626", linestyle="--", linewidth=0.9, alpha=0.6, label="Chance (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylim(40, 86)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("A. Table 3: 3-Way Accuracy (n = 4,770)", fontweight="bold", pad=10)
    ax.legend(fontsize=7.5, loc="upper right", frameon=True)

    # --- Panel B: Section 8 Paired Ablation Deltas ---
    ax = axes[1]
    ab_items = [
        ("LawLens Stage B1\nvs Base CT+Stat", sec8["lawlens_stage_b1_vs_e10_ct_stat"]),
        ("+ChromaDB RAG\n(SimCases vs CT)", sec8["add_chromadb_similar_cases (CT+SimCases vs CT_Only)"]),
        ("+Statutes\n(CT+Stat vs CT)", sec8["add_statutes (CT+Stat vs CT_Only)"]),
        ("+Stat & Prec\n(vs CT Only)", sec8["add_statutes_and_precedents (CT+Stat+Prec vs CT_Only)"]),
        ("+Precedents\n(vs CT+Stat)", sec8["add_precedents (CT+Stat+Prec vs CT+Stat)"]),
        ("Remove Ratio\n(Facts vs CT)", sec8["remove_ruling_via_facts (Facts_Only vs CT_Only)"]),
        ("Verdict Mask\n(M3 vs CT)", sec8["surgical_verdict_masking (M3_Masked vs CT_Only)"]),
    ]
    ab_labels = [k for k, _ in ab_items]
    ab_deltas = [v["delta_acc_pp"] for _, v in ab_items]
    ab_ps = [v["exact_mcnemar_p"] for _, v in ab_items]
    colors_b = ["#16a34a" if d > 0 else ("#64748b" if p > 0.05 else "#dc2626") for d, p in zip(ab_deltas, ab_ps)]

    y_pos = np.arange(len(ab_labels))
    bars_b = ax.barh(y_pos, ab_deltas, color=colors_b, height=0.58)
    ax.axvline(0, color="#0f172a", linewidth=1.0)
    for bar, d, p in zip(bars_b, ab_deltas, ab_ps):
        sig = "***" if p < 1e-3 else ("*" if p < 0.05 else "ns")
        offset = 0.4 if d >= 0 else -0.4
        ha = "left" if d >= 0 else "right"
        ax.text(d + offset, bar.get_y() + bar.get_height() / 2, f"{d:+.2f} pp ({sig})", va="center", ha=ha, fontsize=8, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ab_labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(-20.0, 15.5)
    ax.set_xlabel("Paired Accuracy Change (percentage points)")
    ax.set_title("B. Section 8: Exact McNemar Ablations", fontweight="bold", pad=10)

    # --- Panel C: Table 4 Explanation Quality ---
    ax = axes[2]
    rl_o = [t4_done[c]["reproduced"]["rouge_l"] for c in cfgs_a]
    me_o = [t4_done[c]["reproduced"]["meteor"] for c in cfgs_a]
    bl_o = [t4_done[c]["reproduced"]["bleu"] for c in cfgs_a]
    ms_o = [t4_done[c]["reproduced"].get("semsim_minilm_l6_v2") or 0.0 for c in cfgs_a]
    has_ms = any(v > 0 for v in ms_o)

    w2 = 0.19 if has_ms else 0.25
    offsets = [-1.5 * w2, -0.5 * w2, 0.5 * w2, 1.5 * w2] if has_ms else [-w2, 0.0, w2]
    ax.bar(x + offsets[0], rl_o, width=w2, label="ROUGE-L", color="#0284c7")
    ax.bar(x + offsets[1], me_o, width=w2, label="METEOR", color="#7c3aed")
    ax.bar(x + offsets[2], bl_o, width=w2, label="BLEU-4", color="#f59e0b")
    if has_ms:
        ax.bar(x + offsets[3], ms_o, width=w2, label="SemSim (MiniLM)", color="#10b981")

    for i, c in enumerate(cfgs_a):
        ax.text(x[i] + offsets[0], rl_o[i] + 0.012, f"{rl_o[i]:.2f}", ha="center", va="bottom", fontsize=7)
        if has_ms:
            ax.text(x[i] + offsets[3], ms_o[i] + 0.012, f"{ms_o[i]:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylim(0, 0.92 if has_ms else 0.36)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title("C. Table 4: Explanation Quality (n = 4,770)", fontweight="bold", pad=10)
    ax.legend(fontsize=7.5, loc="upper right", frameon=True)

    fig.suptitle("NyayaRAG (arXiv:2508.00709v3) Verified Reproduction & LawLens Comparison", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_png = OUT / "fig_nyayarag_100pct_comparison.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 300-DPI comparison figure -> {out_png}")


if __name__ == "__main__":
    main()
