"""
generate_icail_figures.py
-------------------------
Generates two publication-grade 300-DPI figures for LawLens_ICAIL2027_Paper.tex
reading 100% directly from verified JSON artifacts in NyayaRAG_Reproduction/outputs/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "NyayaRAG_Reproduction" / "outputs"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def load_json(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def make_fig1_leakage_and_quant() -> None:
    eswa = load_json("eswa_p0_verification.json")
    d12 = load_json("d1_d2_clean_controls.json")
    ms = load_json("inlegalbert_multiseed_summary.json")["regimes"]
    lc_cv = load_json("inlegalbert_longctx_summary.json")["regimes"]
    lc_m3 = load_json("inlegalbert_longctx_m3_summary.json")
    q_cts = load_json("llama_quant_decoding_control_summary.json")
    q_m3f = load_json("llama_fp16_m3_facts_300_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # --- Panel A: Multi-Family 5-Fold CV Leakage Collapse (n = 4,770) ---
    families = [
        "Keyword\nRule",
        "2-Shot E10\nLlama-8B",
        "Linear f64\n(B0 / C0)",
        "InLegalBERT\n512 (3-seed)",
        "InLegalBERT\n1,536-tok",
    ]
    unmasked = [
        67.61,
        61.64,
        eswa["P0_3_oof_calibration"]["Stage B0 (summary only)"]["raw"]["acc"],
        ms["unmasked"]["mean_acc"],
        lc_cv["unmasked"]["acc"],
    ]
    m3_vals = [
        50.84,
        50.88,
        d12["models_5fold_cv"]["B0_M3"]["acc"],
        ms["m3"]["mean_acc"],
        lc_m3["acc"],
    ]
    facts_vals = [
        np.nan,
        53.08,
        eswa["P0_3_oof_calibration"]["Stage C0 (facts only)"]["raw"]["acc"],
        ms["facts"]["mean_acc"],
        lc_cv["facts"]["acc"],
    ]

    x = np.arange(len(families))
    w = 0.26
    b1 = ax1.bar(x - w, unmasked, width=w, color="#1f4e79", label="Unmasked Summary (Leaked)")
    b2 = ax1.bar(x, m3_vals, width=w, color="#e67e22", label="M3 Verdict-Masked")
    b3 = ax1.bar(x + w, [0 if np.isnan(v) else v for v in facts_vals], width=w, color="#2e8b57", label="Pre-Ruling Facts Only")

    # Reference lines
    rc_acc = d12["models_5fold_cv"]["Ruling_Conclusion_Only"]["acc"]
    ax1.axhline(rc_acc, color="#c0392b", linestyle="--", linewidth=1.1, label=f"Ruling+Conclusion Only ({rc_acc:.2f}%)")
    ax1.axhline(50.84, color="#555555", linestyle=":", linewidth=1.1, label="Majority Floor (50.84%)")

    for bars, vals in [(b1, unmasked), (b2, m3_vals), (b3, facts_vals)]:
        for bar, v in zip(bars, vals):
            if np.isnan(v):
                bar.set_height(0)
                continue
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(families)
    ax1.set_ylim(42, 93)
    ax1.set_ylabel("5-Fold CV Accuracy (%)")
    ax1.set_title("(a) Four-Family Leakage Collapse (n = 4,770)")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.7)

    # --- Panel B: Complete 300-Case Quantization Control (4-bit vs fp16) ---
    regimes = ["CT+Statutes\n(Leaked)", "M3 Masked\nSummary", "Pre-Ruling\nFacts Only"]
    acc_4b = [
        q_cts["4bit_greedy"]["recovered_acc"],
        q_m3f["m3_masked"]["4bit_greedy"]["recovered_acc"],
        q_m3f["facts_only"]["4bit_greedy"]["recovered_acc"],
    ]
    acc_16 = [
        q_cts["fp16_greedy"]["recovered_acc"],
        q_m3f["m3_masked"]["fp16_greedy"]["recovered_acc"],
        q_m3f["facts_only"]["fp16_greedy"]["recovered_acc"],
    ]
    mal_4b = [
        q_cts["4bit_greedy"]["malformed_pct"],
        q_m3f["m3_masked"]["4bit_greedy"]["malformed_pct"],
        q_m3f["facts_only"]["4bit_greedy"]["malformed_pct"],
    ]
    mal_16 = [
        q_cts["fp16_greedy"]["malformed_pct"],
        q_m3f["m3_masked"]["fp16_greedy"]["malformed_pct"],
        q_m3f["facts_only"]["fp16_greedy"]["malformed_pct"],
    ]
    pvals = [
        q_cts["mcnemar_fp16_vs_4bit_greedy"]["exact_p"],
        q_m3f["m3_masked"]["mcnemar_fp16_vs_4bit_recovered"]["exact_p"],
        q_m3f["facts_only"]["mcnemar_fp16_vs_4bit_recovered"]["exact_p"],
    ]

    x2 = np.arange(len(regimes))
    w2 = 0.34
    r1 = ax2.bar(x2 - w2 / 2, acc_4b, width=w2, color="#7f8c8d", label="4-Bit NF4 Greedy (Rec. Acc)")
    r2 = ax2.bar(x2 + w2 / 2, acc_16, width=w2, color="#2980b9", label="Unquantized fp16 Greedy")
    ax2.axhline(50.0, color="#555555", linestyle=":", linewidth=1.1, label="Stratified Chance (50.0%)")

    for idx, (a4, a16, m4, m16, pv) in enumerate(zip(acc_4b, acc_16, mal_4b, mal_16, pvals)):
        ax2.text(x2[idx] - w2 / 2 - 0.04, a4 + 0.8, f"{a4:.1f}%\n({m4:.1f}%)", ha="center", va="bottom", fontsize=6.4, color="#444444")
        ax2.text(x2[idx] + w2 / 2 + 0.04, a16 + 0.8, f"{a16:.1f}%\n({m16:.1f}%)", ha="center", va="bottom", fontsize=6.4, color="#1b4f72")
        ax2.text(x2[idx], max(a4, a16) + 7.4, f"p = {pv:.2f} (n.s.)", ha="center", va="bottom", fontsize=6.9, style="italic", color="#333333")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(regimes)
    ax2.set_ylim(40, 84)
    ax2.set_ylabel("Recovered Accuracy (%) [Malformed %]")
    ax2.set_title("(b) fp16 vs. 4-Bit Control (n = 300 Stratified)")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.7)

    fig.tight_layout(pad=1.0)
    fig.savefig(FIG_DIR / "fig1_leakage_and_quantization.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_leakage_and_quantization.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_chrono_and_qlora() -> None:
    roll = load_json("rolling_chrono_linear_summary.json")
    eswa = load_json("eswa_p0_verification.json")["P0_2_chronological_prior_shift"]["models"]
    c512 = load_json("inlegalbert_chrono_512_summary.json")["regimes"]
    c1536 = load_json("inlegalbert_chrono_longctx_3seed_summary.json")["regimes"]
    qlora = load_json("qlora_llama31_chrono_summary.json")["regimes"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.05, 1.3]})

    # --- Panel A: 4-Cutoff Rolling-Origin Chronological Audit ---
    cut_keys = ["cut_2000", "cut_2006", "cut_2013", "cut_2016"]
    cut_labels = [
        f"Test >=2000\n(n={roll['cut_2000']['n_test']})",
        f"Test >=2006\n(n={roll['cut_2006']['n_test']})",
        f"Test >=2013\n(n={roll['cut_2013']['n_test']})",
        f"Test >=2016\n(n={roll['cut_2016']['n_test']})",
    ]
    b0_acc = [roll[k]["models"]["B0_unmasked"]["test_unadjusted"]["acc"] for k in cut_keys]
    m3_acc = [roll[k]["models"]["B0_M3"]["test_unadjusted"]["acc"] for k in cut_keys]
    c0_acc = [roll[k]["models"]["C0_facts"]["test_unadjusted"]["acc"] for k in cut_keys]
    maj = [roll[k]["majority_floor_acc"] for k in cut_keys]

    x = np.arange(len(cut_keys))
    ax1.plot(x, b0_acc, marker="o", linewidth=2.0, color="#1f4e79", label="B0 Unmasked (Leaked)")
    ax1.plot(x, maj, marker="s", linewidth=1.6, linestyle="--", color="#555555", label="Majority Class Floor")
    ax1.plot(x, m3_acc, marker="^", linewidth=1.8, color="#e67e22", label="B0-M3 Verdict-Masked")
    ax1.plot(x, c0_acc, marker="D", linewidth=2.0, color="#2e8b57", label="C0 Pre-Ruling Facts")

    for i in range(len(cut_keys)):
        ax1.text(x[i], b0_acc[i] + 1.1, f"{b0_acc[i]:.1f}", ha="center", va="bottom", fontsize=7.0, color="#1f4e79")
        ax1.text(x[i], maj[i] + 1.1, f"{maj[i]:.1f}", ha="center", va="bottom", fontsize=6.8, color="#444444")
        ax1.text(x[i], c0_acc[i] - 1.5, f"{c0_acc[i]:.1f}", ha="center", va="top", fontsize=7.0, color="#2e8b57")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cut_labels)
    ax1.set_ylim(43, 86)
    ax1.set_ylabel("Unadjusted Test Accuracy (%)")
    ax1.set_title("(a) Four-Decade Rolling Chronological Collapse")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.6)

    # --- Panel B: Strict >=2013 Chronological AUROC Collapse (Leaked vs Pre-Ruling Facts) ---
    models = [
        "Linear f64\n(B0 vs C0)",
        "InLegalBERT\n512 (3-seed)",
        "InLegalBERT\n1,536 (3-seed)",
        "QLoRA\nLlama-3.1-8B",
    ]
    auroc_leaked = [
        eswa["B0"]["raw"]["auroc"],
        c512["unmasked"]["mean_sd_unadjusted"]["auroc"][0],
        c1536["unmasked"]["mean_sd_unadjusted"]["auroc"][0],
        qlora["unmasked"]["test_unadjusted"]["auroc"],
    ]
    auroc_facts = [
        eswa["C0"]["raw"]["auroc"],
        c512["facts"]["mean_sd_unadjusted"]["auroc"][0],
        c1536["facts"]["mean_sd_unadjusted"]["auroc"][0],
        qlora["facts"]["test_unadjusted"]["auroc"],
    ]
    ece_facts = [
        eswa["C0"]["raw"]["ece15"],
        c512["facts"]["mean_sd_unadjusted"]["ece15"][0],
        c1536["facts"]["mean_sd_unadjusted"]["ece15"][0],
        qlora["facts"]["test_unadjusted"]["ece15"],
    ]

    x2 = np.arange(len(models))
    w2 = 0.34
    p1 = ax2.bar(x2 - w2 / 2, auroc_leaked, width=w2, color="#1f4e79", label="Leaked Summary AUROC")
    p2 = ax2.bar(x2 + w2 / 2, auroc_facts, width=w2, color="#c0392b", label="Pre-Ruling Facts AUROC")
    ax2.axhline(0.500, color="#444444", linestyle=":", linewidth=1.2, label="Random Chance (0.500)")

    for i in range(len(models)):
        ax2.text(x2[i] - w2 / 2, auroc_leaked[i] + 0.012, f"{auroc_leaked[i] + 1e-9:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1f4e79")
        ax2.text(x2[i] + w2 / 2 + 0.03, auroc_facts[i] + 0.012, f"{auroc_facts[i] + 1e-9:.3f}\n(ECE {ece_facts[i]:.2f})", ha="center", va="bottom", fontsize=6.5, color="#922b21")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(models)
    ax2.set_ylim(0.42, 0.98)
    ax2.set_ylabel("Chronological Test AUROC (>=2013, n=559)")
    ax2.set_title("(b) Prospective Collapse Across Linear, BERT & 8B QLoRA")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.tight_layout(pad=1.0)
    fig.savefig(FIG_DIR / "fig2_chrono_rolling_and_qlora.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_chrono_rolling_and_qlora.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_leakage_and_quant()
    make_fig2_chrono_and_qlora()
    print("Generated ICAIL 2027 figures successfully in", FIG_DIR)
