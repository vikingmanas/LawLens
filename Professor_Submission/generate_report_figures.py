"""
generate_report_figures.py
--------------------------
Generates 5 clean, high-DPI figures for the Galgotias University SoAI B.Tech Project Report:
  1. fig1_architecture.png    : 3-Tier Web + Dual-Track ML Architecture
  2. fig2_usecase_sequence.png: Use Case & Sequence Diagram for LawLens QA
  3. fig3_dfd_class.png       : Level-1 DFD & Core Module Class Diagram
  4. fig4_leakage_collapse.png: Leaked vs. M3-Masked vs. Facts Accuracy (n = 4,770)
  5. fig5_dli_census.png      : Multi-Benchmark DLI Census Across 6 Indian LJP Corpora (n = 21,390)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

OUT = Path(__file__).resolve().parent / "report_figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.9


def box(ax, x, y, w, h, title, body="", fc="#F8FAFC", ec="#1E3A8A", tc="#0F172A", fs=9):
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.4
    )
    ax.add_patch(rect)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=fs - 1.3, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)


def arrow(ax, x1, y1, x2, y2, label="", color="#1E293B"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", color=color, lw=1.3)
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.02, label, ha="center", va="bottom", fontsize=7.5, color="#334155",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "LawLens (SoAI-191) 3-Tier Web & Dual-Track ML Architecture",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A")

    # Tier 1: Presentation
    box(ax, 0.04, 0.72, 0.92, 0.17, "Tier 1: Presentation Layer (Web UI — HTML5 / CSS3 / PDF.js)",
        "Split-screen PDF Viewer | Natural-Language Query Bar | Clickable [Page X, Para Y] Citation Chips | Statute & Leakage Badges",
        fc="#EFF6FF", ec="#1D4ED8", fs=9.5)

    # Tier 2: Middle Tier
    box(ax, 0.04, 0.40, 0.43, 0.22, "Tier 2A: FastAPI Application Server",
        "/api/upload, /api/load-sample, /api/ask\nPyMuPDF Page/Para Chunker + Statute Regex\nHybrid TF-IDF + BM25 Retriever + Refusal Guard",
        fc="#F0FDF4", ec="#15803D", fs=9)
    box(ax, 0.53, 0.40, 0.43, 0.22, "Tier 2B: LLM & Leakage Audit Engine",
        "Groq / Gemini / Local Extractive Grounded QA\nDispositionKB + Hybrid OSD Sentence Masking (M3)\nComposite DLI, Invariance Reg. & SAR Attribution",
        fc="#FEF3C7", ec="#B45309", fs=9)

    # Tier 3: Data Layer
    box(ax, 0.04, 0.08, 0.28, 0.21, "Data Tier A: Uploaded PDFs",
        "In-memory Page/Para Chunks\nJSON Evaluation Logs (12-Q Suite)",
        fc="#F8FAFC", ec="#475569", fs=8.5)
    box(ax, 0.36, 0.08, 0.28, 0.21, "Data Tier B: NyayaRAG Corpus",
        "4,962 Single / 4,930 Multi Cases\nFixed-Code Llama-3.1 & InLegalBERT",
        fc="#F8FAFC", ec="#475569", fs=8.5)
    box(ax, 0.68, 0.08, 0.28, 0.21, "Data Tier C: 6-Corpus Census",
        "21,390 Cases (NyayaRAG, ILDC,\nPredEx, TathyaNyaya) + KB YAML",
        fc="#F8FAFC", ec="#475569", fs=8.5)

    arrow(ax, 0.26, 0.72, 0.26, 0.62, "HTTP/JSON")
    arrow(ax, 0.74, 0.72, 0.74, 0.62, "Audit API")
    arrow(ax, 0.47, 0.51, 0.53, 0.51, "Context")
    arrow(ax, 0.18, 0.40, 0.18, 0.29)
    arrow(ax, 0.50, 0.40, 0.50, 0.29)
    arrow(ax, 0.82, 0.40, 0.82, 0.29)

    fig.tight_layout()
    fig.savefig(OUT / "fig1_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig2_usecase_sequence():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.8), dpi=220)

    # Left: Use Case Diagram
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title("Use Case Model (LawLens System)", fontsize=10, fontweight="bold", color="#0F172A")
    rect = patches.Rectangle((0.28, 0.08), 0.68, 0.84, fill=True, facecolor="#F8FAFC", edgecolor="#334155", lw=1.3)
    ax1.add_patch(rect)
    ax1.text(0.62, 0.88, "<<system>> LawLens", ha="center", fontsize=9, fontweight="bold", color="#1E3A8A")

    # Actors
    box(ax1, 0.02, 0.62, 0.20, 0.14, "Legal Analyst /\nStudent", fc="#EFF6FF", ec="#1D4ED8", fs=8)
    box(ax1, 0.02, 0.24, 0.20, 0.14, "ML Benchmark\nAuditor", fc="#FEF3C7", ec="#B45309", fs=8)

    ucs = [
        (0.62, 0.74, "UC1: Upload / Load Sample PDF"),
        (0.62, 0.58, "UC2: Ask Grounded Question"),
        (0.62, 0.42, "UC3: Verify [Page X, Para Y]"),
        (0.62, 0.26, "UC4: Audit Dataset DLI & Mask"),
        (0.62, 0.12, "UC5: Repair Leaked Summaries"),
    ]
    for cx, cy, lbl in ucs:
        el = patches.Ellipse((cx, cy), 0.56, 0.10, facecolor="white", edgecolor="#1E3A8A", lw=1.1)
        ax1.add_patch(el)
        ax1.text(cx, cy, lbl, ha="center", va="center", fontsize=7.8, color="#0F172A")
    for cy in (0.74, 0.58, 0.42):
        ax1.plot([0.22, 0.34], [0.69, cy], color="#1D4ED8", lw=1.1)
    for cy in (0.26, 0.12):
        ax1.plot([0.22, 0.34], [0.31, cy], color="#B45309", lw=1.1)

    # Right: Sequence Diagram
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("Sequence Diagram: Grounded Legal QA", fontsize=10, fontweight="bold", color="#0F172A")
    objs = [("User", 0.10), ("FastAPI", 0.36), ("Retriever", 0.63), ("LLM+Guard", 0.90)]
    for nm, xp in objs:
        box(ax2, xp - 0.09, 0.84, 0.18, 0.09, nm, fc="#EFF6FF", ec="#1D4ED8", fs=8)
        ax2.plot([xp, xp], [0.08, 0.84], linestyle="--", color="#64748B", lw=1.0)

    steps = [
        (0.74, 0.10, 0.36, "1. POST /api/upload (PDF)"),
        (0.63, 0.36, 0.63, "2. Index Page/Para Chunks"),
        (0.52, 0.10, 0.36, "3. POST /api/ask (Query)"),
        (0.41, 0.36, 0.63, "4. Top-5 TF-IDF + BM25"),
        (0.30, 0.63, 0.90, "5. Score >= tau? Else Refuse"),
        (0.19, 0.90, 0.36, "6. Cited Answer [Page, Para]"),
        (0.10, 0.36, 0.10, "7. Render PDF Highlight"),
    ]
    for yp, x1, x2, lbl in steps:
        arrow(ax2, x1, yp, x2, yp, lbl, color="#0F172A")

    fig.tight_layout()
    fig.savefig(OUT / "fig2_usecase_sequence.png", bbox_inches="tight")
    plt.close(fig)


def fig3_dfd_class():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.6), dpi=220)

    # Left: Level-1 DFD
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title("Level-1 Data Flow Diagram (DFD)", fontsize=10, fontweight="bold", color="#0F172A")
    box(ax1, 0.03, 0.65, 0.24, 0.16, "Judgment PDF /\nLJP Corpus", fc="#EFF6FF", ec="#1D4ED8", fs=8)
    box(ax1, 0.37, 0.65, 0.26, 0.16, "1.0 Segment &\nStatute Parser", fc="#F0FDF4", ec="#15803D", fs=8)
    box(ax1, 0.72, 0.65, 0.25, 0.16, "D1: Chunk &\nOSD Index", fc="#FEF3C7", ec="#B45309", fs=8)
    box(ax1, 0.37, 0.30, 0.26, 0.18, "2.0 Hybrid\nRetrieval & Guard", fc="#F0FDF4", ec="#15803D", fs=8)
    box(ax1, 0.72, 0.30, 0.25, 0.18, "3.0 Citation QA /\nDLI Audit Report", fc="#EFF6FF", ec="#1D4ED8", fs=8)
    box(ax1, 0.03, 0.30, 0.24, 0.18, "User Query /\nAudit CLI", fc="#EFF6FF", ec="#1D4ED8", fs=8)
    arrow(ax1, 0.27, 0.73, 0.37, 0.73, "Raw Text")
    arrow(ax1, 0.63, 0.73, 0.72, 0.73, "Chunks")
    arrow(ax1, 0.27, 0.39, 0.37, 0.39, "Query")
    arrow(ax1, 0.84, 0.65, 0.54, 0.48, "Top-k")
    arrow(ax1, 0.63, 0.39, 0.72, 0.39, "Verified")

    # Right: Core Class Diagram
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("Core Class Diagram (app & leakaudit)", fontsize=10, fontweight="bold", color="#0F172A")
    box(ax2, 0.04, 0.58, 0.42, 0.30, "HybridLegalIndex",
        "+ chunks: List[PagePara]\n+ build_index()\n+ search(query, k=5)", fc="#F8FAFC", ec="#1E3A8A", fs=8)
    box(ax2, 0.54, 0.58, 0.42, 0.30, "GroundedLLMEngine",
        "+ provider: groq|gemini|local\n+ refusal_threshold: float\n+ generate_answer()", fc="#F8FAFC", ec="#1E3A8A", fs=8)
    box(ax2, 0.04, 0.14, 0.42, 0.30, "DispositionKB",
        "+ families: RegEx[]\n+ exclusion_guards: RegEx[]\n+ score_sentence_fast()", fc="#FFFBEB", ec="#B45309", fs=8)
    box(ax2, 0.54, 0.14, 0.42, 0.30, "OutcomeSentenceDetector",
        "+ mode: rules|tfidf|bert\n+ mask_documents_batch()\n+ compute_dli()", fc="#FFFBEB", ec="#B45309", fs=8)
    arrow(ax2, 0.46, 0.73, 0.54, 0.73, "feeds")
    arrow(ax2, 0.46, 0.29, 0.54, 0.29, "guards")

    fig.tight_layout()
    fig.savefig(OUT / "fig3_dfd_class.png", bbox_inches="tight")
    plt.close(fig)


def fig4_leakage_collapse():
    families = ["Keyword Rule\n(Zero-Learning)", "Prompted 4-bit\nLlama-3.1-8B", "Converged TF-IDF\nProbe (float64)", "Fine-Tuned\nInLegalBERT"]
    unmasked = [67.61, 61.64, 73.71, 77.17]
    m3_masked = [50.84, 50.88, 58.97, 57.09]
    facts_only = [52.14, 53.08, 56.73, 55.74]

    x = np.arange(len(families))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.8, 4.4), dpi=220)
    b1 = ax.bar(x - w, unmasked, w, label="Unmasked Summary (Leaked)", color="#1D4ED8", edgecolor="#0F172A")
    b2 = ax.bar(x, m3_masked, w, label="M3 Sentence-Masked", color="#F59E0B", edgecolor="#0F172A")
    b3 = ax.bar(x + w, facts_only, w, label="Pre-Ruling Facts Only", color="#10B981", edgecolor="#0F172A")
    ax.axhline(50.84, color="#DC2626", linestyle="--", linewidth=1.2, label="Majority-Class Floor (50.84%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("Accuracy (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("Decision-Text Leakage Collapse Across Four Model Families (n = 4,770 SCI Cases)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(families, fontsize=8.5)
    ax.set_ylim(40, 86)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_leakage_collapse.png", bbox_inches="tight")
    plt.close(fig)


def fig5_dli_census():
    # Exact verified numbers from LeakAudit_LJP/results/census/census.json
    corpora = [
        "NyayaRAG Multi\n(n=3,629)",
        "NyayaRAG Single\n(n=4,770)",
        "TathyaNyaya\n(n=2,389)",
        "ILDC Single\n(n=5,000)",
        "PredEx Leaked\n(n=2,801)",
        "PredEx Clean\n(n=2,801)",
    ]
    dlis = [0.5337, 0.5277, 0.0313, 0.0285, 0.0222, 0.0215]
    lo = [0.5337 - 0.5184, 0.5277 - 0.5112, 0.0313 - 0.0253, 0.0285 - 0.0234, 0.0222 - 0.0158, 0.0215 - 0.0152]
    hi = [0.5501 - 0.5337, 0.5402 - 0.5277, 0.0376 - 0.0313, 0.0341 - 0.0285, 0.0289 - 0.0222, 0.0282 - 0.0215]
    colors = ["#DC2626", "#DC2626", "#16A34A", "#16A34A", "#16A34A", "#16A34A"]

    x = np.arange(len(corpora))
    fig, ax = plt.subplots(figsize=(8.8, 4.2), dpi=220)
    bars = ax.bar(x, dlis, yerr=[lo, hi], capsize=4, color=colors, edgecolor="#0F172A", alpha=0.9)
    ax.axhline(0.25, color="#B91C1C", linestyle="--", lw=1.1, label="HIGH Leakage Threshold (DLI >= 0.25)")
    ax.axhline(0.08, color="#D97706", linestyle=":", lw=1.1, label="MODERATE Threshold (DLI >= 0.08)")

    for bar, v in zip(bars, dlis):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_ylabel("Decision Leakage Index (DLI)", fontsize=9.5, fontweight="bold")
    ax.set_title("Multi-Benchmark DLI Census Across Six Indian LJP Corpora (21,390 Cases Total)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(corpora, fontsize=8)
    ax.set_ylim(0, 0.65)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_dli_census.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_architecture()
    fig2_usecase_sequence()
    fig3_dfd_class()
    fig4_leakage_collapse()
    fig5_dli_census()
    print("Generated 5 figures in", OUT)
