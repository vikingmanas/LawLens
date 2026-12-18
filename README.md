<h1 align="center">
  LawLens (SoAI-191)
</h1>
<p align="center">
  <b>A Retrieval-Augmented, Source-Grounded Question-Answering System for Legal Judgments &amp; Indian Legal Judgment Prediction</b>
</p>
<p align="center">
  B.Tech CSE (Sem VII) Project &amp; Research Paper • School of Computer Science &amp; Engineering, Galgotias University (Odd 2026–2027) • <b>UN SDG Goal 16</b> (Access to Justice for All)
</p>

---

## Project Details

| Field | Details |
|---|---|
| **Project ID** | `SoAI-191` (*Application of Machine Learning*) |
| **Project Outcome** | Project and Research Paper (`SCOPUS Conference` / `SCOPUS Journal`) |
| **Authors** | Manas Dubey (`23SCSE1410020` / `23131410121`), Ritwick Srivastava (`23SCSE1410027` / `23131410171`) |
| **Faculty Guide** | Mr. Dinesh Tiwari (`GUSCSE202640031`) |
| **Research Foundation** | Built upon &amp; extending [NyayaRAG (Nigam et al., IJCNLP-AACL 2025)](https://arxiv.org/abs/2508.00709) |

---

## Overview

Legal judgments are lengthy, structurally dense, and filled with statutory citations and judicial precedents. General-purpose LLMs frequently hallucinate on court cases (58%–88% in prior benchmarks), and even commercial legal RAG systems exhibit 17%–33% unsupported claims.

**LawLens** addresses this across two integrated tracks:

1. **Source-Grounded Legal Document QA (Application Track):**
   - Ingests uploaded legal judgments / PDFs and segments them into structured sections while preserving **page numbers and paragraph indices**.
   - Converts sections into vector embeddings stored in a vector database for semantic retrieval.
   - Answers natural-language questions **strictly from retrieved document context**, attaching exact **page and paragraph-level references** so users can verify every claim directly against the source judgment.
2. **Statutory-Precedent Fusion for Judgment Prediction (Research Track — `NyayaRAG_Reproduction/`):**
   - Reproduces and audits the single-document Supreme Court of India benchmark from **NyayaRAG** (`L-NLProc/NyayaRAG`, `4,962` source records / `n = 4,770` binary cases).
   - Diagnoses baseline failure modes (`19.69%` malformed `##PREDICTION:` tags, `95.4%` Rejected-class skew, `5.37%` Class-1 recall) and proposes **Algorithm 3.1: Statutory-Precedent Fusion** — combining canonical output recovery, 28 verdict-polarity features, 5 L2-normalized sublinear TF-IDF views, leak-free temporal-aware cosine k-NN retrieval (`precedent_year <= query_year`), and convex L2-regularized logistic calibration under 5-fold stratified cross-validation.

---

## Key Verified Results (`n = 4,770` Binary SCI Cases, 5-Fold Stratified CV)

| Category | Method / Configuration | Accuracy (%) | Macro-Precision (%) | Macro-Recall (%) | Macro-F1 (%) |
|---|---|---:|---:|---:|---:|
| Paper Reference | Facts Only | 51.13 | 51.36 | 51.30 | 50.68 |
| Paper Reference | CaseText Only | 62.27 | 33.50 | 30.88 | 29.45 |
| Paper Reference | CaseText + Statutes | 67.07 | 45.29 | 44.55 | 44.32 |
| Paper Reference | CaseText + Statutes + Precedents | 64.71 | 43.50 | 42.98 | 42.78 |
| Baseline Implementation | CaseText Only (Strict Parsed, `n = 3,818`) | 53.64 | 55.59 | 51.21 | 40.47 |
| Baseline Implementation | CaseText Only (Strict + Unparsed → 0, `n = 4,770`) | 51.55 | 54.53 | 50.79 | 38.35 |
| Baseline Implementation | CaseText Only (Tag + Explanation Recovered, `n = 4,770`) | 52.49 | 57.58 | 51.76 | 40.66 |
| **Execution 1 (Stage A)** | Explanation Calibration | 68.20 | 68.19 | 68.18 | 68.18 |
| **Execution 2 (Stage B1)** | **CaseText + Statutes Fusion (Best Overall)** | **73.73** | **74.03** | **73.63** | **73.59** |
| **Execution 3 (Stage B2)** | Full Hybrid + Temporal k-NN + LLM | 72.54 ± 1.57 | 72.55 ± 1.57 | 72.50 ± 1.58 | 72.51 ± 1.58 |
| **Execution 4 (Stage C)** | Pre-Ruling (`Facts + Statutes + Cited + Temporal k-NN`) | 58.09 | 58.12 | 57.99 | 57.86 |

- **Section & prompt audit (`n = 4,770`):** `85.7%` (`4,086`) contain `Ruling by Present Court (Decision)` and `92.9%` (`4,432`) contain `Conclusion` (traced directly to NyayaRAG Table 2's summarization prompt).
- **Zero-learning & neural leakage confirmation (`reviewer_experiments.py`, `kaggle_inlegalbert_eval.py`):** On unmasked summaries, a deterministic keyword rule reaches **`67.61%`** (dropping to the majority floor **`50.84%`** on `M3` masked inputs), linear probes drop from **`73.75%`** to **`58.99%`** (`B1-M3`, `p_Holm = 7.4e-14`; matched-length truncation stays at `64.63%`), and fine-tuned **`InLegalBERT`** (5-fold CV, 512 tokens) drops **`-20.08 pp`** from **`77.17%`** (AUROC `0.8528`) to **`57.09%`** (`M3`, AUROC `0.6031`) and **`55.74%`** (`facts`, AUROC `0.5738`).
- **Dual-annotator human mask audit (`E8`, `n = 150`):** `100.0%` inter-annotator agreement (**Cohen's κ = 1.00**), confirming only `1.33%` (`2/150`) residual decision leakage after `M3` masking.
- **Controlled GPU re-run on masked `M3` inputs (`kaggle_masked_llm_eval.py`, `n = 4,770`):** Re-running prompted 4-bit `Llama-3.1-8B-Instruct` on `M3` drops accuracy to **`50.94%`** (`35.40%` macro-F1, `1.92%` Class-1 recall), and Stage A-M calibration reaches **`55.05%`** (converged LR; `55.20%` baseline solver, `-12.92 pp` vs. unmasked Stage A).
- **Robustness & chronological shift (`verify_and_revise.py`, `reviewer_experiments.py`):** Group-aware CV for near-duplicates (cosine `>= 0.90` and 5-shingle Jaccard `>= 0.80`), `5×5` repeated CV with Nadeau–Bengio corrected tests (`df = 24`, Holm), `5×3` nested CV, and strict chronological split (`train <= 2005`, `test >= 2013`, `n = 559`: `B1 = 74.42%`, `B2_std = 78.18%`, `B1-M3 = 54.92%`, `C = 50.98%`).
- **Generalization & external replication (`e13_generalization_audit.py`, `E13`):** 3-class `n = 4,962` drops **`-15.98 pp`** (`71.20% → 55.22%`; keyword `64.99% → 48.87%`); NyayaRAG multi-document partition (`n = 4,930`) exhibits **`83.94%`** *Ruling* and **`91.44%`** *Conclusion* leakage; and external expert-segmented **PredEx** (`n = 2,801`) converges at **`60.37%`** (`AUROC 0.644`), matching NyayaRAG's masked/pre-ruling ceiling.
- **Fixed-code prompted LLM across all 4 NyayaRAG configs (`kaggle_e10_eval.py`, `E10`, all `n = 4,770`):** Fixing syntax/variable/slicing bugs yields **`65.28%` Acc / `65.22%` M-F1** on unmasked *CaseText + Statutes* and **`64.44%` / `64.03%`** on *CaseText + Statutes + Precedents*, dropping **`-12.20 pp`** to **`53.08%` / `53.01%`** on pre-ruling *Facts Only* — completing **all 15 / 15** reviewer critique experiments across the full `n = 4,770` binary set.

---

## Repository Structure

```text
LawLens/
├── README.md                        # Project overview (this file)
├── .gitignore                       # Ignores virtualenvs, .env, HF cache, *.zip, and __pycache__
├── requirements.txt                 # Shared Python dependencies (app + research)
├── app/                             # Working Source-Grounded Legal PDF Q&A Web App (FastAPI + PDF.js)
│   ├── README.md                    # App quick-start & API configuration
│   ├── main.py                      # FastAPI backend (/api/upload, /api/load-sample, /api/ask)
│   ├── pdf_processor.py             # PyMuPDF page/paragraph chunking + statute & M3 cue audit
│   ├── retriever.py                 # Hybrid TF-IDF cosine + saturating BM25 + legal synonym expansion
│   ├── llm_engine.py                # Strict citation-grounded Gemini / Groq / Local fallback + refusal guard
│   ├── sample_pdf.py                # 1-click sample Supreme Court judgment PDF generator
│   ├── evaluate_lawlens.py          # Objective 5 QA retrieval, citation & refusal evaluation suite
│   ├── evaluation_results.json      # Verified 12-question benchmark results (Local & live Groq)
│   └── static/                      # Split-screen PDF viewer + clickable [Page X, ¶Y] UI
├── docs/
│   └── PROJECT_PROGRESS_AND_ACHIEVEMENTS.md  # Full Phase 1–5 progress, metrics & roadmap
├── Professor_Submission/            # Consolidated submission bundle for faculty review
│   ├── README.md                    # Index of all submission deliverables
│   ├── LawLens_IEEE_Paper.tex       # Clean IEEEtran conference/journal manuscript
│   ├── Phase1_2_*.docx              # Phase 1 & 2 Problem Identification + Literature Review
│   ├── Phase3..5_*.docx / Alg*.docx # Formal Phase 3–5 Word reports & Algorithm 3.1
│   ├── *.md                         # Markdown technical reports & first draft
│   └── *.json / *.csv               # Verified benchmark, audit & revision result files
└── NyayaRAG_Reproduction/           # Self-contained research reproduction & experiments
    ├── README.md                    # Reproduction guide & layout
    ├── requirements.txt
    ├── run_methodology.py           # 5-fold CV evaluation for Stages A, B1, B2, C
    ├── extra_experiments.py         # Audit, leak-control masking, pre-ruling ablations & chronological split
    ├── verify_and_revise.py         # Full table verification, M3 masking, near-dup & 5x3 nested CV
    ├── reviewer_experiments.py      # E1-E7, E14-E15 audit (keyword rule, ECE/Brier, Nadeau-Bengio, length control)
    ├── e13_generalization_audit.py  # E13 3-class (4,962), multi-doc (4,930) & external PredEx (2,801) audit
    ├── kaggle_masked_llm_eval.py    # GPU re-run of Llama-3.1-8B-Instruct on masked inputs
    ├── kaggle_e10_eval.py           # E10 fixed-code GPU re-run of remaining 3 NyayaRAG prompt configs
    ├── kaggle_inlegalbert_eval.py   # 5-fold InLegalBERT neural leakage benchmark (E9)
    ├── split_data.py                # Dataset chunking utility
    ├── code/                        # Upstream NyayaRAG inference & summarization scripts
    ├── CSVS/                        # Baseline CaseText Only predictions (results_chunk_1..4.csv)
    ├── data/                        # Ground-truth labels (single_labels.json) & HF dataset links
    ├── outputs/                     # Saved JSON summaries and out-of-fold prediction CSVs
    └── images/                      # Architecture diagrams & assets
```

---

## Quick Start: Running the LawLens Web Application (`app/`)

1. **Install dependencies from the repository root:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Start the FastAPI server:**
   ```bash
   uvicorn app.main:app --reload
   ```
3. **Open `http://127.0.0.1:8000`** in your browser:
   - Click **Load Sample SCI Judgment** (or upload any legal PDF).
   - Ask questions and click any **`[Page X, ¶Y]`** citation badge to highlight the exact paragraph in the split-screen PDF viewer.
   - Optionally configure a free **Gemini** or **Groq** API key in **Settings** (or run 100% offline in Local Extractive Grounded mode).
4. **Run the Objective 5 QA & Citation Evaluation benchmark:**
   ```bash
   python -m app.evaluate_lawlens
   ```
   Verified results (`app/evaluation_results.json`): `Hit@1 = 87.5%`, `Hit@3 = 100.0%`, `MRR = 0.9375`; `100.0%` Grounded Answer Rate, `100.0%` Citation Presence, `100.0%` Citation Validity, and `100.0%` Unanswerable Refusal Rate in both Local and live Groq (`openai/gpt-oss-120b`) modes.

---

## Getting Started (Reproducing Research Experiments)

1. **Navigate to the reproduction workspace and install dependencies:**
   ```bash
   cd NyayaRAG_Reproduction
   pip install -r requirements.txt
   ```
2. **Download the large dataset archives (excluded from Git due to GitHub's 100 MB limit):**
   See [NyayaRAG_Reproduction/data/README.md](NyayaRAG_Reproduction/data/README.md) for direct links to the [L-NLProc/NyayaRAG](https://huggingface.co/datasets/L-NLProc/NyayaRAG) dataset on Hugging Face (`3.CaseText_Statutes.zip`, `7.Facts Only.zip`, `8.Facts_Statutes_Precedents.zip`), and place them in `NyayaRAG_Reproduction/data/`.
3. **Run the main 5-fold CV methodology, supplementary ablations, and full audit/revision suite:**
   ```bash
   python run_methodology.py
   python extra_experiments.py --boot 2000
   python verify_and_revise.py
   ```

---

## Acknowledgment & Upstream Citation

The judgment prediction benchmark, dataset, and baseline scripts in `NyayaRAG_Reproduction/` are adapted from **NyayaRAG** ([GitHub](https://github.com/ShubhamKumarNigam/NyayaRAG), [arXiv:2508.00709](https://arxiv.org/abs/2508.00709)):

```bibtex
@inproceedings{nigam-etal-2025-nyayarag,
    title = "{N}yaya{RAG}: Realistic Legal Judgment Prediction with {RAG} under the {I}ndian Common Law System",
    author = "Nigam, Shubham Kumar and Patnaik, Balaramamahanthi Deepak and Mishra, Shivam and Thomas, Ajay Varghese and Shallum, Noel and Ghosh, Kripabandhu and Bhattacharya, Arnab",
    booktitle = "Proceedings of the 14th International Joint Conference on Natural Language Processing and the 4th Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics",
    month = dec,
    year = "2025",
    address = "Mumbai, India",
    url = "https://aclanthology.org/2025.ijcnlp-long.92/",
    doi = "10.18653/v1/2025.ijcnlp-long.92",
    pages = "1709--1726"
}
```
