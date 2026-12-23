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
| **Execution 1 (Stage A)** | Explanation Calibration (orig. / fixed) | 68.05 / 67.59 | 68.06 / 67.38 | 68.04 / 67.34 | 68.04 / 67.34 |
| **Execution 2 (Stage B1)** | **CaseText + Statutes Fusion (Best Linear)** | **73.71** | **73.99** | **73.61** | **73.57** |
| **Execution 3 (Stage B2)** | Full Hybrid + Temporal k-NN (`B2_std`) | 72.43 | 72.46 | 72.40 | 72.40 |
| **Execution 4 (Stage C)** | Pre-Ruling (`Facts + Statutes + Cited + Temporal k-NN`) | 57.95 | 57.99 | 57.84 | 57.73 |

- **Section & prompt audit (`n = 4,770`):** `85.7%` (`4,086`) contain `Ruling by Present Court (Decision)` and `92.9%` (`4,432`) contain `Conclusion` (traced directly to NyayaRAG Table 2's summarization prompt).
- **Zero-learning & neural leakage confirmation (`reviewer_experiments.py`, `kaggle_inlegalbert_eval.py`):** On unmasked summaries, a deterministic keyword rule reaches **`67.61%`** (dropping to the majority floor **`50.84%`** on `M3` masked inputs), converged `float64` linear probes drop from **`73.71%`** to **`58.97%`** (`B1-M3`, `p_Holm = 7.4e-14`; 10-seed matched-length truncation stays at `65.71% ± 0.60%`), and fine-tuned **`InLegalBERT`** (5-fold CV, 512 tokens) drops **`-20.08 pp`** from **`77.17%`** (AUROC `0.853`) to **`57.09%`** (`M3`, AUROC `0.603`) and **`55.74%`** (`facts`, AUROC `0.574`).
- **Preliminary team masking check (`E8`, `n = 150`):** Two authors independently audited `150` random `M3` outputs (`100.0%` agreement, `PABAK = 1.00`, `2/150 = 1.33%` residual cues, Wilson 95% CI `[0.37%, 4.73%]`); blinded `300`-/`100`-/`200`-item workbooks are released for independent legal-professional validation with Cohen's κ.
- **Controlled GPU re-run on masked `M3` inputs (`kaggle_masked_llm_eval.py`, `n = 4,770`):** Re-running repaired prompted 4-bit `Llama-3.1-8B-Instruct` on `M3` drops accuracy to **`50.88%`** recovered / **`50.94%`** strict (`35.44%` / `35.40%` macro-F1), and Stage A-M calibration reaches **`55.01%`** (`-12.58 pp` vs. repaired unmasked Stage A `67.59%`).
- **Robustness & chronological shift (`verify_and_revise.py`, `eswa_p0_fixes.py`):** Group-aware CV for near-duplicates (cosine `>= 0.90` and 5-shingle Jaccard `>= 0.80`), `5×5` repeated CV with Nadeau–Bengio corrected tests (`df = 24`, Holm), `5×3` nested CV, and strict chronological split (`train <= 2005`, `test >= 2013`, `n = 559`: BalAcc / AUROC `B1 = 75.48% / 0.811`, `B2_std = 77.41% / 0.821`, `B1-M3 = 56.10% / 0.577`, `C = 50.82% / 0.548`).
- **Generalization & external replication (`e13_generalization_audit.py`, `eswa_p0_fixes.py`):** 3-class `n = 4,962` drops **`-15.98 pp`** (`71.20% → 55.22%`; keyword `64.99% → 48.87%`); NyayaRAG multi-document partition (`n = 4,930`) exhibits **`83.94%`** *Ruling* and **`91.44%`** *Conclusion* leakage; and external expert-segmented **PredEx** (`n = 2,801`) converges at **`59.80%`** (`AUROC 0.640`) in `float64`, rising `+1.25 pp` to `61.05%` with verdict-stripped rationales.
- **Repaired prompted LLM across all 4 NyayaRAG configs (`kaggle_e10_eval.py`, `E10`, all `n = 4,770`):** Fixing syntax/variable/slicing bugs yields **`61.64%`** on unmasked *CaseText Only* (`55.62%` strict), **`65.28%` Acc / `65.22%` M-F1** on unmasked *CaseText + Statutes*, and **`64.44%` / `64.03%`** on *CaseText + Statutes + Precedents*, dropping **`-12.20 pp`** to **`53.08%` / `53.01%`** on pre-ruling *Facts Only*.

---

## Repository Structure

```text
LawLens/
├── README.md                        # Project overview (this file)
├── .gitignore                       # Ignores virtualenvs, .env, HF cache, *.zip, and __pycache__
├── requirements.txt                 # Shared Python dependencies (app + research)
├── app/                             # Legal PDF QA plus paper-style NyayaRAG Llama prediction demo
│   ├── README.md                    # App quick-start & API configuration
│   ├── main.py                      # FastAPI backend (/api/upload, /api/load-sample, /api/ask)
│   ├── pdf_processor.py             # PyMuPDF page/paragraph chunking + statute & M3 cue audit
│   ├── retriever.py                 # Hybrid TF-IDF cosine + saturating BM25 + legal synonym expansion
│   ├── llm_engine.py                # Strict citation-grounded Gemini / Groq / Local fallback + refusal guard
│   ├── nyayarag_llm.py              # Paper-style few-shot Llama CaseText + Statutes inference
│   ├── nyayarag_prediction.py       # Separate Stage B1 TF-IDF/logistic audit variant
│   ├── train_nyayarag_model.py      # Builds the separate Stage B1 audit artifact
│   ├── sample_pdf.py                # 1-click sample Supreme Court judgment PDF generator
│   ├── evaluate_lawlens.py          # Objective 5 QA retrieval, citation & refusal evaluation suite
│   ├── evaluation_results.json      # Latest 12-question benchmark result (Local passed; Groq connection failed here)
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
   Latest run (`app/evaluation_results.json`): retrieval `Hit@1 = 87.5%`, `Hit@3 = 100.0%`, `MRR = 0.9375`; Local mode passed groundedness, citation, and refusal checks at `100.0%`. The Groq attempts hit a connection error and fell back to Local mode, so live Groq was not verified in this run.
5. **Use the NyayaRAG paper prediction demo:** The app opens on **NyayaRAG Prediction**. Configure authorized Hugging Face access to `meta-llama/Llama-3.1-8B-Instruct` and suitable GPU memory, then enter a case summary and cited statutes. The separate Stage B1 TF-IDF/logistic audit variant is not the app's paper-model inference path.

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
