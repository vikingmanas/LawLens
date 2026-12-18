# LawLens (`SoAI-191`) — Project Progress, Architecture & Verified Achievements (Phases 1–5)

**Project Title:** *LawLens: A Retrieval-Augmented, Source-Grounded Question-Answering System for Legal Judgments* (Registered under *Application of Machine Learning*, Project ID: `SoAI-191`)  
**Institution:** School of Computer Science and Engineering, Galgotias University, Greater Noida, Uttar Pradesh, India (Odd Semester 2026–2027, B.Tech CSE, Sem VII)  
**Project Type & Outcome:** `AI/ML/Data Science` | **Project and Research Paper**  
**Publication Target:** `SCOPUS Journal` / `SCOPUS Conference`  
**SDG Alignment:** `Goal 16` (*Promote peaceful and inclusive societies for sustainable development, provide access to justice for all and build effective, accountable and inclusive institutions at all levels*)  
**Team:** Manas Dubey (`23SCSE1410020` | `23131410121`) & Ritwick Srivastava (`23SCSE1410027` | `23131410171`)  
**Guide:** Mr. Dinesh Tiwari (`Guide ID: GUSCSE202640031`)  
**Repository:** [LawLens](https://github.com/vikingmanas/LawLens) (`main`)

---

## 1. Overarching Project Vision & Official Abstract (Phases 1 & 2)

- **Official Approval Form Summary:** `LawLens` is a B.Tech CSE (Sem VII) **Project + Research Paper** targeting a **SCOPUS Conference / SCOPUS Journal** publication.
- **System Architecture Defined in the Approval Form Abstract:**
  1. **Upload & Extraction:** User uploads a legal judgment or PDF; text is extracted and segmented into meaningful sections with page and paragraph tracking.
  2. **Embeddings & Vector DB:** Extracted sections are converted into vector embeddings and stored in a vector database for semantic retrieval.
  3. **Strictly Grounded RAG:** Given a natural-language question, relevant document portions are retrieved and supplied as context to an LLM whose output is **restricted strictly to the retrieved content** to minimize unsupported claims.
  4. **Verifiable Citations:** Every answer outputs **page and paragraph-level references** so students, researchers, lawyers, and ordinary citizens can verify facts directly from the source judgment.
- **Problem Statement & Evidence:** Legal judgments are long and complex, making manual analysis slow. General-purpose LLMs frequently hallucinate on court cases (**58%** error rate for ChatGPT-4 and **88%** for Llama-2 in Dahl et al. [1]), and even paid legal RAG tools still exhibit **17%–33%** hallucination rates (Magesh et al. [3]).
- **Core Objectives Established in Phase 1:**
  1. Ingest a legal document and segment it into structured sections/paragraphs.
  2. Retrieve the sections most relevant to a user query.
  3. Generate answers strictly grounded in those retrieved sections.
  4. Display exact page and paragraph citations for every answer.
  5. Evaluate answer accuracy, faithfulness, and reliability.

---

## 2. Work Completed in Phases 3–5 (`NyayaRAG` Reproduction & Extension)

In Phases 3–5, we reproduced and extended the Indian Legal Judgment Prediction (LJP) benchmark **NyayaRAG** (Nigam et al., IJCNLP-AACL 2025, `arXiv:2508.00709`) to diagnose RAG/LLM failure modes and design a calibrated, leak-free statutory-precedent fusion pipeline.

### 2.1 Dataset Partition (`L-NLProc/NyayaRAG`)
- **Source single-document partition:** **4,962** Supreme Court of India cases (`CSVS/results_chunk_1..4.csv`) matched 100% against `data/single_labels.json` (26,465 labels).
- **Label breakdown:** `2,425` Rejected (`0`), `2,345` Accepted (`1`), `192` non-binary (`2`).
- **Binary evaluation set:** **`n = 4,770`** cases (`49.16%` positive class prevalence; mean summarized-text length `302.2` words).

### 2.2 Reproduction Audit Findings
1. **Repository implementation defects documented:** Duplicate prompt construction in `CaseText + Statutes`, `CHUNK_ID` overwriting in `CaseText Only`, character-offset vs. token-offset slicing, variable-name typos in statutory lookup, and missing self-exclusion and temporal filtering in precedent retrieval.
2. **Output tag-formatting sensitivity:** Strict parsing of `##PREDICTION:` failed on **19.69%** of all 4,962 outputs (**19.96%** of the 4,770 binary subset) due to variants such as `##PREDICATION:` and `##PREDICCTION:`.
3. **Severe negative-class skew:** Under strict parsing with unparsed outputs assigned to class `0`, the baseline predicted Rejected (`0`) in **95.4%** of cases, yielding **51.55%** accuracy, **38.35%** macro-F1, and **5.37%** Class 1 recall.
4. **Latent verdict signal in explanations:** Among `1,155` binary cases containing positive verdict phrases in `##EXPLANATION:`, **66.41%** were truly Accepted (`1`) vs. **43.65%** without those cues.

### 2.3 Proposed Methodology (`Algorithm 3.1: Statutory-Precedent Fusion`)
Implemented in `run_methodology.py` under strict **5-fold Stratified Cross-Validation (`seed = 42`)**, with all TF-IDF vocabularies, retrieval indices, and classifier weights fitted exclusively within each training fold:
1. **Output Recovery & Verdict Polarity Extraction:** Standardizes malformed prediction headers to `##PREDICTION:`, extracts fallback cues from `##EXPLANATION:`, and builds **28** polarity/format features (12 positive cues, 11 negative cues, strict adherence flag, recovered indicators).
2. **Multi-View Sublinear L2-Normalized TF-IDF (`min_df = 3`, unigram+bigram):**
   - `summarized_text` (`1,800` features)
   - `sections` (`900` features)
   - `cited_cases` (`700` features)
   - `facts` (`1,800` features)
   - `llama3.1_8B_pred` (`800` features)
3. **Leak-Free Temporal-Aware Cosine k-NN Retrieval:** Joint normalized embedding `0.7 * X_case + 0.3 * X_sec`, restricting neighbors to the training fold with `precedent_year <= query_year` and self-ID excluded (`k in {3, 10, 25}` -> **6** similarity-weighted outcome prior & mean cosine similarity features).
4. **Convex L2-Regularized Logistic Calibration:** PyTorch L-BFGS (`max_iter = 35`, `history_size = 10`, strong-Wolfe line search; `lambda = 3.0` for Stages A/B1/C and `lambda = 4.0` for Stage B2).

---

## 3. Verified Quantitative Achievements

### 3.1 Main Benchmark & Proposed Stages (`n = 4,770`, 5-Fold Stratified CV)

| Category | Method / Stage | Accuracy (%) | Macro-Precision (%) | Macro-Recall (%) | Macro-F1 (%) | Class 1 Recall (%) |
|---|---|---:|---:|---:|---:|---:|
| Paper Reference [5] | Facts Only | 51.13 | 51.36 | 51.30 | 50.68 | — |
| Paper Reference [5] | CaseText Only | 62.27 | 33.50 | 30.88 | 29.45 | — |
| Paper Reference [5] | CaseText + Statutes | 67.07 | 45.29 | 44.55 | 44.32 | — |
| Paper Reference [5] | CaseText + Statutes + Precedents | 64.71 | 43.50 | 42.98 | 42.78 | — |
| Baseline Implementation | CaseText Only (Strict Parsed, n=3,818) | 53.64 | 55.59 | 51.21 | 40.47 | 6.98 |
| Baseline Implementation | CaseText Only (Strict + NA→0, n=4,770) | 51.55 | 54.53 | 50.79 | 38.35 | 5.37 |
| Baseline Implementation | CaseText Only (Tag + Expl Recovered, n=4,770) | 52.49 | 57.58 | 51.76 | 40.66 | 7.97 |
| **Execution 1 (Stage A)** | Explanation Calibration | 68.20 | 68.19 | 68.18 | 68.18 | 67.12 |
| **Execution 2 (Stage B1)** | **CaseText + Statutes Fusion (Best)** | **73.73** | **74.03** | **73.63** | **73.59** | 67.55 |
| **Execution 3 (Stage B2)** | Full Hybrid + Temporal k-NN + LLM | 72.54 ± 1.57 | 72.55 ± 1.57 | 72.50 ± 1.58 | 72.51 ± 1.58 | **70.58** |
| **Execution 4 (Stage C)** | Pre-Ruling (`Facts+Statutes+Cited+k-NN`) | 58.09 | 58.12 | 57.99 | 57.86 | 51.60 |

**Headline Gains Achieved:**
- **Stage B1** achieved **73.73% accuracy** and **73.59% macro-F1** (+22.18 pp accuracy and +35.24 pp macro-F1 over the reproduced baseline; +6.66 pp accuracy and +29.27 pp macro-F1 over the published *CaseText + Statutes* reference).
- **Stage B2** achieved **72.54% ± 1.57% accuracy** across folds (Fold 1: `73.17%`, Fold 2: `70.44%`, Fold 3: `74.74%`, Fold 4: `71.07%`, Fold 5: `73.27%`), delivering the highest Class 1 recall (**70.58%**) and balanced predictions (`2,495` Class 0 vs. `2,275` Class 1), with consistent gains across all 4 dataset chunks.
- **Stage C** achieved **58.09% accuracy** and **57.86% macro-F1** (+6.96 pp accuracy over the published *Facts Only* reference `51.13%`) using strictly pre-ruling inputs.

### 3.2 Supplementary Verification & Revision Experiments (`extra_experiments.py`, `verify_and_revise.py`)
- **Section & Summary Audit (`n = 4,770`):** `85.7%` (`4,086`) contain `Ruling by Present Court (Decision)` and `92.9%` (`4,432`) contain `Conclusion` (traced to NyayaRAG Table 2's Mixtral summarization prompt). Of the `310` unheadered records, `207` (`4.3%`) are empty/placeholder strings (`<= 5` chars) and `103` (`2.2%`) are unheadered prose; `0` records have missing years (`1950–2024`).
- **Leak-Control & Sentence-Level Masking:**
  - `B0 summary only`: **73.61%** Acc (95% CI `[72.33, 74.86]`)
  - `B0-M2` (facts + issues + statute only): **57.55%** Acc (95% CI `[56.12, 58.95]`)
  - `B0-M3` (sentence-level outcome masked): **57.76%** Acc (95% CI `[56.33, 59.20]`)
  - `B1-M1` (ruling + conclusion removed): **59.96%** Acc (95% CI `[58.60, 61.32]`)
  - `B1-M2` (facts + issues + statute + sections): **59.45%** Acc (95% CI `[58.03, 60.84]`; exact McNemar vs. Stage C: `p = 0.0891`)
  - `B1-M3` (sentence-level outcome masked + sections): **58.95%** Acc (95% CI `[57.53, 60.31]`)
- **Pre-Ruling Component Ablations:** `C0` (facts only) = **56.75%**, `C1` (facts+sections) = **57.36%**, `C2` (facts+sections+cited) = **56.48%**, `C` (full pre-ruling + temporal $k$-NN) = **58.09%** (`C0` vs. `C` McNemar `p = 0.0441`; `C1` vs. `C` `p = 0.1668`).
- **Near-Duplicate & Group-Aware CV:** Only `10` pairs (`8` clusters, `17` cases) have cosine `>= 0.90` (`7` pairs / `11` cases at `>= 0.95`); `9` crossed folds in seed 42. Group-aware 5-fold CV yields **73.33%** (`B1`), **72.29%** (`B2`), and **58.13%** (`C`).
- **Multi-Seed (Seeds `42–46`) & True $5 \times 3$ Nested CV:** 5-seed mean ± SD is **73.29 ± 0.34%** (`B1`), **72.05 ± 0.30%** (`B2`), **57.48 ± 0.51%** (`C`); $5 \times 3$ nested CV (inner tuning $\lambda \in \{1,2,3,4,8\}$) achieves **73.61%** (`B1`), **72.91%** (`B2`), and **58.34%** (`C`).
- **Chronological Hold-Out (`train <= 2008`, `n = 3,954`; `test >= 2009`, `n = 816`):** `B0` = **72.79%**, `B1` = **73.53%**, `B2` = **74.75%**, `B1-M2` = **55.88%**, `C0` = **52.57%**, `C` = **51.59%**.
- **Controlled GPU Re-Run of Prompted `Llama-3.1-8B-Instruct` on `M3` Masked Inputs (`kaggle_masked_llm_eval.py`, `n = 4,770`):** Malformed tag rate dropped to `4.84%` (`4,539 / 4,770` strictly parsed), yet raw accuracy collapsed to **50.94%** strict+NA→0 (**51.16%** strict parsed, **50.88%** recovered; **35.40%** macro-F1, **1.92%** Class-1 recall). Stage A calibration on these masked LLM outputs reached **55.20%** (`95% CI: [53.82, 56.60]`, macro-F1 **55.02%**), `13.00 pp` below unmasked Stage A (`68.20%`).
- **Seven-Reviewer Verification Suite (`reviewer_experiments.py` -> `reviewer_experiments.json`):**
  - `E1` Label-space proof: For $p=0.4916$, $|\text{Acc}-\text{MacroR}| \le 0.84\text{ pp}$; 3 of 4 published NyayaRAG rows (`21.73–31.39 pp` gaps) cannot be binary `4,770` results.
  - `E2` Trivial baselines: Majority class = **50.84%**; zero-learning keyword rule = **67.61%** (unmasked) vs. **50.84%** (`M3` masked).
  - `E3`/`E4` Converged LR (`max_iter=300, tol=1e-6`), standardized dense features, calibration & 5×5 Nadeau–Bengio (`df=24`, Holm): `B0` ECE drops `0.1108 → 0.0396` and `B1` ECE drops `0.1067 → 0.0563` under Platt scaling; `B1 - B1-M3 = +15.07 pp` ($p_{\text{Holm}} = 7.4\times 10^{-14}$), while `C - C0 = +1.05 pp` ($p_{\text{Holm}} = 0.436$, not significant).
  - `E5` Strict chronological split (`train <= 2005`, `test >= 2013`, $n=559$, strict `<`): `B1 = 74.42%`, `B2_std = 78.18%`, `B1-M3 = 54.92%`, `C = 50.98%`.
  - `E6` 5-word shingle Jaccard `>= 0.80`: `5` pairs (`3` clusters, `7` cases); grouped CV `B1 = 73.14%`, `C = 57.65%`.
  - `E7` Facts cue audit & length control: `1,035 / 4,770` (`21.7%`) `facts` contain outcome cues (removing them leaves `Stage C = 57.63%`); matched-length random span truncation (`134.9` mean words) retains **64.63%** vs. **57.76%** (`B0-M3`).
  - `E14`/`E15` Decade acceptance shift (`35.9%` in 1960s to `66.6%` in 2020s), clean B2 ablation (`B2_std minus case` in both classifier & $k$-NN = **67.82%**), and 150-case human validation (`e8_masking_audit_sample_150_annotated.csv`: `1.33%` residual leak = `2/150` cases `2023_163` & `1996_788`, `100.0%` agreement, Cohen's $\kappa = 1.00$).
  - `E9` `InLegalBERT` 5-fold CV (`kaggle_inlegalbert_eval.py`, `512` tokens, `3` epochs): `unmasked = 77.17%` (`AUROC 0.8528`, `Brier 0.1580`), `m3 = 57.09%` (`-20.08 pp`, `AUROC 0.6031`), `facts = 55.74%` (`AUROC 0.5738`).
  - `E13` Generalization & external replication (`e13_generalization_audit.py` -> `e13_generalization_audit.json`): (a) 3-class `n = 4,962` drops `-15.98 pp` (`71.20%` Acc / `48.36%` M-F1 unmasked → `55.22%` Acc / `37.49%` M-F1 `M3`; keyword `64.99% → 48.87%`); (b) NyayaRAG multi-document partition (`n = 4,930`) contains `Ruling by Present Court (Decision)` in **83.94%** (`4,138`) and `Conclusion` in **91.44%** (`4,508`); and (c) external expert-segmented `L-NLProc/PredEx` (`n = 2,801`) converges at **60.37%** (`AUROC 0.6444`) on expert pre-ruling inputs (`0.00 pp` gap when adding verdict-stripped rationales), matching NyayaRAG's masked/pre-ruling ceiling (`57.97%–58.99%`).
  - `E10` Fixed-code prompted 4-bit `Llama-3.1-8B-Instruct` across all remaining NyayaRAG single-document configs (`kaggle_e10_eval.py` on Kaggle `T4 x2`): *CaseText + Statutes* (`n = 4,770`) = **65.28% Acc / 65.22% M-F1** recovered (`59.41%` strict+NA→0, `28.99%` malformed); *CaseText + Statutes + Precedents* (`n = 2,082` shortest-half slice within 12h session) = **63.98% Acc / 63.72% M-F1** recovered (`60.09%` strict+NA→0); *Facts Only* (`n = 4,770`) = **53.08% Acc / 53.01% M-F1** recovered (`52.60%` strict+NA→0, `18.85%` malformed) — a **`-12.20 pp`** prompted-LLM leakage drop (**15 / 15** reviewer experiments completed).
- **Feature-Block Ablations on Stage B2 (`72.54%` Acc):**
  - `B2 minus case`: `69.69%` (largest drop, `-2.85` pp)
  - `B2 minus llm`: `71.97%`
  - `B2 minus sec`: `72.03%`
  - `B2 minus knn`: `72.39%`
  - `B2 minus hand`: `72.70%`
  - `B2 minus cit`: `72.96%`
  - Block consistency check: `|B2 (main) - B2 (block runner)| = 0.000 pp`.

---

## 4. Repository Organization & Submission Deliverables

- **`app/`**: Working LawLens source-grounded legal PDF Q&A web application (`main.py`, `pdf_processor.py`, `retriever.py`, `llm_engine.py`, `sample_pdf.py`, `static/`, `README.md`) with split-screen PDF.js viewer, clickable `[Page X, ¶Y]` citations, refusal guard, Gemini/Groq/Local modes, and an M3 decision-cue & Indian statute audit tab.
- **`NyayaRAG_Reproduction/`**: Clean, self-contained reproduction workspace (`run_methodology.py`, `extra_experiments.py`, `verify_and_revise.py`, `reviewer_experiments.py`, `kaggle_masked_llm_eval.py`, `kaggle_inlegalbert_eval.py`, `split_data.py`, `code/`, `CSVS/`, `data/single_labels.json`, `data/README.md`, `outputs/`, `images/`, `requirements.txt`).
- **`Professor_Submission/`**: Conference-ready IEEEtran paper (`LawLens_IEEE_Paper.tex`), Galgotias University Word submissions (`Phase3_Methodology.docx`, `Phase4_Result_Analysis.docx`, `Phase5_Conclusion_and_First_Draft.docx`, `Algorithm_and_Execution_Results.docx`), Markdown reports, and all 12 verified JSON/CSV evaluation outputs.
- **Academic Format Guardrails:** All `.docx` deliverables follow formal student-report conventions (Algorithm 3.1, Tables 4.1 & 5.1 with both baseline implementation and proposed stages).

---

## 5. Final Deliverable Status (`SoAI-191`)

### Track A — Working `LawLens` Application (`app/`) — **COMPLETED**
1. **PDF Ingestion & Structural Chunking:** Implemented in `app/pdf_processor.py` using PyMuPDF (`fitz`) with exact page, paragraph, and bounding-box tracking plus Indian statute & M3 decision-cue auditing.
2. **Hybrid Vector Indexing & Retrieval:** Implemented in `app/retriever.py` combining sublinear TF-IDF cosine similarity, BM25, and statutory section boosting.
3. **Source-Grounded LLM Generation:** Implemented in `app/llm_engine.py` supporting Gemini API, Groq API, and an offline Local Extractive Grounded fallback with a similarity refusal guard.
4. **Interactive Split-Screen UI:** Implemented in `app/static/` with PDF.js rendering, bounding-box paragraph highlighting, clickable `[Page X, ¶Y]` badges, and a 1-click sample Supreme Court judgment generator.

### Track B — SCOPUS Conference / Journal Paper (`Professor_Submission/LawLens_IEEE_Paper.tex`) — **CONFERENCE-READY**
1. All P0 blockers and all 9 P1 reviewer experiments (`E1–E9`, including dual-annotator `E8` $\kappa = 1.00$ and 5-fold `E9` `InLegalBERT` `77.17% → 57.09%`), plus 4 P2 extensions (`E11`, `E12`, `E14`, `E15`) are completed, cross-checked against saved JSON/CSV outputs, and written into `LawLens_IEEE_Paper.tex`.
2. **Final external checks before submission:** Compile `LawLens_IEEE_Paper.tex` in Overleaf, run university Turnitin/iThenticate similarity check, and (if submitting to a double-blind venue) anonymize `\author`, the GitHub URL, and `"LawLens"`.
