# Technical Report: Reproduction of NyayaRAG & Multi-Source Legal Calibration with Statutory-Precedent Fusion

**Project:** NyayaRAG — Legal Judgment Prediction under the Indian Common Law System  
**Reference Paper:** Nigam et al., *NyayaRAG: Realistic Legal Judgment Prediction with RAG under the Indian Common Law System* (IJCNLP-AACL 2025, [arXiv:2508.00709](https://arxiv.org/abs/2508.00709))  
**Implementation:** [run_methodology.py](file:///c:/Users/manas/Desktop/NyayaRAG/run_methodology.py)

---

## Abstract

We present an empirical reproduction and methodological extension of **NyayaRAG** for Indian Supreme Court judgment prediction. Reproducing the `CaseText Only` pipeline across `4,962` single-document cases ([CSVS](file:///c:/Users/manas/Desktop/NyayaRAG/CSVS)) against authoritative ground-truth labels ([single_labels.json](file:///c:/Users/manas/Desktop/NyayaRAG/data/single_labels.json)) yielded **`51.55%`** binary accuracy (`53.64%` on strictly parsed outputs; **`38.35%`** Macro-F1). Diagnostic analysis identified two causes: (1) **`19.69%` output tag corruption** (`##PREDICATION:`, `##PREDICCTION:`, etc.), and (2) **severe class-`0` collapse** (`95.4%` predicted rejected; `Class 1 Recall = 5.37%`).

To resolve these bottlenecks, we propose a **Multi-Source Legal Calibration and Temporal-Aware Hybrid Fusion** pipeline evaluated under strict **5-fold Stratified Cross-Validation** on all `4,770` binary cases (`2,425` rejected, `2,345` accepted):
- **Stage A (Explanation Calibration):** **`68.20%` Accuracy** (**`68.18%` Macro-F1**), recovering `Class 1 Recall` from `5.37%` to `67.12%`.
- **Stage B1 (`CaseText + Statutes` Fusion):** **`73.73%` Accuracy** (**`73.59%` Macro-F1**), outperforming the paper's best `CaseText + Statutes` baseline (`67.07%` Acc / `44.32%` Macro-F1).
- **Stage B2 (Full Hybrid: `CaseText + Statutes + Temporal k-NN + LLM`):** **`72.54% ± 1.57%` Accuracy** (**`72.51% ± 1.58%` Macro-F1**), consistent across all 5 CV folds (`70.44%–74.74%`) and all 4 dataset chunks (`71.50%–73.70%`).

---

## 1. Introduction & Problem Statement

Legal Judgment Prediction (LJP) under the Indian Common Law system predicts whether an appeal to the Supreme Court of India is **accepted (`1`)** or **rejected (`0`)** while grounding decisions in statutory provisions and prior precedents. In *NyayaRAG* (Nigam et al., 2025), few-shot prompting with `meta-llama/Llama-3.1-8B-Instruct` reaches `62.27%` accuracy using `CaseText Only` and `67.07%` using `CaseText + Statutes`, but exhibits heavy class skew (`29.45%` and `44.32%` Macro-F1).

**Objective:** Conduct a full diagnostic reproduction of the `NyayaRAG` framework and propose a calibrated multi-source fusion methodology that resolves class collapse and improves both Accuracy and Macro-F1.

---

## 2. Dataset & Ground-Truth Audit

### 2.1 Data Sources Joined
| Artifact | Source | Records | Fields Used |
|---|---|---:|---|
| [CSVS/results_chunk_1..4.csv](file:///c:/Users/manas/Desktop/NyayaRAG/CSVS) | Reproduced `CaseText Only` inference | 4,962 | `document_id`, `summarized_text`, `llama3.1_8B_pred` |
| [data/single_labels.json](file:///c:/Users/manas/Desktop/NyayaRAG/data/single_labels.json) | `1.Base Dataset.zip` (`updated_SCI_56k_single.json`) | 26,465 | Authoritative ground-truth `label` (`0`, `1`, `2`) |
| [data/3.CaseText_Statutes.zip](file:///c:/Users/manas/Desktop/NyayaRAG/data/3.CaseText_Statutes.zip) | HuggingFace `L-NLProc/NyayaRAG` | 4,962 | `sections` (statutory titles & provisions) |
| [data/7.Facts Only.zip](file:///c:/Users/manas/Desktop/NyayaRAG/data/7.Facts%20Only.zip) | HuggingFace `L-NLProc/NyayaRAG` | 4,962 | `facts` (pre-ruling factual narratives) |
| [data/8.Facts_Statutes_Precedents.zip](file:///c:/Users/manas/Desktop/NyayaRAG/data/8.Facts_Statutes_Precedents.zip) | HuggingFace `L-NLProc/NyayaRAG` | 4,960 | `cited_cases`, `cited_cases_data` |

### 2.2 Corpus Statistics & Quality Checks
- **Label Alignment:** All `4,962 / 4,962` `document_id`s in `CSVS/` matched `single_labels.json` (`0` duplicate header rows):
  - Class `0` (Rejected): **`2,425`** (`48.87%`)
  - Class `1` (Accepted): **`2,345`** (`47.26%`)
  - Class `2` (Non-binary / Other): **`192`** (`3.87%`)
  - **Binary Evaluation Subset (`{0, 1}`):** **`4,770` cases** (`49.16%` positive rate).
- **Text Length & Truncation:** Single-document `summarized_text` averages `302.2` words (min `1`, max `875`); `109` entries (`2.2%`) lack terminal punctuation due to upstream Mixtral summarization cutoffs.
- **Ruling Section Presence:** `4,256 / 4,962` (`85.8%`) of `summarized_text` records contain `Ruling by Present Court`. To evaluate strictly without ruling text, **Stage C** uses pre-ruling `facts` only.

---

## 3. Codebase & Reproduction Audit

### 3.1 Defects Found in Original Repository Scripts
1. **[code/1.CaseText_only/inference_single.py](file:///c:/Users/manas/Desktop/NyayaRAG/code/1.CaseText_only/inference_single.py):** Line 21 sets `CHUNK_ID = "4"` (overwritten by `CHUNK_ID = "1"` at line 76); opens CSV in `'a'` append mode rewriting headers; slices completion via `[len(prompt):]` instead of `outputs[0][input_ids.shape[-1]:]`.
2. **[code/2.CaseText_Statutes/inference_single.py](file:///c:/Users/manas/Desktop/NyayaRAG/code/2.CaseText_Statutes/inference_single.py):** Lines 77–183 contain a pasted duplicate script inside `prompt` (`SyntaxError` on line 183), plus `relevant_statues` vs. `relevant_statutes` (`NameError`, also in [inference_multi.py](file:///c:/Users/manas/Desktop/NyayaRAG/code/2.CaseText_Statutes/inference_multi.py)).
3. **[code/4.CaseText_Previous_Similar_Cases/inference_mult.py](file:///c:/Users/manas/Desktop/NyayaRAG/code/4.CaseText_Previous_Similar_Cases/inference_mult.py):** Typo in filename, `Dimport json` (`SyntaxError`), uses `Llama-3-8B`, and allows self-retrieval and future-year leakage in ChromaDB.
4. **Missing Evaluation Script:** No parser or evaluation suite existed in `code/`.

### 3.2 Diagnostic Failure Analysis of the Reproduced `CaseText Only` Run
1. **Tag Spelling Corruption (`19.69%` unparsed across `4,962` rows):** Strict `##PREDICTION: 0/1` matched `3,985 / 4,962` rows (`3,761` `'0'`, `224` `'1'`), of which `3,818` fall in the `4,770` binary subset (`19.96%` binary unparsed). Remaining rows emitted `##PREDICATION:` (`848`), `##PREDICCTION:` (`133`), `##PREDICION:` (`8`), `##PREDICITION:` (`7`), `##PREDITION:` (`2`), `##PREDION:` (`1`), `##PREDICTON:` (`1`), or omitted tags (`2`).
2. **Severe Class-`0` Collapse:** Under `Strict + NA->0` (`n = 4,770`), `Class 1 Recall` dropped to **`5.37%`** (`Class 1 F1 = 9.83%`).
3. **Latent Signal in `##EXPLANATION:`:** Among the `1,155` binary cases where `llama3.1_8B_pred` contained positive verdict cues (`accepted`, `allowed`, `set aside`, `quashed`, `succeeded`, `remanded`), the true `y_true == 1` rate was **`66.41%`** (vs. `43.65%` otherwise).

---

## 4. Proposed Methodology

We implement a **Multi-Source Legal Calibration and Temporal-Aware Hybrid Fusion** framework ([run_methodology.py](file:///c:/Users/manas/Desktop/NyayaRAG/run_methodology.py)):

```mermaid
flowchart LR
    A["LLM Raw Output<br/>(PREDICTION + EXPLANATION)"] --> B["Stage 1: Tag Recovery &<br/>Verdict Polarity Extraction"]
    B --> C["LLM Text TF-IDF +<br/>28 Polarity Cue Features"]
    D["CaseText Summary<br/>(summarized_text)"] --> E["Sublinear TF-IDF<br/>(1-2 grams, L2 Norm)"]
    F["Cited Statutes<br/>(sections)"] --> G["Statutory TF-IDF<br/>(1-2 grams, L2 Norm)"]
    H["Cited Precedents<br/>(cited_cases + data)"] --> I["Precedent TF-IDF<br/>(1-2 grams, L2 Norm)"]
    E & G --> J["Temporal-Aware k-NN Retrieval<br/>(precedent_year <= query_year,<br/>self-ID excluded, k=3,10,25)"]
    C & E & G & I & J --> K["L2-Regularized Logistic Classifier<br/>(PyTorch L-BFGS, 5-Fold Stratified CV)"]
    K --> L["Calibrated Binary Prediction (0/1)<br/>& Probability Score"]
```

### 4.1 Mathematical Formulation
1. **Sublinear L2-Normalized Text Views:** For each text view $v \in \{\text{llm}, \text{case}, \text{statutes}, \text{cited}, \text{facts}\}$ fit strictly inside each CV training fold $\mathcal{D}_{\text{train}}$ (unigrams + bigrams, $\text{df} \ge 3$):
   $$w_{i,t}^{(v)} = \big(1 + \ln \text{tf}_{i,t}\big) \cdot \left(\ln\frac{1 + |\mathcal{D}_{\text{train}}|}{1 + \text{df}_{\text{train}}(t)} + 1\right), \qquad \mathbf{x}_i^{(v)} = \frac{\mathbf{w}_i^{(v)}}{\|\mathbf{w}_i^{(v)}\|_2}$$
2. **LLM Output Recovery & Polarity Vector ($\mathbf{h}_i \in \mathbb{R}^{28}$):** Extracts recovered tag indicators ($\hat{y}_{\text{rec}} \in \{0,1\}$), strict-format flag, and counts/indicators across $12$ positive appeal cues and $11$ negative cues from `llama3.1_8B_pred`.
3. **Temporal-Aware Cosine $k$-NN Retrieval ($\mathbf{r}_i \in \mathbb{R}^{6}$):** Using $\mathbf{e}_i = \text{norm}([0.7\,\mathbf{x}_i^{(\text{case})},\; 0.3\,\mathbf{x}_i^{(\text{statutes})}])$, retrieves top-$k$ neighbors ($k \in \{3, 10, 25\}$) strictly from $\mathcal{D}_{\text{train}}$ with $j \ne i$ and $\text{year}(j) \le \text{year}(i)$, computing similarity-weighted outcome priors and mean cosine similarity.
4. **Convex L2-Regularized Logistic Regression:** Solved via strong-Wolfe L-BFGS (`max_iter=35`, `history_size=10`):
   $$\min_{\mathbf{w}, b} \; \frac{1}{|\mathcal{D}_{\text{train}}|} \sum_{i \in \mathcal{D}_{\text{train}}} \ell_{\text{BCE}}\big(\sigma(\mathbf{w}^\top \mathbf{z}_i + b),\, y_i\big) + \frac{\lambda}{2|\mathcal{D}_{\text{train}}|} \|\mathbf{w}\|_2^2$$

---

## 5. Complete Experimental Results

### 5.1 Published Paper Benchmarks (`Llama-3.1-8B-Instruct`)
| Pipeline | Partition | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | G-Eval (/10) |
|---|---|---:|---:|---:|---:|---:|
| **Facts Only** | Single / Multi | 51.13 / 53.71 | 51.36 / 51.18 | 51.30 / 51.18 | 50.68 / 51.18 | 3.53 / — |
| **CaseText Only** | Single / Multi | 62.27 / 53.10 | 33.50 / 25.26 | 30.88 / 23.95 | 29.45 / 20.81 | 4.17 / — |
| **CaseText + Precedents** | Single / Multi | 61.73 / 57.53 | 41.92 / 61.34 | 41.35 / 61.19 | 40.81 / 57.53 | — |
| **CaseText + Previous Similar Cases** | Single / Multi | 57.53 / 61.73 | 61.34 / 41.92 | 61.19 / 41.35 | 57.53 / 57.53 | — |
| **CaseText + Statutes** *(Paper Best Single)* | Single / Multi | **67.07** / 60.36 | 45.29 / 64.22 | 44.55 / 64.04 | 44.32 / 60.35 | **4.21** / — |
| **CaseText + Statutes + Precedents** | Single / Multi | **64.71** / **65.86** | 43.50 / 63.94 | 42.98 / 63.99 | 42.78 / **63.96** | 4.11 / — |

### 5.2 Overall Results: Baseline Reproduction vs. Proposed Methodology (`4,770` Binary Cases)
| Method | $n$ | Acc (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | Confusion (`TN / FP / FN / TP`) |
|---|---:|---:|---:|---:|---:|---|
| **Reproduced `CaseText Only` (Strict, all 4,962 w/ unparsed=wrong)** | 4,962 | 41.27 | — | — | — | — |
| **Reproduced `CaseText Only` (Strict `##PREDICTION:` Parsed)** | 3,818 | 53.64 | 55.59 | 51.21 | 40.47 | `1922 / 92 / 1678 / 126` |
| **Reproduced `CaseText Only` (Strict + NA→`0`)** | 4,770 | 51.55 | 54.53 | 50.79 | 38.35 | `2333 / 92 / 2219 / 126` |
| **Reproduced `CaseText Only` (Tag + Expl Recovered)** | 4,770 | 52.49 | 57.58 | 51.76 | 40.66 | `2317 / 108 / 2158 / 187` |
| **Stage A: Explanation Calibration (5-fold CV)** | 4,770 | **68.20** | **68.19** | **68.18** | **68.18** | `1679 / 746 / 771 / 1574` |
| **Stage B1: `CaseText + Statutes` Fusion (5-fold CV)** | 4,770 | **73.73** | **74.03** | **73.63** | **73.59** | `1933 / 492 / 761 / 1584` |
| **Stage B2: Proposed Hybrid (`CaseText+Statutes+k-NN+LLM`)** | 4,770 | **72.54** | **72.55** | **72.50** | **72.51** | `1805 / 620 / 690 / 1655` |
| **Stage C: Pre-Ruling (`Facts+Statutes+Cited+k-NN`)** | 4,770 | 58.09 | 58.12 | 57.99 | 57.86 | `1561 / 864 / 1135 / 1210` |

### 5.3 Per-Class Precision, Recall, and F1 Breakdown
| Method | Class `0` (Rejected) P / R / F1 (%) | Class `1` (Accepted) P / R / F1 (%) |
|---|---|---|
| **Reproduced `CaseText Only` (Strict Parsed, `n=3,818`)** | `53.39 / 95.43 / 68.47` | `57.80 / 6.98 / 12.46` |
| **Reproduced `CaseText Only` (Strict + NA→`0`)** | `51.25 / 96.21 / 66.88` | `57.80 / 5.37 / 9.83` |
| **Reproduced `CaseText Only` (Tag + Expl Recovered)** | `51.78 / 95.55 / 67.16` | `63.39 / 7.97 / 14.17` |
| **Stage A: Explanation Calibration** | `68.53 / 69.24 / 68.88` | `67.84 / 67.12 / 67.48` |
| **Stage B1: `CaseText + Statutes` Fusion** | **`71.75 / 79.71 / 75.52`** | **`76.30 / 67.55 / 71.66`** |
| **Stage B2: Full Hybrid** | `72.34 / 74.43 / 73.37` | `72.75 / 70.58 / 71.65` |
| **Stage C: Pre-Ruling Variant** | `57.90 / 64.37 / 60.96` | `58.34 / 51.60 / 54.76` |

### 5.4 Per-Chunk Comparison (`results_chunk_1..4.csv`)
| Chunk File | Total Rows | Binary (`{0,1}`) | Strict Parsed | Baseline Strict+NA→0 Acc / F1 | Baseline Recovered Acc / F1 | Proposed Hybrid (B2) Acc / F1 |
|---|---:|---:|---:|---:|---:|---:|
| [results_chunk_1.csv](file:///c:/Users/manas/Desktop/NyayaRAG/CSVS/results_chunk_1.csv) | 1,241 | 1,190 | 928 | 52.27% / 38.31% | 53.36% / 41.32% | **73.70% / 73.66%** |
| [results_chunk_2.csv](file:///c:/Users/manas/Desktop/NyayaRAG/CSVS/results_chunk_2.csv) | 1,241 | 1,184 | 968 | 50.42% / 37.70% | 51.60% / 40.09% | **72.13% / 72.11%** |
| [results_chunk_3.csv](file:///c:/Users/manas/Desktop/NyayaRAG/CSVS/results_chunk_3.csv) | 1,241 | 1,200 | 971 | 52.00% / 39.00% | 52.67% / 40.76% | **71.50% / 71.44%** |
| [results_chunk_4.csv](file:///c:/Users/manas/Desktop/NyayaRAG/CSVS/results_chunk_4.csv) | 1,239 | 1,196 | 951 | 51.51% / 38.38% | 52.34% / 40.47% | **72.83% / 72.82%** |

### 5.5 5-Fold Stratified Cross-Validation Stability (Stage B2)
| Validation Fold | $n$ | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) |
|---|---:|---:|---:|---:|---:|
| Fold 1 | 954 | 73.17 | 73.16 | 73.15 | 73.15 |
| Fold 2 | 954 | 70.44 | 70.45 | 70.40 | 70.41 |
| Fold 3 | 954 | 74.74 | 74.78 | 74.69 | 74.70 |
| Fold 4 | 954 | 71.07 | 71.11 | 71.02 | 71.02 |
| Fold 5 | 954 | 73.27 | 73.26 | 73.26 | 73.26 |
| **Mean ± Std** | **4,770** | **72.54 ± 1.57** | **72.55 ± 1.57** | **72.50 ± 1.58** | **72.51 ± 1.58** |

- **Probability Calibration:** Stage B2 predicts `2,495` class `0` and `2,275` class `1` (closely matching true `2,425` / `2,345`), with mean predicted probability $0.376 \pm 0.189$ on true `0` vs. $0.612 \pm 0.201$ on true `1`.

### 5.6 Qualitative Case Studies
| `document_id` | True Label | Baseline Output Snippet | Proposed Hybrid (B2) |
|---|---:|---|---|
| `2008_627` | `1` (Accepted) | `##PREDICATION: 0 ##EXPLANATION: The appeal is rejected because the High Court's decision was set aside, and the matter was remitted...` | **`1`** ($\hat{p} = 0.987$) |
| `2021_113` | `1` (Accepted) | `##PREDICCTION: 0 ##EXPLANATION: The appeal is rejected because the High Court failed to properly exercise its discretion...` | **`1`** ($\hat{p} = 0.986$) |
| `2002_671` | `1` (Accepted) | `##PREDICATION: 0 ##EXPLANATION: The appeal is rejected because the Trial Court's order was restored...` | **`1`** ($\hat{p} = 0.985$) |

---

## 6. Discussion, Limitations & Future Work

1. **Summary vs. Pre-Ruling Evaluation:** `85.8%` of `summarized_text` in `NyayaRAG` contains `Ruling by Present Court`, so `CaseText` pipelines evaluate reasoning/extraction over post-judgment summaries (`73.73%` Stage B1 vs. `67.07%` paper), whereas `Facts`-only (**Stage C**, `58.09%` vs. `51.13%` paper) measures pure pre-ruling prediction.
2. **B1 (`73.73%`) vs. B2 (`72.54%`):** B2 concatenates L2-normalized TF-IDF blocks with unscaled count features (`pos_hits`, `neg_hits`) under a single $\lambda = 4.0$. Feature-block standardization or probability stacking of Stage A + Stage B1 is expected to improve B2 further.
3. **Future Extensions:** Patch [code/2.CaseText_Statutes/inference_single.py](file:///c:/Users/manas/Desktop/NyayaRAG/code/2.CaseText_Statutes/inference_single.py), use official Llama-3.1 chat templates (`do_sample=False`), and upgrade $k$-NN embeddings to `InLegalBERT` / `BGE-large` + Cross-Encoder reranking.

---

## 7. Reproducibility & Artifacts

Run the complete benchmark locally:
```powershell
.\nyaya_env\Scripts\python.exe run_methodology.py
```

- **Pipeline Script:** [run_methodology.py](file:///c:/Users/manas/Desktop/NyayaRAG/run_methodology.py)
- **Out-of-Fold Predictions (`4,770` cases):** [proposed_methodology_predictions.csv](file:///c:/Users/manas/Desktop/NyayaRAG/outputs/proposed_methodology_predictions.csv)
- **Metrics Summary JSON:** [methodology_eval_summary.json](file:///c:/Users/manas/Desktop/NyayaRAG/outputs/methodology_eval_summary.json)
- **Project First Draft:** [PROJECT_FIRST_DRAFT.md](file:///c:/Users/manas/Desktop/NyayaRAG/PROJECT_FIRST_DRAFT.md)
