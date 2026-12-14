# Multi-Source Legal Calibration and Statutory-Precedent Fusion for Indian Legal Judgment Prediction

**First Draft — Project Report**  
**Base Framework:** NyayaRAG (*Nigam et al., IJCNLP-AACL 2025*, [arXiv:2508.00709](https://arxiv.org/abs/2508.00709))  
**Implementation:** [run_methodology.py](file:///c:/Users/manas/Desktop/NyayaRAG/run_methodology.py)

---

## Abstract

Automated Legal Judgment Prediction (LJP) under the Indian Common Law system is challenging due to long judicial narratives, complex statutory dependencies, and reliance on prior precedents. In *NyayaRAG*, Retrieval-Augmented Generation (RAG) with `Llama-3.1-8B-Instruct` improves prediction accuracy when combining case text with statutes (`67.07%`) over case text alone (`62.27%`), yet suffers from low Macro-F1 (`29.45%–44.32%`) due to severe class prediction skew. In our reproduction of the `CaseText Only` pipeline across `4,962` Supreme Court of India cases (`4,770` binary cases), strict parsing achieved `53.64%` accuracy (`51.55%` across all `4,770` cases; `38.35%` Macro-F1), driven by `19.69%` malformed output tags and negative-class collapse (`Class 1 Recall = 5.37%`).

To address these limitations, we propose a **Multi-Source Legal Calibration and Temporal-Aware Hybrid Fusion** methodology evaluated under strict 5-fold Stratified Cross-Validation on the `4,770` binary cases (`2,425` rejected, `2,345` accepted). First, calibrating over the LLM's own generated `##EXPLANATION:` text (**Stage A**) improves accuracy to **`68.20%`** (`68.18%` Macro-F1). Second, fusing case summaries with statutory provisions (**Stage B1**) reaches **`73.73%` Accuracy** (`73.59%` Macro-F1), outperforming the paper's best `CaseText + Statutes` baseline (`67.07%` Acc / `44.32%` Macro-F1). Finally, integrating cited precedents and leak-free temporal-aware $k$-NN retrieval (**Stage B2**) achieves **`72.54% ± 1.57%` Accuracy** (`72.51%` Macro-F1) consistently across all folds and dataset chunks.

---

## 1. Introduction

India's judicial system faces millions of pending cases, motivating AI-assisted Legal Judgment Prediction (LJP) systems that forecast whether an appeal will be **accepted (`1`)** or **rejected (`0`)** while providing interpretable legal reasoning. Unlike civil law systems, Indian jurisprudence relies heavily on **statutory provisions** (e.g., IPC, CrPC, Constitution, Income-tax Act) and **judicial precedents**.

*NyayaRAG* (Nigam et al., 2025) introduced a benchmark of Supreme Court of India judgments from IndianKanoon, summarized via `Mixtral-8x7B-Instruct` and evaluated with `Llama-3.1-8B-Instruct` across multiple input pipelines (`Facts Only`, `CaseText Only`, `CaseText + Statutes`, `CaseText + Precedents`, and `CaseText + Statutes + Precedents`). However, reproducing and analyzing the framework highlights two core limitations:
1. **Severe Class-Prediction Skew:** Even in the published benchmark, `CaseText Only` (`62.27%` Accuracy) reports only `29.45%` Macro-F1, and `CaseText + Statutes` (`67.07%` Accuracy) reports `44.32%` Macro-F1.
2. **Format Sensitivity & Missing Retrieval Constraints:** Minor tag-formatting deviations (`##PREDICTION:` typos) and unconstrained similarity retrieval (self-retrieval and temporal leakage in `code/4`) degrade reliability.

In this project, we reproduce the *NyayaRAG* pipeline, audit its codebase and output failure modes, and propose a **Multi-Source Legal Calibration & Statutory-Precedent Fusion** methodology that substantially improves both Accuracy and Macro-F1.

---

## 2. Dataset & Problem Formulation

We evaluate on the single-document benchmark from `L-NLProc/NyayaRAG` (`4,962` cases in [CSVS](file:///c:/Users/manas/Desktop/NyayaRAG/CSVS)), aligned by `document_id` with authoritative ground-truth labels from `1.Base Dataset.zip` ([single_labels.json](file:///c:/Users/manas/Desktop/NyayaRAG/data/single_labels.json)) and auxiliary legal knowledge from `3.CaseText_Statutes.zip`, `7.Facts Only.zip`, and `8.Facts_Statutes_Precedents.zip`:

- **Label Distribution (`4,962` total):** `2,425` Rejected (`0`, `48.87%`), `2,345` Accepted (`1`, `47.26%`), and `192` non-binary (`2`, `3.87%`).
- **Binary Evaluation Subset (`{0, 1}`):** **`4,770` cases** (`49.16%` positive class).
- **Text Characteristics:** Summarized case texts average `302.2` words (`2.2%` truncated without terminal punctuation); `85.8%` (`4,256/4,962`) contain `Ruling by Present Court` sections as part of the official `CaseText` benchmark, while `facts` provides a strictly pre-ruling view.

---

## 3. Reproduction Audit & Failure Diagnosis

Auditing the original repository and our reproduced `CaseText Only` outputs revealed:
1. **Repository Defects:** Script corruption in `code/2.CaseText_Statutes/inference_single.py` (`SyntaxError` from a duplicated script inside `prompt` + `relevant_statues` `NameError`), `CHUNK_ID` overwrite in `code/1.CaseText_only/inference_single.py`, `[len(prompt):]` character slicing instead of token-offset slicing, and self-retrieval / future-year leakage in `code/4.CaseText_Previous_Similar_Cases/`.
2. **Output Tag Corruption (`19.69%`):** Across `4,962` cases, strict `##PREDICTION: 0/1` parsing matched `3,985` rows (`3,818` binary). The remaining rows contained spelling variants (`##PREDICATION:` `848`, `##PREDICCTION:` `133`, `##PREDICION:` `8`, `##PREDICITION:` `7`, etc.).
3. **Negative-Class Collapse (`Class 1 Recall = 5.37%`):** Under strict parsing with unparsed defaulted to `0`, the reproduced `CaseText Only` model predicted `0` in `95.4%` of cases (`51.55%` Accuracy, `38.35%` Macro-F1; `53.64%` on the `3,818` parsed subset).
4. **Latent Explanation Signal:** Among `1,155` binary cases where `##EXPLANATION:` contained positive appeal cues (`accepted`, `allowed`, `set aside`, `quashed`, `succeeded`, `remanded`), the true `1` rate was **`66.41%`** (vs. `43.65%` otherwise)—demonstrating that the model's reasoning retained strong predictive signal even when its `##PREDICTION:` tag collapsed.

---

## 4. Proposed Methodology

To harness this latent reasoning signal alongside statutory and precedent knowledge, we propose a four-component pipeline ([run_methodology.py](file:///c:/Users/manas/Desktop/NyayaRAG/run_methodology.py)) evaluated under **5-fold Stratified Cross-Validation** (`SEED = 42`), where all vocabularies, retrieval indices, and weights are fit strictly on each fold's training split:

1. **Output Recovery & Verdict Polarity Features ($\mathbf{h}_i \in \mathbb{R}^{28}$):** Recovers malformed `##PRED*:` tags, extracts strict-format adherence, and encodes $12$ positive and $11$ negative legal verdict cues from `llama3.1_8B_pred`.
2. **Multi-View Sublinear L2-Normalized TF-IDF:** Computes unigram+bigram TF-IDF representations ($\text{df} \ge 3$) across `llama3.1_8B_pred` (`800` features), `summarized_text` (`1,800`), statutory `sections` (`900`), and `cited_cases` (`700`).
3. **Leak-Free Temporal-Aware Cosine $k$-NN Retrieval ($\mathbf{r}_i \in \mathbb{R}^{6}$):** Using joint CaseText + Statute embeddings $\mathbf{e}_i = \text{norm}([0.7\,\mathbf{x}_i^{(\text{case})},\; 0.3\,\mathbf{x}_i^{(\text{statutes})}])$, retrieves top-$k$ neighbors ($k \in \{3, 10, 25\}$) strictly from the training fold with $j \ne i$ and `precedent_year <= query_year`, computing similarity-weighted outcome priors and mean similarities.
4. **Convex L2-Regularized Logistic Regression:** Trained via strong-Wolfe L-BFGS in PyTorch (`BCEWithLogitsLoss`) to produce calibrated probabilities and balanced binary predictions.

---

## 5. Results Summary (`4,770` Binary Cases)

| Method | Accuracy (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) |
|---|---:|---:|---:|---:|
| NyayaRAG Paper: `Facts Only` | 51.13 | 51.36 | 51.30 | 50.68 |
| NyayaRAG Paper: `CaseText Only` | 62.27 | 33.50 | 30.88 | 29.45 |
| NyayaRAG Paper: `CaseText + Statutes` *(Best Paper)* | 67.07 | 45.29 | 44.55 | 44.32 |
| Reproduced `CaseText Only` (Strict + NA→`0`) | 51.55 | 54.53 | 50.79 | 38.35 |
| Reproduced `CaseText Only` (Tag+Expl Recovered) | 52.49 | 57.58 | 51.76 | 40.66 |
| **Proposed Stage A: Explanation Calibration** | **68.20** | **68.19** | **68.18** | **68.18** |
| **Proposed Stage B1: `CaseText + Statutes` Fusion** | **73.73** | **74.03** | **73.63** | **73.59** |
| **Proposed Stage B2: Full Hybrid (`CaseText+Statutes+k-NN+LLM`)** | **72.54** | **72.55** | **72.50** | **72.51** |
| **Proposed Stage C: Pre-Ruling (`Facts+Statutes+Cited+k-NN`)** | 58.09 | 58.12 | 57.99 | 57.86 |

- **Per-Class Recovery:** Class `1` Recall improved from `5.37%` (reproduced baseline) to `67.12%` (Stage A), `67.55%` (Stage B1), and `70.58%` (Stage B2).
- **Cross-Fold & Cross-Chunk Stability (Stage B2):** `72.54% ± 1.57%` Accuracy across 5 folds (`70.44%–74.74%`) and `71.50%–73.70%` across all 4 chunks.

---

## 6. Conclusion & Future Work

### Conclusion
In this project, we reproduced and audited the *NyayaRAG* Legal Judgment Prediction framework on Indian Supreme Court judgments and proposed a **Multi-Source Legal Calibration and Temporal-Aware Hybrid Fusion** methodology. Our diagnostic reproduction revealed that raw `CaseText Only` inference suffered from `19.69%` tag-formatting errors and severe negative-class collapse (`51.55%` Accuracy, `38.35%` Macro-F1, `5.37%` Class `1` Recall), even while generated explanations preserved meaningful legal polarity.

By introducing explanation-level calibration (**Stage A**), Accuracy improved to **`68.20%`** (`68.18%` Macro-F1). Integrating statutory provisions (**Stage B1**) and leak-free temporal-aware precedent retrieval (**Stage B2**) further boosted performance to **`73.73%` Accuracy** (`73.59%` Macro-F1) and **`72.54% ± 1.57%` Accuracy** (`72.51%` Macro-F1), respectively—surpassing the original paper's best `CaseText + Statutes` baseline (`67.07%` Accuracy, `44.32%` Macro-F1). Under strict pre-ruling `Facts`-only evaluation (**Stage C**), our approach also improved accuracy by `+6.96%` over the `Facts Only` baseline (`51.13%` → `58.09%`).

### Future Work
1. **Legal-Domain Dense Embeddings & Reranking:** Replace TF-IDF vectors in temporal $k$-NN retrieval with domain-pretrained legal encoders (`InLegalBERT` / `BGE-large`) and Cross-Encoder reranking to further improve pre-ruling `Facts`-only prediction (**Stage C**).
2. **Feature-Block Scaling & Stacking:** Apply per-view calibration or meta-stacking between Stage A (`68.20%`) and Stage B1 (`73.73%`) to prevent unscaled count features from diluting statutory TF-IDF weights in Stage B2.
3. **Chat-Templated Reasoning-First Inference:** Deploy the patched [code/2.CaseText_Statutes/inference_single.py](file:///c:/Users/manas/Desktop/NyayaRAG/code/2.CaseText_Statutes/inference_single.py) with official Llama-3.1 chat templates, deterministic decoding (`do_sample=False`), and reasoning-first prompting (`##EXPLANATION` before `##PREDICTION`).
4. **Multi-Document & Three-Class Extension:** Extend the calibration pipeline to the `4,930`-case multi-document partition (`SCI_56k_multi_5k_summarised.json`) and explicitly model the `192` non-binary (`label = 2`) outcomes.
