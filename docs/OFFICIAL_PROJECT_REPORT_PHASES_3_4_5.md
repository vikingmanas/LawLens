APPLICATION OF MACHINE LEARNING
NyayaRAG Reproduction and Multi-Source Legal Calibration
PROJECT REPORT
Phase 3: Methodology
Submitted in partial fulfilment of the requirements for the degree of
BACHELOR OF TECHNOLOGY
in
COMPUTER SCIENCE AND ENGINEERING
Submitted by
Manas Dubey
Admission No. 23SCSE1410020 | Enrollment No. 23131410121
Ritwick Srivastava
Admission No. 23SCSE1410027 | Enrollment No. 23131410171
Under the guidance of
Mr. Dinesh Tiwari
School of Computer Science and Engineering
Galgotias University
Greater Noida, Uttar Pradesh, India
Odd Semester 2026–2027 | Project ID: SoAI-191

PHASE 3
METHODOLOGY

3.1 Experimental Objective and Data
In this phase, we reproduce the single-document Legal Judgment Prediction (LJP) baseline from NyayaRAG [5] and implement our proposed multi-source calibration extension. The objective is to combine LLM prediction-output signals, case summaries, statutory provisions, cited precedents, and factual narratives to classify Supreme Court appeals as Accepted (1) or Rejected (0).
The source single-case partition contains 4,962 Supreme Court of India cases. Ground-truth labels from the base dataset comprise 2,425 Rejected (0), 2,345 Accepted (1), and 192 non-binary (2) records. After excluding the 192 non-binary cases, the binary evaluation set contains n = 4,770 cases (49.16% positive prevalence), with an average summarized-text length of 302.2 words.

3.2 Reproduction Audit and Baseline Implementation
We first reproduced the CaseText Only baseline pipeline from the NyayaRAG repository using Llama-3.1-8B-Instruct on the 4,962 single-document cases. During our reproduction audit, we identified and documented several codebase and output-level bottlenecks:
1. Repository implementation defects: duplicate prompt text in the CaseText + Statutes script, CHUNK_ID overwriting in the CaseText Only script, character-offset output slicing instead of token-offset slicing, variable-name typos in statutory lookup, and missing self-exclusion and temporal filtering in precedent retrieval.
2. Output tag-formatting sensitivity: strict parsing of ##PREDICTION: missed 19.69% of the 4,962 outputs (19.96% within the binary subset) due to formatting variants such as ##PREDICATION: and ##PREDICCTION:.
3. Severe negative-class skew: under strict parsing with unparsed outputs assigned to class 0, our baseline implementation predicted Rejected (0) in 95.4% of cases, resulting in 51.55% accuracy, 38.35% macro-F1, and only 5.37% Class 1 recall.
4. Latent signal in explanations: inspecting the generated ##EXPLANATION: text showed that among 1,155 binary cases containing positive verdict cues, 66.41% were genuinely Accepted (1), compared with 43.65% among cases without those cues. This observation directly motivated our proposed calibration stage.

3.3 Output Recovery and Verdict Polarity Extraction
To resolve output-tag sensitivity, we standardize malformed prediction headers to the canonical ##PREDICTION: field and extract fallback verdict indicators from the ##EXPLANATION: text. We construct 28 verdict-polarity and format-recovery features from llama3.1_8B_pred, including recovered prediction indicators, a strict-format adherence flag, and counts and binary indicators across 12 positive appeal cues (such as "appeal is accepted", "appeal is allowed", "set aside", "quashed", and "remanded") and 11 negative cues (such as "appeal is rejected", "appeal is dismissed", "no merit", "upheld", and "affirmed").
Output normalization runs as a deterministic parsing step, while all dataset-dependent vocabularies and model weights are fitted strictly within each cross-validation training fold.

3.4 Multi-View Sublinear L2-Normalized TF-IDF
We represent five legal text views independently: summarized_text (1,800 features), sections (900 features), cited_cases (700 features), facts (1,800 features), and llama3.1_8B_pred (800 features). Each view uses unigram and bigram features with sublinear term-frequency scaling (1 + ln(tf)) and a minimum document frequency of 3. The resulting TF-IDF vectors are L2-normalized and concatenated with the 28 verdict-polarity features. Within each fold, vocabularies and inverse-document-frequency weights are learned strictly on the training split and applied to the held-out split.

3.5 Leak-Free Temporal-Aware Cosine k-NN Retrieval
To fix self-retrieval and future-year leakage in precedent lookup, we build a joint normalized embedding combining case-text and statutory TF-IDF vectors weighted at 0.7 and 0.3, respectively. For each query case, eligible neighbors are restricted to the training fold and must satisfy precedent_year <= query_year while excluding the query case's own identifier. Using cosine similarity for k = 3, 10, and 25, we compute a similarity-weighted outcome prior and mean cosine similarity at each k, yielding 6 retrieval features.

3.6 Convex L2-Regularized Logistic Calibration
The fused multi-view, polarity, and retrieval feature vector is classified using L2-regularized logistic regression. We optimize the convex binary cross-entropy objective using PyTorch L-BFGS with strong-Wolfe line search (maximum 35 iterations, history size 10), using regularization λ = 3.0 for Stages A, B1, and C, and λ = 4.0 for Stage B2.

3.7 Algorithm: Multi-Source Legal Calibration and Statutory-Precedent Fusion
Algorithm 3.1 summarizes the end-to-end training and evaluation procedure used in our proposed methodology.

Algorithm 3.1: Multi-Source Legal Calibration and Statutory-Precedent Fusion
Input: Case summaries S, Facts F, Statutes Sec, Cited precedents Cit, LLM outputs L, Binary labels Y in {0, 1}^N (N = 4,770), Case years T.
Output: Out-of-fold calibrated probabilities p_hat and binary verdicts y_hat in {0, 1}^N.
1. For each case i = 1..N, normalize malformed ##PREDICTION: tags in L[i], extract fallback polarity from ##EXPLANATION:, and build 28-dimensional feature vector h[i].
2. Partition {1..N} into 5 stratified folds (seed = 42).
3. For each fold f = 1..5 with training split D_train and validation split D_val:
   a. Fit sublinear L2-normalized unigram+bigram TF-IDF (min_df = 3) strictly on D_train for each view: X_llm (800), X_case (1,800), X_sec (900), X_cit (700), and X_fac (1,800); transform D_val.
   b. Form joint embedding e[i] = norm([0.7 * X_case[i], 0.3 * X_sec[i]]). For each query i, retrieve top-k (k in {3, 10, 25}) neighbors j in D_train satisfying j != i and year[j] <= year[i]; compute similarity-weighted outcome priors and mean similarities to form retrieval vector r[i] in R^6.
   c. Concatenate features by stage: Stage A = [X_llm, h]; Stage B1 = [X_case, X_sec]; Stage B2 = [X_llm, h, X_case, X_sec, X_cit, r]; Stage C = [X_fac, X_sec, X_cit, r_facts].
   d. Train L2-regularized logistic regression using PyTorch L-BFGS (max_iter = 35, history_size = 10, strong-Wolfe line search; lambda = 3.0 for A/B1/C, lambda = 4.0 for B2) on D_train.
   e. Predict p_hat[i] = sigmoid(w^T z[i] + b) and y_hat[i] = 1 if p_hat[i] >= 0.5 else 0 for all i in D_val.
4. Aggregate out-of-fold predictions across all N = 4,770 cases and compute Accuracy, Macro-Precision, Macro-Recall, Macro-F1, and class-wise metrics.

3.8 Evaluation Protocol and Methodological Summary
Both our baseline implementation and all four proposed methodology stages (Stages A, B1, B2, and C) are evaluated on the same n = 4,770 binary cases using five-fold stratified cross-validation (seed = 42). Stratification preserves the class ratio across all folds, and all data-dependent fitting is contained strictly within each training fold. Overall, our pipeline integrates canonical output recovery, explanation-derived verdict polarity, multi-view legal TF-IDF, leak-free temporal precedent retrieval, and convex L2-regularized logistic calibration.

REFERENCES
[5] S. K. Nigam et al., “NyayaRAG: Realistic legal judgment prediction with RAG under the Indian common law system,” in Proc. IJCNLP-AACL, Mumbai, India, pp. 1709–1726, 2025. [Online]. Available: https://aclanthology.org/2025.ijcnlp-long.92/

================================================================================

APPLICATION OF MACHINE LEARNING
NyayaRAG Reproduction and Multi-Source Legal Calibration
PROJECT REPORT
Phase 4: Result Analysis
Submitted in partial fulfilment of the requirements for the degree of
BACHELOR OF TECHNOLOGY
in
COMPUTER SCIENCE AND ENGINEERING
Submitted by
Manas Dubey
Admission No. 23SCSE1410020 | Enrollment No. 23131410121
Ritwick Srivastava
Admission No. 23SCSE1410027 | Enrollment No. 23131410171
Under the guidance of
Mr. Dinesh Tiwari
School of Computer Science and Engineering
Galgotias University
Greater Noida, Uttar Pradesh, India
Odd Semester 2026–2027 | Project ID: SoAI-191

PHASE 4
RESULT ANALYSIS

4.1 Experimental Setup
All experiments are conducted on the single-document Supreme Court partition from the NyayaRAG dataset [5]. The source partition contains 4,962 records: 2,425 Rejected (0), 2,345 Accepted (1), and 192 non-binary (2) cases. Excluding the 192 non-binary records yields n = 4,770 binary evaluation cases (49.16% positive class). We report our reproduced baseline implementation alongside all four proposed methodology stages (Stages A, B1, B2, and C) evaluated under five-fold stratified cross-validation (seed = 42), where all TF-IDF vocabularies, temporal retrieval indices, and classifier weights are fitted strictly within each training fold.

4.2 Overall Benchmark Comparison
Table 4.1 presents the published NyayaRAG reference baselines [5], our reproduced baseline implementation, and our proposed methodology results.

Table 4.1: Published Reference Baselines, Baseline Implementation, and Proposed Methodology Results
| Category | Method | Accuracy (%) | Macro-Precision (%) | Macro-Recall (%) | Macro-F1 (%) |
| Paper Reference | NyayaRAG Facts Only [5] | 51.13 | 51.36 | 51.30 | 50.68 |
| Paper Reference | NyayaRAG CaseText Only [5] | 62.27 | 33.50 | 30.88 | 29.45 |
| Paper Reference | NyayaRAG CaseText + Statutes [5] | 67.07 | 45.29 | 44.55 | 44.32 |
| Paper Reference | NyayaRAG CaseText + Statutes + Precedents [5] | 64.71 | 43.50 | 42.98 | 42.78 |
| Our Baseline Implementation | Reproduced CaseText Only (Strict Parsed, n = 3,818) | 53.64 | 55.59 | 51.21 | 40.47 |
| Our Baseline Implementation | Reproduced CaseText Only (Strict + Unparsed -> 0, n = 4,770) | 51.55 | 54.53 | 50.79 | 38.35 |
| Our Baseline Implementation | Reproduced CaseText Only (Tag + Explanation Recovered, n = 4,770) | 52.49 | 57.58 | 51.76 | 40.66 |
| Our Proposed Methodology | Stage A: Explanation Calibration (5-fold CV, n = 4,770) | 68.20 | 68.19 | 68.18 | 68.18 |
| Our Proposed Methodology | Stage B1: CaseText + Statutes Fusion (5-fold CV, n = 4,770) | 73.73 | 74.03 | 73.63 | 73.59 |
| Our Proposed Methodology | Stage B2: Full Hybrid with Temporal k-NN and LLM (5-fold CV, n = 4,770) | 72.54 ± 1.57 | 72.55 ± 1.57 | 72.50 ± 1.58 | 72.51 ± 1.58 |
| Our Proposed Methodology | Stage C: Pre-Ruling Facts + Statutes + Cited + Temporal k-NN (5-fold CV, n = 4,770) | 58.09 | 58.12 | 57.99 | 57.86 |

4.3 Per-Class Precision, Recall, and F1
Table 4.2 reports class-wise results for our baseline implementation and each proposed stage, where Class 0 denotes Rejected and Class 1 denotes Accepted.

Table 4.2: Class-Specific Metrics by Configuration
| Configuration | Class 0 Precision (%) | Class 0 Recall (%) | Class 0 F1 (%) | Class 1 Precision (%) | Class 1 Recall (%) | Class 1 F1 (%) |
| Baseline: CaseText Only, strict parsed outputs (n = 3,818) | 53.39 | 95.43 | 68.47 | 57.80 | 6.98 | 12.46 |
| Baseline: CaseText Only, unparsed assigned to class 0 (n = 4,770) | 51.25 | 96.21 | 66.88 | 57.80 | 5.37 | 9.83 |
| Baseline: CaseText Only, recovered tags and explanation cues (n = 4,770) | 51.78 | 95.55 | 67.16 | 63.39 | 7.97 | 14.17 |
| Proposed Stage A: Explanation Calibration | 68.53 | 69.24 | 68.88 | 67.84 | 67.12 | 67.48 |
| Proposed Stage B1: CaseText + Statutes Fusion | 71.75 | 79.71 | 75.52 | 76.30 | 67.55 | 71.66 |
| Proposed Stage B2: Full Hybrid | 72.34 | 74.43 | 73.37 | 72.75 | 70.58 | 71.65 |
| Proposed Stage C: Pre-Ruling Variant | 57.90 | 64.37 | 60.96 | 58.34 | 51.60 | 54.76 |

4.4 Per-Chunk Comparison
Table 4.3 compares our baseline implementation against Proposed Stage B2 across all four dataset chunks, showing consistent improvements across every subset.

Table 4.3: Baseline Implementation vs. Proposed Stage B2 by Dataset Chunk
| Chunk | Total Rows | Binary Cases | Baseline Strict+NA->0 Acc / F1 (%) | Baseline Recovered Acc / F1 (%) | Proposed Stage B2 Acc / F1 (%) |
| 1 | 1,241 | 1,190 | 52.27 / 38.31 | 53.36 / 41.32 | 73.70 / 73.66 |
| 2 | 1,241 | 1,184 | 50.42 / 37.70 | 51.60 / 40.09 | 72.13 / 72.11 |
| 3 | 1,241 | 1,200 | 52.00 / 39.00 | 52.67 / 40.76 | 71.50 / 71.44 |
| 4 | 1,239 | 1,196 | 51.51 / 38.38 | 52.34 / 40.47 | 72.83 / 72.82 |

4.5 Five-Fold Stratified Cross-Validation Stability
Table 4.4 reports Stage B2 metrics for each held-out fold and the overall mean with standard deviation.

Table 4.4: Stage B2 Five-Fold Stability
| Fold | n | Accuracy (%) | Macro-Precision (%) | Macro-Recall (%) | Macro-F1 (%) |
| 1 | 954 | 73.17 | 73.16 | 73.15 | 73.15 |
| 2 | 954 | 70.44 | 70.45 | 70.40 | 70.41 |
| 3 | 954 | 74.74 | 74.78 | 74.69 | 74.70 |
| 4 | 954 | 71.07 | 71.11 | 71.02 | 71.02 |
| 5 | 954 | 73.27 | 73.26 | 73.26 | 73.26 |
| Mean ± SD | 4,770 | 72.54 ± 1.57 | 72.55 ± 1.57 | 72.50 ± 1.58 | 72.51 ± 1.58 |

4.6 Key Analytical Findings
1. Baseline output validation and class skew: Malformed prediction tags affected 19.69% of all 4,962 records (19.96% in the binary subset). In addition, the baseline model predicted Rejected (0) in 95.4% of cases, resulting in 5.37% Class 1 recall and 38.35% macro-F1. However, the explanation text retained strong polarity cues: among 1,155 binary cases containing positive verdict phrases, 66.41% had the true Accepted label, compared with 43.65% among cases without those cues.
2. Explanation calibration (Stage A): Calibrating over the explanation text and polarity cues raised Class 1 recall from 5.37% to 67.12%, achieving 68.20% accuracy and 68.18% macro-F1.
3. Statutory grounding (Stage B1): Combining CaseText summaries with cited statutory sections achieved our highest overall performance at 73.73% accuracy and 73.59% macro-F1, improving +22.18% accuracy over our baseline implementation (51.55%) and +6.66% accuracy (+29.27% macro-F1) over the published CaseText + Statutes reference (67.07% accuracy, 44.32% macro-F1).
4. Temporal retrieval and class balance (Stage B2): Adding cited precedents and leak-free temporal-aware k-NN retrieval (precedent_year <= query_year) achieved 72.54% ± 1.57% accuracy and 72.51% ± 1.58% macro-F1, while delivering our highest Class 1 recall (70.58%) and balanced predictions (2,495 Class 0 vs. 2,275 Class 1).
5. Pre-ruling generalization (Stage C): Using strictly pre-ruling Facts alongside statutes, cited cases, and temporal k-NN achieved 58.09% accuracy and 57.86% macro-F1 (+6.96% above the published Facts Only reference of 51.13%).
6. Feature-block scaling: Stage B2 scored 1.19 percentage points lower in accuracy than Stage B1 because it combines normalized text views with unscaled count features under a single regularization penalty. Per-view probability stacking is a natural next step.

4.7 Reproducibility
All baseline evaluations and five-fold cross-validation experiments (seed = 42) are reproducible via run_methodology.py, which saves out-of-fold predictions (outputs/proposed_methodology_predictions.csv) and structured evaluation metrics (outputs/methodology_eval_summary.json).

REFERENCES
[5] S. K. Nigam et al., “NyayaRAG: Realistic legal judgment prediction with RAG under the Indian common law system,” in Proc. IJCNLP-AACL, Mumbai, India, pp. 1709–1726, 2025. [Online]. Available: https://aclanthology.org/2025.ijcnlp-long.92/

================================================================================

APPLICATION OF MACHINE LEARNING
NyayaRAG Reproduction and Multi-Source Legal Calibration
PROJECT REPORT
Phase 5: Conclusion and First Draft
Submitted in partial fulfilment of the requirements for the degree of
BACHELOR OF TECHNOLOGY
in
COMPUTER SCIENCE AND ENGINEERING
Submitted by
Manas Dubey
Admission No. 23SCSE1410020 | Enrollment No. 23131410121
Ritwick Srivastava
Admission No. 23SCSE1410027 | Enrollment No. 23131410171
Under the guidance of
Mr. Dinesh Tiwari
School of Computer Science and Engineering
Galgotias University
Greater Noida, Uttar Pradesh, India
Odd Semester 2026–2027 | Project ID: SoAI-191

PHASE 5
CONCLUSION AND FIRST DRAFT

Abstract
This report presents our reproduction and methodological extension of NyayaRAG for Indian Supreme Court judgment prediction [5]. We evaluate both our reproduced baseline implementation and our proposed methodology on 4,770 binary cases under five-fold stratified cross-validation. During our reproduction audit, we identified repository implementation defects, prediction-tag formatting errors in 19.69% of the 4,962 source records, and strong negative-class skew in the baseline CaseText Only predictions (51.55% accuracy, 38.35% macro-F1, and 5.37% Class 1 recall). To address these issues, we propose a Multi-Source Legal Calibration and Temporal-Aware Hybrid Fusion framework combining canonical tag recovery, explanation-derived polarity features, five L2-normalized TF-IDF text views, leak-free temporal precedent retrieval, and convex L2-regularized logistic calibration. Our CaseText + Statutes Fusion model (Stage B1) achieved the highest overall result at 73.73% accuracy and 73.59% macro-F1, while our full hybrid model (Stage B2) achieved 72.54% ± 1.57% accuracy and 72.51% ± 1.58% macro-F1, outperforming both our baseline implementation and the published NyayaRAG reference scores.

5.1 Introduction and Project Synthesis
Legal Judgment Prediction (LJP) classifies Supreme Court of India appeals as Accepted (1) or Rejected (0) while grounding reasoning in statutory provisions and judicial precedents [5]. Building on our Phase 1 and Phase 2 review of legal RAG, hallucination risks, and Indian court corpora [1]–[5], Phases 3–5 focus on reproducing the single-document NyayaRAG benchmark, diagnosing its practical failure modes, and developing a calibrated multi-source fusion methodology that improves both accuracy and class-balanced macro-F1.

5.2 Dataset and Reproduction Audit
The single-document partition contains 4,962 cases from the Supreme Court of India, comprising 2,425 Rejected (0), 2,345 Accepted (1), and 192 non-binary (2) cases. Excluding the non-binary records yields n = 4,770 binary cases (49.16% positive prevalence), with a mean summarized-text length of 302.2 words.
While reproducing the repository code, we identified and documented several implementation bugs: duplicated prompt construction in the CaseText + Statutes script, CHUNK_ID overwriting in the CaseText Only script, character-offset output slicing instead of token-offset slicing, variable-name typos in statutory lookup, and missing self-exclusion and temporal filtering in precedent retrieval. Our revised retrieval rule strictly enforces precedent_year <= query_year and excludes the query case's own identifier.
In our reproduced CaseText Only baseline outputs, 19.69% of the 4,962 records contained malformed prediction tags (such as ##PREDICATION: and ##PREDICCTION:), and 95.4% of cases were predicted as Rejected (0), yielding 51.55% accuracy and 5.37% Class 1 recall. However, inspecting the generated explanations showed that among 1,155 binary cases containing positive verdict cues, 66.41% were genuinely Accepted (1), compared with 43.65% without those cues—motivating our explanation-calibration stage.

5.3 Proposed Methodology Summary
Our proposed methodology standardizes prediction tags and extracts 28 format-recovery and verdict-polarity features from llama3.1_8B_pred. It builds sublinear, L2-normalized TF-IDF representations across five views: summarized_text, sections, cited_cases, facts, and llama3.1_8B_pred. A temporal-aware cosine k-NN retrieval module (k = 3, 10, 25) operates strictly within each training fold, excludes self-identifiers, and enforces precedent_year <= query_year. The combined features are classified using convex L2-regularized logistic calibration optimized via PyTorch L-BFGS, with all data-dependent fitting contained within each training fold.

5.4 Consolidated Results Summary
Table 5.1 compares the published NyayaRAG reference scores, our baseline implementation, and our proposed methodology results across all 4,770 binary cases.

Table 5.1: Published Reference, Baseline Implementation, and Proposed Methodology Results
| Category | Method | Accuracy (%) | Macro-Precision (%) | Macro-Recall (%) | Macro-F1 (%) |
| Paper Reference | NyayaRAG Facts Only [5] | 51.13 | 51.36 | 51.30 | 50.68 |
| Paper Reference | NyayaRAG CaseText Only [5] | 62.27 | 33.50 | 30.88 | 29.45 |
| Paper Reference | NyayaRAG CaseText + Statutes [5] | 67.07 | 45.29 | 44.55 | 44.32 |
| Paper Reference | NyayaRAG CaseText + Statutes + Precedents [5] | 64.71 | 43.50 | 42.98 | 42.78 |
| Our Baseline Implementation | Reproduced CaseText Only (Strict Parsed, n = 3,818) | 53.64 | 55.59 | 51.21 | 40.47 |
| Our Baseline Implementation | Reproduced CaseText Only (Strict + Unparsed -> 0, n = 4,770) | 51.55 | 54.53 | 50.79 | 38.35 |
| Our Baseline Implementation | Reproduced CaseText Only (Tag + Explanation Recovered, n = 4,770) | 52.49 | 57.58 | 51.76 | 40.66 |
| Our Proposed Methodology | Stage A: Explanation Calibration | 68.20 | 68.19 | 68.18 | 68.18 |
| Our Proposed Methodology | Stage B1: CaseText + Statutes Fusion | 73.73 | 74.03 | 73.63 | 73.59 |
| Our Proposed Methodology | Stage B2: Full Hybrid with Temporal k-NN and LLM | 72.54 ± 1.57 | 72.55 ± 1.57 | 72.50 ± 1.58 | 72.51 ± 1.58 |
| Our Proposed Methodology | Stage C: Pre-Ruling Facts + Statutes + Cited + Temporal k-NN | 58.09 | 58.12 | 57.99 | 57.86 |

Table 5.2: Class-Specific Metrics for Proposed Stages
| Stage | Class 0 Precision / Recall / F1 (%) | Class 1 Precision / Recall / F1 (%) |
| Stage A: Explanation Calibration | 68.53 / 69.24 / 68.88 | 67.84 / 67.12 / 67.48 |
| Stage B1: CaseText + Statutes Fusion | 71.75 / 79.71 / 75.52 | 76.30 / 67.55 / 71.66 |
| Stage B2: Full Hybrid | 72.34 / 74.43 / 73.37 | 72.75 / 70.58 / 71.65 |
| Stage C: Pre-Ruling Variant | 57.90 / 64.37 / 60.96 | 58.34 / 51.60 / 54.76 |

5.5 Conclusion
In this project, we reproduced the NyayaRAG legal judgment prediction framework, audited its implementation, and proposed a multi-source calibration extension evaluated on 4,770 binary Supreme Court cases. Our reproduction uncovered script defects, malformed output tags in 19.69% of records, and severe negative-class skew in baseline CaseText Only predictions (51.55% accuracy, 5.37% Class 1 recall).
By combining output recovery, explanation-derived verdict polarity features, multi-view text representations, and leak-free temporal precedent retrieval within five-fold stratified cross-validation, our methodology substantially improved both accuracy and class balance. Stage A achieved 68.20% accuracy (68.18% macro-F1), Stage B1 achieved our peak accuracy of 73.73% (73.59% macro-F1), and Stage B2 achieved 72.54% ± 1.57% accuracy (72.51% ± 1.58% macro-F1) with 70.58% Class 1 recall. Even under strict pre-ruling Facts-only evaluation (Stage C), accuracy improved to 58.09% compared with 51.13% for the published Facts Only baseline.

5.6 Future Work
1. Feature-block scaling and stacking: Evaluate per-view calibration or probability stacking so unscaled count features do not dilute statutory TF-IDF weights in Stage B2.
2. Temporal split validation: Add chronological holdouts where all evaluation judgments occur strictly after the training years.
3. Legal-domain dense retrieval: Compare domain-pretrained legal encoders (such as InLegalBERT) and cross-encoder reranking for precedent retrieval under the same temporal eligibility rules.
4. Multi-document and three-class expansion: Extend the calibration pipeline to the multi-document partition and explicitly model the 192 non-binary (label 2) cases.

REFERENCES
[1] M. Dahl, V. Magesh, M. Suzgun, and D. E. Ho, “Large legal fictions: Profiling legal hallucinations in large language models,” J. Legal Anal., vol. 16, no. 1, pp. 64–93, 2024. [Online]. Available: https://arxiv.org/abs/2401.01301
[2] Y. Gao et al., “Retrieval-augmented generation for large language models: A survey,” arXiv:2312.10997, 2023. [Online]. Available: https://arxiv.org/abs/2312.10997
[3] V. Magesh, F. Surani, M. Dahl, M. Suzgun, C. D. Manning, and D. E. Ho, “Hallucination-free? Assessing the reliability of leading AI legal research tools,” J. Empirical Legal Stud., vol. 22, no. 2, 2025. [Online]. Available: https://arxiv.org/abs/2405.20362
[4] V. Malik, R. Sanjay, S. K. Nigam, K. Ghosh, S. K. Guha, A. Bhattacharya, and A. Modi, “ILDC for CJPE: Indian legal documents corpus for court judgment prediction and explanation,” in Proc. ACL-IJCNLP, 2021. [Online]. Available: https://aclanthology.org/2021.acl-long.313/
[5] S. K. Nigam et al., “NyayaRAG: Realistic legal judgment prediction with RAG under the Indian common law system,” in Proc. IJCNLP-AACL, Mumbai, India, pp. 1709–1726, 2025. [Online]. Available: https://aclanthology.org/2025.ijcnlp-long.92/
