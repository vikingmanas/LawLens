# Professor Submission — LawLens (`SoAI-191`)

**Project Title:** *LawLens: A Retrieval-Augmented, Source-Grounded Question-Answering System for Legal Judgments*  
**Course / Term:** Application of Machine Learning — B.Tech CSE (Sem VII, Odd 2026–2027), Galgotias University  
**Team:** Manas Dubey (`23SCSE1410020` | `23131410121`) & Ritwick Srivastava (`23SCSE1410027` | `23131410171`)  
**Faculty Guide:** Mr. Dinesh Tiwari (`GUSCSE202640031`)  
**Outcome & Target:** Project and Research Paper (`SCOPUS Conference` / `SCOPUS Journal`) • SDG Goal 16

---

## 1. Official Word Submissions (`.docx`)

| Document | Description |
|---|---|
| [Phase1_2_Problem_Identification_and_Literature_Review.docx](Phase1_2_Problem_Identification_and_Literature_Review.docx) | Problem Identification (Phase 1) and Literature Review of 10 legal QA/hallucination/RAG studies (Phase 2) |
| [Phase3_Methodology.docx](Phase3_Methodology.docx) | Reproduction audit, feature design, leak-free temporal retrieval, and Algorithm 3.1 |
| [Phase4_Result_Analysis.docx](Phase4_Result_Analysis.docx) | Tables 4.1–4.4 comparing paper baselines, reproduced baseline, and Stages A, B1, B2, C |
| [Phase5_Conclusion_and_First_Draft.docx](Phase5_Conclusion_and_First_Draft.docx) | Conclusion, project synthesis, and first draft of the paper |
| [Algorithm_and_Execution_Results.docx](Algorithm_and_Execution_Results.docx) | Algorithm 3.1 specification and execution summary |

## 2. Research Papers (ICAIL 2027 ACM & University IEEE) & Markdown Reports

| Report | Scope |
|---|---|
| [LawLens_ICAIL2027_ACM.tex](LawLens_ICAIL2027_ACM.tex) | **Double-anonymized ACM `sigconf` manuscript for ICAIL 2027** ($\le 10$ pages incl. 43 references, thoroughly developed AI \& Law / ICAIL / JURIX related work, split dataset & calibration tables, 5-of-6 single-partition label-space proof, empirical 41.72% tag-rate breakdown, `float64` consistency, and anonymous repository link) |
| [LawLens_IEEE_Paper.tex](LawLens_IEEE_Paper.tex) | Named university/professor IEEEtran archive version synced with all verified experiments |
| [OFFICIAL_PROJECT_REPORT_PHASES_3_4_5.md](OFFICIAL_PROJECT_REPORT_PHASES_3_4_5.md) | Complete consolidated Phases 3–5 report in academic format |
| [FULL_REPORT.md](FULL_REPORT.md) | Full technical report covering audit, fusion methodology, and chunk-wise analysis |
| [PROJECT_FIRST_DRAFT.md](PROJECT_FIRST_DRAFT.md) | Research manuscript first draft |
| [GUIDE_SUMMARY.md](GUIDE_SUMMARY.md) | Executive summary for guide review |
| [REPRODUCTION_REPORT.md](REPRODUCTION_REPORT.md) | Detailed baseline diagnostic and reproduction log |

## 3. Verified Output & Result Files

| File | Contents |
|---|---|
| [methodology_eval_summary.json](methodology_eval_summary.json) | Main benchmark metrics for reproduced baselines and Stages A, B1, B2, C (`n = 4,770`) |
| [stage_b1_vs_e10_comparison.json](stage_b1_vs_e10_comparison.json) | Exact converged-float64 Stage B1 versus repaired E10 CaseText + Statutes paired comparison on the same 4,770 cases: accuracy `73.71%` vs `65.28%` (`+8.43 pp`; paired bootstrap 95% CI `[6.86, 10.10]`; exact McNemar `p = 3.32e-24`) |
| [stage_b1_vs_e10_paired_predictions.csv](stage_b1_vs_e10_paired_predictions.csv) | Per-case labels, OOF Stage B1 probabilities/predictions, and recovered E10 predictions used for the paired comparison |
| [proposed_methodology_predictions.csv](proposed_methodology_predictions.csv) | Out-of-fold predictions and probabilities across all 4,770 binary cases |
| [extra_experiments.json](extra_experiments.json) | Section audit, leak-control masking (`B0-M2`, `B1-M1`, `B1-M2`), pre-ruling ablations (`C0`–`C2`), feature-block ablations, 95% bootstrap CIs, McNemar p-values, and chronological hold-out (`>2008`) |
| [extra_experiments_predictions.csv](extra_experiments_predictions.csv) | Out-of-fold predictions for supplementary experiments |
| [verification_audit.json](verification_audit.json) | Recomputed audit counts (tag variants, `1,155` cue cases, CBI sample `1990_417`), Table III class-wise metrics, Table IV fold SDs, and per-chunk breakdown |
| [revision_experiments.json](revision_experiments.json) | Sentence-level masking (`B0-M3`, `B1-M3`), near-duplicate group-aware CV (`cos >= 0.90`), 5-seed stability (`42–46`), and 5×3 nested CV |
| [masked_llama31_m3_predictions.csv](masked_llama31_m3_predictions.csv) | Full Kaggle GPU re-run of prompted `Llama-3.1-8B-Instruct` on `M3` masked inputs (`n = 4,770`) |
| [masked_llama31_m3_predictions_summary.json](masked_llama31_m3_predictions_summary.json) | Masked prompted LLM metrics (`50.94%` raw strict+NA→0; `55.20%` after Stage A calibration) |
| [reviewer_experiments.json](reviewer_experiments.json) | Full `E1–E8`, `E14–E15` verification suite (label-space proof, zero-learning keyword rules, Brier/ECE/AUROC + Platt, 5×5 Nadeau–Bengio + Holm, strict `<` chronological split, Jaccard `>=0.80` duplicates, length control, `E8` human mask validation, and case-type/decade error analysis) |
| [e8_masking_audit_sample_150_annotated.csv](e8_masking_audit_sample_150_annotated.csv) | Completed 150-case dual-annotator `M3` masking audit (`1.33%` residual leak, `100.0%` agreement, $\kappa = 1.00$) |
| [inlegalbert_e9_summary.json](inlegalbert_e9_summary.json) | `E9` 5-fold CV `InLegalBERT` metrics (`unmasked = 77.17%`, `m3 = 57.09%`, `facts = 55.74%`, plus Brier/ECE-15/AUROC) |
| [inlegalbert_e9_predictions.csv](inlegalbert_e9_predictions.csv) | Out-of-fold probabilities for `InLegalBERT` across `unmasked`, `m3`, and `facts` (`n = 4,770`) |
| [e13_generalization_audit.json](e13_generalization_audit.json) | `E13` generalization & external replication: 3-class `n = 4,962` (`71.20% → 55.22%`, `-15.98 pp`), multi-document `n = 4,930` section audit (`83.94%` Ruling, `91.44%` Conclusion), and external `PredEx` `n = 2,801` contrast (`60.37%` expert pre-ruling ceiling) |
| [e10_casetext_only_predictions_summary.json](e10_casetext_only_predictions_summary.json) | `E10 / B13` fixed-code unmasked `CaseText Only` prompted 4-bit `Llama-3.1-8B-Instruct` (`n = 4,770`): **`61.64%` Acc / `59.22%` M-F1** recovered (`55.62%` strict+NA→0, `41.72%` malformed; `+10.75 pp` above M3-masked `50.88%`, McNemar $p = 4.6 \times 10^{-48}$) |
| [e10_facts_only_predictions_summary.json](e10_facts_only_predictions_summary.json) | `E10` fixed-code `Facts Only` prompted 4-bit `Llama-3.1-8B-Instruct` (`n = 4,770`): `53.08%` Acc / `53.01%` M-F1 recovered (`52.60%` strict+NA→0, `18.85%` malformed) |
| [e10_casetext_statutes_predictions_summary.json](e10_casetext_statutes_predictions_summary.json) | `E10` fixed-code `CaseText + Statutes` prompted 4-bit `Llama-3.1-8B-Instruct` (`n = 4,770`): `65.28%` Acc / `65.22%` M-F1 recovered (`59.41%` strict+NA→0, `28.99%` malformed; `+12.20 pp` over `Facts Only`) |
| [e10_casetext_statutes_precedents_predictions_summary.json](e10_casetext_statutes_precedents_predictions_summary.json) | `E10` fixed-code `CaseText + Statutes + Precedents` prompted 4-bit `Llama-3.1-8B-Instruct` (`n = 4,770`): `64.44%` Acc / `64.03%` M-F1 recovered (`60.25%` strict+NA→0, `24.05%` malformed) |
| [eswa_p0_verification.json](eswa_p0_verification.json) | Complete P0 (`P0-1..P0-6`) & `B11–B28` verification suite: like-for-like fixed-code `CaseText Only` vs M3 McNemar (`61.64% → 50.88%`, $p = 4.6 \times 10^{-48}$, `P0-1/B13`), inner-3-fold OOF Platt/Temperature/Isotonic calibration + adaptive ECE-15 (`P0-3/B16`), chronological prior-shift controls (`65.12%` test prevalence, Balanced Acc, AUROC CIs, val-prior adjustment, `B2_std` probability shift, `P0-2/B14–B15`), `float64` L-BFGS + `scikit-learn` exact parity (`max |Δp| <= 1.2e-5`, `B17`), exact `977` vs `1,002` header audit + unparsed sensitivity + Cue OR `2.55` (`B11`), PredEx `3,044→2,801` per-fold + McNemar + leaked `70.80%` replication (`B18–B19`), Wilson CI/PABAK (`B20`), disjoint verdict lexicon (`B21`), pure `B2_std` Table V rows, 10-seed length control (`65.71% ± 0.60%`), and 2,000-resample bootstrap CIs |
| [requirements-audit.txt](requirements-audit.txt) | Exact pinned CPU audit package versions (`Python 3.13.7`, `torch==2.10.0+cpu`, `numpy==2.2.6`, `pandas==2.3.2`, `scikit-learn==1.7.2`) |
| [requirements-kaggle-gpu.txt](requirements-kaggle-gpu.txt) | Exact pinned Kaggle T4 GPU package versions (`torch==2.11.0+cu130`, `transformers==5.27.1`, `bitsandbytes==0.51.0`, `accelerate==1.16.0`, `Llama-3.1-8B-Instruct` commit `0e9e39f2`) |
| [lawlens_app_evaluation.json](lawlens_app_evaluation.json) | Latest Objective 5 run of the `LawLens` PDF Q&A app: retrieval `Hit@1 = 87.5%`, `Hit@3 = 100.0%`, `MRR = 0.9375`; Local mode passed grounding/citation/refusal checks. Groq calls had connection errors and fell back to Local mode in this run, so live Groq was not verified |

> **Runnable code & datasets:** See [../NyayaRAG_Reproduction/](../NyayaRAG_Reproduction/).
