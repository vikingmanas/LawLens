# NyayaRAG Reproduction & Extension (`LawLens` Research Track)

Self-contained reproduction and methodological extension of **NyayaRAG** (*Nigam et al., IJCNLP-AACL 2025*, [`arXiv:2508.00709`](https://arxiv.org/abs/2508.00709)) on `4,962` single-document Supreme Court of India cases (`n = 4,770` binary cases).

## Directory Layout

| Path | Purpose |
|---|---|
| [run_methodology.py](run_methodology.py) | Evaluates baseline `CSVS/` outputs and runs 5-fold Stratified CV (`seed=42`) for Stages A, B1, B2, and C |
| [compare_b1_e10.py](compare_b1_e10.py) | Regenerates converged float64 Stage B1 out-of-fold predictions and pairs them with repaired E10 CaseText + Statutes predictions on the same 4,770 cases; reports paired bootstrap CIs and exact McNemar test |
| [extra_experiments.py](extra_experiments.py) | Section audit, leak-control masking (`B0-M2`, `B1-M1`, `B1-M2`), pre-ruling ablations (`C0`–`C2`), feature-block ablations, 95% bootstrap CIs, exact McNemar tests, and chronological hold-out (`<=2008` / `>2008`) |
| [verify_and_revise.py](verify_and_revise.py) | Recomputes every audit statistic, Table III, Table IV, and per-chunk row (`verification_audit.json`) + runs sentence masking (`M3`), near-duplicate group-aware CV, 5-seed CV, and 5×3 nested CV (`revision_experiments.json`) |
| [kaggle_masked_llm_eval.py](kaggle_masked_llm_eval.py) | GPU script for Kaggle/Colab to re-run `Llama-3.1-8B-Instruct` on masked pre-ruling summaries (`M2`/`M3`) |
| [kaggle_e10_eval.py](kaggle_e10_eval.py) | GPU script for Kaggle (`T4 x2`) to run `E10` fixed-code `Llama-3.1-8B-Instruct` across `facts_only`, `casetext_statutes`, and `casetext_statutes_precedents` (`n = 4,770`) |
| [kaggle_inlegalbert_eval.py](kaggle_inlegalbert_eval.py) | GPU script for Kaggle/Colab to fine-tune `law-ai/InLegalBERT` (5-fold CV) on `unmasked`, `m3`, and `facts` (`E9`) |
| [reviewer_experiments.py](reviewer_experiments.py) | Runs `E1–E7`, `E14–E15` reviewer verification suite (label-space check, keyword rules, Brier/ECE/AUROC, 5×5 Nadeau–Bengio + Holm, strict `<` split, Jaccard duplicates, length control, error analysis) and exports `e8_masking_audit_sample_150.csv` |
| [eswa_p0_fixes.py](eswa_p0_fixes.py) | Double-precision (`float64`) L-BFGS probes, `scikit-learn` cross-check, inner 3-fold OOF Platt/temp/isotonic calibration, strict `>=2013` chronological prior-shift evaluation, disjoint keyword rule, and 10-seed matched-length control (`outputs/eswa_p0_verification.json`) |
| [fix_d1_d2_controls.py](fix_d1_d2_controls.py) | Bug-free `Ruling+Conclusion`-only probe (97.0 w), exact 165.1-w M3 complement, and aligned Lower-Court-Preserving `M3-LC` linear control (`outputs/d1_d2_clean_controls.json`) |
| [kaggle_reviewer_controls.py](kaggle_reviewer_controls.py) | Step 4 Kaggle Dual-T4 GPU bundle: live `app/nyayarag_llm.py` GPU load smoke test, archived GPU package/HF SHA manifest (`outputs/kaggle_gpu_versions.json`), and stratified 300-case `fp16` vs. 4-bit sampled/greedy control on `CaseText+Statutes` (`outputs/llama_quant_decoding_control_summary.json`) |
| [kaggle_step5_multiseed_and_longctx.py](kaggle_step5_multiseed_and_longctx.py) | Step 5 Kaggle Dual-T4 GPU bundle: 3-seed (42–44) 512-tok 5-fold CV `InLegalBERT` (`outputs/inlegalbert_multiseed_summary.json`) and 1,536-tok chunked `InLegalBERT` CV on `unmasked` & `facts` (`outputs/inlegalbert_longctx_summary.json`) |
| [kaggle_step6_conference_controls.py](kaggle_step6_conference_controls.py) | Step 6 Kaggle Dual-T4 GPU bundle: 3-seed 512-tok & 1,536-tok chronological `InLegalBERT` (`outputs/inlegalbert_chrono_*_summary.json`) + 5-fold CV 1,536-tok `InLegalBERT` on `M3` (`outputs/inlegalbert_longctx_m3_summary.json`) |
| [kaggle_step7_top_venue_controls.py](kaggle_step7_top_venue_controls.py) | Step 7 Top-Venue (ICAIL 2027 / ACL ARR) GPU bundle: 4-cutoff rolling-origin chronological linear audit, 3-seed chronological 1,536-tok `InLegalBERT`, 5-fold CV neural `InLegalBERT` on `M3-LC`, chronological 4-bit QLoRA `Llama-3.1-8B-Instruct` sequence classifier (`facts` & `unmasked`), and 300-case `fp16` greedy `Llama-3.1-8B` control on `M3` & `facts` |
| [print_paper_metrics.py](print_paper_metrics.py) | Recomputes live headline metrics from saved 4,770 per-case prediction CSVs, Step 6 JSONs, and `app/` evaluation logs |
| [e13_generalization_audit.py](e13_generalization_audit.py) | Runs `E13` generalization & external replication: 3-class `n = 4,962` (`E13-A`), multi-document `n = 4,930` section audit (`E13-B`), and external `L-NLProc/PredEx` `n = 2,801` contrast (`E13-C`) |
| [split_data.py](split_data.py) | Splits `SCI_56k_single_5k_summarised.json` into 4 chunks |
| [code/](code/) | Upstream NyayaRAG inference and summarization scripts |
| [CSVS/](CSVS/) | Baseline `CaseText Only` chunked inference predictions (`results_chunk_1..4.csv`) |
| [data/](data/) | Ground-truth labels ([single_labels.json](data/single_labels.json)) and Hugging Face SHA-256 manifest ([data/README.md](data/README.md)) |
| [outputs/](outputs/) | Verified JSON summaries and out-of-fold prediction CSVs |
| [images/](images/) | Framework diagrams and assets |
| [requirements.txt](requirements.txt) | Python dependencies |

## Canonical Table-to-Artifact Manifest

| Paper Table / Section | Canonical Output Artifact(s) |
|---|---|
| Table I (Dataset & Splits) | `data/single_labels.json`, `outputs/verification_audit.json`, `outputs/eswa_p0_verification.json` |
| Table II (5-Fold CV Probes & Masking) | `outputs/e10_*_predictions.csv`, `outputs/masked_llama31_m3_predictions.csv`, `outputs/eswa_p0_verification.json`, `outputs/d1_d2_clean_controls.json`, `outputs/inlegalbert_multiseed_summary.json`, `outputs/inlegalbert_longctx_summary.json`, `outputs/inlegalbert_longctx_m3_summary.json` |
| Table III (Resampling & Chronological Shift) | `outputs/eswa_p0_verification.json`, `outputs/facts_temporal_fair_comparison.json`, `outputs/inlegalbert_chrono_512_summary.json`, `outputs/inlegalbert_chrono_longctx_summary.json` |
| Sec. V.A Quantization Control ($n=300$) | `outputs/llama_quant_decoding_control_300.csv`, `outputs/llama_quant_decoding_control_summary.json` |
| Table IV (Companion `app/` Audit) | `app/multidoc_sci_evaluation.json`, `app/indomain_unanswerable_evaluation.json`, `app/dense_retriever_evaluation.json`, `outputs/app_nyayarag_llm_gpu_smoke.json` |
| Sec. VI GPU Environment & HF SHAs | `outputs/kaggle_gpu_versions.json`, `outputs/kaggle_gpu_versions.txt` |

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the auxiliary `.zip` datasets (`3.CaseText_Statutes.zip`, `7.Facts Only.zip`, `8.Facts_Statutes_Precedents.zip`) from [`L-NLProc/NyayaRAG`](https://huggingface.co/datasets/L-NLProc/NyayaRAG) (linked in [data/README.md](data/README.md)) into `NyayaRAG_Reproduction/data/`.
3. Execute from inside `NyayaRAG_Reproduction/`:
   ```bash
   python run_methodology.py
   python extra_experiments.py --boot 2000
   python verify_and_revise.py
   ```
