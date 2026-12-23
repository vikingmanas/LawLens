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
| [e13_generalization_audit.py](e13_generalization_audit.py) | Runs `E13` generalization & external replication: 3-class `n = 4,962` (`E13-A`), multi-document `n = 4,930` section audit (`E13-B`), and external `L-NLProc/PredEx` `n = 2,801` contrast (`E13-C`) |
| [split_data.py](split_data.py) | Splits `SCI_56k_single_5k_summarised.json` into 4 chunks |
| [code/](code/) | Upstream NyayaRAG inference and summarization scripts |
| [CSVS/](CSVS/) | Baseline `CaseText Only` chunked inference predictions (`results_chunk_1..4.csv`) |
| [data/](data/) | Ground-truth labels ([single_labels.json](data/single_labels.json)) and Hugging Face links ([data/README.md](data/README.md)) |
| [outputs/](outputs/) | Verified JSON summaries and out-of-fold prediction CSVs |
| [images/](images/) | Framework diagrams and assets |
| [requirements.txt](requirements.txt) | Python dependencies |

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
