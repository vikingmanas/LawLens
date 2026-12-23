# LeakAudit-LJP Automated Audit Report: `predex`

- **Input Regime:** Expert-segmented pre-ruling text
- **Evaluated Cases:** `n = 1000` (Accepted prevalence: `48.6%`)
- **Detector Scorer:** `tfidf` | **Runtime:** `124.86s` | **Peak Memory:** `215.0 MB`
- **Decision Leakage Index (DLI):** **`0.0257`** (95% CI `[0.0163, 0.0367]`) — **LOW (Clean Pre-Ruling)**

## 1. Leakage Decomposition

| Metric | Unmasked (Raw) | OSD-Masked | Delta |
|---|---:|---:|---:|
| Documents with OSD Outcome Sentence | `2.89%` | `0.00%` | `-2.89 pp` |
| Zero-Learning Keyword Balanced Acc | `52.17%` | `50.0%` | `-2.17 pp` |
| Converged TF-IDF Probe Accuracy | `58.2%` | `58.0%` | `-0.20 pp` |
| Converged TF-IDF Probe Balanced Acc | `57.84%` | `57.63%` | `-0.21 pp` |
| Converged TF-IDF Probe AUROC | `0.6101` | `0.6074` | `-0.0027` |

## 2. Executable Five-Point Validity Checklist

| Check | Verdict | Evidence |
|---|---|---|
| 1. Pre-decision input purity (DLI < 0.08 and doc-leak < 10%) | **PASS** | DLI = 0.026 (0.016..0.037), doc-leak = 2.89% |
| 2. Post-mask zero-learning keyword floor (|BalAcc_kw_masked - 50%| <= 2 pp) | **PASS** | Keyword BalAcc: raw 52.17% -> masked 50.0% |
| 3. Pre-ruling field contamination check | **N/A** | No separate pre_ruling column |
| 4. Temporal label-shift check (|late - early Accepted %| <= 10 pp) | **WARN** | Early (41.94%) -> Late (65.57%), drift = +23.64 pp |
| 5. Algebraic label-space feasibility of reported metrics | **N/A** | No external rows provided |
