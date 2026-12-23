# LeakAudit-LJP Automated Audit Report: `predex_leaked`

- **Input Regime:** PredEx + decision-bearing final rationale
- **Evaluated Cases:** `n = 1000` (Accepted prevalence: `48.6%`)
- **Detector Scorer:** `tfidf` | **Runtime:** `39989.47s` | **Peak Memory:** `255.4 MB`
- **Decision Leakage Index (DLI):** **`0.0256`** (95% CI `[0.0161, 0.0369]`) — **LOW (Clean Pre-Ruling)**

## 1. Leakage Decomposition

| Metric | Unmasked (Raw) | OSD-Masked | Delta |
|---|---:|---:|---:|
| Documents with OSD Outcome Sentence | `3.07%` | `0.00%` | `-3.07 pp` |
| Zero-Learning Keyword Balanced Acc | `52.18%` | `50.0%` | `-2.18 pp` |
| Converged TF-IDF Probe Accuracy | `58.9%` | `58.0%` | `-0.90 pp` |
| Converged TF-IDF Probe Balanced Acc | `58.54%` | `57.64%` | `-0.90 pp` |
| Converged TF-IDF Probe AUROC | `0.6133` | `0.6116` | `-0.0017` |

## 2. Executable Five-Point Validity Checklist

| Check | Verdict | Evidence |
|---|---|---|
| 1. Pre-decision input purity (DLI < 0.08 and doc-leak < 10%) | **PASS** | DLI = 0.026 (0.016..0.037), doc-leak = 3.07% |
| 2. Post-mask zero-learning keyword floor (|BalAcc_kw_masked - 50%| <= 2 pp) | **PASS** | Keyword BalAcc: raw 52.18% -> masked 50.0% |
| 3. Pre-ruling field contamination check | **WARN** | 37.4% of pre_ruling records contain outcome cues |
| 4. Temporal label-shift check (|late - early Accepted %| <= 10 pp) | **WARN** | Early (41.94%) -> Late (65.57%), drift = +23.64 pp |
| 5. Algebraic label-space feasibility of reported metrics | **N/A** | No external rows provided |
