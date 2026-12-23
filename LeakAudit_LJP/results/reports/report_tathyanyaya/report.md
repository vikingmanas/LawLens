# LeakAudit-LJP Automated Audit Report: `tathyanyaya`

- **Input Regime:** Fact-only SCI benchmark
- **Evaluated Cases:** `n = 2389` (Accepted prevalence: `47.72%`)
- **Detector Scorer:** `tfidf` | **Runtime:** `81.14s` | **Peak Memory:** `181.4 MB`
- **Decision Leakage Index (DLI):** **`0.0313`** (95% CI `[0.0253, 0.0369]`) — **LOW (Clean Pre-Ruling)**

## 1. Leakage Decomposition

| Metric | Unmasked (Raw) | OSD-Masked | Delta |
|---|---:|---:|---:|
| Documents with OSD Outcome Sentence | `8.14%` | `0.00%` | `-8.14 pp` |
| Zero-Learning Keyword Balanced Acc | `50.83%` | `50.0%` | `-0.83 pp` |
| Converged TF-IDF Probe Accuracy | `60.03%` | `59.98%` | `-0.05 pp` |
| Converged TF-IDF Probe Balanced Acc | `59.58%` | `59.56%` | `-0.02 pp` |
| Converged TF-IDF Probe AUROC | `0.6321` | `0.6306` | `-0.0015` |

## 2. Executable Five-Point Validity Checklist

| Check | Verdict | Evidence |
|---|---|---|
| 1. Pre-decision input purity (DLI < 0.08 and doc-leak < 10%) | **PASS** | DLI = 0.031 (0.025..0.037), doc-leak = 8.14% |
| 2. Post-mask zero-learning keyword floor (|BalAcc_kw_masked - 50%| <= 2 pp) | **PASS** | Keyword BalAcc: raw 50.83% -> masked 50.0% |
| 3. Pre-ruling field contamination check | **N/A** | No separate pre_ruling column |
| 4. Temporal label-shift check (|late - early Accepted %| <= 10 pp) | **WARN** | Early (38.05%) -> Late (58.08%), drift = +20.03 pp |
| 5. Algebraic label-space feasibility of reported metrics | **N/A** | No external rows provided |
