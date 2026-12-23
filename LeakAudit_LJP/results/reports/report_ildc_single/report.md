# LeakAudit-LJP Automated Audit Report: `ildc_single`

- **Input Regime:** End-masked SCI judgment
- **Evaluated Cases:** `n = 1000` (Accepted prevalence: `46.5%`)
- **Detector Scorer:** `tfidf` | **Runtime:** `53.85s` | **Peak Memory:** `103.9 MB`
- **Decision Leakage Index (DLI):** **`0.0073`** (95% CI `[0.0046, 0.0135]`) — **LOW (Clean Pre-Ruling)**

## 1. Leakage Decomposition

| Metric | Unmasked (Raw) | OSD-Masked | Delta |
|---|---:|---:|---:|
| Documents with OSD Outcome Sentence | `1.66%` | `0.00%` | `-1.66 pp` |
| Zero-Learning Keyword Balanced Acc | `50.31%` | `50.0%` | `-0.31 pp` |
| Converged TF-IDF Probe Accuracy | `56.9%` | `57.5%` | `+0.60 pp` |
| Converged TF-IDF Probe Balanced Acc | `54.67%` | `55.29%` | `+0.62 pp` |
| Converged TF-IDF Probe AUROC | `0.6019` | `0.6017` | `-0.0002` |

## 2. Executable Five-Point Validity Checklist

| Check | Verdict | Evidence |
|---|---|---|
| 1. Pre-decision input purity (DLI < 0.08 and doc-leak < 10%) | **PASS** | DLI = 0.007 (0.005..0.013), doc-leak = 1.66% |
| 2. Post-mask zero-learning keyword floor (|BalAcc_kw_masked - 50%| <= 2 pp) | **PASS** | Keyword BalAcc: raw 50.31% -> masked 50.0% |
| 3. Pre-ruling field contamination check | **N/A** | No separate pre_ruling column |
| 4. Temporal label-shift check (|late - early Accepted %| <= 10 pp) | **WARN** | Early (39.03%) -> Late (53.36%), drift = +14.33 pp |
| 5. Algebraic label-space feasibility of reported metrics | **N/A** | No external rows provided |
