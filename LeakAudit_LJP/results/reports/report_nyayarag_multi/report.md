# LeakAudit-LJP Automated Audit Report: `nyayarag_multi`

- **Input Regime:** LLM summary (multi-petition)
- **Evaluated Cases:** `n = 3629` (Accepted prevalence: `47.86%`)
- **Detector Scorer:** `tfidf` | **Runtime:** `293.66s` | **Peak Memory:** `192.7 MB`
- **Decision Leakage Index (DLI):** **`0.5337`** (95% CI `[0.5184, 0.5507]`) — **HIGH (Severe Decision Leakage)**

## 1. Leakage Decomposition

| Metric | Unmasked (Raw) | OSD-Masked | Delta |
|---|---:|---:|---:|
| Documents with OSD Outcome Sentence | `92.45%` | `0.00%` | `-92.45 pp` |
| Zero-Learning Keyword Balanced Acc | `66.7%` | `50.0%` | `-16.70 pp` |
| Converged TF-IDF Probe Accuracy | `74.4%` | `59.85%` | `-14.55 pp` |
| Converged TF-IDF Probe Balanced Acc | `73.89%` | `59.37%` | `-14.52 pp` |
| Converged TF-IDF Probe AUROC | `0.8205` | `0.6213` | `-0.1992` |

## 2. Executable Five-Point Validity Checklist

| Check | Verdict | Evidence |
|---|---|---|
| 1. Pre-decision input purity (DLI < 0.08 and doc-leak < 10%) | **FAIL** | DLI = 0.534 (0.518..0.551), doc-leak = 92.45% |
| 2. Post-mask zero-learning keyword floor (|BalAcc_kw_masked - 50%| <= 2 pp) | **PASS** | Keyword BalAcc: raw 66.7% -> masked 50.0% |
| 3. Pre-ruling field contamination check | **WARN** | 12.54% of pre_ruling records contain outcome cues |
| 4. Temporal label-shift check (|late - early Accepted %| <= 10 pp) | **WARN** | Early (34.79%) -> Late (57.02%), drift = +22.23 pp |
| 5. Algebraic label-space feasibility of reported metrics | **N/A** | No external rows provided |
