# LeakAudit-LJP Automated Audit Report: `nyayarag_single`

- **Input Regime:** LLM summary (post-ruling prompt)
- **Evaluated Cases:** `n = 4770` (Accepted prevalence: `49.16%`)
- **Detector Scorer:** `tfidf` | **Runtime:** `288.2s` | **Peak Memory:** `252.8 MB`
- **Decision Leakage Index (DLI):** **`0.5277`** (95% CI `[0.5150, 0.5405]`) — **HIGH (Severe Decision Leakage)**

## 1. Leakage Decomposition

| Metric | Unmasked (Raw) | OSD-Masked | Delta |
|---|---:|---:|---:|
| Documents with OSD Outcome Sentence | `92.43%` | `0.00%` | `-92.43 pp` |
| Zero-Learning Keyword Balanced Acc | `66.81%` | `50.0%` | `-16.81 pp` |
| Converged TF-IDF Probe Accuracy | `73.63%` | `59.27%` | `-14.36 pp` |
| Converged TF-IDF Probe Balanced Acc | `73.5%` | `59.18%` | `-14.32 pp` |
| Converged TF-IDF Probe AUROC | `0.8119` | `0.6222` | `-0.1897` |

## 2. Executable Five-Point Validity Checklist

| Check | Verdict | Evidence |
|---|---|---|
| 1. Pre-decision input purity (DLI < 0.08 and doc-leak < 10%) | **FAIL** | DLI = 0.528 (0.515..0.540), doc-leak = 92.43% |
| 2. Post-mask zero-learning keyword floor (|BalAcc_kw_masked - 50%| <= 2 pp) | **PASS** | Keyword BalAcc: raw 66.81% -> masked 50.0% |
| 3. Pre-ruling field contamination check | **WARN** | 13.04% of pre_ruling records contain outcome cues |
| 4. Temporal label-shift check (|late - early Accepted %| <= 10 pp) | **WARN** | Early (37.04%) -> Late (57.3%), drift = +20.25 pp |
| 5. Algebraic label-space feasibility of reported metrics | **FAIL** | 1/6 reported rows feasible on binary set |

## 3. Algebraic Label-Space Validation of Reported Benchmark Rows

| Reported Configuration | Acc (%) | Macro-Recall (%) | `|Acc - MacroR|` (pp) | Bound (pp) | Status |
|---|---:|---:|---:|---:|---|
| Facts Only [NyayaRAG Table 3] | 51.13 | 51.30 | 0.17 | 0.84 | **PASS (Binary-consistent)** |
| CaseText Only [NyayaRAG Table 3] | 62.27 | 30.88 | 31.39 | 0.84 | **FAIL: |Acc - MacroR| = 31.39 pp > 0.84 pp bound** |
| CaseText + Statutes [NyayaRAG Table 3] | 67.07 | 44.55 | 22.52 | 0.84 | **FAIL: |Acc - MacroR| = 22.52 pp > 0.84 pp bound** |
| CaseText + Precedents [NyayaRAG Table 3] | 61.73 | 41.35 | 20.38 | 0.84 | **FAIL: |Acc - MacroR| = 20.38 pp > 0.84 pp bound** |
| CaseText + Statutes + Precedents [NyayaRAG Table 3] | 64.71 | 42.98 | 21.73 | 0.84 | **FAIL: |Acc - MacroR| = 21.73 pp > 0.84 pp bound** |
| Facts + Statutes + Precedents [NyayaRAG Table 3] | 50.58 | 33.56 | 17.02 | 0.84 | **FAIL: |Acc - MacroR| = 17.02 pp > 0.84 pp bound** |
