# Verification README — Paper Numbers to Scripts & Artifacts

Every quantitative figure in `LawLens_ICAIL2027_ACM.tex` traces directly to an executed script and saved output artifact:

| Paper Section / Table | Metric / Claim | Script | Output Artifact |
|---|---|---|---|
| §3.1 Upstream commit & license | `L-NLProc/NyayaRAG` commit `dae849c5`, Apache-2.0 | `fetch_icail_assets.py` | `data/.cache/upstream_repo_meta.json` |
| §3.1 Era & Header audit | Era Accepted rates, with/without Ruling header, placeholders | `icail_v4_fixes.py` | `outputs/icail_v4_fixes.json` (`era`) |
| §3.2 Section & `facts` audit | 85.7% Ruling, 92.9% Conclusion, 21.70% `facts` cues | `extra_experiments.py`, `eswa_p0_fixes.py` | `outputs/extra_experiments.json`, `outputs/eswa_p0_verification.json` |
| §3.3(2) Retrieval self-hit | 95.72% self-in-top-3, 66.04% later-year query share | `icail_v4_fixes.py` | `outputs/icail_v4_fixes.json` (`retrieval`) |
| §3.3(3–4) Tag typos & collapse | 977 / 1,002 typos, 41.72% repaired strict fail, 99.92% digit | `eswa_p0_fixes.py`, `icail_v4_fixes.py` | `outputs/eswa_p0_verification.json`, `outputs/icail_v4_fixes.json` (`fallback`) |
| §4.1 InLegalBERT truncation | 15.20% summary, 1.57% M3, 35.37% `facts`, 48.13% `sections` > 512 | `icail_v4_fixes.py` | `outputs/icail_v4_fixes.json` (`truncation_inlegalbert`) |
| §4.3 Legal annotation sheets | 300 M3, 100 `facts`-cue, 200 disposition (excl. 62 sensitive) | `icail_v4_fixes.py` | `Professor_Submission/annotation_sheets/` |
| §5.1 Label-space identity | 5/6 rows infeasible at $p=0.4916$, prevalence bounds | `icail_v4_fixes.py` | `outputs/icail_v4_fixes.json` (`label_bound`) |
| §5.2 Table 3 Headline | Keyword, Prompted 8B (repaired/M3), B0–B2_std, InLegalBERT, C0/C | `eswa_p0_fixes.py`, `kaggle_e10_eval.py`, `kaggle_inlegalbert_eval.py` | `outputs/eswa_p0_verification.json`, `outputs/e10_*_summary.json`, `outputs/inlegalbert_e9_summary.json` |
| §5.2 Leakage strata & probe | 74.53% decision-only probe; cue-present vs cue-absent B0/BERT | `icail_v4_fixes.py` | `outputs/icail_v4_fixes.json` (`leakage_strata`) |
| §5.2 Disposition sensitivity | Remand/partial exclusion (15.82 -> 15.33 pp gap) | `icail_v4_fixes.py` | `outputs/icail_v4_fixes.json` (`disposition_sensitivity`) |
| §5.3 Solver & OOF Calibration | `float64` L-BFGS convergence, Platt/Temp/Iso ECE-15 | `eswa_p0_fixes.py` | `outputs/eswa_p0_verification.json` |
| §5.4 Robustness & Chrono | $5\times 5$ CV, Nadeau–Bengio, $\ge 2013$ BalAcc/AUROC/prior-adj | `eswa_p0_fixes.py` | `outputs/eswa_p0_verification.json` |
| §5.6 Generalization & PredEx | 3-class ($n=4,962$), Multi ($n=4,930$), PredEx ($n=2,801$) | `e13_generalization_audit.py`, `eswa_p0_fixes.py` | `outputs/e13_generalization_audit.json`, `outputs/eswa_p0_verification.json` |
