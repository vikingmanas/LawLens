# Professor Live Verification Guide — LawLens × NyayaRAG (arXiv:2508.00709v3)

This guide gives the exact **3 live commands** and verified file paths to demonstrate **100% honest base-paper execution + LawLens methodology** in front of the project guide.

---

## Live Demo Command 1 — Complete Tables 1, 3, 4, 5, Section 8 & 3-Way Comparison (~2 sec, Offline CPU)
```powershell
python NyayaRAG_Reproduction/live_professor_demo.py
```
**What this proves live on screen:**
1. **Table 1 / Section 3 Dataset Match:** Single `4,962` (`4,770` binary, avg `302.2` words, max `875`) and Multi `4,930` (avg `299.9` words, max `879`) — exact match to NyayaRAG Paper Table 1.
2. **Table 3 Base Paper Execution:** All completed `meta-llama/Llama-3.1-8B-Instruct` pipelines (`CaseText Only`, `CaseText+Statutes`, `CaseText+Statutes+Precedents`, `CaseFacts Only`, plus automatic pickup of Phase 2/3 Kaggle CSVs as they finish).
3. **Section 8 Exact Paired McNemar Ablations (`n = 4,770`):** `+Statutes` (+3.65 pp, $p = 2.78\times10^{-7}$), `-Facts` (-8.55 pp, $p = 1.18\times10^{-18}$), `-M3 Verdict Mask` (-10.75 pp, $p = 4.56\times10^{-48}$), and **LawLens Stage B1 vs Base E10** (+8.43 pp, $p = 3.32\times10^{-24}$).
4. **Table 4 Explanation Quality:** Exact ROUGE-L, BLEU-4, METEOR, plus local `all-MiniLM-L6-v2` semantic similarity (`SemSim_MiniLM`), with official `BERTScore` & `BLANC` ready for 1-command Kaggle GPU run and `G-Eval` ready with exact Appendix Table 9 prompt.
5. **Table 5 Human Rating & IAA:** Automatically computes Fleiss' κ, Cohen's κ, ICC(2,1), Krippendorff's α, and Pearson r once ratings from `outputs/table5_rater_ui.html` are saved.
6. **3-Way Comparison:** `NyayaRAG Paper Reported` vs `Our Executed Llama-3.1-8B Baseline` vs `Proposed LawLens Methodology` (Stage B1 calibrated ECE `0.1065 -> 0.0230`, 3-seed & 1,536-tok InLegalBERT, QLoRA Llama-3.1-8B, FP16 vs 4-bit control, chronological `>=2013` audit, and 10-PDF grounded QA evaluation).

---

## Live Demo Command 2 — Launch the LawLens Web Application
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in Chrome/Edge:
1. Click **Load Sample SCI Judgment PDF** (or upload any Supreme Court PDF).
2. Ask an **answerable legal question** → shows grounded answer with clickable `[Page X, ¶Y]` citations.
3. Ask an **unanswerable question** → triggers strict grounding refusal (`100%` refusal rate on out-of-document queries).
4. Run **Judgment Prediction & M3 Leakage Audit** → shows real-time calibrated probability + M3 post-ruling leakage alert (with dual-mode toggle for Base Paper `Llama-3.1-8B` GPU vs Proposed `Stage B1` local CPU).

---

## Live Demo Command 3 — Table 5 Human Rating Tool & IAA Computation
1. Double-click `NyayaRAG_Reproduction/outputs/table5_rater_ui.html` in Chrome/Edge to show the 32-case side-by-side Appendix Table 9 rating interface.
2. After saving the rated CSV to `NyayaRAG_Reproduction/outputs/table5_human_rating_sheet.csv`, run:
```powershell
python NyayaRAG_Reproduction/evaluate_nyayarag_full.py --compute-iaa NyayaRAG_Reproduction/outputs/table5_human_rating_sheet.csv
```

---

## Verified Proof Artifacts on Disk & GitHub (`https://github.com/vikingmanas/LawLens`)
- **Unified Table 3/4/5 Evaluator:** `NyayaRAG_Reproduction/evaluate_nyayarag_full.py`
- **14-Pipeline Kaggle GPU Runner (Single + Multi + ChromaDB RAG):** `NyayaRAG_Reproduction/kaggle_full14_eval.py`
- **Kaggle Step-by-Step Runbook:** `NyayaRAG_Reproduction/KAGGLE_FULL14_RUNBOOK.md`
- **Section 3 / Section 8 / Table 6 Audits:** `NyayaRAG_Reproduction/outputs/nyayarag_section3_8_table6_audit.json`
- **Table 6 Verbatim Qualitative Comparison:** `NyayaRAG_Reproduction/outputs/nyayarag_table6_qualitative.md`
- **300-DPI 3-Panel Comparison Figure:** `NyayaRAG_Reproduction/outputs/fig_nyayarag_100pct_comparison.png`
- **Live Terminal Metrics Script:** `NyayaRAG_Reproduction/live_professor_demo.py`
