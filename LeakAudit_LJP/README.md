# LeakAudit-LJP: Intelligent System for Detecting, Quantifying, and Mitigating Decision-Text Leakage in Legal Judgment Prediction

**Target Venue:** *Expert Systems with Applications* (ESWA, Elsevier — Separate Intelligent-System Track)  
**Companion Motivating Case-Study Paper:** *Decision-Text Leakage Inflates Judgment Prediction on Indian Supreme Court Cases: A Reproducibility Audit of NyayaRAG* (ICAIL 2027 submission, cited explicitly in Section 1 & Section 2 so the two manuscripts maintain strict non-overlapping contributions).

---

## 1. System Architecture & Novel Contributions

Unlike a standalone single-dataset audit, **LeakAudit-LJP** is an end-to-end intelligent system comprising four novel technical modules:

1. **Hybrid Legal Outcome-Sentence Detector (`OSD`, `kb/disposition_kb.yaml` + `leakaudit/core.py`):**
   - Combines a frozen Indian appellate disposition knowledge base (with **context-exclusion guards** distinguishing lower-court history, counsel contentions, and statutory definitions from the present Court's own final disposition) with learned sentence classifiers (`tfidf_hybrid` on CPU and `InLegalBERT` `bert_hybrid` on GPU).
2. **Decision Leakage Index (`DLI` $\in [0, 1]$, `scripts/n05_census.py`):**
   - Bounded composite benchmark diagnostic combining document-level outcome prevalence ($C_{\text{doc}}$), zero-learning keyword exploitability ($G_{\text{kw}}$), and converged `float64` probe discrimination inflation ($G_{\text{probe}}$) with bootstrap 95% confidence intervals across **six Indian LJP benchmark splits (`21,390` cases)**: `nyayarag_single`, `nyayarag_multi`, `predex_leaked`, `ildc_single`, `predex`, and `tathyanyaya`.
3. **Leakage-Invariant Consistency Training & Integrated-Gradients SAR (`scripts/n07_leak_invariant.py`, `scripts/n06_attribution.py`):**
   - Symmetric-KL consistency regularization forcing predictive invariance across raw ($x_{\text{raw}}$), OSD-masked ($x_{\text{mask}}$), and counterfactual disposition-swapped ($x_{\text{cf}}$) views, verified via token-level **Saliency Attribution Ratio (`SAR`)**.
4. **Temporal Label-Shift Adaptation, Selective Abstention, Summary Repair & RAG Retrieval Validator (`scripts/n08..n10`, `leakaudit_cli.py`):**
   - Unsupervised target-prior adaptation via **Saerens–Latinne–Decaestecker EM** and **Lipton BBSE**, risk–coverage selective abstention, surgical benchmark summary repair (`ROUGE-L` + post-repair `DLI` verification), RAG future/self-hit retrieval auditing, algebraic label-space feasibility validation, and one-command Markdown/JSON audit report generation.

---

## 2. Quickstart (CPU)

```bash
cd LeakAudit_LJP
python tests/run_smoke.py
python scripts/n00_prepare_datasets.py
python scripts/run_cpu_pipeline.py
python leakaudit_cli.py audit --dataset nyayarag_single --scorer tfidf --report-rows results/nyayarag_published_rows.csv --out results/reports/report_nyayarag_single
```

---

## 3. Optional Kaggle T4 x2 GPU Neural Upgrade Commands

To add `Qwen2.5-7B-Instruct-AWQ` 20k sentence labels and `law-ai/InLegalBERT` neural OSD + consistency-training rows on Kaggle `GPU T4 x2`:

```bash
# 1. Train InLegalBERT hybrid Outcome-Sentence Detector (~45 mins on T4)
python scripts/n02_llm_label.py --pool work/pool.csv --out work/llm_labels.csv --model Qwen/Qwen2.5-7B-Instruct-AWQ --max-n 20000
python scripts/n03_train_osd.py --pool work/pool.csv --llm work/llm_labels.csv --out results --bert --model law-ai/InLegalBERT

# 2. Run InLegalBERT Leakage-Invariant Consistency Training (3 seeds, ~1 hr/variant on T4)
python scripts/n04_mask_eval.py --dataset nyayarag_single --scorers rules tfidf bert --out work/mask_nyayarag_single
for s in 0 1 2; do
  for v in leaked masked augment cf consistency; do
    python scripts/n07_leak_invariant.py --data work/mask_nyayarag_single/masked_texts.csv --mask-col text__OSD_bert --arch bert --variant $v --seed $s --out results/inv_bert
  done
done
```

---

## 4. ESWA Submission Files (`paper/`)

- [paper/LeakAudit_ESWA_Paper.tex](paper/LeakAudit_ESWA_Paper.tex) — Double-anonymized single-column Elsevier `elsarticle` manuscript (56 references, zero identifying metadata).
- [paper/Title_Page.tex](paper/Title_Page.tex) — Separate Title Page with author names, affiliations, CRediT, Competing Interests, Funding, Data Availability, and Generative-AI declaration.
- [paper/Highlights.md](paper/Highlights.md) — 5 ESWA Highlights bullets (each $\le 85$ characters including spaces).
