# NyayaRAG 100% Execution Runbook (Kaggle T4 x2 + Local Verification)

This runbook executes **100% of Tables 3, 4, and 5** from `ResearchPaper/2508.00709v3.pdf` using `meta-llama/Llama-3.1-8B-Instruct` on Kaggle **GPU T4 x2** (with `HF_TOKEN` stored in Kaggle Secrets).

## Current Completion Status
- **Single Partition (4/7 DONE):** `casetext_only`, `casetext_statutes`, `casetext_statutes_precedents`, `facts_only`
- **Single Partition (3/7 REMAINING — Phase 2):**
  1. `casetext_similar_cases` (ChromaDB + `all-MiniLM-L6-v2` top-3 semantic RAG)
  2. `casetext_precedents`
  3. `facts_statutes_precedents`
- **Multi Partition (0/7 DONE — Phase 3, n = 4,930):** all 7 configs (`casetext_statutes_precedents`, `casetext_statutes`, `casetext_only`, `casetext_similar_cases`, `casetext_precedents`, `facts_only`, `facts_statutes_precedents`)

---

## Kaggle Setup (Cell 1 — Run Once Per Notebook)
Turn **Accelerator = GPU T4 x2**, **Internet = ON**, and attach your **`HF_TOKEN`** Secret (with Meta Llama 3.1 license accepted).

```python
import os
from kaggle_secrets import UserSecretsClient

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

!pip install -q -U bitsandbytes accelerate transformers chromadb sentence-transformers
!rm -rf /kaggle/working/LawLens
!git clone https://github.com/vikingmanas/LawLens.git /kaggle/working/LawLens
%cd /kaggle/working/LawLens/NyayaRAG_Reproduction
```

---

## Phase 2 — Complete Remaining 3 Single-Partition Pipelines (100% Single)
Run **one pipeline per Kaggle notebook session** (~1.5–1.8 hrs on T4 x2 with `--max-new-tokens 200` for complete, un-truncated explanations):

### Phase 2A — `casetext_similar_cases` (Core ChromaDB RAG Pipeline)
```python
!CUDA_VISIBLE_DEVICES=0 python -u kaggle_full14_eval.py --partition single --config casetext_similar_cases --retrieval-backend chromadb --max-new-tokens 200 --start 0 --end 2385 --out /kaggle/working/s_sim_p1.csv & \
 CUDA_VISIBLE_DEVICES=1 python -u kaggle_full14_eval.py --partition single --config casetext_similar_cases --retrieval-backend chromadb --max-new-tokens 200 --start 2385 --out /kaggle/working/s_sim_p2.csv & \
 wait
!python -u kaggle_full14_eval.py --partition single --config casetext_similar_cases --merge /kaggle/working/s_sim_p1.csv /kaggle/working/s_sim_p2.csv --out /kaggle/working/full14_single_casetext_similar_cases_predictions.csv
```

### Phase 2B — `casetext_precedents`
```python
!CUDA_VISIBLE_DEVICES=0 python -u kaggle_full14_eval.py --partition single --config casetext_precedents --max-new-tokens 200 --start 0 --end 2385 --out /kaggle/working/s_prec_p1.csv & \
 CUDA_VISIBLE_DEVICES=1 python -u kaggle_full14_eval.py --partition single --config casetext_precedents --max-new-tokens 200 --start 2385 --out /kaggle/working/s_prec_p2.csv & \
 wait
!python -u kaggle_full14_eval.py --partition single --config casetext_precedents --merge /kaggle/working/s_prec_p1.csv /kaggle/working/s_prec_p2.csv --out /kaggle/working/full14_single_casetext_precedents_predictions.csv
```

### Phase 2C — `facts_statutes_precedents`
```python
!CUDA_VISIBLE_DEVICES=0 python -u kaggle_full14_eval.py --partition single --config facts_statutes_precedents --max-new-tokens 200 --start 0 --end 2385 --out /kaggle/working/s_fsp_p1.csv & \
 CUDA_VISIBLE_DEVICES=1 python -u kaggle_full14_eval.py --partition single --config facts_statutes_precedents --max-new-tokens 200 --start 2385 --out /kaggle/working/s_fsp_p2.csv & \
 wait
!python -u kaggle_full14_eval.py --partition single --config facts_statutes_precedents --merge /kaggle/working/s_fsp_p1.csv /kaggle/working/s_fsp_p2.csv --out /kaggle/working/full14_single_facts_statutes_precedents_predictions.csv
```

---

## Phase 3 — Complete All 7 Multi-Partition Pipelines (14/14 = 100% Table 3)
`kaggle_full14_eval.py` automatically downloads `1.Base Dataset.zip` once and extracts `data/multi_labels.json` before sharding across both T4 GPUs. Replace `CONFIG` with each of the 7 pipelines in priority order:
1. `casetext_statutes_precedents`
2. `casetext_statutes`
3. `casetext_only`
4. `casetext_similar_cases`
5. `casetext_precedents`
6. `facts_only`
7. `facts_statutes_precedents`

```python
CONFIG = "casetext_statutes_precedents"  # change for each of the 7 Multi pipelines
# Pre-extract multi_labels.json once before spawning 2 workers
!python -u kaggle_full14_eval.py --partition multi --config {CONFIG} --dry-run
# Run dual-T4 shards (auto-splits ~4,930 binary cases at index 2465)
!CUDA_VISIBLE_DEVICES=0 python -u kaggle_full14_eval.py --partition multi --config {CONFIG} --max-new-tokens 200 --start 0 --end 2465 --out /kaggle/working/m_{CONFIG}_p1.csv & \
 CUDA_VISIBLE_DEVICES=1 python -u kaggle_full14_eval.py --partition multi --config {CONFIG} --max-new-tokens 200 --start 2465 --out /kaggle/working/m_{CONFIG}_p2.csv & \
 wait
!python -u kaggle_full14_eval.py --partition multi --config {CONFIG} --merge /kaggle/working/m_{CONFIG}_p1.csv /kaggle/working/m_{CONFIG}_p2.csv --out /kaggle/working/full14_multi_{CONFIG}_predictions.csv
```

---

## Phase 4 — Official Table 4 (BERTScore, BLANC, G-Eval) & Table 5 (IAA)
After copying finished CSVs into `NyayaRAG_Reproduction/outputs/`:

### 4A. Official Table 4 (ROUGE-L, BLEU, METEOR, BERTScore, BLANC on Kaggle GPU)
```python
!pip install -q rouge-score nltk sacrebleu bert-score blanc
!python -c "import nltk; nltk.download('wordnet', quiet=True); nltk.download('omw-1.4', quiet=True)"
!python -u evaluate_nyayarag_full.py --bertscore --blanc --max-semantic-n 4770
```

### 4B. Optional G-Eval (GPT-4o-mini, Appendix Table 9 Prompt)
```bash
set OPENAI_API_KEY=sk-...
python NyayaRAG_Reproduction/evaluate_nyayarag_full.py --geval --geval-sample 100
```

### 4C. Table 5 Human Rating & Inter-Annotator Agreement (IAA)
1. Open `NyayaRAG_Reproduction/outputs/table5_human_rating_sheet.csv` in Excel/Google Sheets.
2. Have 2–3 raters independently fill `rater1_score_1to10`, `rater2_score_1to10`, `rater3_score_1to10` (1–10 scale).
3. Run:
```bash
python NyayaRAG_Reproduction/evaluate_nyayarag_full.py --compute-iaa NyayaRAG_Reproduction/outputs/table5_human_rating_sheet.csv
```

---

## Phase 5 — 1-Command Live Verification in Front of Professor
```bash
python NyayaRAG_Reproduction/evaluate_nyayarag_full.py --no-local-semantic
```
