# NyayaRAG 100% EXACT Paper Execution Runbook (Zero Shortcuts — Appendix A.2 + Section 4.3.4)

This runbook executes **100% of NyayaRAG (`ResearchPaper/2508.00709v3.pdf`) strictly as stated in the paper**, with **NO quantization, NO truncated token budget, NO reduced RAG pool**:

| Paper Specification | Exact Paper Value (`2508.00709v3.pdf`) | Command Flag (`--paper-exact`) |
|---|---|---|
| **Model** | `meta-llama/Llama-3.1-8B-Instruct` | Default |
| **Precision** | True **FP16** (`device_map="auto"`, zero 4-bit quantization) | `--paper-exact` (`precision=fp16`, spans both T4 GPUs = 32 GB VRAM) |
| **Decoding** | `do_sample=True`, `temperature=0.2`, `top_p=0.9` (Appendix A.2) | `--paper-exact` (`seed=42`) |
| **Max Output Tokens** | `max_new_tokens=750` (Table 8 & `code/*.py`) | `--paper-exact` (`eos_token_id` stops cleanly at end) |
| **RAG Corpus (`casetext_similar_cases`)** | All **56,387 SCI judgments** in ChromaDB (`all-MiniLM-L6-v2`, top-3) (Sec. 4.3.4) | `--paper-exact` (`rag_pool=56k`, auto-downloads `5.CaseText_Previous_Similar_Cases.zip`) |
| **Partitions & Pipelines** | **All 14 pipelines**: 7 Single (`n=4,770`) + 7 Multi (`n=4,930`) | `--partition single` & `--partition multi` |
| **Table 4 Metrics** | Official `ROUGE-L`, `BLEU`, `METEOR`, `BERTScore`, `BLANC`, `G-Eval (gpt-4o-mini)` | `evaluate_nyayarag_full.py --bertscore --blanc --geval` |
| **Table 5 Human IAA** | Fleiss' κ, Cohen's κ, ICC, Krippendorff's α, Pearson r | `table5_rater_ui.html` + `--compute-iaa` |

---

## Kaggle Setup (Cell 1 — Run Once Per Notebook)
Turn **Accelerator = GPU T4 x2** (32 GB combined VRAM for true FP16 `device_map="auto"`), **Internet = ON**, and attach your **`HF_TOKEN`** Secret.

```python
import os
from kaggle_secrets import UserSecretsClient

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

!pip install -q -U accelerate transformers chromadb sentence-transformers
!rm -rf /kaggle/working/LawLens
!git clone https://github.com/vikingmanas/LawLens.git /kaggle/working/LawLens
%cd /kaggle/working/LawLens/NyayaRAG_Reproduction
```

---

## Exact Paper Execution (`--paper-exact` FP16 + `T=0.2, p=0.9` + `max_new_tokens=750` + 56k ChromaDB)

> **Why sharding into 2 halves (`0:2385` and `2385:4770`) matters in FP16:**
> In true FP16 (`device_map="auto"`), **one** worker spans both T4 GPUs (32 GB VRAM) so there is zero 4-bit quantization. Run Part 1 (`0:2385`) in Session A and Part 2 (`2385:4770`) in Session B (or in parallel on 2 Kaggle accounts), then merge! Because the script writes after every batch and auto-resumes on restart, **zero progress is ever lost**.

### Cell 2 — Run Any Single OR Multi Pipeline in `--paper-exact` Mode
Set `PARTITION` (`"single"` or `"multi"`), `CONFIG`, and `SHARD` (`"part1"` or `"part2"`):

```python
PARTITION = "single"            # "single" or "multi"
CONFIG = "casetext_statutes"    # casetext_only | casetext_statutes | casetext_precedents | casetext_similar_cases | casetext_statutes_precedents | facts_only | facts_statutes_precedents
SHARD = "part1"                 # "part1" (first half) or "part2" (second half)

HALF = 2385 if PARTITION == "single" else 2465
START, END_ARG = (0, f"--end {HALF}") if SHARD == "part1" else (HALF, "")
OUT_CSV = f"/kaggle/working/paperexact_{PARTITION}_{CONFIG}_{SHARD}.csv"

!python -u kaggle_full14_eval.py \
    --partition {PARTITION} \
    --config {CONFIG} \
    --paper-exact \
    --batch-size 4 \
    --start {START} {END_ARG} \
    --out {OUT_CSV}
```

### Cell 3 — Merge Part 1 + Part 2 Into Final Verified CSV & Summary JSON
(After both halves finish, attach both CSVs or keep them in `/kaggle/working/`):
```python
!python -u kaggle_full14_eval.py \
    --partition {PARTITION} \
    --config {CONFIG} \
    --merge /kaggle/working/paperexact_{PARTITION}_{CONFIG}_part1.csv /kaggle/working/paperexact_{PARTITION}_{CONFIG}_part2.csv \
    --out /kaggle/working/full14_{PARTITION}_{CONFIG}_predictions.csv
```

### Recommended Order of All 14 `--paper-exact` Pipelines
**Single Partition (7/7):**
1. `casetext_statutes` (Paper's #1 Single score: 67.07%)
2. `casetext_similar_cases` (Core 56,387-case ChromaDB RAG pipeline!)
3. `casetext_precedents`
4. `casetext_statutes_precedents`
5. `casetext_only`
6. `facts_only`
7. `facts_statutes_precedents`

**Multi Partition (7/7, auto-extracts `multi_labels.json` from `1.Base Dataset.zip` using exact Section 4.2 rule):**
8. `casetext_statutes_precedents` (Paper's #1 Multi score: 65.86%)
9. `casetext_statutes`
10. `casetext_similar_cases` (56,387-case ChromaDB RAG)
11. `casetext_precedents`
12. `casetext_only`
13. `facts_only`
14. `facts_statutes_precedents`

---

## Step 2 — Run Official Table 4 Metrics (ROUGE-L, BLEU, METEOR, BERTScore, BLANC, G-Eval)
Once your finished `full14_*.csv` files are in `NyayaRAG_Reproduction/outputs/`:

```python
!pip install -q rouge-score nltk sacrebleu bert-score blanc openai
!python -c "import nltk; nltk.download('wordnet', quiet=True); nltk.download('omw-1.4', quiet=True)"
!python -u evaluate_nyayarag_full.py --bertscore --blanc --max-semantic-n 4770
```

For **G-Eval (`gpt-4o-mini`, exact Appendix Table 9 prompt)** (attach `OPENAI_API_KEY` in Kaggle Secrets or local env):
```python
os.environ["OPENAI_API_KEY"] = UserSecretsClient().get_secret("OPENAI_API_KEY")
!python -u evaluate_nyayarag_full.py --geval --geval-sample 500
```

---

## Step 3 — Run Our Proposed LawLens Methodology Over ALL 14 Pipelines (Single + Multi)
Right after `data/multi_labels.json` is extracted on Kaggle (or locally for Single):
```python
!python -u lawlens_over_base14.py --partition both --allow-download
```
This trains and evaluates our **Multi-View Calibrated Hybrid LawLens Methodology** on the **exact same 14 Single + Multi datasets** with strict 5-fold out-of-fold validation + Platt calibration + exact paired McNemar $p$-values against the executed base paper!
