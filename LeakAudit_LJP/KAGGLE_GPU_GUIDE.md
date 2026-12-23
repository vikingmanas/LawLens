# Kaggle T4 x2 GPU Execution Guide for LeakAudit-LJP

All CPU modules, the 6-benchmark DLI census (`21,390` cases), 5-variant × 3-seed consistency-regularized neural MLP experiments, Integrated-Gradients SAR attribution, Saerens-EM/BBSE prior-shift & selective prediction, RAG retrieval audit, summary repair, and end-to-end CLI reports are **already executed and saved** in `LeakAudit_LJP/results/`.

If you also want to add the optional **GPU neural transformer tier** (`Qwen2.5-7B-Instruct-AWQ` 20,000-sentence LLM teacher + `law-ai/InLegalBERT` OSD & consistency training) on Kaggle `GPU T4 x2`, paste these 3 cells into a Kaggle notebook (`Accelerator: GPU T4 x2`, `Internet: ON`, `HF_TOKEN` enabled):

### Cell 1 — Clone Repo & Install Packages
```python
!rm -rf /kaggle/working/LawLens
!git clone https://github.com/vikingmanas/LawLens.git /kaggle/working/LawLens
!pip install -q -U transformers accelerate bitsandbytes autoawq scipy scikit-learn pyyaml pyarrow
```

### Cell 2 — Train InLegalBERT Hybrid Outcome-Sentence Detector (`RQ1`)
```python
%cd /kaggle/working/LawLens/LeakAudit_LJP
!python tests/run_smoke.py
# Upload or generate pool.csv, then run LLM sentence teacher & fine-tune InLegalBERT OSD:
!python scripts/n02_llm_label.py --pool work/pool.csv --out work/llm_labels.csv --model Qwen/Qwen2.5-7B-Instruct-AWQ --max-n 20000
!python scripts/n03_train_osd.py --pool work/pool.csv --llm work/llm_labels.csv --out /kaggle/working/leakaudit_gpu_out --bert --model law-ai/InLegalBERT
```

### Cell 3 — Fine-Tune InLegalBERT Leakage-Invariant Consistency Models (`RQ3–RQ4`)
```python
%cd /kaggle/working/LawLens/LeakAudit_LJP
!python scripts/n04_mask_eval.py --dataset nyayarag_single --scorers rules tfidf bert --model-dir /kaggle/working/leakaudit_gpu_out/osd_models --out /kaggle/working/mask_nyayarag
!for v in leaked masked consistency; do \
   python scripts/n07_leak_invariant.py --data /kaggle/working/mask_nyayarag/masked_texts.csv --mask-col text__OSD_bert --arch bert --variant $v --seed 0 --save-model --out /kaggle/working/leakaudit_gpu_out/inv_bert; \
 done
!python scripts/n06_attribution.py --model-dir /kaggle/working/leakaudit_gpu_out/inv_bert/model_leaked_s0 --data /kaggle/working/mask_nyayarag/masked_texts.csv --scorer bert --n 300 --out /kaggle/working/leakaudit_gpu_out/attr_bert_leaked
!python scripts/n06_attribution.py --model-dir /kaggle/working/leakaudit_gpu_out/inv_bert/model_consistency_s0 --data /kaggle/working/mask_nyayarag/masked_texts.csv --scorer bert --n 300 --out /kaggle/working/leakaudit_gpu_out/attr_bert_consistency
!cd /kaggle/working && zip -qr leakaudit_gpu_results.zip leakaudit_gpu_out
```
