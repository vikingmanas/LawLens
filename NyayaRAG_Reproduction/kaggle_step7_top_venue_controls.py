"""
kaggle_step7_top_venue_controls.py
----------------------------------
Step 7 Top-Venue Controls (ICAIL 2027 / ACL ARR / EMNLP / NLLP) for Kaggle Dual Tesla T4 x2.
Closes every remaining major reviewer gap (E5, E6, and neural E7) in one reproducible run:

  1. --mode prep
       (a) Pre-downloads L-NLProc/NyayaRAG archives + caches InLegalBERT & Llama-3.1-8B tokenizer.
       (b) Runs Rolling-Origin Chronological Audit across 4 expanding cutoffs
           (<=1995/test>=2000, <=2000/test>=2006, <=2005/test>=2013, <=2010/test>=2016)
           for converged float64 linear probes (B0 unmasked, B0-M3, C0 facts, C 4-view).

  2. --mode gpu0_ilb_extras   [run on CUDA_VISIBLE_DEVICES=0]
       (a) E6 Multi-Seed LongCtx (1,536-tok): runs seeds 43 & 44 of chronological
           1,536-tok Chunked InLegalBERT across (unmasked, m3, facts), merging with
           saved seed 42 (outputs/inlegalbert_chrono_longctx_predictions.csv) for
           complete 3-seed (42, 43, 44) mean +/- SD metrics & ECE-15.
       (b) E7 Neural M3-LC Control: runs 5-fold CV 512-tok InLegalBERT (seed 42,
           exact matched fold seeding) on the Lower-Court-Preserving Mask (M3-LC)
           and pairs it via exact McNemar test against saved InLegalBERT-M3 (seed 42).

  3. --mode gpu1_qlora_llama  [run in PARALLEL on CUDA_VISIBLE_DEVICES=1]
       (a) E6 Fine-Tuned 8B LLM Baseline: fine-tunes 4-bit NF4 QLoRA
           meta-llama/Llama-3.1-8B-Instruct (AutoModelForSequenceClassification,
           r=16, alpha=32, q/k/v/o_proj + score head, max_len=1024, 2 epochs)
           strictly chronologically (train<=2005, val 06-12, test>=2013) on BOTH
           pre-ruling `facts` AND `unmasked` summaries, reporting unadjusted +
           val-prior Bayes-adjusted Acc, BalAcc, M-F1, AUROC, Brier, ECE-15, and
           exact paired McNemar p vs. repaired 2-shot E10.

  4. --mode dual_fp16_m3_facts [run sequentially on BOTH T4 GPUs via device_map="auto"]
       (a) E5 fp16 Quantization Control on M3 & Facts: runs unquantized fp16 greedy
           Llama-3.1-8B-Instruct on the exact same 300 stratified cases (seed 42)
           for BOTH M3 masked summaries and pre-ruling `facts`, measuring malformed
           header %, strict+NA->0 Acc/M-F1, recovered Acc/M-F1, R0/R1/BalAcc,
           2,000-resample paired bootstrap 95% CI, and exact McNemar p vs. saved
           4-bit greedy E10 predictions on those identical 300 cases.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
)

import eswa_p0_fixes as p0  # noqa: E402
import kaggle_e10_eval as e10  # noqa: E402
import kaggle_inlegalbert_eval as base_ilb  # noqa: E402
import kaggle_reviewer_controls as rc  # noqa: E402
import kaggle_step6_conference_controls as s6  # noqa: E402
import run_methodology as rm  # noqa: E402

LLAMA_ID = "meta-llama/Llama-3.1-8B-Instruct"
ILB_ID = "law-ai/InLegalBERT"

LOWER_COURT_RE = re.compile(
    r"\b(high\s+court|trial\s+court|sessions\s+(?:court|judge)|magistrate|"
    r"tribunal|itat|cestat|ncdrc|nclat|appellate\s+(?:court|authority|tribunal|assistant)|"
    r"division\s+bench|single\s+judge|learned\s+judge|courts?\s+below|lower\s+courts?|"
    r"district\s+(?:court|judge)|civil\s+judge|family\s+court|labour\s+court|"
    r"industrial\s+court|collector|commissioner\s+of\s+appeals|subordinate\s+court)\b",
    re.I,
)
PRESENT_COURT_RE = re.compile(
    r"\b(supreme\s+court|this\s+court|present\s+court|apex\s+court|"
    r"we\s+(?:hold|find|are\s+of\s+the\s+view|dismiss|allow|set\s+aside)|"
    r"ruling\s+by\s+present\s+court|in\s+this\s+appeal\s+before\s+us)\b",
    re.I,
)


def mask_m3_lc_aligned(text: str) -> str:
    """Lower-court-preserving M3 aligned 100% with kaggle_inlegalbert_eval.mask_m3."""
    parts = base_ilb.HEADER_RE.split(text)
    secs = {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    keep = {"facts", "issues", "statute"}
    m2 = " ".join(f"{k}: {v}" for k, v in secs.items() if k.lower() in keep) if secs else text
    sents = re.split(r"(?<=[.!?])\s+|\n+", m2)
    kept = []
    for s in sents:
        if not s.strip():
            continue
        if base_ilb.OUTCOME_SENT_RE.search(s):
            if LOWER_COURT_RE.search(s) and not PRESENT_COURT_RE.search(s):
                kept.append(s)
        else:
            kept.append(s)
    return " ".join(kept).strip() or "."


def paired_bootstrap_ci_pp(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 2000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    a_ok = (pa == y_true).astype(np.float64)
    b_ok = (pb == y_true).astype(np.float64)
    diff = a_ok - b_ok
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def eval_llm_outputs_full(y_true: np.ndarray, texts: list[str]) -> dict:
    base = rc.eval_outputs(y_true, texts)
    rp = base["rec_preds"]
    r0 = float(((rp == 0) & (y_true == 0)).sum() / max(1, (y_true == 0).sum()) * 100.0)
    r1 = float(((rp == 1) & (y_true == 1)).sum() / max(1, (y_true == 1).sum()) * 100.0)
    base["rec_r0"] = round(r0, 2)
    base["rec_r1"] = round(r1, 2)
    base["rec_bal_acc"] = round((r0 + r1) / 2.0, 2)
    return base


def run_rolling_chrono_cpu(out_dir: Path) -> dict:
    """Fast CPU expanding-origin chronological audit across 4 cutoffs for linear probes."""
    print("\n=== Rolling-Origin Chronological Audit (4 Expanding Cutoffs, float64 L-BFGS) ===", flush=True)
    df = p0.load_all_data_cached()
    dfb = df[df["y_raw"].astype(str).isin(["0", "1"])].copy().reset_index(drop=True)
    y = dfb["y_raw"].astype(int).to_numpy()
    years = dfb["year"].to_numpy()

    orig = dfb["summarized_text"].tolist()
    m3 = [base_ilb.mask_m3(t) for t in orig]
    facts = dfb["facts"].tolist()

    pretok = {
        "orig": [Counter(rm.tokenize(t, 2)) for t in orig],
        "m3": [Counter(rm.tokenize(t, 2)) for t in m3],
        "facts": [Counter(rm.tokenize(t, 2)) for t in facts],
        "sec": [Counter(rm.tokenize(f"{t} {b}", 2)) for t, b in zip(dfb["sec_titles"], dfb["sec_body"])],
        "cited": [Counter(rm.tokenize(c, 2)) for c in dfb["cited_text"]],
    }

    cutoffs = [
        ("cut_2000", 1995, 1996, 1999, 2000),
        ("cut_2006", 2000, 2001, 2005, 2006),
        ("cut_2013", 2005, 2006, 2012, 2013),
        ("cut_2016", 2010, 2011, 2015, 2016),
    ]
    model_specs = [
        ("B0_unmasked", "orig", {"case"}),
        ("B0_M3", "m3", {"case"}),
        ("C0_facts", "facts", {"case"}),
        ("C_4view", "facts", {"case", "sec", "cit", "knn"}),
    ]

    results = {}
    for name, tr_max, va_min, va_max, te_min in cutoffs:
        tr = np.where(years <= tr_max)[0]
        va = np.where((years >= va_min) & (years <= va_max))[0]
        te = np.where(years >= te_min)[0]
        pi_tr = float(y[tr].mean())
        pi_va = float(y[va].mean())
        pi_te = float(y[te].mean())
        maj_floor = round(max(pi_te, 1.0 - pi_te) * 100.0, 2)
        c_entry = {
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "n_test": int(len(te)),
            "pi_tr": round(pi_tr, 4),
            "pi_val": round(pi_va, 4),
            "pi_test": round(pi_te, 4),
            "majority_floor_acc": maj_floor,
            "models": {},
        }
        for mname, ckey, blks in model_specs:
            Xtr, Xte = p0.build_fold_features(
                pretok, y, years, tr, te, blks,
                case_key=ckey, knn_on_facts=(ckey == "facts"), strict_lt_knn=True,
            )
            p_te, _ = p0.fit_predict_lr_f64(Xtr, y[tr], Xte, l2=3.0)
            p_te_adj = s6.bayes_prior_adjust(p_te, pi_tr, pi_va)
            m_raw = s6.full_prob_metrics(y[te], p_te)
            m_adj = s6.full_prob_metrics(y[te], p_te_adj)
            c_entry["models"][mname] = {"test_unadjusted": m_raw, "test_val_prior_adjusted": m_adj}
            print(
                f"  [{name} n_te={len(te)} maj={maj_floor}%] {mname:12s}: "
                f"unadj acc={m_raw['acc']:.2f}% bal={m_raw['bal_acc']:.2f}% auroc={m_raw['auroc']:.4f} ece={m_raw['ece15']:.4f} | "
                f"vp acc={m_adj['acc']:.2f}% bal={m_adj['bal_acc']:.2f}%",
                flush=True,
            )
        results[name] = c_entry

    (out_dir / "rolling_chrono_linear_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_gpu0_ilb_extras(out_dir: Path, seeds: list[int], max_chunks: int, epochs: int) -> None:
    """GPU 0: (A) Seeds 43 & 44 of Chrono 1,536-tok InLegalBERT; (B) 5-fold CV InLegalBERT on M3-LC."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_bin, text_map, y, years = s6.load_binary_texts_with_years()
    tr_idx = np.where(years <= 2005)[0]
    va_idx = np.where((years >= 2006) & (years <= 2012))[0]
    te_idx = np.where(years >= 2013)[0]
    pi_tr, pi_va, pi_te = float(y[tr_idx].mean()), float(y[va_idx].mean()), float(y[te_idx].mean())
    test_doc_ids = df_bin.iloc[te_idx]["document_id"].astype(str).tolist()
    e10_te = s6.load_e10_test_preds(test_doc_ids)

    # --- Part A: Multi-seed (43, 44) Chrono 1,536-tok InLegalBERT + merge with saved seed 42 ---
    print(f"\n=== GPU 0 Part A: Chrono LongCtx (1,536-tok) InLegalBERT Seeds {seeds} ===", flush=True)
    seed42_csv = Path("outputs/inlegalbert_chrono_longctx_predictions.csv")
    pred_df = pd.DataFrame({"document_id": test_doc_ids, "y_true": y[te_idx]})
    s42_df = pd.read_csv(seed42_csv).set_index("document_id").loc[test_doc_ids] if seed42_csv.exists() else None

    summary_lc = {
        "max_tokens": max_chunks * 512,
        "split": {"n_train": len(tr_idx), "n_val": len(va_idx), "n_test": len(te_idx), "pi_tr": round(pi_tr, 4), "pi_val": round(pi_va, 4), "pi_test": round(pi_te, 4)},
        "seeds_all": ([42] if s42_df is not None else []) + seeds,
        "regimes": {},
    }

    for reg in ("unmasked", "m3", "facts"):
        per_seed = {}
        if s42_df is not None and f"prob_longctx_{reg}" in s42_df.columns:
            p42 = s42_df[f"prob_longctx_{reg}"].to_numpy(dtype=np.float32)
            p42_adj = s42_df[f"prob_longctx_{reg}_valprior"].to_numpy(dtype=np.float32)
            pred_df[f"prob_longctx_{reg}_s42"] = p42
            pred_df[f"prob_longctx_{reg}_valprior_s42"] = p42_adj
            e42 = {
                "test_unadjusted": s6.full_prob_metrics(y[te_idx], p42),
                "test_val_prior_adjusted": s6.full_prob_metrics(y[te_idx], p42_adj),
            }
            if reg in e10_te:
                e42["mcnemar_unadj_vs_e10"] = s6.mcnemar_exact(y[te_idx], (p42 >= 0.5).astype(int), e10_te[reg])
            per_seed["42"] = e42

        for sd in seeds:
            print(f"  [Chrono LongCtx {reg} seed={sd}] training...", flush=True)
            p_va, p_te = s6.train_eval_longctx_split(
                text_map[reg], y, tr_idx, va_idx, te_idx,
                seed=sd, max_chunks=max_chunks, epochs=epochs, batch_size=6, device=device,
            )
            assert p_te is not None
            p_te_adj = s6.bayes_prior_adjust(p_te, pi_tr, pi_va)
            pred_df[f"prob_longctx_{reg}_s{sd}"] = p_te
            pred_df[f"prob_longctx_{reg}_valprior_s{sd}"] = p_te_adj
            m_raw = s6.full_prob_metrics(y[te_idx], p_te)
            m_adj = s6.full_prob_metrics(y[te_idx], p_te_adj)
            entry = {
                "val_raw": s6.full_prob_metrics(y[va_idx], p_va),
                "test_unadjusted": m_raw,
                "test_val_prior_adjusted": m_adj,
            }
            if reg in e10_te:
                entry["mcnemar_unadj_vs_e10"] = s6.mcnemar_exact(y[te_idx], (p_te >= 0.5).astype(int), e10_te[reg])
                entry["mcnemar_valprior_vs_e10"] = s6.mcnemar_exact(y[te_idx], (p_te_adj >= 0.5).astype(int), e10_te[reg])
            per_seed[str(sd)] = entry
            print(
                f"  [Chrono LongCtx {reg} seed={sd}] unadj acc={m_raw['acc']:.2f}% bal={m_raw['bal_acc']:.2f}% "
                f"auroc={m_raw['auroc']:.4f} ece={m_raw['ece15']:.4f} | vp acc={m_adj['acc']:.2f}% bal={m_adj['bal_acc']:.2f}%",
                flush=True,
            )

        all_keys = sorted(per_seed.keys(), key=int)

        def _agg(block: str, metric: str):
            vals = [per_seed[k][block][metric] for k in all_keys]
            prec = 4 if metric in ("auroc", "brier", "ece15", "aece15") else 2
            return [round(float(np.mean(vals)), prec), round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, prec)]

        summary_lc["regimes"][reg] = {
            "per_seed": per_seed,
            "mean_sd_unadjusted": {m: _agg("test_unadjusted", m) for m in ("acc", "bal_acc", "macro_f1", "auroc", "brier", "ece15", "aece15")},
            "mean_sd_val_prior": {m: _agg("test_val_prior_adjusted", m) for m in ("acc", "bal_acc", "macro_f1", "auroc", "brier", "ece15", "aece15")},
        }
        # Checkpoint after each regime
        pred_df.to_csv(out_dir / "inlegalbert_chrono_longctx_3seed_predictions.csv", index=False)
        (out_dir / "inlegalbert_chrono_longctx_3seed_summary.json").write_text(json.dumps(summary_lc, indent=2), encoding="utf-8")

    print("\n=== GPU 0 Part A Complete: 3-Seed Chrono LongCtx Summary ===")
    for reg, rv in summary_lc["regimes"].items():
        print(f"  {reg}: unadj={rv['mean_sd_unadjusted']} | vp={rv['mean_sd_val_prior']}", flush=True)

    # --- Part B: Neural 5-Fold CV InLegalBERT (512-tok, seed 42) on M3-LC ---
    print("\n=== GPU 0 Part B: 5-Fold CV InLegalBERT (512-tok, seed 42) on M3-LC ===", flush=True)
    m3lc_texts = [mask_m3_lc_aligned(t) for t in text_map["unmasked"]]
    mean_m3_w = round(float(np.mean([len(t.split()) for t in text_map["m3"]])), 2)
    mean_m3lc_w = round(float(np.mean([len(t.split()) for t in m3lc_texts])), 2)
    n_changed = sum(1 for a, b in zip(text_map["m3"], m3lc_texts) if a != b)
    print(f"  M3 mean words={mean_m3_w} | M3-LC mean words={mean_m3lc_w} | cases changed={n_changed}/{len(y)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(ILB_ID)

    def collate_fn(batch):
        b_texts = [x[0] for x in batch]
        b_labels = torch.tensor([x[1] for x in batch], dtype=torch.long)
        enc = tokenizer(b_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        return enc, b_labels

    oof_m3lc = np.zeros(len(y), dtype=np.float32)
    fold_accs = []
    for fold_idx, (tr, va) in enumerate(base_ilb.stratified_kfold_indices(y, k=5, seed=42), 1):
        # Exact matched fold seeding with kaggle_inlegalbert_eval.py
        torch.manual_seed(42 * 100 + fold_idx)
        np.random.seed(42 * 100 + fold_idx)
        model = AutoModelForSequenceClassification.from_pretrained(ILB_ID, num_labels=2).to(device)
        tr_loader = DataLoader(base_ilb.TextDataset([m3lc_texts[i] for i in tr], y[tr]), batch_size=16, shuffle=True, collate_fn=collate_fn)
        va_loader = DataLoader(base_ilb.TextDataset([m3lc_texts[i] for i in va], y[va]), batch_size=32, shuffle=False, collate_fn=collate_fn)

        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        total_steps = len(tr_loader) * epochs
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        for _ in range(epochs):
            model.train()
            for enc, yb in tr_loader:
                enc = {k: v.to(device) for k, v in enc.items()}
                yb = yb.to(device)
                opt.zero_grad()
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    loss = model(**enc, labels=yb).loss
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()

        model.eval()
        buf = []
        with torch.no_grad():
            for enc, _ in va_loader:
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(**enc).logits
                buf.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        p_va = np.concatenate(buf)
        oof_m3lc[va] = p_va
        f_acc = round(float(((p_va >= 0.5).astype(int) == y[va]).mean() * 100.0), 2)
        fold_accs.append(f_acc)
        print(f"  [InLegalBERT M3-LC fold={fold_idx}/5] acc={f_acc:.2f}%", flush=True)
        del model, opt, sched
        gc.collect()
        torch.cuda.empty_cache()

    m3lc_metrics = s6.full_prob_metrics(y, oof_m3lc)
    m3lc_metrics["fold_accs"] = fold_accs
    m3lc_metrics["mean_m3_words"] = mean_m3_w
    m3lc_metrics["mean_m3lc_words"] = mean_m3lc_w
    m3lc_metrics["cases_changed_n"] = int(n_changed)

    e9_path = Path("outputs/inlegalbert_e9_predictions.csv")
    if e9_path.exists():
        e9_df = pd.read_csv(e9_path).set_index("document_id").loc[df_bin["document_id"].astype(str).tolist()]
        p_m3 = e9_df["prob_m3"].to_numpy(dtype=np.float32)
        m3lc_metrics["m3_baseline_s42"] = s6.full_prob_metrics(y, p_m3)
        m3lc_metrics["paired_mcnemar_m3lc_vs_m3"] = s6.mcnemar_exact(y, (oof_m3lc >= 0.5).astype(int), (p_m3 >= 0.5).astype(int))
        m3lc_metrics["paired_bootstrap_ci95_pp"] = paired_bootstrap_ci_pp(y, (oof_m3lc >= 0.5).astype(int), (p_m3 >= 0.5).astype(int))

    pd.DataFrame({"document_id": df_bin["document_id"], "y_true": y, "prob_m3lc_s42": oof_m3lc}).to_csv(
        out_dir / "inlegalbert_m3lc_s42_predictions.csv", index=False
    )
    (out_dir / "inlegalbert_m3lc_s42_summary.json").write_text(json.dumps(m3lc_metrics, indent=2), encoding="utf-8")
    print("\n=== GPU 0 Part B Complete: InLegalBERT M3-LC Summary ===")
    print(json.dumps(m3lc_metrics, indent=2), flush=True)


def run_gpu1_qlora_llama(out_dir: Path, seed: int, max_length: int, epochs: int) -> None:
    """GPU 1: 4-bit NF4 QLoRA Llama-3.1-8B-Instruct Sequence Classifier (Chrono facts & unmasked)."""
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    df_bin, text_map, y, years = s6.load_binary_texts_with_years()
    tr_idx = np.where(years <= 2005)[0]
    va_idx = np.where((years >= 2006) & (years <= 2012))[0]
    te_idx = np.where(years >= 2013)[0]
    pi_tr, pi_va, pi_te = float(y[tr_idx].mean()), float(y[va_idx].mean()), float(y[te_idx].mean())
    test_doc_ids = df_bin.iloc[te_idx]["document_id"].astype(str).tolist()
    e10_te = s6.load_e10_test_preds(test_doc_ids)

    tokenizer = AutoTokenizer.from_pretrained(LLAMA_ID, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    pred_df = pd.DataFrame({"document_id": test_doc_ids, "y_true": y[te_idx]})
    summary = {
        "model_id": LLAMA_ID,
        "method": "4-bit NF4 QLoRA AutoModelForSequenceClassification (r=16, alpha=32, q/k/v/o + score)",
        "seed": seed,
        "max_length": max_length,
        "epochs": epochs,
        "split": {"n_train": len(tr_idx), "n_val": len(va_idx), "n_test": len(te_idx), "pi_tr": round(pi_tr, 4), "pi_val": round(pi_va, 4), "pi_test": round(pi_te, 4)},
        "regimes": {},
    }

    # Run `facts` FIRST (most important top-venue test), then `unmasked` (sanity/leakage contrast)
    for reg in ("facts", "unmasked"):
        t0 = time.time()
        print(f"\n=== GPU 1: QLoRA Llama-3.1-8B-Instruct Chronological Classifier [{reg}] ===", flush=True)
        s6.seed_everything(seed)

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForSequenceClassification.from_pretrained(
            LLAMA_ID,
            num_labels=2,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            token=token,
        )
        base_model.config.pad_token_id = tokenizer.pad_token_id
        base_model.config.use_cache = False
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)

        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            modules_to_save=["score"],
            bias="none",
        )
        model = get_peft_model(base_model, lora_cfg)
        model.print_trainable_parameters()

        texts = text_map[reg]
        prefix = "Predict Supreme Court of India appeal outcome (0=Rejected, 1=Accepted) from pre-ruling case facts:\n" if reg == "facts" else "Predict Supreme Court of India appeal outcome (0=Rejected, 1=Accepted) from case summary:\n"

        def collate_fn(batch):
            b_txt = [prefix + x[0] for x in batch]
            b_y = torch.tensor([x[1] for x in batch], dtype=torch.long)
            enc = tokenizer(b_txt, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            return enc, b_y

        tr_loader = DataLoader(base_ilb.TextDataset([texts[i] for i in tr_idx], y[tr_idx]), batch_size=2, shuffle=True, collate_fn=collate_fn)
        va_loader = DataLoader(base_ilb.TextDataset([texts[i] for i in va_idx], y[va_idx]), batch_size=4, shuffle=False, collate_fn=collate_fn)
        te_loader = DataLoader(base_ilb.TextDataset([texts[i] for i in te_idx], y[te_idx]), batch_size=4, shuffle=False, collate_fn=collate_fn)

        grad_accum = 8  # effective batch size = 16
        try:
            import bitsandbytes as bnb
            opt = bnb.optim.PagedAdamW8bit(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=0.01)
        except Exception:
            opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=0.01)

        total_opt_steps = max(1, (len(tr_loader) // grad_accum) * epochs)
        sched = get_linear_schedule_with_warmup(opt, int(0.08 * total_opt_steps), total_opt_steps)
        loss_fn = nn.CrossEntropyLoss()

        model.train()
        for ep in range(epochs):
            running_loss = 0.0
            opt.zero_grad()
            for step, (enc, yb) in enumerate(tqdm(tr_loader, desc=f"QLoRA-{reg} ep{ep+1}/{epochs}"), 1):
                enc = {k: v.to("cuda:0") for k, v in enc.items()}
                yb = yb.to("cuda:0")
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(**enc).logits.float()
                    loss = loss_fn(logits, yb) / grad_accum
                loss.backward()
                running_loss += float(loss.item()) * grad_accum
                if step % grad_accum == 0 or step == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
            print(f"  [QLoRA {reg} ep {ep+1}/{epochs}] mean_loss={running_loss / len(tr_loader):.4f}", flush=True)

        model.eval()

        def _predict(loader):
            buf = []
            with torch.inference_mode():
                for enc, _ in tqdm(loader, desc=f"eval-{reg}"):
                    enc = {k: v.to("cuda:0") for k, v in enc.items()}
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = model(**enc).logits.float()
                    buf.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
            return np.concatenate(buf)

        p_va = _predict(va_loader)
        p_te = _predict(te_loader)
        p_te_adj = s6.bayes_prior_adjust(p_te, pi_tr, pi_va)

        pred_df[f"prob_qlora_{reg}"] = p_te
        pred_df[f"prob_qlora_{reg}_valprior"] = p_te_adj

        m_va = s6.full_prob_metrics(y[va_idx], p_va)
        m_raw = s6.full_prob_metrics(y[te_idx], p_te)
        m_adj = s6.full_prob_metrics(y[te_idx], p_te_adj)
        entry = {
            "train_eval_minutes": round((time.time() - t0) / 60.0, 2),
            "val_raw": m_va,
            "test_unadjusted": m_raw,
            "test_val_prior_adjusted": m_adj,
        }
        if reg in e10_te:
            entry["mcnemar_unadj_vs_e10"] = s6.mcnemar_exact(y[te_idx], (p_te >= 0.5).astype(int), e10_te[reg])
            entry["mcnemar_valprior_vs_e10"] = s6.mcnemar_exact(y[te_idx], (p_te_adj >= 0.5).astype(int), e10_te[reg])
            entry["bootstrap_ci95_unadj_vs_e10_pp"] = paired_bootstrap_ci_pp(y[te_idx], (p_te >= 0.5).astype(int), e10_te[reg])

        summary["regimes"][reg] = entry
        pred_df.to_csv(out_dir / "qlora_llama31_chrono_predictions.csv", index=False)
        (out_dir / "qlora_llama31_chrono_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"  [QLoRA {reg}] unadj acc={m_raw['acc']:.2f}% bal={m_raw['bal_acc']:.2f}% auroc={m_raw['auroc']:.4f} ece={m_raw['ece15']:.4f} | "
            f"vp acc={m_adj['acc']:.2f}% bal={m_adj['bal_acc']:.2f}% ({entry['train_eval_minutes']} min)",
            flush=True,
        )

        del model, base_model, opt, sched
        gc.collect()
        torch.cuda.empty_cache()

    print("\n=== GPU 1 Complete: QLoRA Llama-3.1-8B Summary ===")
    print(json.dumps(summary, indent=2), flush=True)


def run_dual_fp16_m3_facts(out_dir: Path, n_cases: int, seed: int, batch_size: int) -> None:
    """Dual T4 (device_map='auto'): unquantized fp16 greedy Llama-3.1-8B on exact 300 stratified M3 & facts."""
    print(f"\n=== Dual-T4 fp16 Greedy Control on M3 & Facts (n={n_cases}, seed={seed}) ===", flush=True)
    df = e10.load_binary_dataset(Path("data"))
    rng = np.random.default_rng(seed)
    half = n_cases // 2
    idx0 = rng.choice(df.index[df["y_raw"] == "0"].to_numpy(), size=half, replace=False)
    idx1 = rng.choice(df.index[df["y_raw"] == "1"].to_numpy(), size=n_cases - half, replace=False)
    sub = df.loc[np.sort(np.concatenate([idx0, idx1]))].reset_index(drop=True)
    y_true = sub["y_raw"].astype(int).to_numpy()
    doc_ids = sub["document_id"].astype(str).tolist()

    prompts_m3 = [e10.build_prompt("casetext_only", row, "m3") for _, row in sub.iterrows()]
    prompts_facts = [e10.build_prompt("facts_only", row, "unmasked") for _, row in sub.iterrows()]

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(LLAMA_ID, token=token)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading unquantized fp16 Llama-3.1-8B-Instruct across dual T4s...", flush=True)
    m16 = AutoModelForCausalLM.from_pretrained(
        LLAMA_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        token=token,
    )
    m16.eval()

    out_m3_fp16 = rc.generate_batch(m16, tokenizer, prompts_m3, batch_size=batch_size, do_sample=False, max_new_tokens=64)
    out_facts_fp16 = rc.generate_batch(m16, tokenizer, prompts_facts, batch_size=batch_size, do_sample=False, max_new_tokens=64)

    del m16
    gc.collect()
    torch.cuda.empty_cache()

    # Load saved 4-bit greedy E10 predictions on the exact same 300 document IDs
    m3_4b_df = pd.read_csv("outputs/masked_llama31_m3_predictions.csv").set_index("document_id").loc[doc_ids]
    facts_4b_df = pd.read_csv("outputs/e10_facts_only_predictions.csv").set_index("document_id").loc[doc_ids]
    out_m3_4b = m3_4b_df["masked_llama31_pred"].astype(str).tolist()
    out_facts_4b = facts_4b_df["llama31_pred"].astype(str).tolist()

    res_m3_16 = eval_llm_outputs_full(y_true, out_m3_fp16)
    res_m3_4 = eval_llm_outputs_full(y_true, out_m3_4b)
    res_f_16 = eval_llm_outputs_full(y_true, out_facts_fp16)
    res_f_4 = eval_llm_outputs_full(y_true, out_facts_4b)

    pd.DataFrame({
        "document_id": doc_ids,
        "y_true": y_true,
        "m3_4bit_greedy": out_m3_4b,
        "m3_fp16_greedy": out_m3_fp16,
        "facts_4bit_greedy": out_facts_4b,
        "facts_fp16_greedy": out_facts_fp16,
    }).to_csv(out_dir / "llama_fp16_m3_facts_300.csv", index=False)

    def _strip(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "rec_preds"}

    summary = {
        "n_cases": int(n_cases),
        "seed": int(seed),
        "m3_masked": {
            "4bit_greedy": _strip(res_m3_4),
            "fp16_greedy": _strip(res_m3_16),
            "mcnemar_fp16_vs_4bit_recovered": s6.mcnemar_exact(y_true, res_m3_16["rec_preds"], res_m3_4["rec_preds"]),
            "bootstrap_ci95_fp16_vs_4bit_pp": paired_bootstrap_ci_pp(y_true, res_m3_16["rec_preds"], res_m3_4["rec_preds"]),
        },
        "facts_only": {
            "4bit_greedy": _strip(res_f_4),
            "fp16_greedy": _strip(res_f_16),
            "mcnemar_fp16_vs_4bit_recovered": s6.mcnemar_exact(y_true, res_f_16["rec_preds"], res_f_4["rec_preds"]),
            "bootstrap_ci95_fp16_vs_4bit_pp": paired_bootstrap_ci_pp(y_true, res_f_16["rec_preds"], res_f_4["rec_preds"]),
        },
    }
    (out_dir / "llama_fp16_m3_facts_300_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Dual-T4 fp16 M3 & Facts Summary ===")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["prep", "gpu0_ilb_extras", "gpu1_qlora_llama", "dual_fp16_m3_facts"],
        required=True,
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[43, 44])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-chunks", type=int, default=3)
    parser.add_argument("--epochs-ilb", type=int, default=3)
    parser.add_argument("--epochs-qlora", type=int, default=2)
    parser.add_argument("--qlora-max-len", type=int, default=1024)
    parser.add_argument("--n-cases", type=int, default=300)
    parser.add_argument("--batch-size-fp16", type=int, default=2)
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/step7_out")
    args = parser.parse_args()

    os.chdir(Path(__file__).resolve().parent)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

    if args.mode == "prep":
        print("=== Step 7 Prep: Caching ZIPs, InLegalBERT, Llama-3.1-8B tokenizer + Rolling Chrono CPU ===", flush=True)
        e10.ensure_aux_zips(Path("data"))
        _ = base_ilb.load_facts_map()
        _ = AutoTokenizer.from_pretrained(ILB_ID)
        _ = AutoModel.from_pretrained(ILB_ID)
        _ = AutoModelForSequenceClassification.from_pretrained(ILB_ID, num_labels=2)
        if token:
            _ = AutoTokenizer.from_pretrained(LLAMA_ID, token=token)
        run_rolling_chrono_cpu(out_dir)
        print("Step 7 prep + rolling chrono audit complete.", flush=True)
    elif args.mode == "gpu0_ilb_extras":
        run_gpu0_ilb_extras(out_dir, seeds=args.seeds, max_chunks=args.max_chunks, epochs=args.epochs_ilb)
    elif args.mode == "gpu1_qlora_llama":
        run_gpu1_qlora_llama(out_dir, seed=args.seed, max_length=args.qlora_max_len, epochs=args.epochs_qlora)
    elif args.mode == "dual_fp16_m3_facts":
        run_dual_fp16_m3_facts(out_dir, n_cases=args.n_cases, seed=args.seed, batch_size=args.batch_size_fp16)


if __name__ == "__main__":
    main()
