"""
kaggle_icail_extensions.py
--------------------------
Single-entry Kaggle Dual-T4 GPU script covering the optional P0/P1 GPU experiments
from the ICAIL 2027 Seven-Reviewer Pre-Submission Review (Dec 2026):
  --task tok750    : P0  300-case stratified max_new_tokens=750 vs 96 agreement check (~1.5h T4)
  --task logprob   : P1  Llama-3.1-8B-Instruct "0"/"1" digit-token logprob AUROC on
                         unmasked CT Only, M3-masked CT Only, and Facts Only (~5-6h T4)
  --task qwen      : P1  Second open LLM (Qwen/Qwen2.5-7B-Instruct) CT Only unmasked vs M3 (~8-10h T4)
  --task bert_len  : P1  InLegalBERT 1-seed length-control span truncation (~1.5h T4)
                     (Multi-seed InLegalBERT already supported by kaggle_inlegalbert_eval.py --seeds 42 43 44)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from kaggle_e10_eval import build_prompt, compute_metrics, load_binary_dataset, mask_m3, parse_recovered, parse_strict


def random_span_truncate(texts: list[str], target_texts: list[str], seed: int = 42) -> list[str]:
    rng = np.random.default_rng(seed)
    out = []
    for orig, tgt in zip(texts, target_texts):
        w = orig.split()
        t_len = min(len(w), len(tgt.split()))
        drop = len(w) - t_len
        if drop <= 0 or t_len == 0:
            out.append(" ".join(w[:t_len]))
            continue
        st = int(rng.integers(0, len(w) - drop + 1))
        out.append(" ".join(w[:st] + w[st + drop :]))
    return out


def load_causal_llm(model_id: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mdl = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
    mdl.eval()
    return tok, mdl


def run_tok750(df: pd.DataFrame, out_dir: Path) -> None:
    # Run the 4 non-digit cases from 96-token CaseText Only + 100 stratified random cases
    ct_csv = Path("outputs/e10_casetext_only_predictions.csv")
    non_digit_ids = set()
    if ct_csv.exists():
        cdf = pd.read_csv(ct_csv, dtype=str, keep_default_na=False)
        hdr_re = re.compile(r"##\s*PRED[A-Z_]*\s*:\s*\**\s*\[?\s*([01])", re.I)
        non_digit_ids = set(cdf[~cdf["llama31_pred"].str.contains(hdr_re)]["document_id"])
    rng = np.random.default_rng(42)
    rand_idx = rng.choice(len(df), size=100, replace=False)
    nd_idx = np.where(df["document_id"].isin(non_digit_ids))[0]
    idx = np.unique(np.concatenate([nd_idx, rand_idx]))
    sub = df.iloc[idx].reset_index(drop=True)
    tok, mdl = load_causal_llm("meta-llama/Llama-3.1-8B-Instruct")
    preds_96, preds_750 = [], []
    for _, row in tqdm(sub.iterrows(), total=len(sub), desc="tok750"):
        prompt = build_prompt("casetext_only", row, "unmasked")
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(mdl.device)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            g = mdl.generate(**enc, max_new_tokens=750, do_sample=False, pad_token_id=tok.eos_token_id)[0, in_len:]
        txt_750 = tok.decode(g, skip_special_tokens=True)
        txt_96 = tok.decode(g[:96], skip_special_tokens=True)
        preds_750.append(parse_recovered(txt_750))
        preds_96.append(parse_recovered(txt_96))
    agree = float(np.mean(np.array(preds_750) == np.array(preds_96)) * 100.0)
    res = {"n": len(sub), "n_non_digit": len(nd_idx), "agreement_96_vs_750_pct": round(agree, 2), "acc_96": compute_metrics(sub["y_raw"].astype(int).to_numpy(), np.array(preds_96, dtype=int))["acc"], "acc_750": compute_metrics(sub["y_raw"].astype(int).to_numpy(), np.array(preds_750, dtype=int))["acc"]}
    (out_dir / "tok750_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(res)


def run_logprob(df: pd.DataFrame, out_dir: Path) -> None:
    tok, mdl = load_causal_llm("meta-llama/Llama-3.1-8B-Instruct")
    id0 = tok.encode("0", add_special_tokens=False)[-1]
    id1 = tok.encode("1", add_special_tokens=False)[-1]
    y = df["y_raw"].astype(int).to_numpy()
    summary = {}
    for label, cfg, mode in [("ct_unmasked", "casetext_only", "unmasked"), ("ct_m3", "casetext_only", "m3"), ("facts_only", "facts_only", "unmasked")]:
        probs = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"logprob_{label}"):
            prompt = build_prompt(cfg, row, mode) + "\n##PREDICTION: "
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(mdl.device)
            with torch.inference_mode():
                logits = mdl(**enc).logits[0, -1]
            p1 = torch.softmax(torch.stack([logits[id0].float(), logits[id1].float()]), dim=0)[1].item()
            probs.append(p1)
        probs_arr = np.array(probs)
        preds = (probs_arr >= 0.5).astype(int)
        summary[label] = {
            "n": len(y),
            "acc": round(float((preds == y).mean() * 100), 2),
            "auroc": round(float(roc_auc_score(y, probs_arr)), 4),
            "mean_p1": round(float(probs_arr.mean()), 4),
        }
        pd.DataFrame({"document_id": df["document_id"], "y_true": y, "p1_digit": probs_arr}).to_csv(out_dir / f"logprob_{label}.csv", index=False)
    (out_dir / "llama_logprob_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def run_qwen(df: pd.DataFrame, out_dir: Path) -> None:
    from sklearn.metrics import balanced_accuracy_score

    tok, mdl = load_causal_llm("Qwen/Qwen2.5-7B-Instruct")
    id0 = tok.encode("0", add_special_tokens=False)[-1]
    id1 = tok.encode("1", add_special_tokens=False)[-1]
    y = df["y_raw"].astype(int).to_numpy()
    res = {}
    for mode in ("unmasked", "m3"):
        probs = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"qwen_logprob_{mode}"):
            prompt = build_prompt("casetext_only", row, mode) + "\n##PREDICTION: "
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(mdl.device)
            with torch.inference_mode():
                logits = mdl(**enc).logits[0, -1]
            p1 = torch.softmax(torch.stack([logits[id0].float(), logits[id1].float()]), dim=0)[1].item()
            probs.append(p1)
        probs_arr = np.array(probs)
        preds = (probs_arr >= 0.5).astype(int)
        m = compute_metrics(y, preds)
        m["bal_acc"] = round(float(balanced_accuracy_score(y, preds) * 100), 2)
        m["auroc"] = round(float(roc_auc_score(y, probs_arr)), 4)
        res[mode] = m
        pd.DataFrame({"document_id": df["document_id"], "y_true": y, "p1_digit": probs_arr}).to_csv(out_dir / f"qwen_logprob_{mode}.csv", index=False)
    (out_dir / "qwen25_ct_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


def run_bert_len(df: pd.DataFrame, out_dir: Path) -> None:
    from kaggle_inlegalbert_eval import run_regime, stratified_kfold_indices

    y = df["y_raw"].astype(int).to_numpy()
    m3_texts = [mask_m3(t) for t in df["summarized_text"]]
    len_texts = random_span_truncate(df["summarized_text"].tolist(), m3_texts, seed=42)
    folds = list(stratified_kfold_indices(y, k=5, seed=42))
    metrics, _ = run_regime("length_control", len_texts, y, folds)
    (out_dir / "inlegalbert_length_control.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["tok750", "logprob", "qwen", "bert_len"], required=True)
    ap.add_argument("--out", default="/kaggle/working/icail_ext")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_binary_dataset(Path("data"))

    if args.task == "tok750":
        run_tok750(df, out_dir)
    elif args.task == "logprob":
        run_logprob(df, out_dir)
    elif args.task == "qwen":
        run_qwen(df, out_dir)
    elif args.task == "bert_len":
        run_bert_len(df, out_dir)


if __name__ == "__main__":
    main()
