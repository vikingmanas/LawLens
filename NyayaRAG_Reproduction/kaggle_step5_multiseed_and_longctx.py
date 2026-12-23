"""
kaggle_step5_multiseed_and_longctx.py
-------------------------------------
Step 5 Reviewer Neural Controls (Kaggle GPU T4 x2):
  1. --mode multiseed : Runs 5-fold `law-ai/InLegalBERT` (512 tokens, 3 epochs)
     on additional seeds (43, 44) across `unmasked`, `m3`, and `facts` to
     produce 3-seed mean +/- SD when combined with existing seed 42.
  2. --mode longctx   : Runs 5-fold Hierarchical Chunked-Pooling `InLegalBERT`
     (up to 3 x 512 = 1,536 subword tokens per case, mean-pooled [CLS] over
     active chunks) on `facts` and `unmasked`, eliminating the 35.37% 512-token
     truncation confound on `facts`.

Dual-GPU Kaggle T4 x2 parallel usage:
  CUDA_VISIBLE_DEVICES=0 python kaggle_step5_multiseed_and_longctx.py --mode multiseed --seeds 43 44 --out-dir /kaggle/working/step5_out &
  CUDA_VISIBLE_DEVICES=1 python kaggle_step5_multiseed_and_longctx.py --mode longctx --seed 42 --max-chunks 3 --out-dir /kaggle/working/step5_out &
  wait
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import random
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import kaggle_inlegalbert_eval as base_ilb  # noqa: E402

MODEL_NAME = "law-ai/InLegalBERT"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def adaptive_ece15(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    edges = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -1e-9, 1.0 + 1e-9
    ece = 0.0
    for i in range(n_bins):
        m = (y_prob > edges[i]) & (y_prob <= edges[i + 1]) if i > 0 else (y_prob >= edges[i]) & (y_prob <= edges[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(y_true)) * abs(y_true[m].mean() - y_prob[m].mean())
    return round(float(ece), 4)


def load_binary_texts() -> tuple[pd.DataFrame, dict[str, list[str]], np.ndarray]:
    labels = json.loads(Path("data/single_labels.json").read_text(encoding="utf-8"))
    dfs = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(glob.glob("CSVS/results_chunk_*.csv"))]
    df = pd.concat(dfs, ignore_index=True)
    df["y_raw"] = df["document_id"].map(lambda x: str(labels.get(x, "NA")))
    df_bin = df[df["y_raw"].isin(["0", "1"])].copy().reset_index(drop=True)
    y = df_bin["y_raw"].astype(int).to_numpy()

    facts_map = base_ilb.load_facts_map()
    unmasked = df_bin["summarized_text"].fillna("").astype(str).tolist()
    m3 = [base_ilb.mask_m3(t) for t in unmasked]
    facts = [str(facts_map.get(str(did), "")) for did in df_bin["document_id"]]
    return df_bin, {"unmasked": unmasked, "m3": m3, "facts": facts}, y


class ChunkedInLegalBERT(nn.Module):
    """Hierarchical mean-pooled InLegalBERT over up to K x 512-token chunks."""

    def __init__(self, model_name: str = MODEL_NAME, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, chunk_mask: torch.Tensor) -> torch.Tensor:
        # input_ids: [B, K, L], attention_mask: [B, K, L], chunk_mask: [B, K]
        B, K, L = input_ids.shape
        out = self.encoder(
            input_ids=input_ids.view(B * K, L),
            attention_mask=attention_mask.view(B * K, L),
        )
        cls = out.last_hidden_state[:, 0, :].view(B, K, -1)
        w = chunk_mask.unsqueeze(-1).float()
        pooled = (cls * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        return self.classifier(self.dropout(pooled))


def tokenize_chunked_batch(tokenizer, texts: list[str], max_chunks: int = 3, chunk_len: int = 512):
    """Split each text into up to `max_chunks` non-overlapping 512-token chunks."""
    B = len(texts)
    pad_id = tokenizer.pad_token_id or 0
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    inner = chunk_len - 2

    ids_all = torch.full((B, max_chunks, chunk_len), pad_id, dtype=torch.long)
    mask_all = torch.zeros((B, max_chunks, chunk_len), dtype=torch.long)
    chunk_mask = torch.zeros((B, max_chunks), dtype=torch.long)

    for b_idx, text in enumerate(texts):
        toks = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=max_chunks * inner)
        if not toks:
            toks = [pad_id]
        n_chunks = min(max_chunks, max(1, (len(toks) + inner - 1) // inner))
        for k in range(n_chunks):
            seg = [cls_id] + toks[k * inner : (k + 1) * inner] + [sep_id]
            L = len(seg)
            ids_all[b_idx, k, :L] = torch.tensor(seg, dtype=torch.long)
            mask_all[b_idx, k, :L] = 1
            chunk_mask[b_idx, k] = 1
    return ids_all, mask_all, chunk_mask


def run_standard_5fold(texts: list[str], y: np.ndarray, seed: int, epochs: int, batch_size: int, device: torch.device) -> tuple[np.ndarray, dict]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    oof_probs = np.zeros(len(y), dtype=np.float32)
    fold_accs = []

    for fold_idx, (tr_idx, va_idx) in enumerate(base_ilb.stratified_kfold_indices(y, k=5, seed=seed)):
        seed_everything(seed * 100 + fold_idx)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
        tr_loader = DataLoader(base_ilb.TextDataset([texts[i] for i in tr_idx], y[tr_idx]), batch_size=batch_size, shuffle=True)
        va_loader = DataLoader(base_ilb.TextDataset([texts[i] for i in va_idx], y[va_idx]), batch_size=batch_size * 2, shuffle=False)

        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        total_steps = len(tr_loader) * epochs
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        loss_fn = nn.CrossEntropyLoss()

        model.train()
        for _ in range(epochs):
            for b_txt, b_y in tr_loader:
                enc = tokenizer(list(b_txt), padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
                b_y = b_y.to(device)
                opt.zero_grad()
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(**enc).logits
                    loss = loss_fn(logits, b_y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()

        model.eval()
        preds_f = []
        with torch.no_grad():
            for b_txt, _ in va_loader:
                enc = tokenizer(list(b_txt), padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
                preds_f.append(probs)
        p_va = np.concatenate(preds_f)
        oof_probs[va_idx] = p_va
        f_acc = float(((p_va >= 0.5).astype(int) == y[va_idx]).mean() * 100.0)
        fold_accs.append(round(f_acc, 2))
        print(f"  [seed={seed} fold={fold_idx}] acc={f_acc:.2f}%", flush=True)

        del model, opt, sched
        gc.collect()
        torch.cuda.empty_cache()

    metrics = base_ilb.compute_metrics(y, (oof_probs >= 0.5).astype(int), oof_probs)
    metrics["auroc"] = round(float(roc_auc_score(y, oof_probs)), 4)
    metrics["aece15"] = adaptive_ece15(y, oof_probs)
    metrics["fold_accs"] = fold_accs
    return oof_probs, metrics


def run_longctx_5fold(texts: list[str], y: np.ndarray, seed: int, max_chunks: int, epochs: int, batch_size: int, device: torch.device) -> tuple[np.ndarray, dict]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    oof_probs = np.zeros(len(y), dtype=np.float32)
    fold_accs = []

    for fold_idx, (tr_idx, va_idx) in enumerate(base_ilb.stratified_kfold_indices(y, k=5, seed=seed)):
        seed_everything(seed * 100 + fold_idx)
        model = ChunkedInLegalBERT(MODEL_NAME).to(device)
        tr_loader = DataLoader(base_ilb.TextDataset([texts[i] for i in tr_idx], y[tr_idx]), batch_size=batch_size, shuffle=True)
        va_loader = DataLoader(base_ilb.TextDataset([texts[i] for i in va_idx], y[va_idx]), batch_size=batch_size * 2, shuffle=False)

        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        total_steps = len(tr_loader) * epochs
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        loss_fn = nn.CrossEntropyLoss()

        model.train()
        for _ in range(epochs):
            for b_txt, b_y in tr_loader:
                ids, mask, cmask = tokenize_chunked_batch(tokenizer, list(b_txt), max_chunks=max_chunks)
                ids, mask, cmask, b_y = ids.to(device), mask.to(device), cmask.to(device), b_y.to(device)
                opt.zero_grad()
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(ids, mask, cmask)
                    loss = loss_fn(logits, b_y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()

        model.eval()
        preds_f = []
        with torch.no_grad():
            for b_txt, _ in va_loader:
                ids, mask, cmask = tokenize_chunked_batch(tokenizer, list(b_txt), max_chunks=max_chunks)
                ids, mask, cmask = ids.to(device), mask.to(device), cmask.to(device)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(ids, mask, cmask)
                probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
                preds_f.append(probs)
        p_va = np.concatenate(preds_f)
        oof_probs[va_idx] = p_va
        f_acc = float(((p_va >= 0.5).astype(int) == y[va_idx]).mean() * 100.0)
        fold_accs.append(round(f_acc, 2))
        print(f"  [longctx K={max_chunks} fold={fold_idx}] acc={f_acc:.2f}%", flush=True)

        del model, opt, sched
        gc.collect()
        torch.cuda.empty_cache()

    metrics = base_ilb.compute_metrics(y, (oof_probs >= 0.5).astype(int), oof_probs)
    metrics["auroc"] = round(float(roc_auc_score(y, oof_probs)), 4)
    metrics["aece15"] = adaptive_ece15(y, oof_probs)
    metrics["fold_accs"] = fold_accs
    metrics["max_tokens"] = max_chunks * 512
    return oof_probs, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["multiseed", "longctx"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[43, 44])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regimes", nargs="+", default=None)
    parser.add_argument("--max-chunks", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/step5_out")
    args = parser.parse_args()

    os.chdir(Path(__file__).resolve().parent)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_bin, text_map, y = load_binary_texts()

    if args.mode == "multiseed":
        regimes = args.regimes or ["unmasked", "m3", "facts"]
        bs = args.batch_size or 16
        summary = {"seeds_run": args.seeds, "regimes": {}}
        pred_df = pd.DataFrame({"document_id": df_bin["document_id"], "y_true": y})

        # Load existing seed 42 summary for 3-seed aggregation
        seed42_path = Path("outputs/inlegalbert_e9_summary.json")
        seed42 = json.loads(seed42_path.read_text(encoding="utf-8")) if seed42_path.exists() else {}

        for reg in regimes:
            print(f"\n=== Multi-Seed InLegalBERT: {reg} ===", flush=True)
            per_seed = {}
            if reg in seed42:
                per_seed["42"] = {"acc": seed42[reg]["acc"], "macro_f1": seed42[reg]["macro_f1"], "auroc": seed42[reg]["auroc"]}
            for sd in args.seeds:
                probs, m = run_standard_5fold(text_map[reg], y, seed=sd, epochs=args.epochs, batch_size=bs, device=device)
                pred_df[f"prob_{reg}_seed{sd}"] = probs
                per_seed[str(sd)] = m
            accs = [v["acc"] for v in per_seed.values()]
            f1s = [v["macro_f1"] for v in per_seed.values()]
            aucs = [v["auroc"] for v in per_seed.values()]
            summary["regimes"][reg] = {
                "per_seed": per_seed,
                "mean_acc": round(float(np.mean(accs)), 2),
                "sd_acc": round(float(np.std(accs, ddof=1)), 2) if len(accs) > 1 else 0.0,
                "mean_mf1": round(float(np.mean(f1s)), 2),
                "mean_auroc": round(float(np.mean(aucs)), 4),
            }
        pred_df.to_csv(out_dir / "inlegalbert_multiseed_predictions.csv", index=False)
        (out_dir / "inlegalbert_multiseed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== MULTI-SEED SUMMARY ===")
        print(json.dumps(summary, indent=2))

    else:
        regimes = args.regimes or ["facts", "unmasked"]
        bs = args.batch_size or 6
        summary = {"seed": args.seed, "max_chunks": args.max_chunks, "max_tokens": args.max_chunks * 512, "regimes": {}}
        pred_df = pd.DataFrame({"document_id": df_bin["document_id"], "y_true": y})
        for reg in regimes:
            print(f"\n=== Long-Context Chunked InLegalBERT (K={args.max_chunks}): {reg} ===", flush=True)
            probs, m = run_longctx_5fold(text_map[reg], y, seed=args.seed, max_chunks=args.max_chunks, epochs=args.epochs, batch_size=bs, device=device)
            pred_df[f"prob_longctx_{reg}"] = probs
            summary["regimes"][reg] = m
        pred_df.to_csv(out_dir / "inlegalbert_longctx_predictions.csv", index=False)
        (out_dir / "inlegalbert_longctx_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== LONG-CONTEXT SUMMARY ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
