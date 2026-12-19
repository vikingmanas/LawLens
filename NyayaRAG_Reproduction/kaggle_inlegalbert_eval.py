"""
kaggle_inlegalbert_eval.py
--------------------------
Fine-tunes `law-ai/InLegalBERT` (512 tokens, 5-fold Stratified CV, seed=42)
on:
  1. unmasked : Post-ruling `summarized_text`
  2. m3       : Sentence-level outcome-masked summaries (M3)
  3. facts    : Pre-ruling `facts` (auto-downloaded from HF `L-NLProc/NyayaRAG` if needed)

Usage on Kaggle (GPU T4 x2 or P100, Internet ON):
  git clone https://github.com/vikingmanas/LawLens.git
  cd LawLens/NyayaRAG_Reproduction
  python kaggle_inlegalbert_eval.py --regimes unmasked m3 facts --epochs 3 --batch-size 16

Saves:
  outputs/inlegalbert_e9_summary.json
  outputs/inlegalbert_e9_predictions.csv
"""

import argparse
import glob
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

SEED = 42

HEADER_RE = re.compile(
    r"\b(Facts|Issues|Statute|Ratio of the decision|"
    r"Ruling by Present Court \(Decision\)|Conclusion)\s*:",
    re.I,
)

OUTCOME_SENT_RE = re.compile(
    r"(appeal\s+(is|are|stands?|be)\s+(accepted|allowed|dismissed|rejected|disposed|partly\s+allowed)|"
    r"appeals?\s+(is|are)\s+(accepted|allowed|dismissed|rejected)|"
    r"set\s+aside|quashed|upheld|affirmed|confirmed|remanded|"
    r"no\s+merit|merit\s+in\s+the\s+appeal|fails?\s+and\s+is\s+dismissed|"
    r"dismissed\s+with\s+costs|allowed\s+with\s+costs|"
    r"impugned\s+(judgment|order)\s+(is|are)\s+(set\s+aside|upheld|confirmed|quashed)|"
    r"##\s*pred[a-z_]*\s*:)",
    re.I,
)


def mask_m3(text: str) -> str:
    parts = HEADER_RE.split(text)
    secs = {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    keep = {"facts", "issues", "statute"}
    masked = " ".join(f"{k}: {v}" for k, v in secs.items() if k.lower() in keep) if secs else text
    sents = re.split(r"(?<=[.!?])\s+|\n+", masked)
    masked = " ".join(s for s in sents if s.strip() and not OUTCOME_SENT_RE.search(s))
    return masked.strip() or "."


def stratified_kfold_indices(y: np.ndarray, k: int = 5, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    folds = [[] for _ in range(k)]
    for i, idx in enumerate(idx0):
        folds[i % k].append(idx)
    for i, idx in enumerate(idx1):
        folds[i % k].append(idx)
    folds = [np.array(sorted(f)) for f in folds]
    for f in range(k):
        va = folds[f]
        tr = np.concatenate([folds[j] for j in range(k) if j != f])
        yield tr, va


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / len(y_true) * 100.0
    p1 = tp / (tp + fp) if (tp + fp) else 0.0
    r1 = tp / (tp + fn) if (tp + fn) else 0.0
    f1_1 = 2 * p1 * r1 / (p1 + r1) if (p1 + r1) else 0.0
    p0 = tn / (tn + fn) if (tn + fn) else 0.0
    r0 = tn / (tn + fp) if (tn + fp) else 0.0
    f1_0 = 2 * p0 * r0 / (p0 + r0) if (p0 + r0) else 0.0
    out = {
        "n": len(y_true),
        "acc": round(acc, 2),
        "macro_p": round((p0 + p1) / 2 * 100.0, 2),
        "macro_r": round((r0 + r1) / 2 * 100.0, 2),
        "macro_f1": round((f1_0 + f1_1) / 2 * 100.0, 2),
        "r0": round(r0 * 100.0, 2),
        "r1": round(r1 * 100.0, 2),
    }
    if y_prob is not None:
        p = np.clip(y_prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
        out["brier"] = round(float(np.mean((p - y_true) ** 2)), 4)
        out["logloss"] = round(float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))), 4)
    return out


class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], int(self.labels[idx])


def load_facts_map() -> dict:
    local_zip = "data/7.Facts Only.zip"
    if not os.path.exists(local_zip):
        from huggingface_hub import hf_hub_download
        print("Downloading 7.Facts Only.zip from L-NLProc/NyayaRAG...", flush=True)
        local_zip = hf_hub_download(
            repo_id="L-NLProc/NyayaRAG",
            filename="7.Facts Only.zip",
            repo_type="dataset",
            local_dir="data",
        )
    facts_map = {}
    with zipfile.ZipFile(local_zip) as z:
        fdata = json.load(z.open("6.Facts/5k_single_summarised_facts.json"))
        for row in fdata:
            facts_map[str(row["document_id"])] = row.get("facts", "")
    return facts_map


def run_regime(
    regime_name: str,
    texts: list[str],
    y: np.ndarray,
    model_name: str,
    epochs: int,
    batch_size: int,
    lr: float,
    max_len: int,
    seed: int = SEED,
) -> tuple[dict, np.ndarray]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def collate_fn(batch):
        b_texts = [x[0] for x in batch]
        b_labels = torch.tensor([x[1] for x in batch], dtype=torch.long)
        enc = tokenizer(
            b_texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        return enc, b_labels

    oof_probs = np.zeros(len(y), dtype=np.float32)
    fold_accs = []

    for fold_idx, (tr, va) in enumerate(stratified_kfold_indices(y, k=5, seed=seed), 1):
        torch.manual_seed(seed * 100 + fold_idx)
        np.random.seed(seed * 100 + fold_idx)

        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
        tr_loader = DataLoader(TextDataset([texts[i] for i in tr], y[tr]), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        va_loader = DataLoader(TextDataset([texts[i] for i in va], y[va]), batch_size=batch_size * 2, shuffle=False, collate_fn=collate_fn)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = len(tr_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        for ep in range(epochs):
            model.train()
            for enc, yb in tr_loader:
                enc = {k: v.to(device) for k, v in enc.items()}
                yb = yb.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out = model(**enc, labels=yb)
                    loss = out.loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

        model.eval()
        probs_va = []
        with torch.no_grad():
            for enc, _ in va_loader:
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(**enc).logits
                p1 = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
                probs_va.append(p1)
        p_va = np.concatenate(probs_va)
        oof_probs[va] = p_va
        f_acc = float(np.mean((p_va >= 0.5).astype(int) == y[va]) * 100.0)
        fold_accs.append(round(f_acc, 2))
        print(f"  [{regime_name}] fold {fold_idx}/5 acc = {f_acc:.2f}%", flush=True)

        del model, optimizer, scheduler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    m = compute_metrics(y, (oof_probs >= 0.5).astype(int), oof_probs)
    m["fold_accs"] = fold_accs
    m["fold_sd"] = round(float(np.std(fold_accs, ddof=1)), 2)
    return m, oof_probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", nargs="+", default=["unmasked", "m3", "facts"], choices=["unmasked", "m3", "facts"])
    ap.add_argument("--model", default="law-ai/InLegalBERT")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42], help="One or more CV seeds (e.g. --seeds 42 43 44)")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    labels = json.load(open("data/single_labels.json", encoding="utf-8"))
    dfs = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(glob.glob("CSVS/results_chunk_*.csv"))]
    df = pd.concat(dfs, ignore_index=True)
    df["y_raw"] = df["document_id"].map(lambda x: str(labels.get(x, "NA")))
    df_bin = df[df["y_raw"].isin(["0", "1"])].copy().reset_index(drop=True)
    y = df_bin["y_raw"].astype(int).to_numpy()

    corpus = {}
    if "unmasked" in args.regimes:
        corpus["unmasked"] = df_bin["summarized_text"].tolist()
    if "m3" in args.regimes:
        corpus["m3"] = [mask_m3(t) for t in df_bin["summarized_text"].tolist()]
    if "facts" in args.regimes:
        fmap = load_facts_map() if not args.dry_run else {}
        corpus["facts"] = [fmap.get(did, "") for did in df_bin["document_id"]]

    print(f"Loaded {len(df_bin)} binary cases. Regimes: {list(corpus.keys())}", flush=True)
    if args.dry_run:
        print("Dry-run OK.")
        return

    summary = {}
    pred_df = pd.DataFrame({"document_id": df_bin["document_id"], "y_true": y})
    for rname, texts in corpus.items():
        if len(args.seeds) == 1:
            s0 = args.seeds[0]
            print(f"\n=== Fine-tuning {args.model} on regime: {rname} (seed={s0}) ===", flush=True)
            m, probs = run_regime(rname, texts, y, args.model, args.epochs, args.batch_size, args.lr, args.max_len, seed=s0)
            summary[rname] = m
            pred_df[f"prob_{rname}"] = probs
            print(f"  => {rname}: Acc={m['acc']}%, Macro-F1={m['macro_f1']}%, Brier={m['brier']}", flush=True)
        else:
            per_seed = {}
            accs, f1s = [], []
            for s in args.seeds:
                print(f"\n=== Fine-tuning {args.model} on regime: {rname} (seed={s}) ===", flush=True)
                m, probs = run_regime(rname, texts, y, args.model, args.epochs, args.batch_size, args.lr, args.max_len, seed=s)
                per_seed[str(s)] = m
                accs.append(m["acc"])
                f1s.append(m["macro_f1"])
                pred_df[f"prob_{rname}_s{s}"] = probs
            summary[rname] = {
                "seeds": args.seeds,
                "acc_mean": round(float(np.mean(accs)), 2),
                "acc_sd": round(float(np.std(accs, ddof=1)), 2),
                "macro_f1_mean": round(float(np.mean(f1s)), 2),
                "macro_f1_sd": round(float(np.std(f1s, ddof=1)), 2),
                "per_seed": per_seed,
            }
            print(f"  => {rname} ({len(args.seeds)} seeds): Acc={summary[rname]['acc_mean']}+/-{summary[rname]['acc_sd']}%", flush=True)

    suffix = "_multiseed" if len(args.seeds) > 1 else "_e9"
    sum_path = os.path.join(args.out_dir, f"inlegalbert{suffix}_summary.json")
    csv_path = os.path.join(args.out_dir, f"inlegalbert{suffix}_predictions.csv")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pred_df.to_csv(csv_path, index=False)
    print(f"\nSaved {sum_path} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
