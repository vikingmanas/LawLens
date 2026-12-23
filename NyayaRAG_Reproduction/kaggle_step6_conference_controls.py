"""
kaggle_step6_conference_controls.py
-----------------------------------
Step 6 Conference-Grade Neural Controls (Kaggle Dual Tesla T4 x2):
  1. --mode prep
       Pre-downloads L-NLProc/NyayaRAG zips and law-ai/InLegalBERT weights once
       so parallel GPU workers never hit download race conditions.
  2. --mode chrono_512
       Strict chronological evaluation (train <= 2005, n=3,412; val 2006..2012,
       n=799; test >= 2013, n=559) of 512-token `law-ai/InLegalBERT` across
       3 seeds (42, 43, 44) and 3 regimes (`unmasked`, `m3`, `facts`), reporting
       both unadjusted (tau=0.5) and validation-only Bayes prior-adjusted
       metrics + exact paired McNemar p-values against repaired E10 (Closes C5).
  3. --mode chrono_longctx_and_cv_m3
       (a) Strict chronological evaluation (<=2005 / 2006..2012 / >=2013) of
           1,536-token Hierarchical Chunked `InLegalBERT` (K=3, seed 42) across
           `unmasked`, `m3`, and `facts` (Closes C5 long-context).
       (b) 5-fold CV (n=4,770, seed 42) of 1,536-token Chunked `InLegalBERT`
           on `m3`, completing the Table I LongCtx triad (Closes C13).
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import random
import re
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import kaggle_e10_eval as e10  # noqa: E402
import kaggle_inlegalbert_eval as base_ilb  # noqa: E402

MODEL_NAME = "law-ai/InLegalBERT"
PRED_RE = re.compile(r"##PRED[A-Z_]*:\s*([01])", re.I)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fixed_ece15(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (y_prob > edges[i]) & (y_prob <= edges[i + 1]) if i > 0 else (y_prob >= edges[i]) & (y_prob <= edges[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(y_true)) * abs(y_true[m].mean() - y_prob[m].mean())
    return round(float(ece), 4)


def adaptive_ece15(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    edges = np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0], edges[-1] = -1e-9, 1.0 + 1e-9
    ece = 0.0
    for i in range(n_bins):
        m = (y_prob > edges[i]) & (y_prob <= edges[i + 1]) if i > 0 else (y_prob >= edges[i]) & (y_prob <= edges[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(y_true)) * abs(y_true[m].mean() - y_prob[m].mean())
    return round(float(ece), 4)


def full_prob_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(int)
    m = base_ilb.compute_metrics(y_true, preds, probs)
    m["bal_acc"] = round((m["r0"] + m["r1"]) / 2.0, 2)
    m["ece15"] = fixed_ece15(y_true, probs)
    m["aece15"] = adaptive_ece15(y_true, probs)
    m["auroc"] = round(float(roc_auc_score(y_true, probs)), 4)
    return m


def bayes_prior_adjust(probs: np.ndarray, pi_tr: float, pi_target: float) -> np.ndarray:
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    shift = math.log((pi_target * (1.0 - pi_tr)) / ((1.0 - pi_target) * pi_tr))
    adj = 1.0 / (1.0 + np.exp(-np.clip(logits + shift, -30.0, 30.0)))
    return adj.astype(np.float32)


def mcnemar_exact(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> dict:
    a_ok = pa == y_true
    b_ok = pb == y_true
    n10 = int((a_ok & ~b_ok).sum())
    n01 = int((~a_ok & b_ok).sum())
    p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    diff_pp = round(float((a_ok.mean() - b_ok.mean()) * 100.0), 2)
    return {"diff_acc_pp": diff_pp, "n10": n10, "n01": n01, "exact_p": p}


def load_binary_texts_with_years() -> tuple[pd.DataFrame, dict[str, list[str]], np.ndarray, np.ndarray]:
    labels = json.loads(Path("data/single_labels.json").read_text(encoding="utf-8"))
    dfs = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(glob.glob("CSVS/results_chunk_*.csv"))]
    df = pd.concat(dfs, ignore_index=True)
    df["y_raw"] = df["document_id"].map(lambda x: str(labels.get(x, "NA")))
    df_bin = df[df["y_raw"].isin(["0", "1"])].copy().reset_index(drop=True)
    y = df_bin["y_raw"].astype(int).to_numpy()
    years = df_bin["document_id"].astype(str).str.split("_").str[0].astype(int).to_numpy()

    facts_map = base_ilb.load_facts_map()
    unmasked = df_bin["summarized_text"].fillna("").astype(str).tolist()
    m3 = [base_ilb.mask_m3(t) for t in unmasked]
    facts = [str(facts_map.get(str(did), "")) for did in df_bin["document_id"]]
    return df_bin, {"unmasked": unmasked, "m3": m3, "facts": facts}, y, years


def load_e10_test_preds(test_doc_ids: list[str]) -> dict[str, np.ndarray]:
    """Load saved E10 binary predictions on the exact chronological test document IDs."""
    mapping = {
        "unmasked": ("outputs/e10_casetext_only_predictions.csv", "llama31_pred"),
        "m3": ("outputs/masked_llama31_m3_predictions.csv", "masked_llama31_pred"),
        "facts": ("outputs/e10_facts_only_predictions.csv", "llama31_pred"),
    }
    out = {}
    for reg, (csv_rel, col) in mapping.items():
        p = Path(csv_rel)
        if not p.exists():
            continue
        edf = pd.read_csv(p).set_index("document_id")
        raw_s = edf.loc[test_doc_ids, col].astype(str)
        out[reg] = raw_s.apply(lambda s: int(PRED_RE.search(s).group(1)) if PRED_RE.search(s) else 0).to_numpy()
    return out


class ChunkedInLegalBERT(nn.Module):
    """Hierarchical mean-pooled InLegalBERT over up to K x 512-token chunks."""

    def __init__(self, model_name: str = MODEL_NAME, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, chunk_mask: torch.Tensor) -> torch.Tensor:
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
    """Tokenize into active non-overlapping 512-token chunks (slices inactive trailing chunks)."""
    B = len(texts)
    pad_id = tokenizer.pad_token_id or 0
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    inner = chunk_len - 2

    ids_all = torch.full((B, max_chunks, chunk_len), pad_id, dtype=torch.long)
    mask_all = torch.zeros((B, max_chunks, chunk_len), dtype=torch.long)
    chunk_mask = torch.zeros((B, max_chunks), dtype=torch.long)

    max_active_k = 1
    for b_idx, text in enumerate(texts):
        toks = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=max_chunks * inner)
        if not toks:
            toks = [pad_id]
        n_chunks = min(max_chunks, max(1, (len(toks) + inner - 1) // inner))
        max_active_k = max(max_active_k, n_chunks)
        for k in range(n_chunks):
            seg = [cls_id] + toks[k * inner : (k + 1) * inner] + [sep_id]
            L = len(seg)
            ids_all[b_idx, k, :L] = torch.tensor(seg, dtype=torch.long)
            mask_all[b_idx, k, :L] = 1
            chunk_mask[b_idx, k] = 1
    return ids_all[:, :max_active_k, :], mask_all[:, :max_active_k, :], chunk_mask[:, :max_active_k]


def train_eval_512_split(
    texts: list[str],
    y: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    seed_everything(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
    tr_loader = DataLoader(base_ilb.TextDataset([texts[i] for i in tr_idx], y[tr_idx]), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(base_ilb.TextDataset([texts[i] for i in va_idx], y[va_idx]), batch_size=batch_size * 2, shuffle=False)
    te_loader = DataLoader(base_ilb.TextDataset([texts[i] for i in te_idx], y[te_idx]), batch_size=batch_size * 2, shuffle=False)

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
    out_probs = []
    for loader in (va_loader, te_loader):
        buf = []
        with torch.no_grad():
            for b_txt, _ in loader:
                enc = tokenizer(list(b_txt), padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(**enc).logits
                buf.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        out_probs.append(np.concatenate(buf))

    del model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return out_probs[0], out_probs[1]


def train_eval_longctx_split(
    texts: list[str],
    y: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray | None,
    seed: int,
    max_chunks: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray | None]:
    seed_everything(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = ChunkedInLegalBERT(MODEL_NAME).to(device)
    tr_loader = DataLoader(base_ilb.TextDataset([texts[i] for i in tr_idx], y[tr_idx]), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(base_ilb.TextDataset([texts[i] for i in va_idx], y[va_idx]), batch_size=batch_size * 2, shuffle=False)
    te_loader = (
        DataLoader(base_ilb.TextDataset([texts[i] for i in te_idx], y[te_idx]), batch_size=batch_size * 2, shuffle=False)
        if te_idx is not None
        else None
    )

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

    def _infer(loader):
        buf = []
        with torch.no_grad():
            for b_txt, _ in loader:
                ids, mask, cmask = tokenize_chunked_batch(tokenizer, list(b_txt), max_chunks=max_chunks)
                ids, mask, cmask = ids.to(device), mask.to(device), cmask.to(device)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(ids, mask, cmask)
                buf.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(buf)

    p_va = _infer(va_loader)
    p_te = _infer(te_loader) if te_loader is not None else None

    del model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return p_va, p_te


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["prep", "chrono_512", "chrono_longctx_and_cv_m3"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-chunks", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/step6_out")
    args = parser.parse_args()

    os.chdir(Path(__file__).resolve().parent)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "prep":
        print("=== Pre-downloading NyayaRAG archives and InLegalBERT once ===", flush=True)
        e10.ensure_aux_zips(Path("data"))
        _ = base_ilb.load_facts_map()
        _ = AutoTokenizer.from_pretrained(MODEL_NAME)
        _ = AutoModel.from_pretrained(MODEL_NAME)
        _ = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
        print("Prep complete.", flush=True)
        return

    df_bin, text_map, y, years = load_binary_texts_with_years()
    tr_idx = np.where(years <= 2005)[0]
    va_idx = np.where((years >= 2006) & (years <= 2012))[0]
    te_idx = np.where(years >= 2013)[0]
    pi_tr = float(y[tr_idx].mean())
    pi_va = float(y[va_idx].mean())
    pi_te = float(y[te_idx].mean())
    test_doc_ids = df_bin.iloc[te_idx]["document_id"].astype(str).tolist()
    e10_te = load_e10_test_preds(test_doc_ids)

    print(
        f"Chrono split: train<=2005 n={len(tr_idx)} (pi={pi_tr:.4f}) | "
        f"val 06-12 n={len(va_idx)} (pi={pi_va:.4f}) | test>=2013 n={len(te_idx)} (pi={pi_te:.4f})",
        flush=True,
    )

    if args.mode == "chrono_512":
        pred_df = pd.DataFrame({"document_id": test_doc_ids, "y_true": y[te_idx]})
        summary = {
            "split": {"n_train": len(tr_idx), "n_val": len(va_idx), "n_test": len(te_idx), "pi_tr": round(pi_tr, 4), "pi_val": round(pi_va, 4), "pi_test": round(pi_te, 4)},
            "seeds": args.seeds,
            "regimes": {},
        }
        for reg in ("unmasked", "m3", "facts"):
            print(f"\n=== Chrono 512-tok InLegalBERT: {reg} ===", flush=True)
            per_seed = {}
            for sd in args.seeds:
                p_va, p_te = train_eval_512_split(text_map[reg], y, tr_idx, va_idx, te_idx, seed=sd, epochs=args.epochs, batch_size=16, device=device)
                p_te_adj = bayes_prior_adjust(p_te, pi_tr, pi_va)
                pred_df[f"prob_{reg}_s{sd}"] = p_te
                pred_df[f"prob_{reg}_valprior_s{sd}"] = p_te_adj
                m_raw = full_prob_metrics(y[te_idx], p_te)
                m_adj = full_prob_metrics(y[te_idx], p_te_adj)
                m_va = full_prob_metrics(y[va_idx], p_va)
                entry = {"val_raw": m_va, "test_unadjusted": m_raw, "test_val_prior_adjusted": m_adj}
                if reg in e10_te:
                    entry["mcnemar_unadj_vs_e10"] = mcnemar_exact(y[te_idx], (p_te >= 0.5).astype(int), e10_te[reg])
                    entry["mcnemar_valprior_vs_e10"] = mcnemar_exact(y[te_idx], (p_te_adj >= 0.5).astype(int), e10_te[reg])
                per_seed[str(sd)] = entry
                print(
                    f"  [{reg} seed={sd}] unadj acc={m_raw['acc']:.2f}% bal={m_raw['bal_acc']:.2f}% auroc={m_raw['auroc']:.4f} | "
                    f"val-prior acc={m_adj['acc']:.2f}% bal={m_adj['bal_acc']:.2f}%",
                    flush=True,
                )

            def _agg(key_block: str, metric: str):
                vals = [per_seed[str(s)][key_block][metric] for s in args.seeds]
                return round(float(np.mean(vals)), 4 if metric in ("auroc", "brier", "ece15", "aece15") else 2), round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4 if metric in ("auroc", "brier", "ece15", "aece15") else 2)

            summary["regimes"][reg] = {
                "per_seed": per_seed,
                "mean_sd_unadjusted": {k: _agg("test_unadjusted", k) for k in ("acc", "bal_acc", "macro_f1", "auroc", "brier", "ece15", "aece15")},
                "mean_sd_val_prior": {k: _agg("test_val_prior_adjusted", k) for k in ("acc", "bal_acc", "macro_f1", "auroc", "brier", "ece15", "aece15")},
            }

        pred_df.to_csv(out_dir / "inlegalbert_chrono_512_predictions.csv", index=False)
        (out_dir / "inlegalbert_chrono_512_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== CHRONO 512 SUMMARY ===")
        print(json.dumps(summary, indent=2))
        return

    # Mode: chrono_longctx_and_cv_m3
    # Part A: Chronological 1,536-tok Chunked InLegalBERT (seed 42) across unmasked, m3, facts
    pred_chrono = pd.DataFrame({"document_id": test_doc_ids, "y_true": y[te_idx]})
    chrono_lc_sum = {
        "seed": args.seed,
        "max_tokens": args.max_chunks * 512,
        "split": {"n_train": len(tr_idx), "n_val": len(va_idx), "n_test": len(te_idx), "pi_tr": round(pi_tr, 4), "pi_val": round(pi_va, 4), "pi_test": round(pi_te, 4)},
        "regimes": {},
    }
    for reg in ("unmasked", "m3", "facts"):
        print(f"\n=== Chrono LongCtx (1,536-tok) InLegalBERT: {reg} ===", flush=True)
        p_va, p_te = train_eval_longctx_split(text_map[reg], y, tr_idx, va_idx, te_idx, seed=args.seed, max_chunks=args.max_chunks, epochs=args.epochs, batch_size=6, device=device)
        assert p_te is not None
        p_te_adj = bayes_prior_adjust(p_te, pi_tr, pi_va)
        pred_chrono[f"prob_longctx_{reg}"] = p_te
        pred_chrono[f"prob_longctx_{reg}_valprior"] = p_te_adj
        m_raw = full_prob_metrics(y[te_idx], p_te)
        m_adj = full_prob_metrics(y[te_idx], p_te_adj)
        entry = {"val_raw": full_prob_metrics(y[va_idx], p_va), "test_unadjusted": m_raw, "test_val_prior_adjusted": m_adj}
        if reg in e10_te:
            entry["mcnemar_unadj_vs_e10"] = mcnemar_exact(y[te_idx], (p_te >= 0.5).astype(int), e10_te[reg])
            entry["mcnemar_valprior_vs_e10"] = mcnemar_exact(y[te_idx], (p_te_adj >= 0.5).astype(int), e10_te[reg])
        chrono_lc_sum["regimes"][reg] = entry
        print(
            f"  [LongCtx {reg}] unadj acc={m_raw['acc']:.2f}% bal={m_raw['bal_acc']:.2f}% auroc={m_raw['auroc']:.4f} | "
            f"val-prior acc={m_adj['acc']:.2f}% bal={m_adj['bal_acc']:.2f}%",
            flush=True,
        )
    pred_chrono.to_csv(out_dir / "inlegalbert_chrono_longctx_predictions.csv", index=False)
    (out_dir / "inlegalbert_chrono_longctx_summary.json").write_text(json.dumps(chrono_lc_sum, indent=2), encoding="utf-8")

    # Part B: 5-fold CV (n=4,770, seed 42) of 1,536-tok Chunked InLegalBERT on M3
    print("\n=== 5-Fold CV LongCtx (1,536-tok) InLegalBERT on M3 (n = 4,770) ===", flush=True)
    oof_m3 = np.zeros(len(y), dtype=np.float32)
    fold_accs = []
    for fold_idx, (f_tr, f_va) in enumerate(base_ilb.stratified_kfold_indices(y, k=5, seed=args.seed)):
        p_va, _ = train_eval_longctx_split(
            text_map["m3"], y, f_tr, f_va, None,
            seed=args.seed * 100 + fold_idx, max_chunks=args.max_chunks, epochs=args.epochs, batch_size=8, device=device,
        )
        oof_m3[f_va] = p_va
        f_acc = float(((p_va >= 0.5).astype(int) == y[f_va]).mean() * 100.0)
        fold_accs.append(round(f_acc, 2))
        print(f"  [LongCtx M3 fold={fold_idx}] acc={f_acc:.2f}%", flush=True)

    m3_cv_metrics = full_prob_metrics(y, oof_m3)
    m3_cv_metrics["fold_accs"] = fold_accs
    m3_cv_metrics["max_tokens"] = args.max_chunks * 512
    pd.DataFrame({"document_id": df_bin["document_id"], "y_true": y, "prob_longctx_m3": oof_m3}).to_csv(
        out_dir / "inlegalbert_longctx_m3_predictions.csv", index=False
    )
    (out_dir / "inlegalbert_longctx_m3_summary.json").write_text(json.dumps(m3_cv_metrics, indent=2), encoding="utf-8")
    print("\n=== 5-FOLD LONGCTX M3 SUMMARY ===")
    print(json.dumps(m3_cv_metrics, indent=2))


if __name__ == "__main__":
    main()
