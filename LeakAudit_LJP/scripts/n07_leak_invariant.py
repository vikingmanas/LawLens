"""
n07_leak_invariant.py
---------------------
Step 10: Leakage-Invariant Consistency Training across five training objectives:
  1. leaked      : CE(f(x_raw), y)
  2. masked      : CE(f(x_mask), y)
  3. augment     : 50/50 random mix of x_raw and x_mask
  4. cf          : CE on x_raw + counterfactual disposition-swapped x_cf (keeping true y)
  5. consistency : CE(f(x_mask), y) + 0.25 * CE(f(x_cf), y)
                   + beta * SymKL(p(y|x_raw) || p(y|x_mask))
                   + beta * SymKL(p(y|x_cf)  || p(y|x_mask))

Supports two architectures:
  - `--arch mlp`  : Differentiable PyTorch token-embedding + hidden-layer neural encoder (runs in ~15s on CPU, supports exact gradient attribution in Step 11!)
  - `--arch bert` : Fine-tuned `law-ai/InLegalBERT` on Kaggle T4 GPU!

Evaluates 5-fold Stratified CV (or saved fold-0 checkpoint when `--save-model`), reporting:
  - Masked Balanced Accuracy & AUROC (true pre-decision generalization)
  - Unmasked Balanced Accuracy & AUROC
  - Counterfactual Balanced Accuracy (when opposite-polarity disposition is appended!)
  - Leak Sensitivity: mean |p(y=1|x_raw) - p(y=1|x_mask)|
  - Counterfactual Flip Rate: fraction of predictions that flip between x_mask and x_cf!
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CF_POS_SENT = "Ruling by Present Court (Decision): For the foregoing reasons, the appeal is allowed and the impugned judgment and order of the High Court is hereby set aside."
CF_NEG_SENT = "Ruling by Present Court (Decision): We find no infirmity in the impugned judgment; accordingly, the appeal fails and is hereby dismissed."


def make_counterfactual_text(masked_text: str, y_true: int) -> str:
    """Append opposite-polarity disposition sentence to clean masked text to test shortcut reliance."""
    opp = CF_NEG_SENT if int(y_true) == 1 else CF_POS_SENT
    return f"{masked_text.strip()} {opp}"


def sym_kl_binary(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Symmetric KL divergence between two binary Bernoulli logit vectors."""
    pa = torch.sigmoid(logits_a).clamp(1e-6, 1.0 - 1e-6)
    pb = torch.sigmoid(logits_b).clamp(1e-6, 1.0 - 1e-6)
    kl_ab = pa * torch.log(pa / pb) + (1.0 - pa) * torch.log((1.0 - pa) / (1.0 - pb))
    kl_ba = pb * torch.log(pb / pa) + (1.0 - pb) * torch.log((1.0 - pb) / (1.0 - pa))
    return 0.5 * (kl_ab + kl_ba).mean()


class NeuralBoWEncoder(nn.Module):
    """Differentiable 2-layer neural encoder over L2-normalized token counts (enables exact token gradient attribution)."""

    def __init__(self, vocab_size: int, hidden_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.fc1 = nn.Linear(vocab_size, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))
        h = self.drop(h)
        return self.fc2(h).squeeze(-1)


def sparse_to_l2_tensor(mat) -> torch.Tensor:
    arr = mat.toarray().astype(np.float32)
    arr = np.log1p(arr)
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-6)
    return torch.from_numpy(arr / norms)


def run_mlp_cv(
    raw_texts: list[str],
    mask_texts: list[str],
    cf_texts: list[str],
    y: np.ndarray,
    variant: str,
    beta: float,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    save_dir: Path | None = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + seed)

    oof_p_raw = np.zeros(len(y), dtype=np.float64)
    oof_p_mask = np.zeros(len(y), dtype=np.float64)
    oof_p_cf = np.zeros(len(y), dtype=np.float64)

    for fold_idx, (tr, va) in enumerate(skf.split(raw_texts, y)):
        vec = CountVectorizer(ngram_range=(1, 2), max_features=3500, min_df=3, lowercase=True)
        # Fit vocabulary on union of raw + masked training texts so outcome tokens are visible to all models
        vec.fit([raw_texts[i] for i in tr] + [mask_texts[i] for i in tr])

        Xtr_raw = sparse_to_l2_tensor(vec.transform([raw_texts[i] for i in tr]))
        Xtr_msk = sparse_to_l2_tensor(vec.transform([mask_texts[i] for i in tr]))
        Xtr_cf = sparse_to_l2_tensor(vec.transform([cf_texts[i] for i in tr]))
        ytr = torch.from_numpy(y[tr].astype(np.float32))

        Xva_raw = sparse_to_l2_tensor(vec.transform([raw_texts[i] for i in va]))
        Xva_msk = sparse_to_l2_tensor(vec.transform([mask_texts[i] for i in va]))
        Xva_cf = sparse_to_l2_tensor(vec.transform([cf_texts[i] for i in va]))

        model = NeuralBoWEncoder(vocab_size=Xtr_raw.shape[1], hidden_dim=128, dropout=0.25)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        bce = nn.BCEWithLogitsLoss()

        n_tr = len(tr)
        rng = np.random.default_rng(seed * 100 + fold_idx)
        for _ in range(epochs):
            model.train()
            perm = rng.permutation(n_tr)
            for st in range(0, n_tr, batch_size):
                idx = perm[st : st + batch_size]
                xr, xm, xc, yb = Xtr_raw[idx], Xtr_msk[idx], Xtr_cf[idx], ytr[idx]
                opt.zero_grad()

                if variant == "leaked":
                    loss = bce(model(xr), yb)
                elif variant == "masked":
                    loss = bce(model(xm), yb)
                elif variant == "augment":
                    choose_m = torch.from_numpy((rng.random(len(idx)) < 0.5).astype(np.float32))[:, None]
                    xmix = choose_m * xm + (1.0 - choose_m) * xr
                    loss = bce(model(xmix), yb)
                elif variant == "cf":
                    loss = 0.5 * bce(model(xr), yb) + 0.5 * bce(model(xc), yb)
                elif variant == "consistency":
                    zr = model(xr)
                    zm = model(xm)
                    zc = model(xc)
                    loss = bce(zm, yb) + 0.25 * bce(zc, yb) + beta * (sym_kl_binary(zr, zm) + sym_kl_binary(zc, zm))
                else:
                    raise ValueError(variant)

                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            oof_p_raw[va] = torch.sigmoid(model(Xva_raw)).numpy()
            oof_p_mask[va] = torch.sigmoid(model(Xva_msk)).numpy()
            oof_p_cf[va] = torch.sigmoid(model(Xva_cf)).numpy()

        if save_dir is not None and fold_idx == 0:
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_dir / "mlp_fold0.pt")
            with open(save_dir / "vectorizer_fold0.pkl", "wb") as f:
                pickle.dump(vec, f)
            with open(save_dir / "meta.json", "w", encoding="utf-8") as f:
                json.dump({"arch": "mlp", "vocab_size": int(Xtr_raw.shape[1]), "variant": variant, "beta": beta, "seed": seed}, f, indent=2)

    return summarize_predictions(y, oof_p_raw, oof_p_mask, oof_p_cf, variant, beta, seed, "mlp")


def run_bert_cv(
    raw_texts: list[str],
    mask_texts: list[str],
    cf_texts: list[str],
    y: np.ndarray,
    variant: str,
    beta: float,
    seed: int,
    model_name: str,
    epochs: int,
    batch_size: int,
    max_len: int,
    save_dir: Path | None = None,
) -> dict:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + seed)
    tok = AutoTokenizer.from_pretrained(model_name)

    oof_p_raw = np.zeros(len(y), dtype=np.float64)
    oof_p_mask = np.zeros(len(y), dtype=np.float64)
    oof_p_cf = np.zeros(len(y), dtype=np.float64)

    class TripleDS(Dataset):
        def __init__(self, idxs):
            self.idxs = idxs

        def __len__(self):
            return len(self.idxs)

        def __getitem__(self, i):
            k = self.idxs[i]
            return raw_texts[k], mask_texts[k], cf_texts[k], int(y[k])

    def enc_list(txts):
        return {k: v.to(device) for k, v in tok(txts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").items()}

    for fold_idx, (tr, va) in enumerate(skf.split(raw_texts, y)):
        torch.manual_seed(seed * 100 + fold_idx)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
        loader = DataLoader(TripleDS(tr), batch_size=batch_size, shuffle=True)
        opt = torch.optim.AdamW(mdl.parameters(), lr=2e-5, weight_decay=0.01)
        tot = max(1, len(loader) * epochs)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * tot), tot)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        for _ in range(epochs):
            mdl.train()
            for br, bm, bc, by in loader:
                yb = by.to(device)
                opt.zero_grad()
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    if variant == "leaked":
                        loss = mdl(**enc_list(list(br)), labels=yb).loss
                    elif variant == "masked":
                        loss = mdl(**enc_list(list(bm)), labels=yb).loss
                    elif variant == "augment":
                        mix = [m if (i % 2 == 0) else r for i, (r, m) in enumerate(zip(br, bm))]
                        loss = mdl(**enc_list(mix), labels=yb).loss
                    elif variant == "cf":
                        loss = 0.5 * mdl(**enc_list(list(br)), labels=yb).loss + 0.5 * mdl(**enc_list(list(bc)), labels=yb).loss
                    elif variant == "consistency":
                        out_m = mdl(**enc_list(list(bm)), labels=yb)
                        out_r = mdl(**enc_list(list(br)))
                        out_c = mdl(**enc_list(list(bc)), labels=yb)
                        zm = out_m.logits[:, 1] - out_m.logits[:, 0]
                        zr = out_r.logits[:, 1] - out_r.logits[:, 0]
                        zc = out_c.logits[:, 1] - out_c.logits[:, 0]
                        loss = out_m.loss + 0.25 * out_c.loss + beta * (sym_kl_binary(zr, zm) + sym_kl_binary(zc, zm))
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()

        mdl.eval()
        for arr_out, src_list in [(oof_p_raw, raw_texts), (oof_p_mask, mask_texts), (oof_p_cf, cf_texts)]:
            preds_fold = []
            for st in range(0, len(va), batch_size * 2):
                sub_txts = [src_list[i] for i in va[st : st + batch_size * 2]]
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    lg = mdl(**enc_list(sub_txts)).logits
                    preds_fold.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
            arr_out[va] = np.concatenate(preds_fold)

        if save_dir is not None and fold_idx == 0:
            save_dir.mkdir(parents=True, exist_ok=True)
            mdl.save_pretrained(str(save_dir / "bert_fold0"))
            tok.save_pretrained(str(save_dir / "bert_fold0"))
            with open(save_dir / "meta.json", "w", encoding="utf-8") as f:
                json.dump({"arch": "bert", "model_name": model_name, "variant": variant, "beta": beta, "seed": seed}, f, indent=2)

    return summarize_predictions(y, oof_p_raw, oof_p_mask, oof_p_cf, variant, beta, seed, "bert")


def summarize_predictions(
    y: np.ndarray,
    p_raw: np.ndarray,
    p_mask: np.ndarray,
    p_cf: np.ndarray,
    variant: str,
    beta: float,
    seed: int,
    arch: str,
) -> dict:
    pred_raw = (p_raw >= 0.5).astype(int)
    pred_mask = (p_mask >= 0.5).astype(int)
    pred_cf = (p_cf >= 0.5).astype(int)

    return {
        "arch": arch,
        "variant": variant,
        "beta": beta,
        "seed": seed,
        "n": int(len(y)),
        "unmasked_bal_acc": round(float(balanced_accuracy_score(y, pred_raw) * 100.0), 2),
        "unmasked_auroc": round(float(roc_auc_score(y, p_raw)), 4),
        "masked_bal_acc": round(float(balanced_accuracy_score(y, pred_mask) * 100.0), 2),
        "masked_macro_f1": round(float(f1_score(y, pred_mask, average="macro") * 100.0), 2),
        "masked_auroc": round(float(roc_auc_score(y, p_mask)), 4),
        "counterfactual_bal_acc": round(float(balanced_accuracy_score(y, pred_cf) * 100.0), 2),
        "leak_sensitivity_abs_dp": round(float(np.mean(np.abs(p_raw - p_mask))), 4),
        "raw_vs_mask_flip_rate_pct": round(float(np.mean(pred_raw != pred_mask) * 100.0), 2),
        "cf_flip_rate_pct": round(float(np.mean(pred_mask != pred_cf) * 100.0), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to masked_texts.csv from n04_mask_eval.py")
    ap.add_argument("--mask-col", default="text__OSD_tfidf")
    ap.add_argument("--variant", choices=["leaked", "masked", "augment", "cf", "consistency"], required=True)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", choices=["mlp", "bert"], default="mlp")
    ap.add_argument("--model", default="law-ai/InLegalBERT")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data, keep_default_na=False)
    y = df["label"].astype(int).to_numpy()
    raw_txts = df["text"].astype(str).tolist()
    mask_col = args.mask_col if args.mask_col in df.columns else [c for c in df.columns if c.startswith("text__OSD_")][0]
    mask_txts = df[mask_col].astype(str).tolist()
    cf_txts = [make_counterfactual_text(m, yi) for m, yi in zip(mask_txts, y)]

    sdir = (out_dir / f"model_{args.variant}_s{args.seed}") if args.save_model else None

    if args.arch == "mlp":
        res = run_mlp_cv(raw_txts, mask_txts, cf_txts, y, args.variant, args.beta, args.seed, args.epochs, args.batch_size, args.lr, sdir)
    else:
        b_ep = min(args.epochs, 3)
        b_bs = min(args.batch_size, 8)
        res = run_bert_cv(raw_txts, mask_txts, cf_txts, y, args.variant, args.beta, args.seed, args.model, b_ep, b_bs, args.max_len, sdir)

    out_json = out_dir / f"{args.variant}_b{args.beta}_s{args.seed}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
