"""
n06_attribution.py
------------------
Step 11: Token-level Input x Gradient / Integrated-Gradients attribution analysis
computing the Saliency Attribution Ratio (SAR):
  SAR(x) = (mean |attr| per token in OSD-flagged outcome sentences)
           / (mean |attr| per token in non-outcome pre-decision sentences)

Works for both saved `--arch mlp` checkpoints (`mlp_fold0.pt`) and `--arch bert`
checkpoints (`bert_fold0/`) produced by `n07_leak_invariant.py --save-model`.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from leakaudit.core import DispositionKB, OutcomeSentenceDetector, split_legal_sentences  # noqa: E402
from scripts.n07_leak_invariant import NeuralBoWEncoder, sparse_to_l2_tensor  # noqa: E402


def compute_sar_mlp(model_dir: Path, texts: list[str], det: OutcomeSentenceDetector) -> list[float]:
    with open(model_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(model_dir / "vectorizer_fold0.pkl", "rb") as f:
        vec = pickle.load(f)

    model = NeuralBoWEncoder(vocab_size=int(meta["vocab_size"]), hidden_dim=128, dropout=0.0)
    model.load_state_dict(torch.load(model_dir / "mlp_fold0.pt", map_location="cpu", weights_only=True))
    model.eval()

    vocab = vec.vocabulary_
    tok_re = re.compile(r"(?u)\b\w\w+\b")

    sars = []
    for txt in texts:
        sents = split_legal_sentences(txt)
        if len(sents) < 2:
            continue
        flags = det.predict_sentences(sents)
        if not np.any(flags == 1) or not np.any(flags == 0):
            continue

        x = sparse_to_l2_tensor(vec.transform([txt]))
        # Integrated gradients along 8 interpolation steps from zero baseline
        grads_acc = torch.zeros_like(x)
        steps = 8
        for k in range(1, steps + 1):
            xk = (x * (k / steps)).detach().requires_grad_(True)
            logit = model(xk).sum()
            logit.backward()
            grads_acc += xk.grad.detach()
        ig = (x * (grads_acc / steps)).abs().squeeze(0).numpy()

        out_scores, pre_scores = [], []
        for s_obj, fl in zip(sents, flags):
            words = tok_re.findall(s_obj["sentence"].lower())
            feats = list(words) + [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
            vals = [float(ig[vocab[ft]]) for ft in feats if ft in vocab]
            if not vals:
                continue
            if fl == 1 or s_obj["section"].lower() in ("ruling by present court (decision)", "conclusion"):
                out_scores.extend(vals)
            else:
                pre_scores.extend(vals)

        if out_scores and pre_scores and np.mean(pre_scores) > 1e-9:
            sars.append(float(np.mean(out_scores) / np.mean(pre_scores)))
    return sars


def compute_sar_bert(model_dir: Path, texts: list[str], det: OutcomeSentenceDetector) -> list[float]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(model_dir / "bert_fold0"))
    mdl = AutoModelForSequenceClassification.from_pretrained(str(model_dir / "bert_fold0")).to(device)
    mdl.eval()
    emb_layer = mdl.get_input_embeddings()

    sars = []
    for txt in texts:
        sents = split_legal_sentences(txt)
        if len(sents) < 2:
            continue
        flags = det.predict_sentences(sents)
        if not np.any(flags == 1) or not np.any(flags == 0):
            continue

        out_txt = " ".join(s["sentence"] for s, fl in zip(sents, flags) if fl == 1)
        out_subtokens = set(tok.tokenize(out_txt.lower()))
        enc = tok(txt, truncation=True, max_length=384, return_tensors="pt").to(device)
        input_ids = enc["input_ids"]
        embeds = emb_layer(input_ids).detach().requires_grad_(True)
        logits = mdl(inputs_embeds=embeds, attention_mask=enc["attention_mask"]).logits
        diff = (logits[0, 1] - logits[0, 0])
        diff.backward()
        sal = (embeds * embeds.grad).abs().sum(dim=-1).squeeze(0).detach().cpu().numpy()
        toks = tok.convert_ids_to_tokens(input_ids.squeeze(0).tolist())

        out_v, pre_v = [], []
        for tk, sv in zip(toks, sal):
            if tk in ("[CLS]", "[SEP]", "[PAD]"):
                continue
            if tk.lower() in out_subtokens:
                out_v.append(float(sv))
            else:
                pre_v.append(float(sv))
        if out_v and pre_v and np.mean(pre_v) > 1e-9:
            sars.append(float(np.mean(out_v) / np.mean(pre_v)))
    return sars


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--scorer", choices=["rules", "tfidf", "bert"], default="tfidf")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mdir = Path(args.model_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data, keep_default_na=False)
    rng = np.random.default_rng(args.seed)
    sub_idx = rng.choice(len(df), size=min(args.n, len(df)), replace=False)
    texts = df.iloc[sub_idx]["text"].astype(str).tolist()

    det = OutcomeSentenceDetector(mode=args.scorer)
    with open(mdir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    sars = compute_sar_mlp(mdir, texts, det) if meta["arch"] == "mlp" else compute_sar_bert(mdir, texts, det)
    arr = np.array(sars, dtype=np.float64)
    summary = {
        "variant": meta["variant"],
        "arch": meta["arch"],
        "n_evaluated_with_mixed_sents": int(len(arr)),
        "median_sar": round(float(np.median(arr)), 4) if len(arr) else 0.0,
        "iqr_25_75": [round(float(np.percentile(arr, 25)), 4), round(float(np.percentile(arr, 75)), 4)] if len(arr) else [0.0, 0.0],
        "mean_sar": round(float(np.mean(arr)), 4) if len(arr) else 0.0,
        "pct_sar_gt_1_5": round(float(np.mean(arr > 1.5) * 100.0), 2) if len(arr) else 0.0,
    }
    with open(out_dir / "sar_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame({"sar": arr}).to_csv(out_dir / "sar_values.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
