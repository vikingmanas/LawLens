"""
n03_train_osd.py
----------------
Step 7: Train the learned Outcome-Sentence Detector (`tfidf` on CPU + optional
`--bert` `law-ai/InLegalBERT` on GPU) on `pool.csv` + `llm_labels.csv` (excluding
any `sent_id` present in `--gold`), and evaluate `rules`, `llm_teacher`, `tfidf_hybrid`,
and `bert_hybrid` on the held-out gold/evaluation set!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from leakaudit.core import DispositionKB, OutcomeSentenceDetector  # noqa: E402


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict:
    out = {
        "n": int(len(y_true)),
        "positives": int(np.sum(y_true == 1)),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }
    if y_prob is not None and len(np.unique(y_true)) == 2:
        out["auroc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--llm", required=True)
    ap.add_argument("--gold", default=None, help="Path to gold_filled_consensus.csv (optional during smoke/dev)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bert", action="store_true", help="Also fine-tune law-ai/InLegalBERT OSD")
    ap.add_argument("--model", default="law-ai/InLegalBERT")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()

    out_dir = Path(args.out)
    model_dir = out_dir / "osd_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    pool_df = pd.read_csv(args.pool)
    llm_df = pd.read_csv(args.llm)
    merged = pool_df.merge(llm_df[["sent_id", "llm_reveals"]], on="sent_id", how="inner")

    gold_df = None
    if args.gold and Path(args.gold).exists():
        gdf = pd.read_csv(args.gold)
        if "consensus_reveals" in gdf.columns and gdf["consensus_reveals"].astype(str).str.strip().ne("").all():
            gold_df = pool_df.merge(gdf[["sent_id", "consensus_reveals"]], on="sent_id", how="inner")

    if gold_df is not None and len(gold_df) >= 50:
        gold_ids = set(gold_df["sent_id"])
        train_df = merged[~merged["sent_id"].isin(gold_ids)].copy().reset_index(drop=True)
        eval_df = gold_df.copy().reset_index(drop=True)
        y_eval = eval_df["consensus_reveals"].astype(int).to_numpy()
        eval_source = "human_gold_consensus"
    else:
        # Strict document-disjoint 80/20 split on silver labels so evaluation has zero document overlap
        uniq_docs = merged["doc_id"].unique()
        rng = np.random.default_rng(42)
        rng.shuffle(uniq_docs)
        n_val_docs = max(1, int(0.20 * len(uniq_docs)))
        val_docs = set(uniq_docs[:n_val_docs])
        train_df = merged[~merged["doc_id"].isin(val_docs)].copy().reset_index(drop=True)
        eval_df = merged[merged["doc_id"].isin(val_docs)].copy().reset_index(drop=True)
        y_eval = eval_df["llm_reveals"].astype(int).to_numpy()
        eval_source = "doc_disjoint_heldout_silver"

    y_train = train_df["llm_reveals"].astype(int).to_numpy()
    tr_recs = train_df.to_dict("records")
    ev_recs = eval_df.to_dict("records")

    kb = DispositionKB()

    # 1. Rules baseline
    det_rules = OutcomeSentenceDetector(mode="rules", kb=kb, model_dir=model_dir)
    p_rules = det_rules.predict_sentences(ev_recs)

    # 2. Train TF-IDF + meta hybrid OSD
    det_tfidf = OutcomeSentenceDetector(mode="tfidf", kb=kb, model_dir=model_dir)
    det_tfidf.fit_tfidf(tr_recs, y_train, save_dir=model_dir)
    prob_tfidf = det_tfidf.predict_proba_sentences(ev_recs)
    pred_tfidf = (prob_tfidf >= det_tfidf.tfidf_thresh).astype(int)

    results = {
        "eval_source": eval_source,
        "n_train_sentences": int(len(train_df)),
        "n_eval_sentences": int(len(eval_df)),
        "rules_only": metrics_dict(y_eval, p_rules),
        "tfidf_hybrid": metrics_dict(y_eval, pred_tfidf, prob_tfidf),
    }

    # Also copy trained TF-IDF model to default results/osd_models so CLI picks it up automatically
    default_mdir = ROOT / "results" / "osd_models"
    default_mdir.mkdir(parents=True, exist_ok=True)
    import shutil

    src_pkl = (model_dir / "osd_tfidf.pkl").resolve()
    dst_pkl = (default_mdir / "osd_tfidf.pkl").resolve()
    if src_pkl != dst_pkl:
        shutil.copyfile(src_pkl, dst_pkl)

    # 3. Optional InLegalBERT fine-tuning
    if args.bert:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(args.model)
        mdl = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)

        class SentDS(Dataset):
            def __init__(self, txts, lbls):
                self.txts = txts
                self.lbls = lbls

            def __len__(self):
                return len(self.txts)

            def __getitem__(self, i):
                return self.txts[i], int(self.lbls[i])

        def collate(batch):
            enc = tok([b[0] for b in batch], padding=True, truncation=True, max_length=160, return_tensors="pt")
            return enc, torch.tensor([b[1] for b in batch], dtype=torch.long)

        loader = DataLoader(SentDS([r["sentence"] for r in tr_recs], y_train), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
        opt = torch.optim.AdamW(mdl.parameters(), lr=args.lr, weight_decay=0.01)
        tot_steps = max(1, len(loader) * args.epochs)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * tot_steps), tot_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        for _ in range(args.epochs):
            mdl.train()
            for enc, yb in loader:
                enc = {k: v.to(device) for k, v in enc.items()}
                yb = yb.to(device)
                opt.zero_grad()
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    loss = mdl(**enc, labels=yb).loss
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()

        bert_save = model_dir / "osd_bert"
        bert_save.mkdir(parents=True, exist_ok=True)
        mdl.save_pretrained(str(bert_save))
        tok.save_pretrained(str(bert_save))

        det_bert = OutcomeSentenceDetector(mode="bert", kb=kb, model_dir=model_dir)
        prob_bert = det_bert.predict_proba_sentences(ev_recs)
        pred_bert = (prob_bert >= det_bert.bert_thresh).astype(int)
        results["bert_hybrid"] = metrics_dict(y_eval, pred_bert, prob_bert)

    with open(out_dir / "osd_eval.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
