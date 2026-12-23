"""
n04_mask_eval.py
----------------
Step 8: Compare masking strategies (`unmasked`, `header_only`, `length_control`,
`OSD_rules`, `OSD_tfidf`, `OSD_bert`) on a dataset, saving `masked_texts.csv`
and `mask_comparison.csv` / `mask_comparison.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from leakaudit.core import (  # noqa: E402
    DispositionKB,
    OutcomeSentenceDetector,
    eval_converged_tfidf_probe,
    load_dataset,
    mask_document,
    mask_documents_batch,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--scorers", nargs="+", default=["rules", "tfidf"], choices=["rules", "tfidf", "bert"])
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.dataset)
    if args.limit and len(df) > args.limit:
        df = df.iloc[: args.limit].copy().reset_index(drop=True)

    kb = DispositionKB()
    y = df["label"].to_numpy()
    raw_texts = df["text"].astype(str).tolist()
    strat_osd = "osd" if args.dataset.startswith("nyayarag") else "osd_sent"

    out_texts_df = pd.DataFrame(
        {
            "id": df["id"],
            "label": y,
            "year": df["year"] if "year" in df.columns else -1,
            "text": raw_texts,
        }
    )
    if "pre_ruling" in df.columns:
        out_texts_df["pre_ruling"] = df["pre_ruling"]

    comp_rows = []

    def eval_variant(vname: str, texts: list[str], pre_rets: list[float], doc_leak_rate: float) -> None:
        kw_p = kb.keyword_predict_docs(texts)
        kw_ba = round(float(balanced_accuracy_score(y, kw_p) * 100.0), 2)
        pr = eval_converged_tfidf_probe(texts, y)
        mean_w = round(float(np.mean([len(t.split()) for t in texts])), 1)
        comp_rows.append(
            {
                "variant": vname,
                "mean_words": mean_w,
                "pre_section_retention": round(float(np.mean(pre_rets)), 4),
                "doc_flagged_pct": round(doc_leak_rate * 100.0, 2),
                "keyword_bal_acc": kw_ba,
                "probe_acc": pr["acc"],
                "probe_bal_acc": pr["bal_acc"],
                "probe_macro_f1": pr["macro_f1"],
                "probe_auroc": pr["auroc"],
            }
        )

    # 1. Unmasked
    eval_variant("unmasked", raw_texts, [1.0] * len(raw_texts), 0.0)

    # 2. Header-only mask (meaningful on structured summaries)
    hdr_res = [mask_document(t, detector=None, strategy="header") for t in raw_texts]
    out_texts_df["text__header"] = [r["masked_text"] for r in hdr_res]
    eval_variant(
        "header_only",
        out_texts_df["text__header"].tolist(),
        [r["pre_retention"] for r in hdr_res],
        float(np.mean([r["n_flagged_sents"] > 0 for r in hdr_res])),
    )

    # 3. OSD scorers
    ref_drops = None
    for sc in args.scorers:
        det = OutcomeSentenceDetector(mode=sc, kb=kb, model_dir=args.model_dir)
        res_sc = mask_documents_batch(raw_texts, detector=det, strategy=strat_osd)
        col = f"text__OSD_{sc}"
        out_texts_df[col] = [r["masked_text"] for r in res_sc]
        out_texts_df[f"leak_flag__{sc}"] = [int(r["n_flagged_sents"] > 0) for r in res_sc]
        out_texts_df[f"leak_density__{sc}"] = [float(r["leak_density"]) for r in res_sc]
        eval_variant(
            f"OSD_{sc}",
            out_texts_df[col].tolist(),
            [r["pre_retention"] for r in res_sc],
            float(np.mean([r["n_flagged_sents"] > 0 for r in res_sc])),
        )
        if ref_drops is None or sc == "tfidf":
            ref_drops = [max(0, r["orig_words"] - r["masked_words"]) for r in res_sc]

    # 4. Matched-length random removal control
    rng = np.random.default_rng(42)
    lc_res = [mask_document(t, strategy="length_ctrl", rng=rng, target_drop_words=dw) for t, dw in zip(raw_texts, ref_drops or [0] * len(raw_texts))]
    out_texts_df["text__length_ctrl"] = [r["masked_text"] for r in lc_res]
    eval_variant("length_control", out_texts_df["text__length_ctrl"].tolist(), [r["pre_retention"] for r in lc_res], 0.0)

    out_texts_df.to_csv(out_dir / "masked_texts.csv", index=False)
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "mask_comparison.csv", index=False)
    with open(out_dir / "mask_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comp_rows, f, indent=2)
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
