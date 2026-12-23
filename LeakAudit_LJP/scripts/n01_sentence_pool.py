"""
n01_sentence_pool.py
--------------------
Step 5: Build a multi-benchmark sentence pool + blinded 400-sentence gold annotation
sheet (`pool`), and compute inter-annotator agreement (`agree`: Cohen's kappa, PABAK,
Wilson 95% CI, consensus export).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from leakaudit.core import DispositionKB, load_dataset, redact_pocso_pii, split_legal_sentences  # noqa: E402


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]


def cmd_pool(args: argparse.Namespace) -> None:
    kb = DispositionKB()
    rng = np.random.default_rng(args.seed)
    pool_rows = []

    for dname in args.datasets:
        try:
            df = load_dataset(dname)
        except FileNotFoundError:
            print(f"Skipping unavailable dataset: {dname}")
            continue

        doc_sample_n = min(len(df), args.docs_per_dataset)
        doc_idxs = rng.choice(len(df), size=doc_sample_n, replace=False)
        for di in doc_idxs:
            row = df.iloc[int(di)]
            sents = split_legal_sentences(str(row["text"]))
            for s in sents:
                txt = redact_pocso_pii(s["sentence"])
                if len(txt.split()) < 4:
                    continue
                kb_res = kb.score_sentence(txt, s["section"])
                pool_rows.append(
                    {
                        "sent_id": f"{dname}__{row['id']}__{s['sent_idx']}",
                        "dataset": dname,
                        "doc_id": str(row["id"]),
                        "doc_label": int(row["label"]),
                        "sent_idx": int(s["sent_idx"]),
                        "n_sents": int(s["n_sents"]),
                        "pos_ratio": float(s["pos_ratio"]),
                        "is_tail_20pct": int(s["is_tail_20pct"]),
                        "section": s["section"],
                        "is_post_section": int(s["is_post_section"]),
                        "is_pre_section": int(s["is_pre_section"]),
                        "kb_reveals": int(kb_res["reveals"]),
                        "kb_direction": int(kb_res["direction"]),
                        "kb_guarded": int(kb_res["guarded"]),
                        "sentence": txt,
                    }
                )

    pool_df = pd.DataFrame(pool_rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pool_df.to_csv(args.out, index=False)
    print(f"Saved sentence pool: {len(pool_df)} sentences across {pool_df['dataset'].nunique()} datasets -> {args.out}")

    # Build stratified 400-sentence blinded gold sheet (enriched 35% KB-positive, 15% guarded/tail hard negatives, 50% general)
    pos_idx = pool_df.index[pool_df["kb_reveals"] == 1].to_numpy()
    hard_idx = pool_df.index[(pool_df["kb_reveals"] == 0) & ((pool_df["kb_guarded"] == 1) | (pool_df["is_tail_20pct"] == 1))].to_numpy()
    easy_idx = pool_df.index[(pool_df["kb_reveals"] == 0) & (pool_df["kb_guarded"] == 0) & (pool_df["is_tail_20pct"] == 0)].to_numpy()

    n_g = min(args.n_gold, len(pool_df))
    n_p = min(len(pos_idx), int(round(n_g * 0.35)))
    n_h = min(len(hard_idx), int(round(n_g * 0.25)))
    n_e = min(len(easy_idx), n_g - n_p - n_h)

    sel = np.concatenate(
        [
            rng.choice(pos_idx, size=n_p, replace=False),
            rng.choice(hard_idx, size=n_h, replace=False),
            rng.choice(easy_idx, size=n_e, replace=False),
        ]
    )
    rng.shuffle(sel)
    gold_sub = pool_df.loc[sel].copy().reset_index(drop=True)

    # Blinded gold sheet (hides kb_reveals, doc_label, and section so human annotators judge purely by sentence text)
    blind = pd.DataFrame(
        {
            "sent_id": gold_sub["sent_id"],
            "dataset": gold_sub["dataset"],
            "sentence": gold_sub["sentence"],
            "A1_reveals": "",
            "A1_direction": "",
            "A2_reveals": "",
            "A2_direction": "",
            "adjudication_notes": "",
        }
    )
    Path(args.gold).parent.mkdir(parents=True, exist_ok=True)
    blind.to_csv(args.gold, index=False)
    print(f"Saved blinded gold annotation sheet ({len(blind)} sentences) -> {args.gold}")


def cmd_agree(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.gold)
    df = df.dropna(subset=["A1_reveals", "A2_reveals"]).copy()
    a1 = df["A1_reveals"].astype(int).to_numpy()
    a2 = df["A2_reveals"].astype(int).to_numpy()
    n = len(a1)
    po = float(np.mean(a1 == a2))
    p1 = float(np.mean(a1 == 1))
    p2 = float(np.mean(a2 == 1))
    pe = p1 * p2 + (1.0 - p1) * (1.0 - p2)
    kappa = (po - pe) / (1.0 - pe) if (1.0 - pe) > 1e-9 else 1.0
    pabak = 2.0 * po - 1.0

    # Consensus defaults to A1 (legal-domain lead) unless consensus_reveals column is explicitly filled
    if "consensus_reveals" in df.columns and df["consensus_reveals"].astype(str).str.strip().ne("").all():
        cons = df["consensus_reveals"].astype(int).to_numpy()
    else:
        cons = a1
    df["consensus_reveals"] = cons

    cons_path = str(Path(args.gold).with_name(Path(args.gold).stem + "_consensus.csv"))
    df.to_csv(cons_path, index=False)

    stats = {
        "n_sentences": int(n),
        "raw_agreement_pct": round(po * 100.0, 2),
        "cohen_kappa": round(float(kappa), 4),
        "pabak": round(float(pabak), 4),
        "consensus_positive_n": int(np.sum(cons == 1)),
        "consensus_positive_pct": round(float(np.mean(cons == 1) * 100.0), 2),
        "consensus_positive_wilson_ci95": wilson_ci(int(np.sum(cons == 1)), n),
        "consensus_csv": cons_path,
    }
    print(json.dumps(stats, indent=2))
    with open(str(Path(args.gold).with_suffix(".agree.json")), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pool = sub.add_parser("pool")
    p_pool.add_argument("--datasets", nargs="+", required=True)
    p_pool.add_argument("--docs-per-dataset", type=int, default=600)
    p_pool.add_argument("--n-gold", type=int, default=400)
    p_pool.add_argument("--seed", type=int, default=42)
    p_pool.add_argument("--out", required=True)
    p_pool.add_argument("--gold", required=True)

    p_agr = sub.add_parser("agree")
    p_agr.add_argument("--gold", required=True)

    args = ap.parse_args()
    if args.cmd == "pool":
        cmd_pool(args)
    else:
        cmd_agree(args)


if __name__ == "__main__":
    main()
