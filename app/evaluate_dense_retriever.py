"""
evaluate_dense_retriever.py
---------------------------
Evaluates the locally cached dense bi-encoder (`sentence-transformers/all-MiniLM-L6-v2`
in `NyayaRAG_Reproduction/data/.cache/all_minilm_l6_v2`) across the exact same
10 real multi-page Supreme Court of India PDFs (51 pages, 211 paragraphs, 30
answerable queries) used in `app/evaluate_multidoc_sci.py` (Reviewer R2 Table III).

Saves:
  app/dense_retriever_evaluation.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from .evaluate_multidoc_sci import BENCHMARK_CASES, PREDEX_CSV, score_ranking, text_to_a4_pdf
from .pdf_processor import parse_pdf_bytes

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "NyayaRAG_Reproduction" / "data" / ".cache" / "all_minilm_l6_v2"
OUT_JSON = Path(__file__).resolve().parent / "dense_retriever_evaluation.json"


def encode_texts(model, tokenizer, texts: list[str], batch_size: int = 32) -> np.ndarray:
    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt")
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            vecs.append(pooled.cpu().numpy())
    return np.vstack(vecs)


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModel.from_pretrained(str(MODEL_DIR))
    model.eval()

    df = pd.read_csv(PREDEX_CSV).set_index("id")
    h1, h3, h5, rrs = [], [], [], []
    per_q = []

    for cid, q_list in BENCHMARK_CASES.items():
        chunks, _ = parse_pdf_bytes(text_to_a4_pdf(cid, str(df.loc[cid]["text"])))
        doc_embs = encode_texts(model, tokenizer, [c.text for c in chunks])
        ans_qs = [q for q in q_list if q["answerable"]]
        q_embs = encode_texts(model, tokenizer, [q["question"] for q in ans_qs])
        sims = q_embs @ doc_embs.T

        for qi, q in enumerate(ans_qs):
            order = np.argsort(-sims[qi])[:5]
            retrieved = [(chunks[int(idx)], float(sims[qi, idx])) for idx in order]
            b1, b3, b5, rr = score_ranking(retrieved, q["expected"])
            h1.append(b1); h3.append(b3); h5.append(b5); rrs.append(rr)
            per_q.append({
                "id": q["id"],
                "case_id": cid,
                "hit1": b1,
                "hit3": b3,
                "hit5": b5,
                "rr": round(rr, 4),
                "top1_label": f"Page {retrieved[0][0].page}, ¶{retrieved[0][0].paragraph}",
                "top1_cos": round(retrieved[0][1], 4),
            })

    n = len(h1)
    summary = {
        "model": "sentence-transformers/all-MiniLM-L6-v2 (local cache)",
        "n_answerable": n,
        "hit_at_1_pct": round(sum(h1) / n * 100.0, 2),
        "hit_at_3_pct": round(sum(h3) / n * 100.0, 2),
        "hit_at_5_pct": round(sum(h5) / n * 100.0, 2),
        "mrr": round(float(np.mean(rrs)), 4),
        "per_question": per_q,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_question"}, indent=2))


if __name__ == "__main__":
    main()
