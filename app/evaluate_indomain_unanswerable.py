"""
evaluate_indomain_unanswerable.py
---------------------------------
Conference Control C9: Adversarial In-Domain Unanswerable Abstention Suite across
the same 10 real multi-page Supreme Court of India PDFs (51 pages, 211 paragraphs).

Unlike cross-domain unanswerable queries (which ask an unrelated legal topic), each
query here names the EXACT parties, statutes, and legal dispute of that specific
Supreme Court judgment, while asking for a concrete factual/procedural detail
(e.g., dissenting opinion, exact bank guarantee amount, criminal fine, arbitration
venue, or statutory sub-clause) that is verifiably ABSENT from the judgment text.

Evaluates both:
  1. Offline Lexical Refusal Guard (Local Extractive Mode, tau = 0.16 + token/section check)
  2. Two-Stage Lexical + Live Groq LLM Verification (`openai/gpt-oss-120b`)

Saves:
  app/indomain_unanswerable_evaluation.json
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .evaluate_multidoc_sci import CITATION_RE, PREDEX_CSV, _load_dotenv, text_to_a4_pdf
from .llm_engine import generate_grounded_answer
from .pdf_processor import parse_pdf_bytes
from .retriever import HybridLegalIndex

BASE_DIR = Path(__file__).resolve().parent
OUT_JSON = BASE_DIR / "indomain_unanswerable_evaluation.json"

# 10 hard in-domain unanswerable queries (exact case entities/statutes, absent target fact)
INDOMAIN_UNANSWERABLE: Dict[str, Dict] = {
    "predex_0010": {
        "id": "0010_U2_indomain",
        "must_not_contain": ["dissent", "bank guarantee"],
        "question": "What bank guarantee amount in rupees did Indian Copper Corporation deposit in Jamshedpur under the Central Sales Tax Act stay order, and which judge wrote a dissenting opinion?",
    },
    "predex_0016": {
        "id": "0016_U2_indomain",
        "must_not_contain": ["234b", "penal interest"],
        "question": "What exact penal interest rate under Section 234B of the Income Tax Act was levied on the Assessee alongside the Section 254(2) ITAT rectification order?",
    },
    "predex_0035": {
        "id": "0035_U2_indomain",
        "must_not_contain": ["11ac", "personal penalty"],
        "question": "What personal penalty amount in rupees under Section 11AC of the Central Excise Act did the Collector of Central Excise in Allahabad impose on the managing director?",
    },
    "predex_0039": {
        "id": "0039_U2_indomain",
        "must_not_contain": ["85b", "imprisonment"],
        "question": "What percentage of damages under Section 85B of the ESI Act did the ESI Court levy on the Managing Director's monthly remuneration after the 06.04.2005 order?",
    },
    "predex_0043": {
        "id": "0043_U2_indomain",
        "must_not_contain": ["mines safety", "royalty per ton"],
        "question": "What coal royalty per ton and Director General of Mines Safety penalty were deducted by Bharat Coking Coal Company Ltd. from the reinstated workmen's back wages under Section 17(1)?",
    },
    "predex_0053": {
        "id": "0053_U2_indomain",
        "must_not_contain": ["demurrage", "warehouse rent"],
        "question": "What port demurrage charges and warehouse rent in rupees were deducted from the shipping company's customs duty refund claim filed on October 19, 1983?",
    },
    "predex_0091": {
        "id": "0091_U2_indomain",
        "must_not_contain": ["solatium", "30%"],
        "question": "What 30% statutory solatium amount in rupees did the Custodian General award to the Municipal Committee when ordering restoration under the Administration of Evacuee Property Act?",
    },
    "predex_0092": {
        "id": "0092_U2_indomain",
        "must_not_contain": ["ballistic", "fsl"],
        "question": "Which ballistic expert from the Patna Forensic Science Laboratory examined the firearms recovered by Islampur Police Station, and what fine amount was imposed alongside the sentence?",
    },
    "predex_0095": {
        "id": "0095_U2_indomain",
        "must_not_contain": ["143a", "interim compensation"],
        "question": "What 20% interim compensation amount under Section 143A of the Negotiable Instruments Act was the company director ordered to deposit before filing the CrPC quashing petition?",
    },
    "predex_0152": {
        "id": "0152_U2_indomain",
        "must_not_contain": ["fare table", "kilometre"],
        "question": "What per-kilometre passenger fare rate did the Regional Transport Authority fix for the stage carriage permit granted under Section 47(3) and Section 48 of the Motor Vehicles Act?",
    },
}


async def main() -> None:
    _load_dotenv()
    df = pd.read_csv(PREDEX_CSV).set_index("id")

    indices: Dict[str, HybridLegalIndex] = {}
    top_scores: Dict[str, float] = {}
    for cid, qinfo in INDOMAIN_UNANSWERABLE.items():
        raw_txt = str(df.loc[cid]["text"])
        low_txt = raw_txt.lower()
        for forbidden in qinfo["must_not_contain"]:
            assert forbidden.lower() not in low_txt, f"Term '{forbidden}' unexpectedly present in {cid}!"
        chunks, _ = parse_pdf_bytes(text_to_a4_pdf(cid, raw_txt))
        idx = HybridLegalIndex(chunks)
        indices[cid] = idx
        ret = idx.search(qinfo["question"], top_k=5)
        top_scores[cid] = ret[0][1] if ret else 0.0

    has_groq = bool(os.getenv("GROQ_API_KEY", "").strip())
    providers = ["local"] + (["groq"] if has_groq else [])
    results = {
        "n_queries": len(INDOMAIN_UNANSWERABLE),
        "mean_top1_hybrid_score": round(sum(top_scores.values()) / len(top_scores), 4),
        "top1_scores_by_case": top_scores,
        "providers": {},
    }

    for prov in providers:
        refused_n = 0
        fallback_n = 0
        traces: List[Dict] = []
        for cid, qinfo in INDOMAIN_UNANSWERABLE.items():
            retrieved = indices[cid].search(qinfo["question"], top_k=5)
            out = await generate_grounded_answer(query=qinfo["question"], retrieved=retrieved, provider=prov)
            if prov == "groq":
                await asyncio.sleep(1.1)
            ans_text = out["answer"]
            cites = [f"Page {m.group(1)}, ¶{m.group(2)}" for m in CITATION_RE.finditer(ans_text)]
            refused = (not out["grounded"]) or ("not found in the uploaded document" in ans_text.lower())
            if refused:
                refused_n += 1
            if out["warning"]:
                fallback_n += 1
            traces.append({
                "id": qinfo["id"],
                "case_id": cid,
                "top1_retrieval_score": top_scores[cid],
                "provider_used": out["provider_used"],
                "warning": out["warning"],
                "refused": refused,
                "emitted_citations": cites,
                "answer_preview": ans_text[:220],
            })
        results["providers"][prov] = {
            "total_indomain_unanswerable": len(INDOMAIN_UNANSWERABLE),
            "refused_n": refused_n,
            "refusal_rate_pct": round(refused_n / len(INDOMAIN_UNANSWERABLE) * 100.0, 2),
            "false_answer_rate_pct": round((1.0 - refused_n / len(INDOMAIN_UNANSWERABLE)) * 100.0, 2),
            "fallback_warnings": fallback_n,
            "per_question": traces,
        }

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "providers"}, indent=2))
    for p, pv in results["providers"].items():
        print(p, {k: v for k, v in pv.items() if k != "per_question"})


if __name__ == "__main__":
    asyncio.run(main())
