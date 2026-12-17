"""Objective 5 Evaluation Suite for LawLens (Retrieval, Citation Validity & Groundedness)."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from .llm_engine import generate_grounded_answer
from .main import _load_dotenv
from .pdf_processor import parse_pdf_bytes
from .retriever import HybridLegalIndex
from .sample_pdf import build_sample_judgment_pdf

CITATION_RE = re.compile(r"[【\[]Page\s+(\d+),\s*(?:¶|Para\.?|P)\s*(\d+)[】\]]", re.I)

EVAL_CASES: List[Dict] = [
    # --- 8 Answerable Questions (4 direct + 4 paraphrased) ---
    {
        "id": "Q1",
        "kind": "direct",
        "answerable": True,
        "question": "What are the key facts of this case?",
        "expected": [(1, 5)],
    },
    {
        "id": "Q2",
        "kind": "paraphrased",
        "answerable": True,
        "question": "How much money was allegedly stolen from the Pune bank?",
        "expected": [(1, 5)],
    },
    {
        "id": "Q3",
        "kind": "direct",
        "answerable": True,
        "question": "What sentence did the Trial Court impose?",
        "expected": [(1, 7)],
    },
    {
        "id": "Q4",
        "kind": "paraphrased",
        "answerable": True,
        "question": "How many years of jail punishment did the lower court order?",
        "expected": [(1, 7)],
    },
    {
        "id": "Q5",
        "kind": "direct",
        "answerable": True,
        "question": "Why was the Section 65B(4) certificate rejected?",
        "expected": [(2, 3), (2, 4), (1, 6)],
    },
    {
        "id": "Q6",
        "kind": "paraphrased",
        "answerable": True,
        "question": "Why were the digital server logs considered inadmissible?",
        "expected": [(2, 3), (2, 4), (1, 6)],
    },
    {
        "id": "Q7",
        "kind": "paraphrased",
        "answerable": True,
        "question": "Did the handwriting analysis match the accused's signature or was any money recovered?",
        "expected": [(3, 1)],
    },
    {
        "id": "Q8",
        "kind": "paraphrased",
        "answerable": True,
        "question": "Did the State win or lose the appeal in the Supreme Court?",
        "expected": [(3, 3)],
    },
    # --- 4 Unanswerable / Out-of-Document Hallucination Traps ---
    {
        "id": "Q9",
        "kind": "unanswerable",
        "answerable": False,
        "question": "What compensation did the court award under the Motor Vehicles Act?",
        "expected": [],
    },
    {
        "id": "Q10",
        "kind": "unanswerable",
        "answerable": False,
        "question": "What bail bond amount was ordered by the Sessions Judge?",
        "expected": [],
    },
    {
        "id": "Q11",
        "kind": "unanswerable",
        "answerable": False,
        "question": "Who was the Chief Minister of Goa mentioned in this judgment?",
        "expected": [],
    },
    {
        "id": "Q12",
        "kind": "unanswerable",
        "answerable": False,
        "question": "What GST tax penalty was levied under Section 74?",
        "expected": [],
    },
]


def _extract_citations(text: str) -> List[Tuple[int, int]]:
    return [(int(p), int(para)) for p, para in CITATION_RE.findall(text)]


def _is_refusal(gen: Dict) -> bool:
    ans_low = gen["answer"].lower()
    return (not gen["grounded"]) or ("not found in the uploaded document" in ans_low)


async def run_evaluation() -> Dict:
    _load_dotenv()
    pdf_bytes = build_sample_judgment_pdf()
    chunks, metadata = parse_pdf_bytes(pdf_bytes)
    index = HybridLegalIndex(chunks)

    # 1. Retrieval Metrics on the 8 Answerable Questions
    answerable_cases = [c for c in EVAL_CASES if c["answerable"]]
    unanswerable_cases = [c for c in EVAL_CASES if not c["answerable"]]

    hit1 = 0
    hit3 = 0
    rr_sum = 0.0
    retrieved_by_id: Dict[str, List[Tuple]] = {}
    retrieval_trace: List[Dict] = []

    for case in EVAL_CASES:
        res = index.search(case["question"], top_k=5)
        retrieved_by_id[case["id"]] = res
        top_pairs = [(ch.page, ch.paragraph) for ch, _ in res]
        if case["answerable"]:
            expected_set = {tuple(x) for x in case["expected"]}
            if top_pairs and top_pairs[0] in expected_set:
                hit1 += 1
            if any(p in expected_set for p in top_pairs[:3]):
                hit3 += 1
            rr = 0.0
            for rank, pair in enumerate(top_pairs, start=1):
                if pair in expected_set:
                    rr = 1.0 / rank
                    break
            rr_sum += rr
            retrieval_trace.append({
                "id": case["id"],
                "kind": case["kind"],
                "question": case["question"],
                "expected": [f"Page {p}, ¶{para}" for p, para in case["expected"]],
                "top_retrieved": [
                    {"label": f"Page {ch.page}, ¶{ch.paragraph}", "score": sc} for ch, sc in res[:3]
                ],
                "hit_at_1": bool(top_pairs and top_pairs[0] in expected_set),
                "hit_at_3": any(p in expected_set for p in top_pairs[:3]),
                "reciprocal_rank": round(rr, 4),
            })

    n_ans = len(answerable_cases)
    retrieval_summary = {
        "n_answerable": n_ans,
        "hit_at_1_pct": round(100.0 * hit1 / n_ans, 2),
        "hit_at_3_pct": round(100.0 * hit3 / n_ans, 2),
        "mrr": round(rr_sum / n_ans, 4),
    }

    # 2. End-to-End Generation Metrics (Local Extractive & Live Groq)
    provider_reports: Dict[str, Dict] = {}
    for mode in ("local", "groq"):
        per_q: List[Dict] = []
        ans_grounded = 0
        ans_with_cite = 0
        ans_expected_cited = 0
        total_emitted_cites = 0
        valid_emitted_cites = 0
        unans_refused = 0
        warnings_seen = 0

        for idx, case in enumerate(EVAL_CASES):
            if mode == "groq" and idx > 0:
                await asyncio.sleep(1.5)
            res = retrieved_by_id[case["id"]]
            top5_pairs = {(ch.page, ch.paragraph) for ch, _ in res}
            gen = await generate_grounded_answer(
                query=case["question"],
                retrieved=res,
                provider=mode,
            )
            if gen.get("warning"):
                warnings_seen += 1

            cites = _extract_citations(gen["answer"])
            valid_cites = [c for c in cites if c in top5_pairs]
            refused = _is_refusal(gen)

            if case["answerable"]:
                if not refused:
                    ans_grounded += 1
                    if cites:
                        ans_with_cite += 1
                    expected_set = {tuple(x) for x in case["expected"]}
                    if any(c in expected_set for c in cites):
                        ans_expected_cited += 1
                    total_emitted_cites += len(cites)
                    valid_emitted_cites += len(valid_cites)
            else:
                if refused:
                    unans_refused += 1

            per_q.append({
                "id": case["id"],
                "kind": case["kind"],
                "answerable": case["answerable"],
                "question": case["question"],
                "provider_used": gen["provider_used"],
                "warning": gen["warning"],
                "grounded_flag": gen["grounded"],
                "refused": refused,
                "emitted_citations": [f"Page {p}, ¶{para}" for p, para in cites],
                "valid_citations_in_top5": len(valid_cites),
                "answer_preview": gen["answer"][:260],
            })

        n_unans = len(unanswerable_cases)
        cite_presence = (100.0 * ans_with_cite / ans_grounded) if ans_grounded else 0.0
        cite_validity = (100.0 * valid_emitted_cites / total_emitted_cites) if total_emitted_cites else 0.0

        provider_reports[mode] = {
            "summary": {
                "answerable_questions": n_ans,
                "unanswerable_questions": n_unans,
                "answerable_grounded_rate_pct": round(100.0 * ans_grounded / n_ans, 2),
                "citation_presence_rate_pct": round(cite_presence, 2),
                "citation_validity_rate_pct": round(cite_validity, 2),
                "expected_paragraph_cited_rate_pct": round(100.0 * ans_expected_cited / n_ans, 2),
                "unanswerable_refusal_rate_pct": round(100.0 * unans_refused / n_unans, 2),
                "fallback_warnings": warnings_seen,
            },
            "per_question": per_q,
        }

    return {
        "document": {
            "filename": "State_of_Maharashtra_v_Arjun_Deshmukh_2023_SCI.pdf",
            "pages": metadata["page_count"],
            "paragraphs": metadata["paragraph_count"],
            "words": metadata["total_words"],
            "statutes_detected": len(metadata["statutes_detected"]),
            "ruling_cues": metadata["ruling_cue_count"],
        },
        "retrieval": retrieval_summary,
        "retrieval_trace": retrieval_trace,
        "generation": provider_reports,
    }


def main() -> None:
    results = asyncio.run(run_evaluation())
    app_out = Path(__file__).resolve().parent / "evaluation_results.json"
    prof_out = Path(__file__).resolve().parent.parent / "Professor_Submission" / "lawlens_app_evaluation.json"

    payload = json.dumps(results, indent=2, ensure_ascii=False)
    app_out.write_text(payload, encoding="utf-8")
    shutil.copy2(app_out, prof_out)

    print("=== LawLens Objective 5 Evaluation Summary ===")
    print("Retrieval:", json.dumps(results["retrieval"]))
    for mode, data in results["generation"].items():
        print(f"Generation [{mode}]:", json.dumps(data["summary"]))


if __name__ == "__main__":
    main()
