"""Multi-document real Indian Supreme Court PDF Q&A evaluation suite for LawLens.

Evaluates LawLens over 10 real, privacy-screened multi-page Supreme Court of India
judgments from PredEx (`LeakAudit_LJP/data/predex_leaked.csv`, 51 A4 pages, 211
indexed paragraphs, 23,422 words) across 40 legal queries (30 answerable + 10
cross-domain out-of-scope unanswerable):
  1. Retrieval ablation: Pure Sublinear TF-IDF vs. Pure Okapi BM25 vs. LawLens Hybrid
     (Hit@1, Hit@3, Hit@5, MRR across 30 answerable queries).
  2. Generation & Refusal Guard evaluation: Local Extractive Mode and Live Groq LLM
     (`openai/gpt-oss-120b`) across all 40 queries (groundedness, citation validity,
     gold-paragraph citation rate, and out-of-scope refusal rate).

Run from repo root:
  python -m app.evaluate_multidoc_sci
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import fitz
import numpy as np
import pandas as pd

from .llm_engine import generate_grounded_answer
from .pdf_processor import ParagraphChunk, parse_pdf_bytes
from .retriever import HybridLegalIndex, ngrams, tokenize

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
PREDEX_CSV = REPO_ROOT / "LeakAudit_LJP" / "data" / "predex_leaked.csv"
OUT_PATH = BASE_DIR / "multidoc_sci_evaluation.json"

CITATION_RE = re.compile(r"\[Page\s+(\d+),\s*(?:¶|P|Para\.?)\s*(\d+)\]", re.I)


def _load_dotenv() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def text_to_a4_pdf(case_id: str, raw_text: str) -> bytes:
    """Render a real Supreme Court judgment text into a multi-page A4 PDF."""
    cleaned = re.sub(r"\b[01]\[ds\]\s*", "\n\n", raw_text)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])|\n+", cleaned) if s.strip()]
    paras = [f"SUPREME COURT OF INDIA - CASE RECORD {case_id.upper()}"]
    buf: List[str] = []
    wc = 0
    for s in sents:
        sw = len(s.split())
        if buf and wc + sw > 135:
            paras.append(" ".join(buf))
            buf, wc = [s], sw
        else:
            buf.append(s)
            wc += sw
    if buf:
        paras.append(" ".join(buf))

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    y = 48
    pno = 1
    for p_txt in paras:
        lines = max(1, len(p_txt) // 80 + 2)
        h = lines * 14 + 14
        if y + h > 785:
            page.insert_text((275, 818), f"Page {pno}", fontsize=9, fontname="helv")
            page = doc.new_page(width=595, height=842)
            pno += 1
            y = 48
        page.insert_textbox(fitz.Rect(50, y, 545, min(795, y + h + 30)), p_txt, fontsize=10, fontname="helv")
        y += h
    page.insert_text((275, 818), f"Page {pno}", fontsize=9, fontname="helv")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def search_tfidf_only(index: HybridLegalIndex, query: str, top_k: int = 5) -> List[Tuple[ParagraphChunk, float]]:
    q_toks = tokenize(query)
    if not q_toks or index.tfidf_matrix.size == 0:
        return []
    q_ngs = ngrams(q_toks)
    q_vec = np.zeros(len(index.vocab), dtype=np.float32)
    for ng in set(q_ngs):
        col = index.vocab.get(ng)
        if col is not None:
            cnt = q_ngs.count(ng)
            q_vec[col] = (1.0 + np.log(cnt)) * index.idf[col]
    norm = float(np.linalg.norm(q_vec))
    if norm <= 0:
        return []
    scores = index.tfidf_matrix @ (q_vec / norm)
    order = np.argsort(-scores)[:top_k]
    return [(index.chunks[int(i)], round(float(scores[i]), 4)) for i in order if scores[i] > 0]


def search_bm25_only(index: HybridLegalIndex, query: str, top_k: int = 5) -> List[Tuple[ParagraphChunk, float]]:
    q_toks = tokenize(query)
    if not q_toks:
        return []
    k1, b = 1.5, 0.75
    scores = np.zeros(index.n_docs, dtype=np.float32)
    for term in set(q_toks):
        idf = index.bm25_idf.get(term, 0.0)
        if idf <= 0:
            continue
        for idx in range(index.n_docs):
            tf = index.doc_tf[idx].get(term, 0)
            if tf > 0:
                dl = float(index.doc_lens[idx])
                scores[idx] += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / index.avgdl))
    order = np.argsort(-scores)[:top_k]
    return [(index.chunks[int(i)], round(float(scores[i]), 4)) for i in order if scores[i] > 0]


BENCHMARK_CASES: Dict[str, List[Dict]] = {
    "predex_0010": [
        {"id": "0010_Q1", "kind": "factual", "answerable": True, "expected": ["Page 1, ¶3"],
         "question": "When did Indian Copper Corporation apply to the Superintendent of Sales Tax in Jamshedpur for registration as a dealer?"},
        {"id": "0010_Q2", "kind": "statutory", "answerable": True, "expected": ["Page 2, ¶4", "Page 2, ¶5"],
         "question": "Which section of the Central Sales Tax Act authorises the Central Government to make rules enumerating goods used in mining or manufacture?"},
        {"id": "0010_Q3", "kind": "holding", "answerable": True, "expected": ["Page 5, ¶1", "Page 6, ¶2", "Page 6, ¶3"],
         "question": "Were hospital equipment, medical supplies, and stationery allowed as goods intended for manufacture of copper?"},
        {"id": "0010_U1", "kind": "unanswerable", "answerable": False, "expected": [],
         "question": "What sentence of imprisonment was imposed under Section 21 of the Narcotic Drugs Act?"},
    ],
    "predex_0016": [
        {"id": "0016_Q1", "kind": "factual", "answerable": True, "expected": ["Page 1, ¶4"],
         "question": "Which foreign software supplier was claimed by the Assessee to have no permanent establishment in India under the DTAA?"},
        {"id": "0016_Q2", "kind": "statutory", "answerable": True, "expected": ["Page 2, ¶3", "Page 2, ¶4", "Page 3, ¶4", "Page 4, ¶2"],
         "question": "What is the limited scope of the Appellate Tribunal's rectification power under Section 254(2) of the Income Tax Act?"},
        {"id": "0016_Q3", "kind": "holding", "answerable": True, "expected": ["Page 3, ¶1", "Page 3, ¶2", "Page 3, ¶5", "Page 4, ¶3"],
         "question": "What remedy was available to the Assessee if the ITAT order dated 06.09.2013 was erroneous on merits?"},
        {"id": "0016_U1", "kind": "unanswerable", "answerable": False, "expected": [],
         "question": "How many stage carriage bus permits were fixed by the Regional Transport Authority?"},
    ],
    "predex_0035": [
        {"id": "0035_Q1", "kind": "factual", "answerable": True, "expected": ["Page 1, ¶3"],
         "question": "On what date did the Superintendent of Central Excise in Allahabad issue the show cause notice under Section 11A?"},
        {"id": "0035_Q2", "kind": "statutory", "answerable": True, "expected": ["Page 1, ¶4", "Page 3, ¶5"],
         "question": "Which section did the Collector of Central Excise invoke on 22.5.1982 to propose revising and setting aside the order?"},
        {"id": "0035_Q3", "kind": "holding", "answerable": True, "expected": ["Page 2, ¶3", "Page 4, ¶3", "Page 4, ¶5"],
         "question": "Did the Supreme Court uphold the Allahabad High Court's conclusion that the excise show cause notices were within limitation?"},
        {"id": "0035_U1", "kind": "unanswerable", "answerable": False, "expected": [],
         "question": "What cheque dishonour fine was imposed on the company directors under Section 138?"},
    ],
    "predex_0039": [
        {"id": "0039_Q1", "kind": "factual", "answerable": True, "expected": ["Page 1, ¶4", "Page 1, ¶5"],
         "question": "Why did the ESI Court declare the order dated 06.04.2005 void and dispose of the case solely on arguments?"},
        {"id": "0039_Q2", "kind": "statutory", "answerable": True, "expected": ["Page 3, ¶2", "Page 3, ¶3", "Page 3, ¶4", "Page 4, ¶1", "Page 5, ¶3"],
         "question": "Under which sub-sections of Section 2 of the ESI Act are the expressions employee and wages defined?"},
        {"id": "0039_Q3", "kind": "holding", "answerable": True, "expected": ["Page 5, ¶3", "Page 5, ¶4", "Page 5, ¶5", "Page 6, ¶1"],
         "question": "Can a Managing Director receiving remuneration be counted as an employee along with 19 other employees under the ESI Act?"},
        {"id": "0039_U1", "kind": "unanswerable", "answerable": False, "expected": [],
         "question": "How many metric tons of damaged sugar were auctioned in Bombay port?"},
    ],
    "predex_0043": [
        {"id": "0043_Q1", "kind": "factual", "answerable": True, "expected": ["Page 1, ¶3", "Page 1, ¶4"],
         "question": "Which colliery vested in the Central Government and thereafter in Bharat Coking Coal Company Ltd. from 1st May 1972?"},
        {"id": "0043_Q2", "kind": "statutory", "answerable": True, "expected": ["Page 2, ¶2", "Page 2, ¶3", "Page 3, ¶1"],
         "question": "How many dismissed workmen were held to be workmen entitled to continuity of service under Section 17(1)?"},
        {"id": "0043_Q3", "kind": "holding", "answerable": True, "expected": ["Page 2, ¶1", "Page 4, ¶1", "Page 4, ¶2", "Page 4, ¶3", "Page 4, ¶4"],
         "question": "How did the Court interpret Section 9(1) and Section 9(2) regarding prior pecuniary liabilities versus reinstated workmen?"},
        {"id": "0043_U1", "kind": "unanswerable", "answerable": False, "expected": [],
         "question": "What maritime salvage fee was awarded by the Admiralty Court in Chennai?"},
    ],
    "predex_0053": [
        {"id": "0053_Q1", "kind": "factual", "answerable": True, "expected": ["Page 1, ¶2", "Page 1, ¶4"],
         "question": "How many metric tons of Indian sugar were covered by the drawback shipping bills and for what price was the damaged sugar sold?"},
        {"id": "0053_Q2", "kind": "factual", "answerable": True, "expected": ["Page 2, ¶1"],
         "question": "What customs duty refund amount in rupees was claimed by the shipping company before the Assistant Collector on October 19, 1983?"},
        {"id": "0053_Q3", "kind": "holding", "answerable": True, "expected": ["Page 2, ¶4", "Page 3, ¶1", "Page 3, ¶4", "Page 4, ¶1", "Page 6, ¶1", "Page 6, ¶4"],
         "question": "Why did the Court hold that damaged sugar unloaded before leaving India was not imported goods liable to customs duty?"},
        {"id": "0053_U1", "kind": "unanswerable", "answerable": False, "expected": [],
         "question": "Which candidate was disqualified for electoral corrupt practices under Section 123?"},
    ],
    "predex_0091": [
        {"id": "0091_Q1", "kind": "factual", "answerable": True, "expected": ["Page 1, ¶2", "Page 1, ¶4", "Page 2, ¶3"],
         "question": "Which Municipal Committee filed an application under Articles 226 and 227 challenging Section 20B of the Displaced Persons Compensation Act?"},
        {"id": "0091_Q2", "kind": "statutory", "answerable": True, "expected": ["Page 1, ¶4", "Page 3, ¶1", "Page 4, ¶1"],
         "question": "Under which section of the Administration of Evacuee Property Act was restoration of property ordered by the Custodian General?"},
        {"id": "0091_Q3", "kind": "holding", "answerable": True, "expected": ["Page 5, ¶2", "Page 5, ¶3", "Page 5, ¶4"],
         "question": "Which Article of the Constitution was violated by Section 20B when depriving an owner of property without a public purpose?"},
        {"id": "0091_U1", "kind": "unanswerable", "answerable": False, "expected": [],
         "question": "What patent royalty percentage was fixed for semiconductor chips under the Patents Act?"},
    ],
    "predex_0092": [
        {"id": "0092_Q1", "kind": "factual", "answerable": True, "expected": ["Page 1, ¶3", "Page 1, ¶4", "Page 1, ¶5"],
         "question": "In which village of Patna District did the occurrence take place at 9 p.m. and when was the FIR lodged at Islampur Police Station?"},
        {"id": "0092_Q2", "kind": "statutory", "answerable": True, "expected": ["Page 2, ¶4", "Page 3, ¶1", "Page 3, ¶2"],
         "question": "What objection did appellants' counsel raise regarding the police command certificate prepared on plain paper?"},
        {"id": "0092_Q3", "kind": "holding", "answerable": True, "expected": ["Page 3, ¶3", "Page 3, ¶4", "Page 4, ¶1", "Page 4, ¶2"],
         "question": "Did the Supreme Court uphold the concurrent conclusions of the two courts below believing the eyewitnesses under Article 136?"},
        {"id": "0092_U1", "kind": "unanswerable", "answerable": False, "expected": [],
         "question": "What environmental compensation was levied by the National Green Tribunal for river effluents?"},
    ],
    "predex_0095": [
        {"id": "0095_Q1", "kind": "statutory", "answerable": True, "expected": ["Page 1, ¶2", "Page 1, ¶4", "Page 2, ¶2"],
         "question": "Under which section of the Code of Criminal Procedure did the appellant pray for quashing the Section 138 complaint?"},
        {"id": "0095_Q2", "kind": "statutory", "answerable": True, "expected": ["Page 2, ¶1", "Page 2, ¶4", "Page 3, ¶1", "Page 3, ¶2", "Page 3, ¶4"],
         "question": "What must be shown under Section 141 of the Negotiable Instruments Act to make a company director vicariously liable?"},
        {"id": "0095_Q3", "kind": "holding", "answerable": True, "expected": ["Page 4, ¶1", "Page 4, ¶4"],
         "question": "Why should a court insist on strict compliance with Section 200 of the Code of Criminal Procedure before issuing summons?"},
        {"id": "0095_U1", "kind": "unanswerable", "answerable": False, "expected": [],
         "question": "What sales tax registration items were claimed for copper mining locomotives in Jamshedpur?"},
    ],
    "predex_0152": [
        {"id": "0152_Q1", "kind": "factual", "answerable": True, "expected": ["Page 1, ¶2", "Page 1, ¶3"],
         "question": "On what date did the Regional Transport Authority grant the stage carriage permit after overruling objections?"},
        {"id": "0152_Q2", "kind": "statutory", "answerable": True, "expected": ["Page 2, ¶2", "Page 4, ¶1", "Page 4, ¶4", "Page 5, ¶1", "Page 5, ¶2"],
         "question": "What are the two stages of inquiry envisaged under Section 47(3) and Section 48 of the Motor Vehicles Act?"},
        {"id": "0152_Q3", "kind": "holding", "answerable": True, "expected": ["Page 5, ¶3", "Page 5, ¶4", "Page 5, ¶5"],
         "question": "Can the general limit on stage carriage permits fixed under Section 47(3) be exceeded or reconsidered under Section 48?"},
        {"id": "0152_U1", "kind": "unanswerable", "answerable": False, "expected": [],
         "question": "What corporate insolvency moratorium period was extended under Section 14 of the Insolvency Code?"},
    ],
}


def score_ranking(retrieved: List[Tuple[ParagraphChunk, float]], expected: List[str]) -> Tuple[bool, bool, bool, float]:
    labels = [f"Page {ch.page}, ¶{ch.paragraph}" for ch, _ in retrieved]
    rr = 0.0
    for rank_idx, lbl in enumerate(labels, start=1):
        if lbl in expected:
            rr = 1.0 / rank_idx
            break
    hit1 = bool(labels and labels[0] in expected)
    hit3 = any(lbl in expected for lbl in labels[:3])
    hit5 = any(lbl in expected for lbl in labels[:5])
    return hit1, hit3, hit5, rr


async def main() -> None:
    _load_dotenv()
    if not PREDEX_CSV.exists():
        raise FileNotFoundError(f"Missing {PREDEX_CSV}")

    df = pd.read_csv(PREDEX_CSV)
    case_ids = list(BENCHMARK_CASES.keys())
    sub = df[df["id"].isin(case_ids)].set_index("id").loc[case_ids]

    indices: Dict[str, HybridLegalIndex] = {}
    corpus_stats = {"n_documents": len(case_ids), "total_pages": 0, "total_paragraphs": 0, "total_words": 0, "documents": []}

    for cid, row in sub.iterrows():
        raw_txt = str(row["text"])
        wc = len(raw_txt.split())
        pdf_bytes = text_to_a4_pdf(cid, raw_txt)
        chunks, meta = parse_pdf_bytes(pdf_bytes)
        indices[cid] = HybridLegalIndex(chunks)
        corpus_stats["total_pages"] += meta["page_count"]
        corpus_stats["total_paragraphs"] += meta["paragraph_count"]
        corpus_stats["total_words"] += wc
        corpus_stats["documents"].append({
            "case_id": cid,
            "label": int(row["label"]),
            "words": wc,
            "pages": meta["page_count"],
            "paragraphs": meta["paragraph_count"],
            "statutes_detected": len(meta["statutes_detected"]),
            "ruling_cues": meta["ruling_cue_count"],
        })

    # 1. 3-way retrieval ablation across all 30 answerable queries
    ret_methods = {
        "tfidf_only": lambda idx, q: search_tfidf_only(idx, q, top_k=5),
        "bm25_only": lambda idx, q: search_bm25_only(idx, q, top_k=5),
        "hybrid_lawlens": lambda idx, q: idx.search(q, top_k=5),
    }
    ret_summary = {}
    for m_name, fn in ret_methods.items():
        h1, h3, h5, rrs = [], [], [], []
        for cid, q_list in BENCHMARK_CASES.items():
            for q in q_list:
                if not q["answerable"]:
                    continue
                res = fn(indices[cid], q["question"])
                b1, b3, b5, rr = score_ranking(res, q["expected"])
                h1.append(b1); h3.append(b3); h5.append(b5); rrs.append(rr)
        n_ans = len(h1)
        ret_summary[m_name] = {
            "n_answerable": n_ans,
            "hit_at_1_pct": round(sum(h1) / n_ans * 100.0, 2),
            "hit_at_3_pct": round(sum(h3) / n_ans * 100.0, 2),
            "hit_at_5_pct": round(sum(h5) / n_ans * 100.0, 2),
            "mrr": round(float(np.mean(rrs)), 4),
        }

    # 2. Generation & Refusal Guard evaluation (Local Extractive + Live Groq)
    has_groq = bool(os.getenv("GROQ_API_KEY", "").strip())
    providers = ["local"] + (["groq"] if has_groq else [])
    gen_results = {}

    for prov in providers:
        ans_total = 0
        ans_grounded = 0
        ans_has_cite = 0
        ans_valid_cite = 0
        ans_gold_cite = 0
        pure_ans_grounded = 0
        pure_ans_valid_cite = 0
        pure_ans_gold_cite = 0
        unans_total = 0
        unans_refused = 0
        fallback_warns = 0
        traces = []

        for cid, q_list in BENCHMARK_CASES.items():
            idx = indices[cid]
            for q in q_list:
                retrieved = idx.search(q["question"], top_k=5)
                valid_set = {f"Page {ch.page}, ¶{ch.paragraph}" for ch, _ in retrieved}

                out = await generate_grounded_answer(query=q["question"], retrieved=retrieved, provider=prov)
                if prov == "groq" and out["grounded"]:
                    await asyncio.sleep(1.1)

                ans_text = out["answer"]
                cites = [f"Page {m.group(1)}, ¶{m.group(2)}" for m in CITATION_RE.finditer(ans_text)]
                valid_cites = [c for c in cites if c in valid_set]
                refused = (not out["grounded"]) or ("not found in the uploaded document" in ans_text.lower())
                is_grounded = bool(out["grounded"] and not refused)
                used_fallback = bool(out["warning"])
                if used_fallback:
                    fallback_warns += 1

                if q["answerable"]:
                    ans_total += 1
                    if is_grounded:
                        ans_grounded += 1
                        if not used_fallback:
                            pure_ans_grounded += 1
                    if cites:
                        ans_has_cite += 1
                    if cites and len(valid_cites) == len(cites):
                        ans_valid_cite += 1
                        if not used_fallback:
                            pure_ans_valid_cite += 1
                    if any(c in q["expected"] for c in valid_cites):
                        ans_gold_cite += 1
                        if not used_fallback:
                            pure_ans_gold_cite += 1
                else:
                    unans_total += 1
                    if refused:
                        unans_refused += 1

                traces.append({
                    "id": q["id"],
                    "case_id": cid,
                    "kind": q["kind"],
                    "answerable": q["answerable"],
                    "provider_used": out["provider_used"],
                    "warning": out["warning"],
                    "grounded": is_grounded,
                    "refused": refused,
                    "emitted_citations": cites,
                    "gold_cited": any(c in q["expected"] for c in valid_cites) if q["answerable"] else None,
                })

        gen_results[prov] = {
            "summary": {
                "answerable_questions": ans_total,
                "unanswerable_questions": unans_total,
                "answerable_grounded_rate_pct": round(ans_grounded / ans_total * 100.0, 2),
                "citation_presence_rate_pct": round(ans_has_cite / ans_total * 100.0, 2),
                "citation_validity_rate_pct": round(ans_valid_cite / ans_total * 100.0, 2),
                "expected_paragraph_cited_rate_pct": round(ans_gold_cite / ans_total * 100.0, 2),
                "pure_provider_grounded_rate_pct": round(pure_ans_grounded / ans_total * 100.0, 2),
                "pure_provider_valid_cite_rate_pct": round(pure_ans_valid_cite / ans_total * 100.0, 2),
                "pure_provider_gold_cite_rate_pct": round(pure_ans_gold_cite / ans_total * 100.0, 2),
                "unanswerable_refusal_rate_pct": round(unans_refused / unans_total * 100.0, 2),
                "fallback_warnings": fallback_warns,
            },
            "per_question": traces,
        }

    report = {
        "corpus": corpus_stats,
        "retrieval_ablation": ret_summary,
        "generation": gen_results,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== Multi-Document Real SCI PDF Evaluation Summary ===")
    print("Corpus:", json.dumps({k: v for k, v in corpus_stats.items() if k != "documents"}))
    for m_name, m_res in ret_summary.items():
        print(f"Retrieval [{m_name}]:", json.dumps(m_res))
    for p_name, p_res in gen_results.items():
        print(f"Generation [{p_name}]:", json.dumps(p_res["summary"]))


if __name__ == "__main__":
    asyncio.run(main())
