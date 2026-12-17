"""Source-grounded answer generation using Gemini API, Groq API, or local extractive fallback."""

from __future__ import annotations

import asyncio
import os
import re
from typing import Dict, List, Optional, Tuple

import httpx

from .pdf_processor import ParagraphChunk
from .retriever import expand_query_tokens, tokenize

SYSTEM_PROMPT = """You are LawLens, a strictly source-grounded legal research assistant.
Rules you MUST follow without exception:
1. Answer ONLY using the numbered source paragraphs provided below. Never use outside legal knowledge, assumptions, or unverified citations.
2. Every factual or legal claim MUST include an inline citation in the exact format [Page X, ¶Y] using ASCII square brackets matching the provided source headers.
3. If the provided paragraphs do not contain enough information to answer the question, respond clearly: "Not found in the uploaded document." and state what related information (if any) appears.
4. Keep the answer concise, structured, and faithful to the exact wording of the court record."""

GENERIC_LEGAL_FRAMING = {
    "court", "supreme", "high", "judgment", "judgement", "order", "ordered", "case",
    "section", "act", "law", "legal", "mentioned", "stated", "said", "according",
    "document", "judge", "appeal", "did", "was", "were", "what", "who", "how",
    "why", "many", "much", "any",
}


def _normalize_citations(text: str) -> str:
    return (
        text.replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("【", "[")
        .replace("】", "]")
    )


def _build_context(retrieved: List[Tuple[ParagraphChunk, float]]) -> str:
    blocks = []
    for ch, score in retrieved:
        blocks.append(f"[Page {ch.page}, ¶{ch.paragraph}] (relevance: {score:.2f})\n{ch.text}")
    return "\n\n---\n\n".join(blocks)


def _local_extractive_answer(query: str, retrieved: List[Tuple[ParagraphChunk, float]]) -> str:
    """Zero-API deterministic grounded answer built strictly from retrieved sentences."""
    q_words = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
    bullets: List[str] = []

    for ch, _score in retrieved[:3]:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ch.text) if len(s.strip()) > 20]
        if not sentences:
            snippet = ch.text[:320].strip()
        else:
            # Pick up to 2 highest-overlap sentences from this paragraph
            scored_s = []
            for idx, s in enumerate(sentences):
                s_words = set(re.findall(r"[a-z0-9]{3,}", s.lower()))
                overlap = len(q_words & s_words)
                scored_s.append((overlap, -idx, s))
            scored_s.sort(reverse=True)
            best = [s for _, _, s in scored_s[:2]]
            snippet = " ".join(best)

        bullets.append(f"- {snippet} [Page {ch.page}, ¶{ch.paragraph}]")

    header = "Based strictly on the uploaded document (Local Grounded Extractive Mode):"
    return header + "\n\n" + "\n".join(bullets)


async def _call_gemini(query: str, context: str, api_key: str, model: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [{"text": f"SOURCE PARAGRAPHS:\n{context}\n\nQUESTION:\n{query}"}],
            }
        ],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 700},
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, params={"key": api_key}, json=payload)
        resp.raise_for_status()
        data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise ValueError("Empty response from Gemini API.")
    parts = candidates[0].get("content", {}).get("parts", [])
    return _normalize_citations("".join(p.get("text", "") for p in parts).strip())


async def _call_groq(query: str, context: str, api_key: str, model: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 700,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"SOURCE PARAGRAPHS:\n{context}\n\nQUESTION:\n{query}"},
        ],
    }
    data = None
    async with httpx.AsyncClient(timeout=30.0) as client:
        for attempt in range(3):
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code == 429 and attempt < 2:
                await asyncio.sleep(3.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            break
    text = data["choices"][0]["message"]["content"].strip()
    return _normalize_citations(text)


def _passes_grounding_guard(
    query: str, retrieved: List[Tuple[ParagraphChunk, float]], min_score: float
) -> bool:
    if not retrieved or retrieved[0][1] < min_score:
        return False

    top_text = " ".join(ch.text for ch, _ in retrieved[:3])
    top_vocab = set(tokenize(top_text))
    content_toks = [t for t in tokenize(query) if t not in GENERIC_LEGAL_FRAMING]

    # Check explicit numeric tokens (e.g., "Section 74") against top-3 retrieved text
    q_nums = re.findall(r"\b\d+[a-z]?\b", query.lower())
    if q_nums:
        top_low = top_text.lower()
        if not any(re.search(rf"\b{re.escape(num)}\b", top_low) for num in q_nums):
            return False

    if not content_toks:
        return True

    exact_hits = sum(1 for t in content_toks if t in top_vocab)
    syn_hits = 0
    for t in content_toks:
        if t in top_vocab:
            continue
        syns = expand_query_tokens([t])
        if any(s in top_vocab for s in syns):
            syn_hits += 1

    if exact_hits == 0 and syn_hits == 0:
        return False
    return True


async def generate_grounded_answer(
    query: str,
    retrieved: List[Tuple[ParagraphChunk, float]],
    provider: str = "auto",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    min_score: float = 0.16,
) -> Dict:
    """Generate a strictly cited answer or refuse if retrieval confidence is below threshold."""
    if not _passes_grounding_guard(query, retrieved, min_score=min_score):
        return {
            "answer": (
                "Not found in the uploaded document. No paragraph met the minimum grounding "
                "similarity threshold for this query. Try rephrasing with terms or statutory "
                "sections that appear in the document."
            ),
            "grounded": False,
            "provider_used": "refusal_guard",
            "warning": None,
        }

    context = _build_context(retrieved)
    effective_provider = (provider or "auto").lower().strip()
    gemini_key = (api_key if effective_provider == "gemini" else None) or os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = (api_key if effective_provider == "groq" else None) or os.getenv("GROQ_API_KEY", "").strip()

    if effective_provider == "auto":
        if api_key and api_key.startswith("gsk_"):
            effective_provider = "groq"
            groq_key = api_key
        elif api_key:
            effective_provider = "gemini"
            gemini_key = api_key
        elif gemini_key:
            effective_provider = "gemini"
        elif groq_key:
            effective_provider = "groq"
        else:
            effective_provider = "local"

    warning: Optional[str] = None

    if effective_provider == "gemini" and gemini_key:
        try:
            ans = await _call_gemini(query, context, gemini_key, model or "gemini-2.0-flash")
            return {"answer": ans, "grounded": True, "provider_used": f"gemini ({model or 'gemini-2.0-flash'})", "warning": None}
        except Exception as exc:
            warning = f"Gemini API error ({exc.__class__.__name__}); fell back to Local Grounded Mode."

    elif effective_provider == "groq" and groq_key:
        groq_model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        try:
            ans = await _call_groq(query, context, groq_key, groq_model)
            return {"answer": ans, "grounded": True, "provider_used": f"groq ({groq_model})", "warning": None}
        except Exception as exc:
            warning = f"Groq API error ({exc.__class__.__name__}); fell back to Local Grounded Mode."

    ans = _local_extractive_answer(query, retrieved)
    return {
        "answer": ans,
        "grounded": True,
        "provider_used": "local_extractive",
        "warning": warning,
    }
