"""PDF ingestion, page/paragraph chunking, and Indian legal audit utilities."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import fitz  # PyMuPDF


STATUTE_PATTERNS = [
    re.compile(r"\bSection\s+\d+[A-Za-z]?(?:\(\d+\))?(?:\s+of\s+(?:the\s+)?[A-Z][A-Za-z\s,]{2,45})?", re.I),
    re.compile(r"\bArticle\s+\d+[A-Za-z]?(?:\(\d+\))?(?:\s+of\s+the\s+Constitution)?", re.I),
    re.compile(r"\b(?:IPC|Cr\.?P\.?C\.?|C\.?P\.?C\.?|BNS|BNSS|BSA|NDPS|POCSO|IT Act|Evidence Act)\b", re.I),
    re.compile(r"\bOrder\s+[IVXLC]+\s+Rule\s+\d+", re.I),
]

# High-precision conclusion markers for PDF chunk decision-intent boosting
RULING_CUE_PATTERNS = [
    re.compile(r"\bappeal\s+(?:is|stands|be)\s+(?:hereby\s+)?(?:allowed|accepted|dismissed|rejected)\b", re.I),
    re.compile(r"\b(?:conviction|sentence|order|judgment|decree|impugned\s+order)\s+(?:is|are|stands)\s+(?:hereby\s+)?(?:set\s+aside|quashed|upheld|affirmed|confirmed)\b", re.I),
    re.compile(r"\b(?:we\s+find\s+no\s+merit|devoid\s+of\s+merit|matter\s+is\s+remanded)\b", re.I),
    re.compile(r"\b(?:for\s+the\s+foregoing\s+reasons|in\s+the\s+result|accordingly,\s+the\s+appeal)\b", re.I),
]

# Exact M3 sentence-level outcome-cue regex from NyayaRAG_Reproduction/kaggle_inlegalbert_eval.py
M3_OUTCOME_RE = re.compile(
    r"(appeal\s+(is|are|stands?|be)\s+(accepted|allowed|dismissed|rejected|disposed|partly\s+allowed)|"
    r"appeals?\s+(is|are)\s+(accepted|allowed|dismissed|rejected)|"
    r"set\s+aside|quashed|upheld|affirmed|confirmed|remanded|"
    r"no\s+merit|merit\s+in\s+the\s+appeal|fails?\s+and\s+is\s+dismissed|"
    r"dismissed\s+with\s+costs|allowed\s+with\s+costs|"
    r"impugned\s+(judgment|order)\s+(is|are)\s+(set\s+aside|upheld|confirmed|quashed)|"
    r"##\s*pred[a-z_]*\s*:)",
    re.I,
)


@dataclass
class ParagraphChunk:
    chunk_id: str
    page: int
    paragraph: int
    text: str
    bbox: List[float]
    char_count: int
    statutes: List[str]
    has_ruling_cue: bool

    def to_dict(self) -> Dict:
        return asdict(self)


def _clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_statutes(text: str) -> List[str]:
    found: List[str] = []
    seen = set()
    for pat in STATUTE_PATTERNS:
        for m in pat.finditer(text):
            val = re.sub(r"\s+", " ", m.group(0)).strip(" ,.;:")
            key = val.lower()
            if key not in seen and len(val) >= 3:
                seen.add(key)
                found.append(val)
    return found


def has_ruling_cue(text: str) -> bool:
    return any(pat.search(text) for pat in RULING_CUE_PATTERNS)


def has_m3_outcome_cue(text: str) -> bool:
    """Detect any M3 outcome-cue pattern used in the NyayaRAG leakage audit."""
    return bool(M3_OUTCOME_RE.search(text or ""))


def parse_pdf_bytes(pdf_bytes: bytes, max_chunk_chars: int = 1200) -> Tuple[List[ParagraphChunk], Dict]:
    """Extract page- and paragraph-indexed chunks with bounding boxes from a PDF."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    chunks: List[ParagraphChunk] = []
    all_statutes: Dict[str, int] = {}
    ruling_cue_chunks: List[str] = []
    global_para = 0
    page_count = len(doc)

    for page_idx in range(page_count):
        page = doc[page_idx]
        page_num = page_idx + 1
        blocks = page.get_text("blocks")
        # Sort top-to-bottom, then left-to-right
        blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))

        page_para = 0
        for b in blocks:
            x0, y0, x1, y1, raw_text, _block_no, block_type = b
            if block_type != 0:  # skip image blocks
                continue
            cleaned = _clean_text(raw_text)
            if len(cleaned) < 20:
                continue

            # Split overly long blocks on double newlines or sentence boundaries
            sub_parts = [cleaned]
            if len(cleaned) > max_chunk_chars:
                sentences = re.split(r"(?<=[.!?])\s+", cleaned)
                sub_parts = []
                buf = ""
                for s in sentences:
                    if buf and len(buf) + len(s) + 1 > max_chunk_chars:
                        sub_parts.append(buf.strip())
                        buf = s
                    else:
                        buf = f"{buf} {s}".strip() if buf else s
                if buf:
                    sub_parts.append(buf.strip())

            for part in sub_parts:
                if len(part) < 15:
                    continue
                page_para += 1
                global_para += 1
                statutes = extract_statutes(part)
                for st in statutes:
                    all_statutes[st] = all_statutes.get(st, 0) + 1
                cue = has_ruling_cue(part)
                chunk_id = f"P{page_num}_Para{page_para}"
                if cue:
                    ruling_cue_chunks.append(chunk_id)

                chunks.append(
                    ParagraphChunk(
                        chunk_id=chunk_id,
                        page=page_num,
                        paragraph=page_para,
                        text=part,
                        bbox=[round(float(x0), 2), round(float(y0), 2), round(float(x1), 2), round(float(y1), 2)],
                        char_count=len(part),
                        statutes=statutes,
                        has_ruling_cue=cue,
                    )
                )

    doc.close()

    top_statutes = sorted(all_statutes.items(), key=lambda kv: (-kv[1], kv[0]))[:25]
    metadata = {
        "page_count": page_count,
        "paragraph_count": len(chunks),
        "total_words": sum(len(c.text.split()) for c in chunks),
        "statutes_detected": [{"name": k, "mentions": v} for k, v in top_statutes],
        "ruling_cue_count": len(ruling_cue_chunks),
        "ruling_cue_chunks": ruling_cue_chunks,
    }
    return chunks, metadata
