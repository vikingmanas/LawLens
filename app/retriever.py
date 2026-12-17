"""Hybrid vector (sublinear TF-IDF cosine) + BM25 + legal-entity retriever."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

from .pdf_processor import ParagraphChunk

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by", "at",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "that", "this",
    "these", "those", "it", "its", "their", "his", "her", "which", "who", "whom",
    "what", "when", "where", "why", "how", "did", "does", "do", "has", "have", "had",
    "not", "no", "but", "if", "into", "about", "than", "then", "also", "such", "can",
    "could", "would", "should", "may", "might", "will", "shall", "under", "between",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Indian legal semantic synonym groups (handles paraphrased queries — Phase 1 Table 1.1)
LEGAL_SYNONYMS: List[Tuple[str, ...]] = [
    ("verdict", "decision", "ruling", "judgment", "outcome", "result", "held", "conclusion", "order"),
    ("dismissed", "rejected", "upheld", "acquitted", "acquittal", "affirmed", "failed", "lose", "lost"),
    ("allowed", "accepted", "overturned", "quashed", "reversed", "set", "aside", "win", "won", "succeeded"),
    ("convicted", "conviction", "guilty", "sentenced", "imprisonment", "punishment", "jail", "prison"),
    ("appellant", "petitioner", "state", "prosecution", "complainant"),
    ("respondent", "accused", "defendant", "defense", "defence"),
    ("electronic", "digital", "server", "computer", "logs", "hard", "drive", "65b"),
    ("certificate", "certification", "affidavit", "admissibility", "admissible", "inadmissible"),
    ("forge", "forged", "forgery", "fake", "fraud", "dishonest", "siphoned", "transfer", "vouchers"),
    ("signature", "signatures", "handwriting", "expert", "specimen"),
    ("statute", "statutes", "section", "sections", "provision", "provisions", "act", "ipc", "crpc", "article"),
    ("facts", "background", "allegations", "incident", "fir", "complaint"),
    ("issue", "issues", "question", "questions", "dispute", "consideration"),
    ("money", "funds", "crores", "rupees", "fine", "recovery", "financial"),
    ("custody", "seized", "chain", "evidence", "proof"),
    ("late", "belated", "delay", "delayed", "contemporaneous", "time"),
]

_SYN_LOOKUP: Dict[str, List[str]] = {}
for _grp in LEGAL_SYNONYMS:
    for _w in _grp:
        _SYN_LOOKUP[_w] = [x for x in _grp if x != _w]


def expand_query_tokens(tokens: List[str]) -> Dict[str, float]:
    """Return weighted query terms: exact terms=1.0, legal synonyms=0.45."""
    weights: Dict[str, float] = {}
    for t in tokens:
        weights[t] = 1.0
    for t in tokens:
        for syn in _SYN_LOOKUP.get(t, []):
            if syn not in weights:
                weights[syn] = 0.45
    return weights


def tokenize(text: str) -> List[str]:
    raw = TOKEN_RE.findall(text.lower())
    return [t for t in raw if len(t) > 1 and t not in STOPWORDS]


def ngrams(tokens: List[str]) -> List[str]:
    out = list(tokens)
    for i in range(len(tokens) - 1):
        out.append(f"{tokens[i]}_{tokens[i + 1]}")
    return out


class HybridLegalIndex:
    """In-memory vector index combining sublinear TF-IDF cosine similarity and BM25."""

    def __init__(self, chunks: List[ParagraphChunk]) -> None:
        self.chunks = chunks
        self.n_docs = len(chunks)
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.tfidf_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.doc_tokens: List[List[str]] = []
        self.doc_tf: List[Counter] = []
        self.doc_lens: np.ndarray = np.zeros(0, dtype=np.float32)
        self.avgdl: float = 1.0
        self.bm25_idf: Dict[str, float] = {}
        self._build()

    def _build(self) -> None:
        if not self.chunks:
            return

        doc_ngrams: List[List[str]] = []
        df_ngrams: Counter = Counter()
        df_unigrams: Counter = Counter()

        for ch in self.chunks:
            toks = tokenize(ch.text)
            self.doc_tokens.append(toks)
            self.doc_tf.append(Counter(toks))
            for t in set(toks):
                df_unigrams[t] += 1

            ngs = ngrams(toks)
            doc_ngrams.append(ngs)
            for ng in set(ngs):
                df_ngrams[ng] += 1

        self.doc_lens = np.array([max(1, len(t)) for t in self.doc_tokens], dtype=np.float32)
        self.avgdl = float(np.mean(self.doc_lens)) if self.n_docs else 1.0

        # BM25 IDF
        for term, df in df_unigrams.items():
            self.bm25_idf[term] = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

        # Vector TF-IDF matrix (cap vocab to top 8000 terms for fast cosine)
        vocab_items = [t for t, _ in df_ngrams.most_common(8000)]
        self.vocab = {t: i for i, t in enumerate(vocab_items)}
        v_size = len(self.vocab)
        if v_size == 0:
            return

        self.idf = np.array(
            [math.log((1.0 + self.n_docs) / (1.0 + df_ngrams[t])) + 1.0 for t in vocab_items],
            dtype=np.float32,
        )

        mat = np.zeros((self.n_docs, v_size), dtype=np.float32)
        for row_idx, ngs in enumerate(doc_ngrams):
            counts = Counter(ngs)
            for ng, cnt in counts.items():
                col = self.vocab.get(ng)
                if col is not None:
                    mat[row_idx, col] = (1.0 + math.log(cnt)) * self.idf[col]

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.tfidf_matrix = mat / norms

    def search(self, query: str, top_k: int = 5) -> List[Tuple[ParagraphChunk, float]]:
        if not self.chunks or self.tfidf_matrix.size == 0:
            return []

        q_toks = tokenize(query)
        if not q_toks:
            return []

        weighted_terms = expand_query_tokens(q_toks)

        # 1. Cosine similarity on sublinear TF-IDF vectors (exact + legal synonyms)
        q_ngs = Counter(ngrams(q_toks))
        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        for ng, cnt in q_ngs.items():
            col = self.vocab.get(ng)
            if col is not None:
                q_vec[col] = (1.0 + math.log(cnt)) * self.idf[col]
        for syn, w in weighted_terms.items():
            if w < 1.0:
                col = self.vocab.get(syn)
                if col is not None and q_vec[col] == 0.0:
                    q_vec[col] = w * self.idf[col]

        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec /= q_norm
            cos_scores = self.tfidf_matrix @ q_vec
        else:
            cos_scores = np.zeros(self.n_docs, dtype=np.float32)

        # 2. BM25 score (exact + weighted legal synonyms)
        k1, b = 1.5, 0.75
        bm25_scores = np.zeros(self.n_docs, dtype=np.float32)
        for term, term_w in weighted_terms.items():
            idf = self.bm25_idf.get(term, 0.0)
            if idf <= 0:
                continue
            for idx in range(self.n_docs):
                tf = self.doc_tf[idx].get(term, 0)
                if tf > 0:
                    dl = float(self.doc_lens[idx])
                    bm25_scores[idx] += term_w * idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self.avgdl))

        # Saturating BM25 normalization so a single weak term cannot rescale to 1.0
        bm25_norm = bm25_scores / (bm25_scores + 3.0)

        # 3. Direct statute / section number & decision-intent boosts
        q_low = query.lower()
        q_nums = set(re.findall(r"\b\d+[a-z]?\b", q_low))
        wants_decision = bool(re.search(r"\b(?:decision|verdict|ruling|conclusion|held|outcome|dismissed|allowed|acquitt|win|won|lose|lost)\b", q_low))
        boost = np.zeros(self.n_docs, dtype=np.float32)
        len_factor = np.ones(self.n_docs, dtype=np.float32)
        for idx, ch in enumerate(self.chunks):
            wc = len(ch.text.split())
            if wc < 18:
                len_factor[idx] = max(0.35, wc / 18.0)
            if q_nums:
                ch_low = ch.text.lower()
                hits = sum(1 for num in q_nums if re.search(rf"\b{re.escape(num)}\b", ch_low))
                if hits:
                    boost[idx] += min(0.15, 0.07 * hits)
            if wants_decision and ch.has_ruling_cue:
                boost[idx] += 0.14

        # Combined score in [0, 1]
        combined = (0.55 * cos_scores + 0.45 * bm25_norm) * len_factor + boost
        # Zero out chunks with zero lexical overlap
        zero_mask = (cos_scores <= 1e-6) & (bm25_scores <= 1e-6)
        combined[zero_mask] = 0.0

        order = np.argsort(-combined)[:top_k]
        results: List[Tuple[ParagraphChunk, float]] = []
        for idx in order:
            score = float(combined[idx])
            if score > 0.0:
                results.append((self.chunks[int(idx)], round(min(1.0, score), 4)))
        return results
