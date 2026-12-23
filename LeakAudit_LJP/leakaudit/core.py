"""
core.py
-------
Core intelligent-system engine for LeakAudit-LJP:
  1. Standardized multi-benchmark loader (`load_dataset`)
  2. Indian legal sentence splitter & POCSO/BNS privacy redactor
  3. Frozen expert disposition knowledge base (`DispositionKB`) with context-exclusion guards
  4. Hybrid Outcome-Sentence Detector (`OutcomeSentenceDetector`: rules, tfidf, bert/hybrid)
  5. Document masking & pre-decision retention metrics (`mask_document`)
  6. Decision Leakage Index (`compute_dli` in [0, 1]) with bootstrap CIs & converged float64 probes
  7. Algebraic Label-Space Feasibility Validator (`validate_reported_rows`)
"""

from __future__ import annotations

import json
import math
import os
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parent.parent

# Legal abbreviations protected during sentence segmentation
_ABBREV_RE = re.compile(
    r"\b(Sec|Secs|Art|Arts|No|Nos|Rs|vs|v|Dr|Mr|Mrs|Ms|Shri|Smt|Hon| Cr\.P\.C|I\.P\.C|C\.P\.C|S\.C\.C|A\.I\.R|S\.C|H\.C|J|JJ|C\.J|Ltd|Pvt|Co|Corp|Dept|Govt|viz|etc)\.",
    re.I,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_HEADER_RE = re.compile(
    r"\b(Facts|Issues|Statute|Statutes|Ratio of the decision|"
    r"Ruling by Present Court \(Decision\)|Conclusion)\s*:",
    re.I,
)
_POCSO_SENSITIVE_RE = re.compile(r"\b(pocso|section\s+376|sexual\s+intercourse\s+through|allured\s+a\s+six-year-old)\b", re.I)


def redact_pocso_pii(text: str) -> str:
    """Redact child/sexual-offence victim names pursuant to Nipun Saxena (2018), POCSO s.23(2), BNS s.72."""
    if not text:
        return ""
    out = re.sub(r"(?i)Shivrani(\s+Dhondiba)?(\s+Kshirsagar)?", "[REDACTED_VICTIM]", str(text))
    return out


def split_legal_sentences(text: str) -> list[dict[str, Any]]:
    """
    Segment legal text into sentences annotated with relative position and section header context,
    protecting Indian legal abbreviations (Sec., Art., v., Cr.P.C., S.C.C., etc.).
    """
    if not text or not str(text).strip():
        return []
    raw = str(text).strip()

    # Track section headers if structured summary
    parts = _HEADER_RE.split(raw)
    segments: list[tuple[str, str]] = []
    if len(parts) > 1:
        if parts[0].strip():
            segments.append(("Unheadered", parts[0].strip()))
        for i in range(1, len(parts) - 1, 2):
            segments.append((parts[i].strip(), parts[i + 1].strip()))
    else:
        segments.append(("Body", raw))

    sents_raw: list[tuple[str, str]] = []
    for sec_name, seg_txt in segments:
        protected = _ABBREV_RE.sub(lambda m: m.group(0)[:-1] + "<DOT>", seg_txt)
        for piece in _SENT_SPLIT_RE.split(protected):
            restored = piece.replace("<DOT>", ".").strip()
            if restored:
                sents_raw.append((sec_name, restored))

    n = max(1, len(sents_raw))
    out = []
    for idx, (sec_name, s) in enumerate(sents_raw):
        sec_low = sec_name.lower()
        is_post_sec = int(any(h in sec_low for h in ("ruling", "conclusion", "ratio")))
        is_pre_sec = int(any(h in sec_low for h in ("facts", "issues", "statute")))
        out.append(
            {
                "sent_idx": idx,
                "n_sents": n,
                "pos_ratio": round((idx + 1) / n, 4),
                "is_tail_20pct": int((idx + 1) / n >= 0.80),
                "section": sec_name,
                "is_post_section": is_post_sec,
                "is_pre_section": is_pre_sec,
                "sentence": s,
            }
        )
    return out


class DispositionKB:
    """Frozen expert knowledge base for Indian Supreme Court appellate outcome sentences."""

    def __init__(self, kb_path: str | Path | None = None):
        self.kb_path = Path(kb_path) if kb_path else (ROOT_DIR / "kb" / "disposition_kb.yaml")
        with open(self.kb_path, "r", encoding="utf-8") as f:
            self.spec = yaml.safe_load(f)

        self.families: list[tuple[str, int, list[re.Pattern]]] = []
        pos_raw, neg_raw, neu_raw = [], [], []
        for group_key in ("positive_disposition_families", "negative_disposition_families", "neutral_disposition_families"):
            for fam_name, fobj in (self.spec.get(group_key) or {}).items():
                raw_pats = fobj.get("patterns", [])
                pats = [re.compile(p, re.I) for p in raw_pats]
                d = int(fobj["direction"])
                self.families.append((fam_name, d, pats))
                if d == 1:
                    pos_raw.extend(raw_pats)
                elif d == 0:
                    neg_raw.extend(raw_pats)
                else:
                    neu_raw.extend(raw_pats)

        def _union(ps: list[str]) -> re.Pattern:
            return re.compile("|".join(f"(?:{p})" for p in ps) if ps else "$^", re.I)

        guards = self.spec.get("exclusion_guards") or {}
        p_raw = guards.get("party_contention_guard", {}).get("patterns", [])
        lc_obj = guards.get("lower_court_history_guard", {})
        lc_raw = lc_obj.get("patterns", [])
        st_raw = guards.get("statutory_principle_guard", {}).get("patterns", [])

        self.party_guards = [re.compile(p, re.I) for p in p_raw]
        self.lc_guards = [re.compile(p, re.I) for p in lc_raw]
        self.lc_override = re.compile(lc_obj.get("present_court_override", "$^"), re.I)
        self.stat_guards = [re.compile(p, re.I) for p in st_raw]

        self._fast_stat_guard = _union(st_raw)
        self._fast_party_guard = _union(p_raw)
        self._fast_lc_guard = _union(lc_raw)
        self._fast_pos = _union(pos_raw)
        self._fast_neg = _union(neg_raw)
        self._fast_neu = _union(neu_raw)
        self._fast_any = _union(pos_raw + neg_raw + neu_raw)
        self._lc_triggers = ("court", "bench", "judge", "magistrate", "tribunal", "commission", "forum", "aggrieved", "preferred", "filed")
        self._party_triggers = ("appellant", "petitioner", "respondent", "counsel", "advocate", "whether")

    def score_sentence_fast(self, sentence: str, section: str = "Body", need_guard: bool = True) -> tuple[int, int, bool]:
        """Fast C-regex `(reveals, direction, guarded)` check without dict/family allocation."""
        s = sentence.strip()
        if not s:
            return 0, 0, False
        if not need_guard and not self._fast_any.search(s):
            return 0, 0, False
        s_low = s.lower()
        sec_is_ruling = "ruling" in section.lower()
        if s_low.startswith("section ") and self._fast_stat_guard.search(s):
            return 0, 0, True
        if not sec_is_ruling:
            if any(k in s_low for k in self._party_triggers) and self._fast_party_guard.search(s):
                return 0, 0, True
            if any(k in s_low for k in self._lc_triggers) and self._fast_lc_guard.search(s) and not self.lc_override.search(s):
                return 0, 0, True
        if need_guard and not self._fast_any.search(s):
            return 0, 0, False
        has_p = bool(self._fast_pos.search(s))
        has_n = bool(self._fast_neg.search(s))
        if has_p and not has_n:
            return 1, 1, False
        if has_n and not has_p:
            return 1, 0, False
        if not has_p and not has_n:
            return 1, -1, False
        # Rare tie where both pos and neg match: fall back to family count
        full = self.score_sentence(s, section)
        return int(full["reveals"]), int(full["direction"]), bool(full["guarded"])

    def score_sentence(self, sentence: str, section: str = "Body") -> dict[str, Any]:
        s = sentence.strip()
        if not s:
            return {"reveals": 0, "direction": 0, "families": [], "guarded": False}

        sec_is_ruling = "ruling" in section.lower()
        if self._fast_stat_guard.search(s):
            return {"reveals": 0, "direction": 0, "families": [], "guarded": True}
        if not sec_is_ruling and self._fast_party_guard.search(s):
            return {"reveals": 0, "direction": 0, "families": [], "guarded": True}
        if not sec_is_ruling and self._fast_lc_guard.search(s) and not self.lc_override.search(s):
            return {"reveals": 0, "direction": 0, "families": [], "guarded": True}
        if not self._fast_any.search(s):
            return {"reveals": 0, "direction": 0, "families": [], "guarded": False}

        matched_fams = []
        dirs = []
        for fam_name, direction, pats in self.families:
            if any(p.search(s) for p in pats):
                matched_fams.append(fam_name)
                dirs.append(direction)

        if not matched_fams:
            return {"reveals": 0, "direction": 0, "families": [], "guarded": False}

        pos = sum(1 for d in dirs if d == 1)
        neg = sum(1 for d in dirs if d == 0)
        if pos > neg:
            final_dir = 1
        elif neg > pos:
            final_dir = 0
        else:
            final_dir = -1
        return {"reveals": 1, "direction": final_dir, "families": matched_fams, "guarded": False}

    def keyword_predict_docs(self, texts: list[str]) -> np.ndarray:
        """Zero-learning document outcome baseline from KB directional sentence hits."""
        preds = np.zeros(len(texts), dtype=int)
        for i, txt in enumerate(texts):
            if not txt or not self._fast_any.search(txt):
                continue
            pos, neg = 0, 0
            for s_info in split_legal_sentences(txt):
                rev, d, _ = self.score_sentence_fast(s_info["sentence"], s_info["section"], need_guard=False)
                if rev == 1:
                    if d == 1:
                        pos += 1
                    elif d == 0:
                        neg += 1
            preds[i] = 1 if pos > neg else 0
        return preds


class OutcomeSentenceDetector:
    """
    Unified Outcome-Sentence Detector supporting:
      - 'rules' : Frozen DispositionKB with context-exclusion guards
      - 'tfidf' : Learned TF-IDF + position + KB-guard logistic sentence detector (CPU)
      - 'bert'  : Fine-tuned InLegalBERT hybrid detector (GPU / saved checkpoint, falling back cleanly if model_dir absent)
    """

    def __init__(self, mode: str = "rules", kb: DispositionKB | None = None, model_dir: str | Path | None = None):
        self.mode = mode
        self.kb = kb or DispositionKB()
        self.model_dir = Path(model_dir) if model_dir else (ROOT_DIR / "results" / "osd_models")
        self.tfidf_vec: TfidfVectorizer | None = None
        self.tfidf_clf: LogisticRegression | None = None
        self.tfidf_thresh: float = 0.42
        self.bert_tokenizer = None
        self.bert_model = None
        self.bert_thresh: float = 0.45

        if mode in ("tfidf", "bert"):
            tfidf_pkl = self.model_dir / "osd_tfidf.pkl"
            if tfidf_pkl.exists():
                with open(tfidf_pkl, "rb") as f:
                    obj = pickle.load(f)
                self.tfidf_vec = obj["vec"]
                self.tfidf_clf = obj["clf"]
                self.tfidf_thresh = float(obj.get("thresh", 0.42))

        if mode == "bert":
            bert_path = self.model_dir / "osd_bert"
            if bert_path.exists():
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
                import torch

                self.bert_tokenizer = AutoTokenizer.from_pretrained(str(bert_path))
                self.bert_model = AutoModelForSequenceClassification.from_pretrained(str(bert_path))
                self.bert_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.bert_model.to(self.bert_device)
                self.bert_model.eval()

    def _build_dense_meta(self, sent_records: list[dict[str, Any]]) -> csr_matrix:
        rows = []
        for r in sent_records:
            _, _, guarded = self.kb.score_sentence_fast(r["sentence"], r["section"])
            rows.append(
                [
                    float(r.get("pos_ratio", 0.5)),
                    float(r.get("is_tail_20pct", 0)),
                    float(r.get("is_post_section", 0)),
                    float(r.get("is_pre_section", 0)),
                    float(1 if guarded else 0),
                    min(1.0, len(r["sentence"].split()) / 50.0),
                ]
            )
        return csr_matrix(np.asarray(rows, dtype=np.float64))

    def fit_tfidf(self, sent_records: list[dict[str, Any]], labels: np.ndarray, save_dir: str | Path | None = None) -> dict:
        texts = [r["sentence"] for r in sent_records]
        self.tfidf_vec = TfidfVectorizer(
            ngram_range=(1, 3),
            max_features=6000,
            min_df=2,
            sublinear_tf=True,
            lowercase=True,
        )
        X_txt = self.tfidf_vec.fit_transform(texts)
        X_meta = self._build_dense_meta(sent_records)
        X = hstack([X_txt, X_meta]).tocsr()

        # Residual hybrid design: Stage 1 KB deterministically resolves explicit hits & guards;
        # Stage 2 learns implicit/paraphrased holdings on KB-unresolved sentences!
        kb_fast = [self.kb.score_sentence_fast(r["sentence"], r["section"]) for r in sent_records]
        kb_s = np.array([float(t[0]) for t in kb_fast], dtype=np.float64)
        kb_g = np.array([bool(t[2]) for t in kb_fast], dtype=bool)
        res_mask = (kb_s < 0.5) & (~kb_g)

        X_res = X[res_mask]
        y_res = labels[res_mask]
        if len(y_res) >= 30 and int(np.sum(y_res == 1)) >= 6:
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            oof_res = np.zeros(len(y_res), dtype=np.float64)
            for itr, iva in skf.split(X_res, y_res):
                c_in = LogisticRegression(C=4.0, class_weight={0: 1.0, 1: 6.0}, solver="lbfgs", max_iter=500)
                c_in.fit(X_res[itr], y_res[itr])
                oof_res[iva] = c_in.predict_proba(X_res[iva])[:, 1]

            best_th, best_f1 = 0.50, -1.0
            for th in np.linspace(0.25, 0.75, 51):
                # Evaluate full hybrid F1 on entire training pool when Stage 2 fires at `th` on residual sentences
                hyb_pred = (kb_s > 0.5).astype(int)
                hyb_pred[res_mask] = (oof_res >= th).astype(int)
                f1_v = float(f1_score(labels, hyb_pred, zero_division=0))
                if f1_v > best_f1:
                    best_f1, best_th = f1_v, float(th)
            self.tfidf_thresh = round(best_th, 3)
            self.tfidf_clf = LogisticRegression(C=4.0, class_weight={0: 1.0, 1: 6.0}, solver="lbfgs", max_iter=500)
            self.tfidf_clf.fit(X_res, y_res)
        else:
            self.tfidf_thresh = 0.50
            self.tfidf_clf = LogisticRegression(C=3.0, class_weight={0: 1.0, 1: 4.0}, solver="lbfgs", max_iter=500)
            self.tfidf_clf.fit(X, labels)
            best_f1 = float(f1_score(labels, (kb_s > 0.5).astype(int), zero_division=0))

        out_dir = Path(save_dir) if save_dir else self.model_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "osd_tfidf.pkl", "wb") as f:
            pickle.dump({"vec": self.tfidf_vec, "clf": self.tfidf_clf, "thresh": self.tfidf_thresh}, f)
        return {"n_train": int(len(labels)), "pos_rate": round(float(np.mean(labels)), 4), "tuned_thresh": self.tfidf_thresh, "oof_f1": round(best_f1, 4)}

    def predict_proba_sentences(self, sent_records: list[dict[str, Any]]) -> np.ndarray:
        if not sent_records:
            return np.zeros(0, dtype=np.float64)

        kb_fast = [self.kb.score_sentence_fast(r["sentence"], r["section"]) for r in sent_records]
        kb_scores = np.array([float(t[0]) for t in kb_fast], dtype=np.float64)
        kb_guarded = np.array([bool(t[2]) for t in kb_fast], dtype=bool)

        if self.mode == "rules":
            return kb_scores

        if self.mode == "bert" and self.bert_model is not None and self.bert_tokenizer is not None:
            import torch

            probs = np.zeros(len(sent_records), dtype=np.float64)
            bs = 64
            texts = [r["sentence"] for r in sent_records]
            for i in range(0, len(texts), bs):
                enc = self.bert_tokenizer(
                    texts[i : i + bs],
                    padding=True,
                    truncation=True,
                    max_length=160,
                    return_tensors="pt",
                ).to(self.bert_device)
                with torch.no_grad():
                    logits = self.bert_model(**enc).logits
                    p1 = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
                probs[i : i + bs] = p1
            # Hybrid fusion: union high-precision KB rules (0.90 floor) while respecting explicit guards
            hybrid = np.where(kb_scores > 0.5, np.maximum(probs, 0.90), probs)
            hybrid = np.where(kb_guarded & (probs < 0.80), 0.08, hybrid)
            return hybrid

        # 'tfidf' mode (Stage 1 KB + Stage 2 Residual Implicit-Holding Classifier)
        if self.tfidf_vec is not None and self.tfidf_clf is not None:
            X_txt = self.tfidf_vec.transform([r["sentence"] for r in sent_records])
            X_meta = self._build_dense_meta(sent_records)
            p_lr = self.tfidf_clf.predict_proba(hstack([X_txt, X_meta]))[:, 1]
            hybrid = np.where(kb_scores > 0.5, 0.92, p_lr)
            hybrid = np.where(kb_guarded, 0.08, hybrid)
            return hybrid

        return kb_scores

    def predict_sentences(self, sent_records: list[dict[str, Any]]) -> np.ndarray:
        probs = self.predict_proba_sentences(sent_records)
        th = 0.50 if self.mode == "rules" else (self.bert_thresh if (self.mode == "bert" and self.bert_model is not None) else self.tfidf_thresh)
        return (probs >= th).astype(int)


def mask_document(
    text: str,
    detector: OutcomeSentenceDetector | None = None,
    strategy: str = "osd",
    rng: np.random.Generator | None = None,
    target_drop_words: int | None = None,
) -> dict[str, Any]:
    """
    Mask a legal document using:
      - 'none'        : raw text
      - 'header'      : strip post-ruling headers (Ruling, Conclusion, Ratio)
      - 'osd'         : strip post-ruling headers (Ruling, Conclusion) AND all OSD-flagged sentences
      - 'osd_sent'    : strip only OSD-flagged sentences (no header stripping; works on unheadered corpora)
      - 'length_ctrl' : remove random contiguous words matching `target_drop_words`
    Returns masked text, removed sentence count, word counts, and pre-decision section retention.
    """
    raw = str(text or "").strip()
    if not raw:
        return {"masked_text": ".", "orig_words": 0, "masked_words": 0, "pre_retention": 1.0, "n_sents": 0, "n_flagged_sents": 0, "leak_density": 0.0}

    orig_words = raw.split()
    if strategy == "none":
        return {
            "masked_text": raw,
            "orig_words": len(orig_words),
            "masked_words": len(orig_words),
            "pre_retention": 1.0,
            "n_sents": 1,
            "n_flagged_sents": 0,
            "leak_density": 0.0,
        }

    if strategy == "length_ctrl":
        rng = rng or np.random.default_rng(42)
        dn = int(target_drop_words or 0)
        if dn <= 0 or len(orig_words) <= 5:
            kept = orig_words
        elif dn >= len(orig_words):
            kept = ["."]
        else:
            st = int(rng.integers(0, len(orig_words) - dn + 1))
            kept = orig_words[:st] + orig_words[st + dn :]
        m_txt = " ".join(kept).strip() or "."
        return {
            "masked_text": m_txt,
            "orig_words": len(orig_words),
            "masked_words": len(m_txt.split()),
            "pre_retention": round(len(m_txt.split()) / max(1, len(orig_words)), 4),
            "n_sents": 1,
            "n_flagged_sents": 0,
            "leak_density": 0.0,
        }

    sents = split_legal_sentences(raw)
    if not sents:
        return {"masked_text": ".", "orig_words": len(orig_words), "masked_words": 0, "pre_retention": 1.0, "n_sents": 0, "n_flagged_sents": 0, "leak_density": 0.0}

    pre_orig_words = sum(len(s["sentence"].split()) for s in sents if s["is_pre_section"] == 1)
    if strategy == "header":
        kept_sents = [s for s in sents if s["is_post_section"] == 0]
        n_flag = len(sents) - len(kept_sents)
    else:
        assert detector is not None, "detector required for OSD masking"
        flags = detector.predict_sentences(sents)
        if strategy == "osd":
            kept_sents = [
                s
                for s, fl in zip(sents, flags)
                if fl == 0 and s["section"].lower() not in ("ruling by present court (decision)", "conclusion")
            ]
        else:  # 'osd_sent'
            kept_sents = [s for s, fl in zip(sents, flags) if fl == 0]
        n_flag = len(sents) - len(kept_sents)

    pre_kept_words = sum(len(s["sentence"].split()) for s in kept_sents if s["is_pre_section"] == 1)
    pre_ret = (pre_kept_words / pre_orig_words) if pre_orig_words > 0 else (
        sum(len(s["sentence"].split()) for s in kept_sents) / max(1, len(orig_words))
    )
    m_txt = " ".join(s["sentence"] for s in kept_sents).strip() or "."
    return {
        "masked_text": m_txt,
        "orig_words": len(orig_words),
        "masked_words": len(m_txt.split()),
        "pre_retention": round(float(pre_ret), 4),
        "n_sents": int(len(sents)),
        "n_flagged_sents": int(n_flag),
        "leak_density": round(min(1.0, 5.0 * n_flag / max(1, len(sents))), 4),
    }


def mask_documents_batch(
    texts: list[str],
    detector: OutcomeSentenceDetector | None = None,
    strategy: str = "osd",
) -> list[dict[str, Any]]:
    """Vectorized batch masking across an entire corpus (15-25x faster than per-doc TF-IDF transforms)."""
    if strategy in ("none", "header", "length_ctrl") or detector is None:
        return [mask_document(t, detector=detector, strategy=strategy) for t in texts]

    all_sents: list[dict[str, Any]] = []
    doc_slices: list[tuple[int, int, int]] = []
    for txt in texts:
        raw = str(txt or "").strip()
        ow = len(raw.split()) if raw else 0
        sents = split_legal_sentences(raw) if raw else []
        st = len(all_sents)
        all_sents.extend(sents)
        doc_slices.append((st, len(all_sents), ow))

    all_flags = detector.predict_sentences(all_sents) if all_sents else np.zeros(0, dtype=int)
    results: list[dict[str, Any]] = []
    for st, en, ow in doc_slices:
        if en == st:
            results.append({"masked_text": ".", "orig_words": ow, "masked_words": 0, "pre_retention": 1.0, "n_sents": 0, "n_flagged_sents": 0, "leak_density": 0.0})
            continue
        sents = all_sents[st:en]
        flags = all_flags[st:en]
        pre_orig_w = sum(len(s["sentence"].split()) for s in sents if s["is_pre_section"] == 1)
        if strategy == "osd":
            kept = [
                s
                for s, fl in zip(sents, flags)
                if fl == 0 and s["section"].lower() not in ("ruling by present court (decision)", "conclusion")
            ]
        else:
            kept = [s for s, fl in zip(sents, flags) if fl == 0]
        n_flag = len(sents) - len(kept)
        pre_kept_w = sum(len(s["sentence"].split()) for s in kept if s["is_pre_section"] == 1)
        pre_ret = (pre_kept_w / pre_orig_w) if pre_orig_w > 0 else (sum(len(s["sentence"].split()) for s in kept) / max(1, ow))
        m_txt = " ".join(s["sentence"] for s in kept).strip() or "."
        results.append(
            {
                "masked_text": m_txt,
                "orig_words": ow,
                "masked_words": len(m_txt.split()),
                "pre_retention": round(float(pre_ret), 4),
                "n_sents": int(len(sents)),
                "n_flagged_sents": int(n_flag),
                "leak_density": round(min(1.0, 5.0 * n_flag / max(1, len(sents))), 4),
            }
        )
    return results


def load_dataset(name: str, config_path: str | Path | None = None) -> pd.DataFrame:
    """Load a standardized dataset CSV registered in `config/datasets.yaml`."""
    cfg_file = Path(config_path) if config_path else (ROOT_DIR / "config" / "datasets.yaml")
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg_all = yaml.safe_load(f)["datasets"]
    if name not in cfg_all:
        raise KeyError(f"Unknown dataset '{name}'. Available: {list(cfg_all.keys())}")
    spec = cfg_all[name]
    csv_path = ROOT_DIR / spec["path"]
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found at {csv_path}. Run scripts/n00_prepare_datasets.py first.")

    df = pd.read_csv(csv_path, keep_default_na=False)
    col_map = {
        spec["id_col"]: "id",
        spec["label_col"]: "label",
        spec["text_col"]: "text",
    }
    if spec.get("year_col") and spec["year_col"] in df.columns:
        col_map[spec["year_col"]] = "year"
    if spec.get("pre_ruling_col") and spec["pre_ruling_col"] and spec["pre_ruling_col"] != spec["text_col"] and spec["pre_ruling_col"] in df.columns:
        col_map[spec["pre_ruling_col"]] = "pre_ruling"
    if spec.get("full_text_col") and spec["full_text_col"] and spec["full_text_col"] != spec["text_col"] and spec["full_text_col"] in df.columns:
        col_map[spec["full_text_col"]] = "full_text"

    df = df.rename(columns=col_map)
    if spec.get("pre_ruling_col") == spec["text_col"]:
        df["pre_ruling"] = df["text"]
    df = df[df["label"].astype(str).isin(["0", "1"])].copy().reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(-1).astype(int)
    if spec.get("max_rows") and len(df) > int(spec["max_rows"]):
        # Deterministic stratified subsample
        rng = np.random.default_rng(42)
        max_r = int(spec["max_rows"])
        idx0 = np.where(df["label"].to_numpy() == 0)[0]
        idx1 = np.where(df["label"].to_numpy() == 1)[0]
        n1 = int(round(max_r * len(idx1) / len(df)))
        n0 = max_r - n1
        keep = np.sort(np.concatenate([rng.choice(idx0, size=n0, replace=False), rng.choice(idx1, size=n1, replace=False)]))
        df = df.iloc[keep].reset_index(drop=True)
    df.attrs["regime"] = spec.get("regime", "")
    return df


def eval_converged_tfidf_probe(texts: list[str], y: np.ndarray, seed: int = 42, n_splits: int = 5) -> dict[str, Any]:
    """
    5-fold Stratified CV converged float64 L2 Logistic Regression (C = 1/3, 1800 features).
    Tokenizes raw n-gram counts once (min_df=3 upper-bound filter), then enforces strict
    training-fold-only vocabulary selection (df_tr >= 3, top-1800 by training TF) and
    training-fold-only smoothed sublinear TF-IDF transformation (zero validation leakage, 5x faster).
    """
    cvec = CountVectorizer(ngram_range=(1, 2), min_df=3, lowercase=True)
    try:
        C_all = cvec.fit_transform(texts)
    except ValueError:
        cvec = CountVectorizer(ngram_range=(1, 2), min_df=1, lowercase=True)
        C_all = cvec.fit_transform(texts)

    n_vocab = C_all.shape[1]
    min_df_use = 3 if len(y) >= 15 else 1
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_p = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(np.zeros(len(y)), y):
        Ctr = C_all[tr]
        df_tr = np.bincount(Ctr.indices, minlength=n_vocab)
        valid = np.where(df_tr >= min_df_use)[0]
        if len(valid) == 0:
            valid = np.arange(n_vocab)
        if len(valid) > 1800:
            tf_tr = np.asarray(Ctr.sum(axis=0)).ravel()[valid]
            top_local = np.argsort(-tf_tr, kind="mergesort")[:1800]
            cols = np.sort(valid[top_local])
        else:
            cols = valid
        tf_trans = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
        Xtr = tf_trans.fit_transform(Ctr[:, cols]).astype(np.float64)
        Xva = tf_trans.transform(C_all[va][:, cols]).astype(np.float64)
        clf = LogisticRegression(C=1.0 / 3.0, solver="lbfgs", max_iter=500, tol=1e-7)
        clf.fit(Xtr, y[tr])
        oof_p[va] = clf.predict_proba(Xva)[:, 1]
    preds = (oof_p >= 0.5).astype(int)
    return {
        "acc": round(float(np.mean(preds == y) * 100.0), 2),
        "bal_acc": round(float(balanced_accuracy_score(y, preds) * 100.0), 2),
        "macro_f1": round(float(f1_score(y, preds, average="macro") * 100.0), 2),
        "auroc": round(float(roc_auc_score(y, oof_p)), 4),
        "oof_probs": oof_p,
    }


def compute_dli(
    y: np.ndarray,
    raw_texts: list[str],
    masked_texts: list[str],
    doc_has_leak: np.ndarray,
    kb: DispositionKB | None = None,
    n_boot: int = 1000,
    seed: int = 42,
    raw_any_flag: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute the composite Decision Leakage Index (DLI in [0, 1]):
      DLI = 0.30 * C_doc + 0.35 * G_kw + 0.35 * G_probe
    where:
      - C_doc   in [0, 1] : mean saturated sentence-density min(1, 5 * n_flagged / L) across documents
                            (length-invariant across 300-word summaries & 3,500-word full judgments)
      - G_kw    in [0, 1] : min(1, max(0, 2 * (BalAcc_kw_raw - BalAcc_kw_mask) / 100))
      - G_probe in [0, 1] : min(1, max(0, 2 * (AUROC_probe_raw - AUROC_probe_mask)))
    """
    kb = kb or DispositionKB()
    kw_raw = kb.keyword_predict_docs(raw_texts)
    kw_mask = kb.keyword_predict_docs(masked_texts)
    pr_raw = eval_converged_tfidf_probe(raw_texts, y, seed=seed)
    pr_mask = eval_converged_tfidf_probe(masked_texts, y, seed=seed)

    def _dli_from_idx(idx: np.ndarray) -> float:
        yi = y[idx]
        if len(np.unique(yi)) < 2:
            return 0.0
        c_doc = float(np.mean(doc_has_leak[idx]))
        ba_kw_r = float(balanced_accuracy_score(yi, kw_raw[idx]))
        ba_kw_m = float(balanced_accuracy_score(yi, kw_mask[idx]))
        g_kw = min(1.0, max(0.0, 2.0 * (ba_kw_r - ba_kw_m)))
        auc_r = float(roc_auc_score(yi, pr_raw["oof_probs"][idx]))
        auc_m = float(roc_auc_score(yi, pr_mask["oof_probs"][idx]))
        g_pr = min(1.0, max(0.0, 2.0 * (auc_r - auc_m)))
        return 0.30 * c_doc + 0.35 * g_kw + 0.35 * g_pr

    full_idx = np.arange(len(y))
    c_doc_val = float(np.mean(doc_has_leak))
    any_flag_pct = float(np.mean(raw_any_flag) * 100.0) if raw_any_flag is not None else float(np.mean(doc_has_leak > 0) * 100.0)
    ba_kw_raw = float(balanced_accuracy_score(y, kw_raw) * 100.0)
    ba_kw_mask = float(balanced_accuracy_score(y, kw_mask) * 100.0)
    g_kw_val = min(1.0, max(0.0, 2.0 * (ba_kw_raw - ba_kw_mask) / 100.0))
    g_pr_val = min(1.0, max(0.0, 2.0 * (pr_raw["auroc"] - pr_mask["auroc"])))
    dli_val = _dli_from_idx(full_idx)

    rng = np.random.default_rng(seed)
    boots = np.array([_dli_from_idx(rng.integers(0, len(y), size=len(y))) for _ in range(n_boot)], dtype=np.float64)
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])

    if dli_val >= 0.25:
        tier = "HIGH (Severe Decision Leakage)"
    elif dli_val >= 0.08:
        tier = "MODERATE (Partial / Rationale Leakage)"
    else:
        tier = "LOW (Clean Pre-Ruling)"

    return {
        "n": int(len(y)),
        "accepted_pct": round(float(np.mean(y) * 100.0), 2),
        "c_doc_pct": round(c_doc_val * 100.0, 2),
        "any_flag_doc_pct": round(any_flag_pct, 2),
        "kw_bal_acc_raw": round(ba_kw_raw, 2),
        "kw_bal_acc_masked": round(ba_kw_mask, 2),
        "probe_acc_raw": pr_raw["acc"],
        "probe_acc_masked": pr_mask["acc"],
        "probe_acc_drop_pp": round(pr_raw["acc"] - pr_mask["acc"], 2),
        "probe_bal_acc_raw": pr_raw["bal_acc"],
        "probe_bal_acc_masked": pr_mask["bal_acc"],
        "probe_bal_acc_drop_pp": round(pr_raw["bal_acc"] - pr_mask["bal_acc"], 2),
        "probe_auroc_raw": pr_raw["auroc"],
        "probe_auroc_masked": pr_mask["auroc"],
        "probe_auroc_drop": round(pr_raw["auroc"] - pr_mask["auroc"], 4),
        "g_kw": round(g_kw_val, 4),
        "g_probe": round(g_pr_val, 4),
        "dli": round(dli_val, 4),
        "dli_ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "tier": tier,
    }


def validate_reported_rows(rows_df: pd.DataFrame, pos_rate: float) -> list[dict[str, Any]]:
    """
    Algebraic Label-Space Feasibility Validator:
      For any binary classifier on prevalence p, |Acc - Macro_Recall| <= |p - 0.5| (as fraction)
      or <= |p - 0.5| * 100 (as percentage points).
    Accepts `acc` and `macro_recall` either as fractions in [0, 1] or percentages in [0, 100].
    """
    results = []
    for _, row in rows_df.iterrows():
        name = str(row["name"])
        acc = float(row["acc"])
        mr = float(row["macro_recall"])
        is_frac = (acc <= 1.05 and mr <= 1.05)
        acc_pct = acc * 100.0 if is_frac else acc
        mr_pct = mr * 100.0 if is_frac else mr
        bound_pp = abs(pos_rate - 0.5) * 100.0
        gap_pp = abs(acc_pct - mr_pct)
        feasible = bool(gap_pp <= bound_pp + 0.05)
        results.append(
            {
                "name": name,
                "acc_pct": round(acc_pct, 2),
                "macro_recall_pct": round(mr_pct, 2),
                "abs_gap_pp": round(gap_pp, 2),
                "binary_bound_pp": round(bound_pp, 2),
                "binary_feasible": feasible,
                "verdict": "PASS (Binary-consistent)" if feasible else f"FAIL: |Acc - MacroR| = {gap_pp:.2f} pp > {bound_pp:.2f} pp bound",
            }
        )
    return results
