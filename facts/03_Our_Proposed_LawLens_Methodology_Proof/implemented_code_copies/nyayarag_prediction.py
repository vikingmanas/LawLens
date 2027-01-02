"""Inference for the NyayaRAG Stage B1 case-text + statutes classifier."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_JSON = MODEL_DIR / "stage_b1_metadata.json"
MODEL_NPZ = MODEL_DIR / "stage_b1_weights.npz"
TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _tokens(text: str) -> Counter:
    terms = TOKEN_RE.findall((text or "").lower())
    grams = list(terms)
    grams.extend(f"{terms[i]}_{terms[i + 1]}" for i in range(len(terms) - 1))
    return Counter(grams)


class NyayaRAGStageB1:
    """Saved full-corpus Stage B1 model, using the paper's two TF-IDF views."""

    def __init__(self) -> None:
        if not MODEL_JSON.exists() or not MODEL_NPZ.exists():
            raise FileNotFoundError(
                "Stage B1 model artifact is missing. From the repository root run: "
                "python -m app.train_nyayarag_model"
            )
        metadata = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
        arrays = np.load(MODEL_NPZ)
        self.case_vocab: Dict[str, int] = metadata["case_vocab"]
        self.section_vocab: Dict[str, int] = metadata["section_vocab"]
        self.case_idf = arrays["case_idf"].astype(np.float32)
        self.section_idf = arrays["section_idf"].astype(np.float32)
        self.weights = arrays["weights"].astype(np.float64)
        self.bias = float(arrays["bias"][0])
        self.platt_a = float(metadata.get("platt_a", 1.0))
        self.platt_b = float(metadata.get("platt_b", 0.0))
        self.is_calibrated = "platt_a" in metadata
        self.metrics = metadata["cross_validation_metrics"]
        self.calibration_metrics = metadata.get("oof_platt_calibration_metrics")

    @staticmethod
    def _encode(text: str, vocab: Dict[str, int], idf: np.ndarray) -> np.ndarray:
        row = np.zeros(len(vocab), dtype=np.float32)
        for term, count in _tokens(text).items():
            idx = vocab.get(term)
            if idx is not None:
                row[idx] = (1.0 + math.log(count)) * idf[idx]
        norm = float(np.linalg.norm(row))
        if norm > 0:
            row /= norm
        return row

    def predict(self, case_text: str, statutes_text: str) -> dict:
        case_vec = self._encode(case_text, self.case_vocab, self.case_idf)
        section_vec = self._encode(statutes_text, self.section_vocab, self.section_idf)
        features = np.concatenate([case_vec, section_vec])
        logit = float(features.astype(np.float64) @ self.weights + self.bias)
        raw_prob = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))
        cal_logit = self.platt_a * logit + self.platt_b
        probability = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, cal_logit))))
        return {
            "prediction": 1 if probability >= 0.5 else 0,
            "label": "Accepted" if probability >= 0.5 else "Rejected",
            "accepted_probability": round(probability, 4),
            "rejected_probability": round(1.0 - probability, 4),
            "raw_accepted_probability": round(raw_prob, 4),
            "calibrated": self.is_calibrated,
            "method": "NyayaRAG Stage B1: OOF Platt-calibrated CaseText + Statutes fusion",
            "cross_validation": self.metrics,
            "oof_platt_calibration": self.calibration_metrics,
        }
