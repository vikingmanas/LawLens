"""LeakAudit-LJP: Intelligent System for Detecting, Quantifying, and Mitigating Decision-Text Leakage in Legal Judgment Prediction."""

from .core import (
    DispositionKB,
    OutcomeSentenceDetector,
    compute_dli,
    load_dataset,
    mask_document,
    redact_pocso_pii,
    split_legal_sentences,
    validate_reported_rows,
)

__all__ = [
    "DispositionKB",
    "OutcomeSentenceDetector",
    "compute_dli",
    "load_dataset",
    "mask_document",
    "mask_documents_batch",
    "redact_pocso_pii",
    "split_legal_sentences",
    "validate_reported_rows",
]
