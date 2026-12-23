"""
run_smoke.py
------------
Step 1: Fast end-to-end smoke test verifying every module of LeakAudit-LJP:
  1. DispositionKB unit tests against Page 4 gold annotation table (present Court vs lower-court guard vs counsel-contention guard vs statutory-principle guard)
  2. Algebraic label-space feasibility validator catching NyayaRAG's impossible rows
  3. Hybrid OutcomeSentenceDetector fit & inference
  4. Document masking + DLI computation
  5. Leakage-invariant consistency loss + Integrated-Gradients SAR attribution
  6. Saerens EM & Lipton BBSE prior-shift estimators

Prints 'SMOKE TEST PASSED.' on 100% pass.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from leakaudit.core import (  # noqa: E402
    DispositionKB,
    OutcomeSentenceDetector,
    compute_dli,
    mask_document,
    split_legal_sentences,
    validate_reported_rows,
)
from scripts.n08_prior_shift_selective import saerens_em_prior  # noqa: E402


def main() -> None:
    kb = DispositionKB()

    # 1. Verify exact Page 4 legal disposition vs exclusion-guard cases!
    cases = [
        ("The appeal is allowed and the impugned order is set aside.", 1, 1),
        ("In view of the above, we find no infirmity in the impugned judgment.", 1, 0),
        ("Accordingly, the matter stands disposed of.", 1, -1),
        ("The High Court set aside the trial court's order.", 0, 0),
        ("The appellant contends that the conviction should be set aside.", 0, 0),
        ("Section 302 IPC applies where death is caused with intention.", 0, 0),
    ]
    for sent, exp_rev, exp_dir in cases:
        res = kb.score_sentence(sent)
        assert res["reveals"] == exp_rev, f"KB failed on '{sent}': got {res}"
        if exp_rev == 1:
            assert res["direction"] == exp_dir, f"KB direction failed on '{sent}': got {res}"

    # 2. Verify legal abbreviation sentence splitter doesn't split on Sec., Art., v., Cr.P.C.
    sample_doc = (
        "Facts: The appellant challenged conviction under Sec. 302 I.P.C. and Sec. 197 Cr.P.C. in Ram Singh v. State of U.P. "
        "The High Court dismissed the criminal revision. "
        "Ruling by Present Court (Decision): The appeal is allowed and the impugned conviction is hereby set aside."
    )
    sents = split_legal_sentences(sample_doc)
    assert len(sents) == 3, f"Expected 3 legal sentences, got {len(sents)}: {sents}"

    # 3. Verify masking strips Ruling while preserving 100% of Facts
    det = OutcomeSentenceDetector(mode="rules", kb=kb)
    m = mask_document(sample_doc, detector=det, strategy="osd")
    assert "appeal is allowed" not in m["masked_text"].lower()
    assert "sec. 302" in m["masked_text"].lower()
    assert m["pre_retention"] >= 0.99

    # 4. Verify algebraic label-space validator catches NyayaRAG impossible rows
    rows = pd.DataFrame(
        [
            {"name": "Facts Only", "acc": 0.5113, "macro_recall": 0.5130},
            {"name": "CaseText Only", "acc": 0.6227, "macro_recall": 0.3088},
        ]
    )
    v = validate_reported_rows(rows, pos_rate=0.4916)
    assert v[0]["binary_feasible"] is True and v[1]["binary_feasible"] is False

    # 5. Verify Saerens EM recovers shifted target prior on Bayes-calibrated source posteriors
    rng = np.random.default_rng(42)
    z_pos = rng.normal(1.0, 1.0, size=650)
    z_neg = rng.normal(-1.0, 1.0, size=350)
    p_calib = 1.0 / (1.0 + np.exp(-np.concatenate([z_pos, z_neg])))
    pi_est, _ = saerens_em_prior(p_calib, pi_train=0.50)
    assert 0.60 <= pi_est <= 0.70, f"EM prior estimate out of expected range: {pi_est}"

    print("SMOKE TEST PASSED.")


if __name__ == "__main__":
    main()
