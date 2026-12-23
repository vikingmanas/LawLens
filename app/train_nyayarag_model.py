"""Fit a deployable Stage B1 model from the local NyayaRAG reproduction data.

Run from the repository root after placing the three source archives in
NyayaRAG_Reproduction/data. Reported research scores remain the held-out 5-fold
out-of-fold scores; this command fits a separate full-data inference artifact.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
REPRO_DIR = ROOT / "NyayaRAG_Reproduction"
sys.path.insert(0, str(REPRO_DIR))

import run_methodology as methodology  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parent / "models"


def main() -> None:
    missing = [
        name
        for name in (
            "3.CaseText_Statutes.zip",
            "7.Facts Only.zip",
            "8.Facts_Statutes_Precedents.zip",
        )
        if not (REPRO_DIR / "data" / name).is_file()
    ]
    if missing:
        raise SystemExit(f"Missing NyayaRAG data archives in {REPRO_DIR / 'data'}: {missing}")

    os.chdir(REPRO_DIR)
    df = methodology.load_all_data()
    df = df[df["y_raw"].astype(str).isin(("0", "1"))].copy().reset_index(drop=True)
    y = df["y_raw"].astype(int).to_numpy(dtype=np.float32)
    case_texts = df["summarized_text"].fillna("").astype(str).tolist()
    section_texts = (df["sec_titles"].fillna("") + " " + df["sec_body"].fillna("")).astype(str).tolist()

    print(f"Fitting deployment artifact on {len(df):,} binary cases...", flush=True)
    case_vec = methodology.FastTfidf(max_features=1800, min_df=3, ngram_max=2)
    case_x = case_vec.fit_transform([Counter(methodology.tokenize(t, 2)) for t in case_texts])
    section_vec = methodology.FastTfidf(max_features=900, min_df=3, ngram_max=2)
    section_x = section_vec.fit_transform([Counter(methodology.tokenize(t, 2)) for t in section_texts])
    X = np.hstack([case_x, section_x]).astype(np.float32)

    x_t = torch.from_numpy(X.astype(np.float64))
    y_t = torch.from_numpy(y.astype(np.float64))
    model = nn.Linear(X.shape[1], 1, dtype=torch.float64)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=500, tolerance_grad=1e-8,
        tolerance_change=1e-12, history_size=20, line_search_fn="strong_wolfe"
    )

    # Match 5-fold CV effective per-sample L2 shrinkage (3.0 / 3816 training cases per fold)
    cv_fold_train_n = 0.8 * len(y_t)

    def closure():
        optimizer.zero_grad()
        loss = criterion(model(x_t).squeeze(-1), y_t)
        loss = loss + 0.5 * (3.0 / cv_fold_train_n) * torch.sum(model.weight ** 2)
        loss.backward()
        return loss

    optimizer.step(closure)
    weights = model.weight.detach().cpu().numpy().reshape(-1).astype(np.float64)
    bias = model.bias.detach().cpu().numpy().reshape(-1).astype(np.float64)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        MODEL_DIR / "stage_b1_weights.npz",
        case_idf=case_vec.idf,
        section_idf=section_vec.idf,
        weights=weights,
        bias=bias,
    )

    verification_path = REPRO_DIR / "outputs" / "eswa_p0_verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    b1_all = verification["P0_3_oof_calibration"]["Stage B1 (summary+sec)"]
    b1 = b1_all["raw"]
    import reviewer_experiments as rexp  # noqa: E402
    import pandas as pd  # noqa: E402

    paired_df = pd.read_csv(REPRO_DIR / "outputs" / "stage_b1_vs_e10_paired_predictions.csv")
    platt_a, platt_b = rexp.fit_platt_scaler(
        paired_df["b1_prob"].to_numpy(), paired_df["y_true"].to_numpy(), is_prob=True
    )
    metadata = {
        "method": "NyayaRAG Stage B1: OOF Platt-calibrated CaseText + Statutes fusion",
        "fit_cases": int(len(df)),
        "fit_note": "Full-corpus deployment fit with OOF Platt calibrator; research scores remain 5-fold OOF.",
        "platt_a": round(float(platt_a), 6),
        "platt_b": round(float(platt_b), 6),
        "oof_platt_calibration_metrics": b1_all["oof_platt"],
        "cross_validation_metrics": {
            key: b1[key] for key in ("n", "acc", "macro_f1", "bal_acc", "auroc") if key in b1
        },
        "case_vocab": case_vec.vocab,
        "section_vocab": section_vec.vocab,
    }
    (MODEL_DIR / "stage_b1_metadata.json").write_text(
        json.dumps(metadata, separators=(",", ":")), encoding="utf-8"
    )
    print(f"Saved inference model to {MODEL_DIR}", flush=True)
    print("Cross-validation metrics shown by the app are from saved out-of-fold research results.")


if __name__ == "__main__":
    main()
