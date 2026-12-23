"""
kaggle_reviewer_controls.py
---------------------------
Step 4 Reviewer Control Bundle (runs on Kaggle T4 x2 in ~25-35 minutes):
  1. Real GPU smoke test of `app.nyayarag_llm.NyayaRAGPaperModel` on actual
     `meta-llama/Llama-3.1-8B-Instruct` weights (eliminating mocked-only caveat).
  2. Stratified 300-case quantization & decoding control on `CaseText + Statutes`:
       (a) 4-bit NF4 greedy (E10 baseline)
       (b) 4-bit NF4 sampled (temp=0.2, top_p=0.9 — NyayaRAG appendix decoding)
       (c) fp16 unquantized greedy (device_map="auto" across dual T4s)
     Measures malformed header rate, strict+NA->0 Acc/M-F1, recovered Acc/M-F1,
     and exact McNemar p-values against 4-bit greedy.

Usage on Kaggle (T4 x2):
  python kaggle_reviewer_controls.py --n-cases 300 --out-dir /kaggle/working/step4_out
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import kaggle_e10_eval as e10  # noqa: E402

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
STRICT_RE = re.compile(r"##PREDICTION:\s*([01])")
TOLERANT_RE = re.compile(r"##PRED[A-Z_]*:\s*([01])", re.I)


def eval_outputs(y_true: np.ndarray, texts: list[str]) -> dict:
    strict_preds, rec_preds = [], []
    strict_ok = 0
    for txt in texts:
        ms = STRICT_RE.search(txt)
        if ms:
            strict_ok += 1
            strict_preds.append(int(ms.group(1)))
        else:
            strict_preds.append(0)
        mr = TOLERANT_RE.search(txt)
        rec_preds.append(int(mr.group(1)) if mr else 0)

    sp = np.array(strict_preds, dtype=int)
    rp = np.array(rec_preds, dtype=int)
    n = len(y_true)
    return {
        "n": int(n),
        "strict_parsed_n": int(strict_ok),
        "malformed_pct": round((1.0 - strict_ok / n) * 100.0, 2),
        "strict_na0_acc": round(accuracy_score(y_true, sp) * 100.0, 2),
        "strict_na0_mf1": round(f1_score(y_true, sp, average="macro") * 100.0, 2),
        "recovered_acc": round(accuracy_score(y_true, rp) * 100.0, 2),
        "recovered_mf1": round(f1_score(y_true, rp, average="macro") * 100.0, 2),
        "rec_preds": rp,
    }


def mcnemar_exact(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> dict:
    a_ok = pa == y_true
    b_ok = pb == y_true
    n10 = int((a_ok & ~b_ok).sum())
    n01 = int((~a_ok & b_ok).sum())
    p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {"n10": n10, "n01": n01, "exact_p": p}


def run_app_llm_smoke(out_dir: Path) -> dict:
    """Part 1: Live GPU smoke test of app/nyayarag_llm.py on real Llama-3.1-8B weights."""
    from app.nyayarag_llm import NyayaRAGPaperModel

    print("\n=== PART 1: Live GPU Smoke Test of app/nyayarag_llm.py ===", flush=True)
    t0 = time.time()
    paper_model = NyayaRAGPaperModel()
    load_sec = round(time.time() - t0, 2)

    cases = [
        {
            "name": "dismissed_sample",
            "case_text": (
                "Facts: The appellant was convicted under Section 420 IPC for cheating a cooperative bank "
                "using forged electronic vouchers. The High Court upheld the acquittal citing an invalid "
                "Section 65B(4) certificate. Conclusion: We find no merit in this appeal and the appeal is dismissed."
            ),
            "statutes_text": "Section 420 IPC; Section 65B(4) Indian Evidence Act, 1872.",
        },
        {
            "name": "allowed_sample",
            "case_text": (
                "Facts: The appellant challenged his dismissal from service without departmental inquiry "
                "or show-cause notice under Article 311(2) of the Constitution. Conclusion: The impugned "
                "order of the High Court is set aside and the appeal is allowed."
            ),
            "statutes_text": "Article 311(2) of the Constitution of India.",
        },
    ]

    smoke_outputs = []
    for item in cases:
        ts = time.time()
        res = paper_model.predict(item["case_text"], item["statutes_text"])
        smoke_outputs.append({
            "name": item["name"],
            "latency_sec": round(time.time() - ts, 2),
            "prediction": res["prediction"],
            "label": res["label"],
            "method": res["method"],
            "model_id": res["model_id"],
            "explanation_preview": res["explanation"][:350],
        })
        print(f"  [{item['name']}] -> {res['label']} ({smoke_outputs[-1]['latency_sec']}s)", flush=True)

    summary = {
        "status": "PASSED_LIVE_GPU",
        "model_id": paper_model.model_id,
        "load_sec": load_sec,
        "cuda_device_count": torch.cuda.device_count(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "cases": smoke_outputs,
    }
    (out_dir / "app_nyayarag_llm_gpu_smoke.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Free VRAM before Part 2
    del paper_model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def save_gpu_environment_info(out_dir: Path, token: str | None = None) -> dict:
    """Archive exact GPU package versions and HF model revision SHAs (Reviewer C12)."""
    import platform
    import subprocess
    import transformers

    env_info: dict = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_device_count": torch.cuda.device_count(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "transformers": transformers.__version__,
    }
    for pkg in ("bitsandbytes", "accelerate", "huggingface_hub", "numpy", "pandas", "scikit-learn"):
        try:
            import importlib.metadata as im
            env_info[pkg] = im.version(pkg)
        except Exception:
            env_info[pkg] = "unknown"

    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        for mid in (MODEL_ID, "law-ai/InLegalBERT"):
            try:
                env_info[f"hf_sha_{mid}"] = api.model_info(mid).sha
            except Exception as exc:
                env_info[f"hf_sha_{mid}"] = f"unavailable ({exc})"
    except Exception:
        pass

    (out_dir / "kaggle_gpu_versions.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    try:
        frz = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        (out_dir / "kaggle_gpu_versions.txt").write_text(frz, encoding="utf-8")
    except Exception:
        pass
    return env_info


def generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    batch_size: int,
    do_sample: bool,
    temperature: float = 0.2,
    top_p: float = 0.9,
    max_new_tokens: int = 64,
) -> list[str]:
    outputs: list[str] = []
    device = next(model.parameters()).device
    for i in tqdm(range(0, len(prompts), batch_size), desc=f"gen(sample={do_sample})"):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2560,
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        with torch.inference_mode():
            out = model.generate(**enc, **gen_kwargs)
        decoded = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
        outputs.extend(d.strip() for d in decoded)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-cases", type=int, default=300, help="Stratified subset size (default 300)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size-4bit", type=int, default=4)
    parser.add_argument("--batch-size-fp16", type=int, default=2)
    parser.add_argument("--skip-app-smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/step4_out")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(Path(__file__).resolve().parent)

    # Part 1: Live GPU smoke test of app/nyayarag_llm.py
    smoke_summary = None
    if not args.skip_app_smoke:
        smoke_summary = run_app_llm_smoke(out_dir)

    # Part 2: Stratified 300-case Quantization & Decoding Control
    print(f"\n=== PART 2: Stratified {args.n_cases}-Case Quantization & Decoding Control ===", flush=True)
    df = e10.load_binary_dataset(Path("data"))
    rng = np.random.default_rng(args.seed)
    half = args.n_cases // 2
    idx0 = rng.choice(df.index[df["y_raw"] == "0"].to_numpy(), size=half, replace=False)
    idx1 = rng.choice(df.index[df["y_raw"] == "1"].to_numpy(), size=args.n_cases - half, replace=False)
    sub = df.loc[np.sort(np.concatenate([idx0, idx1]))].reset_index(drop=True)
    y_true = sub["y_raw"].astype(int).to_numpy()
    prompts = [e10.build_prompt("casetext_statutes", row, "unmasked") for _, row in sub.iterrows()]

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    env_info = save_gpu_environment_info(out_dir, token=token)
    print("Archived GPU versions:", json.dumps(env_info, indent=2), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=token)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # (A) & (B) 4-bit NF4 model: greedy + sampled (temp=0.2, top_p=0.9)
    print("\nLoading 4-bit NF4 Llama-3.1-8B-Instruct...", flush=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    m4 = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb_cfg, device_map="auto", token=token
    )
    m4.eval()
    out_4g = generate_batch(m4, tokenizer, prompts, args.batch_size_4bit, do_sample=False)
    torch.manual_seed(args.seed)
    out_4s = generate_batch(m4, tokenizer, prompts, args.batch_size_4bit, do_sample=True, temperature=0.2, top_p=0.9)
    del m4
    gc.collect()
    torch.cuda.empty_cache()

    # (C) Unquantized fp16 model across dual T4 GPUs (device_map="auto")
    print("\nLoading unquantized float16 Llama-3.1-8B-Instruct across GPUs...", flush=True)
    m16 = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        token=token,
    )
    m16.eval()
    out_16g = generate_batch(m16, tokenizer, prompts, args.batch_size_fp16, do_sample=False)
    del m16
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate and save
    r_4g = eval_outputs(y_true, out_4g)
    r_4s = eval_outputs(y_true, out_4s)
    r_16g = eval_outputs(y_true, out_16g)

    out_df = pd.DataFrame({
        "document_id": sub["document_id"],
        "y_true": y_true,
        "pred_4bit_greedy": out_4g,
        "pred_4bit_sampled": out_4s,
        "pred_fp16_greedy": out_16g,
    })
    out_df.to_csv(out_dir / "llama_quant_decoding_control_300.csv", index=False)

    summary = {
        "n_cases": int(args.n_cases),
        "seed": int(args.seed),
        "config": "casetext_statutes (unmasked)",
        "4bit_greedy": {k: v for k, v in r_4g.items() if k != "rec_preds"},
        "4bit_sampled_t02_p09": {k: v for k, v in r_4s.items() if k != "rec_preds"},
        "fp16_greedy": {k: v for k, v in r_16g.items() if k != "rec_preds"},
        "mcnemar_fp16_vs_4bit_greedy": mcnemar_exact(y_true, r_16g["rec_preds"], r_4g["rec_preds"]),
        "mcnemar_4bit_sampled_vs_greedy": mcnemar_exact(y_true, r_4s["rec_preds"], r_4g["rec_preds"]),
        "app_gpu_smoke": smoke_summary,
    }
    (out_dir / "llama_quant_decoding_control_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STEP 4 CONTROL SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "app_gpu_smoke"}, indent=2))


if __name__ == "__main__":
    main()
