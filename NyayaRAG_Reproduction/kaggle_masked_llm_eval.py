"""
kaggle_masked_llm_eval.py
-------------------------
Runs the exact NyayaRAG CaseText Only Llama-3.1-8B-Instruct prompt on masked
pre-ruling summaries (M2 or M3) on a Kaggle/Colab GPU for a controlled
like-for-like comparison against the original unmasked CaseText Only run.

Usage on Kaggle (after `git clone https://github.com/vikingmanas/LawLens.git`):
  cd LawLens/NyayaRAG_Reproduction
  python kaggle_masked_llm_eval.py --mode m3 --batch-size 8

Supports incremental resume: if interrupted, re-running with the same --out
resumes from the last saved document_id.
"""

import argparse
import csv
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

HEADER_RE = re.compile(
    r"\b(Facts|Issues|Statute|Ratio of the decision|"
    r"Ruling by Present Court \(Decision\)|Conclusion)\s*:",
    re.I,
)

OUTCOME_SENT_RE = re.compile(
    r"(appeal\s+(is|are|stands?|be)\s+(accepted|allowed|dismissed|rejected|disposed|partly\s+allowed)|"
    r"appeals?\s+(is|are)\s+(accepted|allowed|dismissed|rejected)|"
    r"set\s+aside|quashed|upheld|affirmed|confirmed|remanded|"
    r"no\s+merit|merit\s+in\s+the\s+appeal|fails?\s+and\s+is\s+dismissed|"
    r"dismissed\s+with\s+costs|allowed\s+with\s+costs|"
    r"impugned\s+(judgment|order)\s+(is|are)\s+(set\s+aside|upheld|confirmed|quashed)|"
    r"##\s*pred[a-z_]*\s*:)",
    re.I,
)


def mask_summary(text: str, mode: str = "m3") -> str:
    parts = HEADER_RE.split(text)
    secs = {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    keep = {"facts", "issues", "statute"}
    if secs:
        masked = " ".join(f"{k}: {v}" for k, v in secs.items() if k.lower() in keep)
    else:
        masked = text
    if mode == "m3":
        sents = re.split(r"(?<=[.!?])\s+|\n+", masked)
        masked = " ".join(s for s in sents if s.strip() and not OUTCOME_SENT_RE.search(s))
    return masked.strip() or "."


def build_prompt(case_text: str) -> str:
    # Identical few-shot prompt to code/1.CaseText_only/inference_single.py
    return f"""
        You are a legal expert tasked with making a judgment about whether an appeal should be accepted or rejected based on the provided summary of the case. Your task is to evaluate whether the appeal should be accepted (1) or rejected (0) based on the case proceedings provided below.

        ### Example 1:
        Case proceedings: "The defendant was convicted for assaulting a police officer during a protest. The incident was recorded on CCTV footage. Witnesses testified that the defendant acted in self-defense after being pushed by the officer."
        ##PREDICTION: 0
        ##EXPLANATION: The appeal is rejected because the defendant's actions were a direct response to police aggression, and there is no sufficient evidence to prove excessive use of force by the defendant.

        ### Example 2:
        Case proceedings: "The defendant was accused of embezzling funds from a charity. An audit revealed the misappropriation of large sums of money. The defendant was unable to provide any valid financial records to counter the audit findings."
        ##PREDICTION: 1
        ##EXPLANATION: The appeal is accepted because the defendant failed to provide credible evidence to support their claim, and the audit evidence strongly suggests fraudulent activity.

        ### Now, evaluate the following case:
        
        Case proceedings: {case_text}
        
        Provide your judgment by strictly following this format:

           ##PREDICTION: [Insert your prediction here]
           ##EXPLANATION: [Insert your reasoning here that led you to your prediction.]
           
        Strictly do not include anything outside this format. Strictly follow the provided format. Do not generate placeholders like [Insert your prediction here]. Just provide the final judgment and explanation. Do not hallucinate/repeat the same sentence again and again
        """


def parse_strict(txt: str) -> str:
    m = re.search(r"##PREDICTION:\s*([01])", txt)
    return m.group(1) if m else "NA"


def parse_recovered(txt: str) -> str:
    m = re.search(r"##PRED[A-Z_]*:\s*([01])", txt, re.I)
    if m:
        return m.group(1)
    low = txt.lower()
    if "appeal is accepted" in low or "appeal is allowed" in low:
        return "1"
    if "appeal is rejected" in low or "appeal is dismissed" in low:
        return "0"
    return "NA"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / len(y_true) * 100.0
    p1 = tp / (tp + fp) if (tp + fp) else 0.0
    r1 = tp / (tp + fn) if (tp + fn) else 0.0
    f1_1 = 2 * p1 * r1 / (p1 + r1) if (p1 + r1) else 0.0
    p0 = tn / (tn + fn) if (tn + fn) else 0.0
    r0 = tn / (tn + fp) if (tn + fp) else 0.0
    f1_0 = 2 * p0 * r0 / (p0 + r0) if (p0 + r0) else 0.0
    return {
        "n": len(y_true),
        "acc": round(acc, 2),
        "macro_p": round((p0 + p1) / 2 * 100.0, 2),
        "macro_r": round((r0 + r1) / 2 * 100.0, 2),
        "macro_f1": round((f1_0 + f1_1) / 2 * 100.0, 2),
        "r0": round(r0 * 100.0, 2),
        "r1": round(r1 * 100.0, 2),
    }


def evaluate_predictions(csv_path: str):
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    y = df["y_true"].astype(int).to_numpy()
    p_strict = df["masked_llama31_pred"].apply(parse_strict)
    mask_s = p_strict.isin(["0", "1"]).to_numpy()
    p_na0 = np.array([int(p) if p in ("0", "1") else 0 for p in p_strict])
    p_rec = np.array([int(p) if p in ("0", "1") else 0 for p in df["masked_llama31_pred"].apply(parse_recovered)])

    summary = {
        "total_evaluated": len(df),
        "strict_parsed_n": int(mask_s.sum()),
        "malformed_pct": round((~mask_s).mean() * 100.0, 2),
        "strict_parsed": compute_metrics(y[mask_s], p_strict[mask_s].astype(int).to_numpy()) if mask_s.sum() else {},
        "strict_na0": compute_metrics(y, p_na0),
        "recovered": compute_metrics(y, p_rec),
    }
    print("\n=== Masked Prompted Llama-3.1-8B-Instruct Results ===")
    print(json.dumps(summary, indent=2))
    summary_path = os.path.splitext(csv_path)[0] + "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {summary_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["m2", "m3"], default="m3")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=180)
    ap.add_argument("--max-input-tokens", type=int, default=1536)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="Verify data/masking without loading GPU model")
    ap.add_argument("--eval-only", action="store_true", help="Evaluate an existing output CSV")
    args = ap.parse_args()

    out_csv = args.out or f"outputs/masked_llama31_{args.mode}_predictions.csv"
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    if args.eval_only:
        evaluate_predictions(out_csv)
        return

    labels = json.load(open("data/single_labels.json", encoding="utf-8"))
    dfs = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(glob.glob("CSVS/results_chunk_*.csv"))]
    df = pd.concat(dfs, ignore_index=True)
    df["y_raw"] = df["document_id"].map(lambda x: str(labels.get(x, "NA")))
    df_bin = df[df["y_raw"].isin(["0", "1"])].copy().reset_index(drop=True)
    df_bin["masked_text"] = df_bin["summarized_text"].apply(lambda t: mask_summary(t, args.mode))

    subset = df_bin.iloc[args.start:args.end].copy().reset_index(drop=True)
    print(f"Binary cases total={len(df_bin)}, slice=[{args.start}:{args.end}] -> {len(subset)} cases (mode={args.mode})")

    if args.dry_run:
        print("Sample masked text (row 0):", subset.loc[0, "masked_text"][:300])
        print("Dry-run OK.")
        return

    done_ids = set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
        done_ids = set(prev["document_id"])
        print(f"Resuming from {out_csv}: {len(done_ids)} cases already completed.")

    todo = subset[~subset["document_id"].isin(done_ids)].reset_index(drop=True)
    if len(todo) == 0:
        print("All cases in slice already completed.")
        evaluate_predictions(out_csv)
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    compute_dtype = torch.bfloat16 if major >= 8 else torch.float16
    dev_map = {"": 0} if torch.cuda.is_available() else "auto"

    qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(args.model, device_map=dev_map, quantization_config=qcfg)
    model.eval()

    write_header = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["document_id", "y_true", "masked_text", "masked_llama31_pred"])

        for i in tqdm(range(0, len(todo), args.batch_size), desc=f"Llama-3.1-8B ({args.mode})"):
            batch = todo.iloc[i:i + args.batch_size]
            prompts = [build_prompt(t) for t in batch["masked_text"]]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_input_tokens,
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_ids = out_ids[:, in_len:]
            decoded = tokenizer.batch_decode(
                gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            for (_, row), pred_txt in zip(batch.iterrows(), decoded):
                writer.writerow([row["document_id"], row["y_raw"], row["masked_text"], pred_txt])
            f.flush()

    evaluate_predictions(out_csv)


if __name__ == "__main__":
    main()
