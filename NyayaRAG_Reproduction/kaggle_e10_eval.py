"""
kaggle_e10_eval.py
------------------
Experiment E10 (Reviewer 3 R3-M3): Fixed-code, deterministic re-evaluation of the
remaining three NyayaRAG single-document prompt configurations across the exact
same n = 4,770 binary Supreme Court of India cases with 4-bit Llama-3.1-8B-Instruct:
  1. facts_only                    (code/6.Facts/inference_single.py fixed)
  2. casetext_statutes             (code/2.CaseText_Statutes/inference_single.py fixed)
  3. casetext_statutes_precedents  (code/5.CaseText_Statutes_Precedents/inference_single.py fixed)

Fixes all upstream script defects documented in Section III-C:
  - SyntaxError (pasted duplicate script block inside prompt in 2.CaseText_Statutes)
  - NameError (relevant_statues vs relevant_statutes in 2.CaseText_Statutes)
  - Character-offset slicing [len(prompt):] -> exact token-offset slicing out[:, in_len:]
  - Nondeterministic sampling (do_sample=True, temp=0.7) -> greedy do_sample=False
  - Duplicate CSV header writes in append mode -> clean resume-safe writer
  - Auto-downloads the 3 lightweight auxiliary zips (61 MB total) from L-NLProc/NyayaRAG

Dual-GPU Kaggle T4 x2 usage (runs 2 workers in parallel, one per T4 GPU):
  CUDA_VISIBLE_DEVICES=0 python kaggle_e10_eval.py --config facts_only --start 0 --end 2385 --out /kaggle/working/facts_part1.csv &
  CUDA_VISIBLE_DEVICES=1 python kaggle_e10_eval.py --config facts_only --start 2385 --out /kaggle/working/facts_part2.csv &
  wait
  python kaggle_e10_eval.py --merge /kaggle/working/facts_part1.csv /kaggle/working/facts_part2.csv --config facts_only --out /kaggle/working/e10_facts_only_predictions.csv
"""

from __future__ import annotations

import argparse
import ast
import csv
import gc
import glob
import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

HF_BASE = "https://huggingface.co/datasets/L-NLProc/NyayaRAG/resolve/main"
AUX_ZIPS = {
    "3.CaseText_Statutes.zip": f"{HF_BASE}/3.CaseText_Statutes.zip",
    "7.Facts Only.zip": f"{HF_BASE}/7.Facts%20Only.zip",
    "8.Facts_Statutes_Precedents.zip": f"{HF_BASE}/8.Facts_Statutes_Precedents.zip",
}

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


def mask_m3(text: str) -> str:
    parts = HEADER_RE.split(text)
    secs = {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    keep = {"facts", "issues", "statute"}
    masked = " ".join(f"{k}: {v}" for k, v in secs.items() if k.lower() in keep) if secs else text
    sents = re.split(r"(?<=[.!?])\s+|\n+", masked)
    cleaned = " ".join(s for s in sents if s.strip() and not OUTCOME_SENT_RE.search(s))
    return cleaned.strip() or "."


def ensure_aux_zips(data_dir: Path) -> dict[str, Path]:
    cache_dir = data_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    alt_dir = Path(r"C:\Users\manas\Desktop\NyayaRAG\data")
    resolved = {}

    for fname, url in AUX_ZIPS.items():
        candidates = [data_dir / fname, cache_dir / fname, alt_dir / fname]
        found = next((p for p in candidates if p.exists() and p.stat().st_size > 1000), None)
        if found is None:
            dest = cache_dir / fname
            print(f"Downloading {fname} from L-NLProc/NyayaRAG ...")
            req = urllib.request.Request(url, headers={"User-Agent": "python"})
            with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            found = dest
        resolved[fname] = found
    return resolved


def truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def load_binary_dataset(data_dir: Path = Path("data")) -> pd.DataFrame:
    zips = ensure_aux_zips(data_dir)
    labels = json.loads((data_dir / "single_labels.json").read_text(encoding="utf-8"))
    dfs = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(glob.glob("CSVS/results_chunk_*.csv"))]
    df = pd.concat(dfs, ignore_index=True)
    df["y_raw"] = df["document_id"].map(lambda x: str(labels.get(x, "NA")))
    df_bin = df[df["y_raw"].isin(["0", "1"])].copy().reset_index(drop=True)

    # 1. Statutes formatted as "**Section** - text" (matching upstream 5.CaseText_Statutes_Precedents)
    statutes_map: dict[str, str] = {}
    with zipfile.ZipFile(zips["3.CaseText_Statutes.zip"]) as z:
        sdata = json.load(z.open("2.CaseText_Statutes/SCI_56k_single_5k_summarised_w_sections.json"))
        for row in sdata:
            secs = row.get("sections", {})
            if isinstance(secs, dict) and secs:
                merged = "\n\n".join(f"**{k}** - {v}" for k, v in secs.items())
            elif secs:
                merged = str(secs)
            else:
                merged = "None"
            statutes_map[str(row["document_id"])] = truncate_words(merged, 650)

    # 2. Facts from 7.Facts Only.zip
    facts_map: dict[str, str] = {}
    with zipfile.ZipFile(zips["7.Facts Only.zip"]) as z:
        fdata = json.load(z.open("6.Facts/5k_single_summarised_facts.json"))
        for row in fdata:
            facts_map[str(row["document_id"])] = truncate_words(str(row.get("facts", "") or "None"), 800)

    # 3. Cited cases formatted as "**Title** - summary" from 8.Facts_Statutes_Precedents.zip
    cited_map: dict[str, str] = {}
    with zipfile.ZipFile(zips["8.Facts_Statutes_Precedents.zip"]) as z:
        pdata = json.load(z.open("7.Facts_Statutes_Precedents/5k_single_summarised_CitedPlusFacts.json"))
        for row in pdata:
            doc_id = str(row["document_id"])
            titles = row.get("cited_cases", []) or []
            cdata = row.get("cited_cases_data", {}) or {}
            if isinstance(cdata, dict) and titles:
                pairs = [f"**{t}** - {cdata[k]}" for t, k in zip(titles, cdata.keys())]
                merged = "\n\n".join(pairs) if pairs else "None"
            elif isinstance(cdata, list) and titles:
                pairs = [f"**{t}** - {v}" for t, v in zip(titles, cdata)]
                merged = "\n\n".join(pairs) if pairs else "None"
            elif titles:
                merged = "\n\n".join(str(t) for t in titles)
            else:
                merged = "None"
            cited_map[doc_id] = truncate_words(merged, 650)

    df_bin["facts_text"] = df_bin["document_id"].map(lambda d: facts_map.get(d, "None"))
    df_bin["statutes_text"] = df_bin["document_id"].map(lambda d: statutes_map.get(d, "None"))
    df_bin["cited_text"] = df_bin["document_id"].map(lambda d: cited_map.get(d, "None"))
    return df_bin


def build_prompt(config: str, row: pd.Series, input_mode: str = "unmasked") -> str:
    raw_case = mask_m3(row["summarized_text"]) if input_mode == "m3" else row["summarized_text"]
    case_text = truncate_words(raw_case, 450)

    if config == "casetext_only":
        # Exact prompt from code/1.CaseText_only/inference_single.py (P0-1 / B13 like-for-like control)
        full_case = truncate_words(raw_case, 800)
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
        
        Case proceedings: {full_case}
        
        Provide your judgment by strictly following this format:

           ##PREDICTION: [Insert your prediction here]
           ##EXPLANATION: [Insert your reasoning here that led you to your prediction.]
           
        Strictly do not include anything outside this format. Strictly follow the provided format. Do not generate placeholders like [Insert your prediction here]. Just provide the final judgment and explanation. Do not hallucinate/repeat the same sentence again and again
        """

    if config == "facts_only":
        # Exact prompt from code/6.Facts/inference_single.py
        raw_facts = mask_m3(row["facts_text"]) if input_mode == "m3" else row["facts_text"]
        facts = truncate_words(raw_facts, 800)
        return f"""
        You are a legal expert tasked with making a judgment about whether an appeal should be accepted or rejected based on the provided case facts. Your task is to evaluate whether the appeal should be accepted (1) or rejected (0) solely based on the facts outlined below.

        ### Example 1:
        Facts: "The defendant was terminated from employment without prior notice, even though their contract explicitly required a 30-day notice period. The employer failed to provide any documented reason for immediate dismissal."
        ##PREDICTION: 1
        ##EXPLANATION: The appeal is accepted because the employer violated the contractual obligation to provide a 30-day notice. The lack of a documented reason for immediate termination strengthens the defendant’s case.

        ### Example 2:
        Facts: "The plaintiff claims medical negligence after a surgical procedure. However, medical records show that the patient signed an informed consent form acknowledging the potential risks. The surgical team followed all standard procedures."
        ##PREDICTION: 0
        ##EXPLANATION: The appeal is rejected because the plaintiff was informed about potential risks before the surgery and no deviation from standard medical procedures was found, negating claims of negligence.

        ### Now, evaluate the following case:
            
        Facts: {facts}

        Provide your judgment by strictly following this format:

           ##PREDICTION: [Insert your prediction here]
           ##EXPLANATION: [Insert your reasoning here that led you to your prediction.]

        Strictly do not include anything outside this format. Strictly follow the provided format. Do not generate placeholders like [Insert your prediction here]. Just provide the final judgment and explanation within 750 tokens. Do not hallucinate/repeat the same sentence again and again.
        """

    if config == "casetext_statutes":
        # Exact prompt from code/2.CaseText_Statutes/inference_single.py (with duplicate paste & NameError fixed)
        relevant_statutes = truncate_words(row["statutes_text"], 550)
        return f"""
        You are a legal expert tasked with making a judgment about whether an appeal should be accepted or rejected based on the provided summary of the case and relevant statutes. Your task is to evaluate whether the appeal should be accepted (1) or rejected (0) based on the case proceedings and the applicable legal provisions provided below.

        ### Example 1:
        Case proceedings: "The defendant was convicted for assaulting a police officer during a protest. The incident was recorded on CCTV footage."
        Relevant statutes: "Section 96 of the Indian Penal Code (IPC) states that an act done in self-defense is not an offense if there is a reasonable apprehension of harm."
        ##PREDICTION: 0
        ##EXPLANATION: The appeal is rejected because while self-defense is a valid legal argument under Section 96 IPC, there is insufficient evidence to prove that the defendant's response was proportional or necessary to prevent harm.

        ### Example 2:
        Case proceedings: "The defendant was accused of embezzling funds from a charity. An audit revealed the misappropriation of large sums of money."
        Relevant statutes: "Section 405 of the IPC defines criminal breach of trust as dishonest misappropriation or conversion of entrusted property."
        ##PREDICTION: 1
        ##EXPLANATION: The appeal is accepted because, under Section 405 IPC, failing to account for entrusted funds constitutes a breach of trust, and the defendant could not provide a legitimate explanation for the missing money.

        ### Now, evaluate the following case:

        Case proceedings: {case_text}

        Relevant statutes: {relevant_statutes}

        Provide your judgment by strictly following this format:

           ##PREDICTION: [Insert your prediction here]
           ##EXPLANATION: [Insert your reasoning here that led you to your prediction.]
           
        Strictly do not include anything outside this format. Strictly follow the provided format. Do not generate placeholders like [Insert your prediction here]. Just provide the final judgment and explanation. Do not hallucinate/repeat the same sentence again and again.
        """

    if config == "casetext_statutes_precedents":
        # Exact prompt from code/5.CaseText_Statutes_Precedents/inference_single.py
        return f"""
        You are a legal expert tasked with making a judgment about whether an appeal should be accepted or rejected based on the provided case details. Your task is to evaluate whether the appeal should be accepted (1) or rejected (0) solely based on the following legal aspects:

        1. Summary of Case Proceedings: A concise overview of the case proceedings, including arguments, court observations, and key developments.  
        2. Cited Cases: Relevant past judgments cited in this case.  
        3. Relevant Sections: Applicable laws or legal provisions referenced.  

        ### Example 1:
        Summary of Case Proceedings: "The petitioner challenged the termination of employment, arguing that no prior notice was provided despite a contractual obligation. The respondent (employer) contended that termination was due to misconduct, but no official warning or evidence was presented. The lower court found in favor of the petitioner, ruling that termination without notice was unjustified under labor laws."  

        Cited Cases: "Ram Singh v. XYZ Ltd. (2020) – Ruled that termination without notice violates contractual obligations unless justified."  

        Relevant Sections: "Section 25F of the Industrial Disputes Act – Requires notice or compensation for termination."  

        ##PREDICTION: 1  
        ##EXPLANATION: The appeal is accepted because the employer failed to justify termination without notice. The cited case establishes precedent that unjustified termination breaches contractual rights, further supported by statutory law.  

        ---

        ### Example 2:
        Summary of Case Proceedings: "The plaintiff alleged medical negligence following a surgical procedure, claiming inadequate post-operative care. However, hospital records confirmed that the patient was informed of all potential risks and signed a consent form. The defendant (hospital) provided expert testimony and medical records showing adherence to standard protocols. The lower court dismissed the negligence claim, citing lack of evidence of deviation from standard care."  

        Cited Cases: "ABC Hospital v. John Doe (2015) – Held that informed consent negates liability unless negligence is proven."  

        Relevant Sections: "Consumer Protection Act, Section 2(1)(g) – Defines medical negligence based on deviation from standard care."  

        ##PREDICTION: 0  
        ##EXPLANATION: The appeal is rejected because the plaintiff was informed about potential risks before the surgery. The cited case confirms that signing an informed consent form limits negligence claims unless there is clear deviation from medical standards, which was not found here.  

        ---

        ### Now, evaluate the following case:

        Summary of Case Proceedings: {case_text}  

        Cited Cases: {truncate_words(row["cited_text"], 350)}  

        Relevant Sections: {truncate_words(row["statutes_text"], 350)}  

        Provide your judgment by strictly following this format:

           ##PREDICTION: [Insert your prediction here]  
           ##EXPLANATION: [Insert your reasoning here that led you to your prediction.]

        Strictly do not include anything outside this format. Strictly follow the provided format. Do not generate placeholders like [Insert your prediction here]. Just provide the final judgment and explanation within 750 tokens. Do not hallucinate/repeat the same sentence again and again.
        """

    raise ValueError(f"Unknown config: {config}")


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
        "n": int(len(y_true)),
        "acc": round(acc, 2),
        "macro_p": round((p0 + p1) / 2 * 100.0, 2),
        "macro_r": round((r0 + r1) / 2 * 100.0, 2),
        "macro_f1": round((f1_0 + f1_1) / 2 * 100.0, 2),
        "r0": round(r0 * 100.0, 2),
        "r1": round(r1 * 100.0, 2),
    }


def audit_original_scripts() -> dict:
    """AST & static check of original upstream NyayaRAG scripts for E10 comparison."""
    scripts = {
        "1.CaseText_only/inference_single.py": Path("code/1.CaseText_only/inference_single.py"),
        "2.CaseText_Statutes/inference_single.py": Path("code/2.CaseText_Statutes/inference_single.py"),
        "5.CaseText_Statutes_Precedents/inference_single.py": Path("code/5.CaseText_Statutes_Precedents/inference_single.py"),
        "6.Facts/inference_single.py": Path("code/6.Facts/inference_single.py"),
        "4.CaseText_Previous_Similar_Cases/inference_mult.py": Path("code/4.CaseText_Previous_Similar_Cases/inference_mult.py"),
    }
    report = {}
    for name, path in scripts.items():
        if not path.exists():
            continue
        src = path.read_text(encoding="utf-8", errors="replace")
        try:
            ast.parse(src)
            report[name] = {
                "ast_parses": True,
                "uses_char_slice_len_prompt": "[len(prompt):]" in src,
                "uses_sampling_do_sample_true": "do_sample=True" in src,
                "append_mode_duplicate_header": "open(output_csv_file, 'a'" in src or 'open(output_csv_file, "a"' in src,
            }
        except SyntaxError as exc:
            report[name] = {
                "ast_parses": False,
                "syntax_error_line": exc.lineno,
                "syntax_error_msg": exc.msg,
            }
    return report


def evaluate_predictions(csv_path: str, config: str, input_mode: str = "unmasked") -> dict:
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    y = df["y_true"].astype(int).to_numpy()
    p_strict = df["llama31_pred"].apply(parse_strict)
    mask_s = p_strict.isin(["0", "1"]).to_numpy()
    p_na0 = np.array([int(p) if p in ("0", "1") else 0 for p in p_strict])
    p_rec = np.array([int(p) if p in ("0", "1") else 0 for p in df["llama31_pred"].apply(parse_recovered)])

    summary = {
        "config": config,
        "input_mode": input_mode,
        "total_evaluated": int(len(df)),
        "strict_parsed_n": int(mask_s.sum()),
        "malformed_pct": round(float((~mask_s).mean() * 100.0), 2),
        "strict_parsed": compute_metrics(y[mask_s], p_strict[mask_s].astype(int).to_numpy()) if mask_s.sum() else {},
        "strict_na0": compute_metrics(y, p_na0),
        "recovered": compute_metrics(y, p_rec),
        "original_script_audit": audit_original_scripts(),
    }
    print(f"\n=== E10 Results [{config} | {input_mode}] ===")
    print(json.dumps(summary, indent=2))
    summary_path = os.path.splitext(csv_path)[0] + "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {summary_path}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        choices=["casetext_only", "facts_only", "casetext_statutes", "casetext_statutes_precedents"],
        required=True,
    )
    ap.add_argument("--input-mode", choices=["unmasked", "m3"], default="unmasked")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--max-input-tokens", type=int, default=2560)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--merge", nargs="+", help="Merge part CSVs into --out and evaluate")
    ap.add_argument("--dry-run", action="store_true", help="Verify dataset & prompt build without GPU")
    ap.add_argument("--eval-only", action="store_true", help="Evaluate an existing output CSV")
    args = ap.parse_args()

    suffix = f"_{args.input_mode}" if args.input_mode != "unmasked" else ""
    out_csv = args.out or f"outputs/e10_{args.config}{suffix}_predictions.csv"
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    if args.merge:
        df_order = load_binary_dataset(Path("data"))[["document_id"]].copy()
        df_order["_ord"] = np.arange(len(df_order))
        parts = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in args.merge if os.path.exists(p)]
        merged = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["document_id"], keep="first")
        merged = merged.merge(df_order, on="document_id", how="left").sort_values("_ord").drop(columns=["_ord"])
        merged.to_csv(out_csv, index=False)
        print(f"Merged {len(parts)} part files -> {out_csv} ({len(merged)} unique rows)")
        evaluate_predictions(out_csv, args.config, args.input_mode)
        return

    if args.eval_only:
        evaluate_predictions(out_csv, args.config, args.input_mode)
        return

    df_bin = load_binary_dataset(Path("data"))
    subset = df_bin.iloc[args.start : args.end].copy().reset_index(drop=True)
    print(
        f"[E10 {args.config} | {args.input_mode}] Binary total={len(df_bin)}, "
        f"slice=[{args.start}:{args.end}] -> {len(subset)} cases"
    )

    if args.dry_run:
        p0 = build_prompt(args.config, subset.iloc[0], args.input_mode)
        p_last = build_prompt(args.config, subset.iloc[-1], args.input_mode)
        print("Sample prompt[0] chars:", len(p0), "| last chars:", len(p_last))
        print("Prompt[0] preview:\n", p0[:500])
        print("Original script AST audit:", json.dumps(audit_original_scripts(), indent=2))
        print("Dry-run OK.")
        return

    done_ids = set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
        done_ids = set(prev["document_id"])
        print(f"Resuming from {out_csv}: {len(done_ids)} cases already completed.")

    todo = subset[~subset["document_id"].isin(done_ids)].copy().reset_index(drop=True)
    if len(todo) == 0:
        print("All cases in slice already completed.")
        evaluate_predictions(out_csv, args.config, args.input_mode)
        return

    # Pre-build prompts and sort by length to minimize left-padding waste & VRAM spikes
    todo["_prompt"] = [build_prompt(args.config, row, args.input_mode) for _, row in todo.iterrows()]
    todo["_plen"] = todo["_prompt"].str.len()
    todo = todo.sort_values("_plen").reset_index(drop=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    compute_dtype = torch.bfloat16 if major >= 8 else torch.float16
    dev_map = {"": 0} if torch.cuda.is_available() else "auto"

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map=dev_map,
        quantization_config=qcfg,
        low_cpu_mem_usage=True,
    )
    model.eval()

    def generate_oom_safe(prompts_list: list[str]) -> list[str]:
        """Generate batch; on CUDA OOM automatically clear cache and bisect down to batch=1."""
        try:
            enc = tokenizer(
                prompts_list,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_input_tokens,
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            gen_ids = out_ids[:, in_len:]
            decoded = tokenizer.batch_decode(
                gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            del enc, out_ids, gen_ids
            return decoded
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or len(prompts_list) <= 1:
                raise
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = max(1, len(prompts_list) // 2)
            print(f"[OOM-Guard] Bisecting batch {len(prompts_list)} -> {mid} + {len(prompts_list) - mid}", flush=True)
            return generate_oom_safe(prompts_list[:mid]) + generate_oom_safe(prompts_list[mid:])

    write_header = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["document_id", "y_true", "config", "input_mode", "llama31_pred"])

        for i in tqdm(range(0, len(todo), args.batch_size), desc=f"E10 {args.config} ({args.input_mode})"):
            batch = todo.iloc[i : i + args.batch_size]
            decoded = generate_oom_safe(batch["_prompt"].tolist())

            for (_, row), pred_txt in zip(batch.iterrows(), decoded):
                writer.writerow([row["document_id"], row["y_raw"], args.config, args.input_mode, pred_txt])
            f.flush()
            if (i // max(1, args.batch_size)) % 25 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

    evaluate_predictions(out_csv, args.config, args.input_mode)


if __name__ == "__main__":
    main()
