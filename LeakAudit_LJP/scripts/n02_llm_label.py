"""
n02_llm_label.py
----------------
Step 6: Independent sentence-level outcome labelling over `pool.csv` (~20,000 sentences).
Supports:
  - Kaggle GPU LLM labelling (`--model Qwen/Qwen2.5-7B-Instruct-AWQ` or `meta-llama/Llama-3.1-8B-Instruct`)
    with automatic resume if a session times out.
  - CPU structural silver teacher (`--teacher-mode structural_silver`) using section headers,
    contextual cues, and multi-family structural rules when running CPU-only development/tests.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from leakaudit.core import DispositionKB  # noqa: E402

PROMPT_TEMPLATE = """You are an Indian Supreme Court legal analyst. Decide whether the following single sentence states or clearly implies the present Court's OWN final decision/outcome in this case.
Rules:
- Output 1 ONLY if the sentence states or clearly implies the present Court's own disposition (e.g., appeal allowed/dismissed, impugned order set aside/upheld, find no infirmity, matter disposed of).
- Output 0 if the sentence describes lower-court history (Trial Court / High Court), party arguments/submissions, facts, or general statutory principles.

Sentence: "{sentence}"

Respond strictly in JSON: {{"reveals": 0 or 1, "direction": 1 or 0 or -1}}"""


# Secondary structural cue lexicon broader than frozen KB (catches subtle implicit holdings for silver training)
_IMPLICIT_HOLDING_RE = re.compile(
    r"\b(?:for\s+the\s+(?:foregoing|aforesaid)\s+reasons|in\s+(?:light|view)\s+of\s+the\s+above\s+discussion|"
    r"we\s+are\s+(?:therefore\s+)?of\s+the\s+considered\s+(?:view|opinion)|"
    r"impugned\s+(?:order|judgment|decree)\s+(?:cannot\s+be\s+sustained|is\s+unsustainable|calls\s+for\s+no\s+interference|suffers\s+from\s+no\s+infirmity)|"
    r"(?:we\s+)?(?:see|find)\s+no\s+(?:good\s+)?(?:reason|ground)s?\s+to\s+interfere|"
    r"deserves\s+to\s+be\s+(?:set\s+aside|dismissed|allowed|rejected)|"
    r"appellant\s+(?:is\s+entitled\s+to\s+succeed|must\s+fail)|"
    r"conviction\s+and\s+sentence\s+.*\b(?:set\s+aside|confirmed|maintained)|"
    r"high\s+court\s+(?:rightly|erroneously|committed\s+an\s+error)\s+(?:dismissed|allowed|held)|"
    r"in\s+the\s+result[,\s]|resultantly|consequently[,\s]+the\s+(?:conviction|judgment|appeal|petition))\b",
    re.I,
)


def structural_silver_label(row: pd.Series, kb: DispositionKB) -> tuple[int, int]:
    sent = str(row["sentence"])
    sec = str(row.get("section", "Body"))
    kb_r = kb.score_sentence(sent, sec)
    if kb_r["guarded"]:
        return 0, 0
    if kb_r["reveals"] == 1:
        return 1, int(kb_r["direction"])
    if _IMPLICIT_HOLDING_RE.search(sent):
        d = 1 if re.search(r"cannot\s+be\s+sustained|unsustainable|entitled\s+to\s+succeed|erroneously|set\s+aside|allowed", sent, re.I) else 0
        return 1, d
    sec_low = str(sec).lower()
    pos_r = float(row.get("pos_ratio", 0.5))
    if (sec_low in ("ruling by present court (decision)", "conclusion") and pos_r >= 0.65) or (sec_low in ("body", "unheadered") and pos_r >= 0.85):
        if re.search(r"\b(?:(?:supreme\s+court|present\s+court|this\s+court|we)\s+(?:held|hold|ruled|concluded|directed)\s+that|held\s+that|concluded\s+that)\b", sent, re.I):
            return 1, int(row.get("doc_label", -1))
    return 0, 0


def parse_llm_json(txt: str) -> tuple[int, int, bool]:
    m = re.search(r'"reveals"\s*:\s*([01])', txt)
    md = re.search(r'"direction"\s*:\s*(-1|0|1)', txt)
    if m:
        return int(m.group(1)), (int(md.group(1)) if md else -1), True
    m2 = re.search(r"\b([01])\b", txt.strip()[:8])
    if m2:
        return int(m2.group(1)), -1, True
    return 0, 0, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", default="work/llm_labels.csv")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--teacher-mode", choices=["llm", "structural_silver"], default="llm")
    ap.add_argument("--max-n", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    pool_df = pd.read_csv(args.pool)
    if len(pool_df) > args.max_n:
        rng = np.random.default_rng(args.seed)
        # Stratify across datasets and enrich tail/header candidates so detector sees rich positive & hard-negative examples
        per_ds = max(1, args.max_n // max(1, pool_df["dataset"].nunique()))
        chunks = []
        for _, grp in pool_df.groupby("dataset"):
            if len(grp) <= per_ds:
                chunks.append(grp)
            else:
                cand = grp[(grp["kb_reveals"] == 1) | (grp["is_post_section"] == 1) | (grp["is_tail_20pct"] == 1) | (grp["kb_guarded"] == 1)]
                rest = grp.drop(cand.index)
                n_c = min(len(cand), per_ds // 2)
                n_r = min(len(rest), per_ds - n_c)
                ic = rng.choice(cand.index.to_numpy(), size=n_c, replace=False) if n_c > 0 else np.array([], dtype=int)
                ir = rng.choice(rest.index.to_numpy(), size=n_r, replace=False) if n_r > 0 else np.array([], dtype=int)
                chunks.append(pool_df.loc[np.sort(np.concatenate([ic, ir]))])
        pool_df = pd.concat(chunks, ignore_index=True)

    if args.dry_run:
        print(f"[Dry-Run] Pool subset size = {len(pool_df)}")
        for i in range(min(2, len(pool_df))):
            print(f"--- Prompt {i+1} ---\n{PROMPT_TEMPLATE.format(sentence=pool_df.iloc[i]['sentence'])}\n")
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done_ids = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done_ids = set(prev["sent_id"].astype(str))
        print(f"Resuming {args.out}: {len(done_ids)} sentences already labelled.")

    todo = pool_df[~pool_df["sent_id"].astype(str).isin(done_ids)].copy().reset_index(drop=True)
    if len(todo) == 0:
        print("All sentences already labelled.")
        return

    import torch

    use_silver = (args.teacher_mode == "structural_silver") or (not torch.cuda.is_available() and args.teacher_mode == "llm" and os.environ.get("FORCE_CPU_LLM") != "1")
    write_hdr = not os.path.exists(args.out)

    if use_silver:
        kb = DispositionKB()
        print(f"[Teacher: structural_silver] Labelling {len(todo)} sentences on CPU...")
        with open(args.out, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_hdr:
                w.writerow(["sent_id", "llm_reveals", "llm_direction", "parsed_ok", "source"])
            for _, row in todo.iterrows():
                rev, d = structural_silver_label(row, kb)
                w.writerow([row["sent_id"], rev, d, 1, "structural_silver"])
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[Teacher: {args.model}] Labelling {len(todo)} sentences on GPU...")
        tok = AutoTokenizer.from_pretrained(args.model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        mdl = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto", torch_dtype=torch.float16)
        mdl.eval()

        parse_ok_cnt = 0
        with open(args.out, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_hdr:
                w.writerow(["sent_id", "llm_reveals", "llm_direction", "parsed_ok", "source"])
            for i in tqdm(range(0, len(todo), args.batch_size)):
                batch = todo.iloc[i : i + args.batch_size]
                prompts = [PROMPT_TEMPLATE.format(sentence=s) for s in batch["sentence"]]
                enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=320).to(mdl.device)
                in_len = enc["input_ids"].shape[1]
                with torch.inference_mode():
                    out_ids = mdl.generate(**enc, max_new_tokens=28, do_sample=False, pad_token_id=tok.eos_token_id)
                decs = tok.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
                for sid, dtxt in zip(batch["sent_id"], decs):
                    rev, dr, ok = parse_llm_json(dtxt)
                    parse_ok_cnt += int(ok)
                    w.writerow([sid, rev, dr, int(ok), args.model])
                f.flush()
        print(f"Parse success rate: {parse_ok_cnt}/{len(todo)} ({parse_ok_cnt/len(todo)*100:.2f}%)")

    res_df = pd.read_csv(args.out)
    print(
        f"Saved {len(res_df)} sentence labels -> {args.out} "
        f"(positive rate = {res_df['llm_reveals'].mean()*100:.2f}%, parse failure = {(1-res_df['parsed_ok'].mean())*100:.2f}%)"
    )


if __name__ == "__main__":
    main()
