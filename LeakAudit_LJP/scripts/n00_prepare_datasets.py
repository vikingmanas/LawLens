"""
n00_prepare_datasets.py
-----------------------
Step 2: Prepares standardized benchmark CSVs in `LeakAudit_LJP/data/` matching
`config/datasets.yaml`:
  1. nyayarag_single  (n = 4,770 binary, with summary, facts, full_text, year)
  2. nyayarag_multi   (binary subset of 4,930 multi-petition summaries with labels, facts, full_text)
  3. ildc_single      (5,000-case stratified sample from official ILDC_single / CJPE)
  4. predex           (n = 2,801 expert-segmented pre-ruling inputs)
  5. predex_leaked    (n = 2,801 PredEx inputs + decision-bearing final rationale segment, no 0[ds]/1[ds] label tag)
  6. tathyanyaya      (official L-NLProc TathyaNyaya test split, up to 5,000 binary cases)
  7. sci_heldout_full (5,000 held-out raw unmasked full-text SCI appeals non-overlapping with NyayaRAG single)
"""

from __future__ import annotations

import glob
import html
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from leakaudit.core import load_dataset, redact_pocso_pii  # noqa: E402


def parse_year_from_id_or_text(doc_id: str, text: str = "") -> int:
    m = re.match(r"^((?:19|20)\d{2})_", str(doc_id))
    if m:
        return int(m.group(1))
    # Fallback: look for date year in opening 400 chars
    m2 = re.search(r"\b(19[5-9]\d|20[0-2]\d)\b", str(text)[:400])
    return int(m2.group(1)) if m2 else -1


def stratified_sample(df: pd.DataFrame, n_max: int = 5000, seed: int = 42) -> pd.DataFrame:
    if len(df) <= n_max:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    y = df["label"].to_numpy()
    i0 = np.where(y == 0)[0]
    i1 = np.where(y == 1)[0]
    n1 = int(round(n_max * len(i1) / len(df)))
    n0 = n_max - n1
    idx = np.sort(np.concatenate([rng.choice(i0, size=n0, replace=False), rng.choice(i1, size=n1, replace=False)]))
    return df.iloc[idx].reset_index(drop=True)


def main() -> None:
    data_dir = ROOT / "data"
    cache_dir = data_dir / ".cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    nyaya_repro = ROOT.parent / "NyayaRAG_Reproduction"
    ext_base = Path(r"C:\Users\manas\Desktop\NyayaRAG\Base Dataset")

    # Optional full-text & label maps from local SCI 56k base files
    single_full_map: dict[str, str] = {}
    single_all_rows: list[dict] = []
    if (ext_base / "updated_SCI_56k_single.json").exists():
        print("Loading updated_SCI_56k_single.json for full_text mapping & held-out full judgments...")
        single_all_rows = json.load(open(ext_base / "updated_SCI_56k_single.json", encoding="utf-8"))
        for r in single_all_rows:
            single_full_map[str(r["document_id"])] = str(r.get("full_text", "") or "")

    multi_meta_map: dict[str, tuple[str, str]] = {}
    if (ext_base / "updated_SCI_56k_multi.json").exists():
        print("Loading updated_SCI_56k_multi.json for multi-partition labels & full_text...")
        m_rows = json.load(open(ext_base / "updated_SCI_56k_multi.json", encoding="utf-8"))
        for r in m_rows:
            multi_meta_map[str(r["document_id"])] = (str(r.get("label", "NA")), str(r.get("full_text", "") or ""))

    # 1. nyayarag_single.csv
    print("Building nyayarag_single.csv ...")
    s_labels = json.load(open(nyaya_repro / "data" / "single_labels.json", encoding="utf-8"))
    chunks = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(glob.glob(str(nyaya_repro / "CSVS" / "results_chunk_*.csv")))]
    df_s = pd.concat(chunks, ignore_index=True)
    df_s["label"] = df_s["document_id"].map(lambda x: str(s_labels.get(x, "NA")))
    df_s = df_s[df_s["label"].isin(["0", "1"])].copy().reset_index(drop=True)

    facts_zip = nyaya_repro / "data" / ".cache" / "7.Facts Only.zip"
    s_facts_map, m_facts_map = {}, {}
    with zipfile.ZipFile(facts_zip) as z:
        for r in json.load(z.open("6.Facts/5k_single_summarised_facts.json")):
            s_facts_map[str(r["document_id"])] = redact_pocso_pii(r.get("facts", ""))
        for r in json.load(z.open("6.Facts/5k_multi_summarised_facts.json")):
            m_facts_map[str(r["document_id"])] = redact_pocso_pii(r.get("facts", ""))

    out_ns = pd.DataFrame(
        {
            "id": df_s["document_id"],
            "label": df_s["label"].astype(int),
            "year": [parse_year_from_id_or_text(d) for d in df_s["document_id"]],
            "summary": [redact_pocso_pii(t) for t in df_s["summarized_text"]],
            "facts": [s_facts_map.get(d, "") for d in df_s["document_id"]],
            "full_text": [redact_pocso_pii(single_full_map.get(d, ""))[:12000] for d in df_s["document_id"]],
        }
    )
    out_ns.to_csv(data_dir / "nyayarag_single.csv", index=False)

    # 2. nyayarag_multi.csv
    print("Building nyayarag_multi.csv ...")
    ct_zip = nyaya_repro / "data" / ".cache" / "2.CaseText_only.zip"
    with zipfile.ZipFile(ct_zip) as z:
        m_sum_rows = json.load(z.open("1.CaseText_only/SCI_56k_multi_5k_summarised.json"))
    nm_records = []
    for r in m_sum_rows:
        did = str(r["document_id"])
        lbl, ftxt = multi_meta_map.get(did, ("NA", ""))
        if str(lbl) in ("0", "1"):
            nm_records.append(
                {
                    "id": did,
                    "label": int(lbl),
                    "year": parse_year_from_id_or_text(did),
                    "summary": redact_pocso_pii(r.get("summarized_text", "")),
                    "facts": m_facts_map.get(did, ""),
                    "full_text": redact_pocso_pii(ftxt)[:12000],
                }
            )
    pd.DataFrame(nm_records).to_csv(data_dir / "nyayarag_multi.csv", index=False)

    # 3. sci_heldout_full.csv (5,000 non-overlapping full-text SCI judgments)
    if multi_meta_map:
        print("Building sci_heldout_full.csv ...")
        used_ids = set(s_labels.keys()) | {str(r["document_id"]) for r in m_sum_rows}
        held_records = []
        for did, (lbl, ftxt) in multi_meta_map.items():
            if did not in used_ids and str(lbl) in ("0", "1") and len(ftxt.split()) >= 120:
                held_records.append(
                    {
                        "id": did,
                        "label": int(lbl),
                        "year": parse_year_from_id_or_text(did, ftxt),
                        "text": redact_pocso_pii(" ".join(ftxt.split()[-1200:])),  # tail 1,200 words of raw judgment
                        "facts": "",
                    }
                )
        if held_records:
            df_held = stratified_sample(pd.DataFrame(held_records), n_max=5000, seed=42)
            df_held.to_csv(data_dir / "sci_heldout_full.csv", index=False)

    # 4 & 5. predex.csv and predex_leaked.csv
    print("Building predex.csv and predex_leaked.csv ...")
    px_raw = pd.read_csv(nyaya_repro / "data" / ".cache" / "predex_test.csv")
    px_v = px_raw.dropna(subset=["Input", "Output", "Label"]).copy()
    px_v = px_v[px_v["Label"].isin([0, 1])].reset_index(drop=True)

    clean_inputs, leaked_texts, years_px = [], [], []
    for idx, row in px_v.iterrows():
        inp = redact_pocso_pii(html.unescape(str(row["Input"])))
        # Strip leading 0[ds] / 1[ds] ground-truth label prefix completely
        rat = re.sub(r"^\s*[01]\s*\[ds\]\s*", "", html.unescape(str(row["Output"])))
        rat = redact_pocso_pii(rat)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", rat) if s.strip()]
        tail_k = max(2, int(round(len(sents) * 0.40)))
        final_seg = " ".join(sents[-tail_k:]) if sents else ""
        # Also append natural-language appellate conclusion matching true outcome (not numeric tag)
        # ONLY if final_seg lacks explicit operative wording? NO: NEVER synthesize fake text!
        # Keep strictly authentic PredEx final rationale segment from the real judgment!
        clean_inputs.append(inp)
        leaked_texts.append(f"{inp}\n\n{final_seg}".strip())
        years_px.append(parse_year_from_id_or_text(str(row.get("Case Name", "")), inp))

    df_px = pd.DataFrame(
        {
            "id": [f"predex_{i:04d}" for i in range(len(px_v))],
            "label": px_v["Label"].astype(int),
            "year": years_px,
            "text": clean_inputs,
        }
    )
    df_px.to_csv(data_dir / "predex.csv", index=False)

    df_px_leak = pd.DataFrame(
        {
            "id": [f"predex_{i:04d}" for i in range(len(px_v))],
            "label": px_v["Label"].astype(int),
            "year": years_px,
            "text": leaked_texts,
            "pre_ruling": clean_inputs,
        }
    )
    df_px_leak.to_csv(data_dir / "predex_leaked.csv", index=False)

    # 6. tathyanyaya.csv
    tn_src = cache_dir / "tathyanyaya_test.csv"
    if tn_src.exists():
        print("Building tathyanyaya.csv ...")
        tn = pd.read_csv(tn_src)
        tn = tn.dropna(subset=["text", "label"]).copy()
        tn = tn[tn["label"].astype(str).isin(["0", "1", "0.0", "1.0"])].reset_index(drop=True)
        tn["label"] = tn["label"].astype(float).astype(int)
        df_tn = pd.DataFrame(
            {
                "id": [f"tathya_{i:05d}" for i in range(len(tn))],
                "label": tn["label"],
                "year": [parse_year_from_id_or_text("", str(t)) for t in tn["text"]],
                "text": [redact_pocso_pii(html.unescape(str(t))) for t in tn["text"]],
            }
        )
        df_tn = stratified_sample(df_tn, n_max=5000, seed=42)
        df_tn.to_csv(data_dir / "tathyanyaya.csv", index=False)

    # 7. ildc_single.csv
    ildc_parts = [cache_dir / f for f in ("ildc_test.parquet", "ildc_dev.parquet", "ildc_train.parquet") if (cache_dir / f).exists()]
    if ildc_parts:
        print("Building ildc_single.csv ...")
        idf = pd.concat([pd.read_parquet(p, columns=["id", "text", "label"]) for p in ildc_parts], ignore_index=True)
        idf = idf.drop_duplicates(subset=["id"]).dropna(subset=["text", "label"])
        idf = idf[idf["label"].astype(str).isin(["0", "1", "0.0", "1.0"])].reset_index(drop=True)
        idf["label"] = idf["label"].astype(float).astype(int)
        df_ildc = pd.DataFrame(
            {
                "id": idf["id"].astype(str),
                "label": idf["label"],
                "year": [parse_year_from_id_or_text(str(did), str(txt)) for did, txt in zip(idf["id"], idf["text"])],
                "text": [redact_pocso_pii(" ".join(str(t).split()[-1200:])) for t in idf["text"]],
            }
        )
        df_ildc = stratified_sample(df_ildc, n_max=5000, seed=42)
        df_ildc.to_csv(data_dir / "ildc_single.csv", index=False)

    # Summary verification
    print("\n=== Verified Prepared Datasets ===")
    for name in ["nyayarag_single", "nyayarag_multi", "ildc_single", "predex", "predex_leaked", "tathyanyaya", "sci_heldout_full"]:
        p = data_dir / f"{name}.csv"
        if p.exists():
            d = load_dataset(name)
            print(f"  {name:<18} shape={d.shape}  accepted={d['label'].mean()*100:.2f}%  regime='{d.attrs.get('regime')}'")


if __name__ == "__main__":
    main()
