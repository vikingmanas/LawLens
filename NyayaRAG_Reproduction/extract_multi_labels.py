"""
extract_multi_labels.py
-----------------------
Extracts compact `data/multi_labels.json` (`{document_id: "0"|"1"|"2"}`) from local
`C:/Users/manas/Desktop/NyayaRAG/Base Dataset/updated_SCI_56k_multi.json`, first
cross-checking the exact label field against `updated_SCI_56k_single.json` vs
`data/single_labels.json` for 100% consistency (Section 4.2 of arXiv:2508.00709v3:
if any appeal in a multi-petition case is accepted -> 1).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LOCAL_BASE = Path(r"C:\Users\manas\Desktop\NyayaRAG\Base Dataset")


def parse_label(rec: dict[str, Any]) -> str:
    for key in ("Decision", "decision", "label", "Label", "labels", "judgment", "outcome", "binary_label", "verdict"):
        if key not in rec or rec[key] is None:
            continue
        raw = rec[key]
        if isinstance(raw, list):
            vals = [str(x).strip().lower() for x in raw]
            if any(v in ("1", "1.0", "accepted", "allowed", "accept", "true") for v in vals):
                return "1"
            if any(v in ("0", "0.0", "rejected", "dismissed", "reject", "false") for v in vals):
                return "0"
            if any(v in ("2", "2.0") for v in vals):
                return "2"
        if isinstance(raw, dict):
            vals = [str(x).strip().lower() for x in raw.values()]
            if any(v in ("1", "1.0", "accepted", "allowed", "accept", "true") for v in vals):
                return "1"
            if any(v in ("0", "0.0", "rejected", "dismissed", "reject", "false") for v in vals):
                return "0"
        val = str(raw).strip().lower()
        if val in ("0", "1", "2"):
            return val
        if val in ("0.0", "1.0", "2.0"):
            return val[0]
        if val in ("accepted", "allowed", "accept", "true"):
            return "1"
        if val in ("rejected", "dismissed", "reject", "false"):
            return "0"
        toks = re.findall(r"\b[012]\b", val)
        if toks:
            if "1" in toks:
                return "1"
            if "0" in toks:
                return "0"
            return toks[0]
    return "NA"


def main() -> None:
    single_ref = json.loads((DATA / "single_labels.json").read_text(encoding="utf-8"))
    single_json = LOCAL_BASE / "updated_SCI_56k_single.json"
    multi_json = LOCAL_BASE / "updated_SCI_56k_multi.json"

    s_rows = json.loads(single_json.read_text(encoding="utf-8"))
    print("Single keys[0]:", [k for k in s_rows[0].keys() if k not in ("text", "judgement", "facts", "sections")])
    sample_non_text_s = {k: s_rows[0][k] for k in s_rows[0] if k not in ("text", "judgement", "facts", "sections")}
    print("Single non-text sample[0]:", sample_non_text_s)

    matches, checked = 0, 0
    for r in s_rows[:500]:
        did = str(r.get("id", r.get("document_id", "")))
        if did in single_ref:
            checked += 1
            if parse_label(r) == str(single_ref[did]):
                matches += 1
    print(f"Single cross-check: {matches}/{checked} exact matches with single_labels.json")

    m_rows = json.loads(multi_json.read_text(encoding="utf-8"))
    print("Multi len:", len(m_rows), "keys[0]:", [k for k in m_rows[0].keys() if k not in ("text", "judgement", "facts", "sections")])
    sample_non_text_m = {k: m_rows[0][k] for k in m_rows[0] if k not in ("text", "judgement", "facts", "sections")}
    print("Multi non-text sample[0]:", sample_non_text_m)

    multi_labels = {}
    for r in m_rows:
        did = str(r.get("id", r.get("document_id", "")))
        if did:
            multi_labels[did] = parse_label(r)

    dist = {v: sum(1 for x in multi_labels.values() if x == v) for v in sorted(set(multi_labels.values()))}
    out_path = DATA / "multi_labels.json"
    out_path.write_text(json.dumps(multi_labels), encoding="utf-8")
    print(f"Saved {len(multi_labels)} labels -> {out_path} | dist: {dist}")


if __name__ == "__main__":
    main()
