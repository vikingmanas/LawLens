"""
fetch_icail_assets.py
---------------------
Caches external verification assets into gitignored `NyayaRAG_Reproduction/data/.cache/`
so `icail_v4_fixes.py` runs 100% deterministically offline:
  1. Upstream `L-NLProc/NyayaRAG` HuggingFace commit SHA, lastModified, and license metadata
  2. `Exploration-Lab/IL-TUR` `rr` (Rhetorical Roles) train/dev/test splits
  3. `law-ai/InLegalBERT` tokenizer (for exact 512-token subword truncation rates)
  4. `sentence-transformers/all-MiniLM-L6-v2` (ChromaDB default embedding model used in
     `code/4.CaseText_Previous_Similar_Cases/inference_single.py`)
  5. Optional full-judgment disposition flags (`partly allowed` / `remanded`) from local
     `C:/Users/manas/Desktop/NyayaRAG/Base Dataset/updated_SCI_56k_single.json` if present.
"""

from __future__ import annotations

import datetime
import json
import re
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / ".cache"
CACHE.mkdir(parents=True, exist_ok=True)


def main() -> None:
    api = HfApi()

    # 1. Upstream L-NLProc/NyayaRAG commit SHA & metadata
    ds_info = api.dataset_info("L-NLProc/NyayaRAG")
    meta = {
        "audit_date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
        "hf_dataset_id": ds_info.id,
        "hf_commit_sha": ds_info.sha,
        "hf_last_modified": str(ds_info.last_modified),
        "hf_card_data": ds_info.card_data.to_dict() if ds_info.card_data else {},
        "hf_tags": list(ds_info.tags or []),
    }
    # Check if there is also a GitHub URL mentioned in card/README or local NyayaRAG dir
    local_nyaya = Path(r"C:\Users\manas\Desktop\NyayaRAG")
    if local_nyaya.exists():
        meta["local_nyayarag_files"] = [str(p.relative_to(local_nyaya)) for p in local_nyaya.rglob("*") if p.is_file() and p.stat().st_size > 0][:60]
    if (local_nyaya / ".git" / "HEAD").exists():
        head = (local_nyaya / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref_p = local_nyaya / ".git" / head[5:]
            if ref_p.exists():
                meta["local_git_sha"] = ref_p.read_text(encoding="utf-8").strip()
        else:
            meta["local_git_sha"] = head
    with open(CACHE / "upstream_repo_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Saved upstream_repo_meta.json:", meta["hf_commit_sha"], "tags:", meta["hf_tags"])

    # 2. Exploration-Lab/IL-TUR Rhetorical Roles (`rr`)
    ds_files = api.list_repo_files("Exploration-Lab/IL-TUR", repo_type="dataset")
    rr_files = [p for p in ds_files if p.startswith("rr/") and p.endswith(".parquet")]
    print("Found IL-TUR rr files:", rr_files)
    for rf in rr_files:
        try:
            dl = hf_hub_download("Exploration-Lab/IL-TUR", rf, repo_type="dataset")
        except Exception as exc:  # gated dataset: requires the user to request access on HF
            print(f"IL-TUR RR not accessible ({type(exc).__name__}); skipping rhetorical-role assets.")
            break
        dst = CACHE / f"iltur_{rf.replace('/', '_')}"
        shutil.copyfile(dl, dst)
        print("Cached:", dst.name)

    # 3. law-ai/InLegalBERT tokenizer
    tok_dir = CACHE / "inlegalbert_tokenizer"
    if not tok_dir.exists():
        tok = AutoTokenizer.from_pretrained("law-ai/InLegalBERT")
        tok.save_pretrained(str(tok_dir))
    print("Cached InLegalBERT tokenizer.")

    # 4. sentence-transformers/all-MiniLM-L6-v2 (ChromaDB default model)
    minilm_dir = CACHE / "all_minilm_l6_v2"
    if not minilm_dir.exists():
        mtok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        mmod = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        mtok.save_pretrained(str(minilm_dir))
        mmod.save_pretrained(str(minilm_dir))
    print("Cached all-MiniLM-L6-v2.")

    # 5. Extract full-judgment tail disposition indicators (remand / partly allowed) for the 4,962 single cases
    single_full = local_nyaya / "Base Dataset" / "updated_SCI_56k_single.json"
    if single_full.exists():
        labels = set(json.load(open(ROOT / "data" / "single_labels.json", encoding="utf-8")).keys())
        raw_rows = json.load(open(single_full, encoding="utf-8"))
        tail_map = {}
        remand_re = re.compile(r"\b(?:remanded|remand\s+the\s+matter|remitted\s+back|remitted\s+to\s+the\s+high\s+court|matter\s+is\s+remitted)\b", re.I)
        partial_re = re.compile(r"\b(?:partly\s+allowed|allowed\s+in\s+part|partially\s+allowed|modified\s+to\s+the\s+extent|sentence\s+is\s+reduced|reduced\s+to\s+the\s+period\s+already\s+undergone)\b", re.I)
        for r in raw_rows:
            did = str(r.get("id", r.get("document_id", "")))
            if did in labels:
                txt_val = r.get("text", r.get("judgement", ""))
                if isinstance(txt_val, list):
                    full_s = " ".join(str(x) for x in txt_val)
                else:
                    full_s = str(txt_val)
                words = full_s.split()
                tail_350 = " ".join(words[-350:]) if words else ""
                tail_map[did] = {
                    "full_word_count": len(words),
                    "full_tail_has_remand": int(bool(remand_re.search(tail_350))),
                    "full_tail_has_partial": int(bool(partial_re.search(tail_350))),
                }
        with open(CACHE / "single_full_disposition_meta.json", "w", encoding="utf-8") as f:
            json.dump(tail_map, f)
        print(f"Saved full-judgment disposition metadata for {len(tail_map)} cases.")


if __name__ == "__main__":
    main()
