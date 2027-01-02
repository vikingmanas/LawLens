"""
kaggle_full14_eval.py
---------------------
Complete 14-Pipeline NyayaRAG Execution Runner (7 Single + 7 Multi) for Kaggle GPU (T4 x2)
using meta-llama/Llama-3.1-8B-Instruct, faithfully matching all 7 Table 3 configurations
of NyayaRAG (arXiv:2508.00709v3):

  1. casetext_only                (code/1.CaseText_only)
  2. casetext_statutes            (code/2.CaseText_Statutes - SyntaxError/NameError fixed)
  3. casetext_precedents          (code/3.CaseText_Precedents)
  4. casetext_similar_cases       (code/4.CaseText_Previous_Similar_Cases - ChromaDB + all-MiniLM-L6-v2 top-3 RAG)
  5. casetext_statutes_precedents (code/5.CaseText_Statutes_Precedents)
  6. facts_only                   (code/6.Facts)
  7. facts_statutes_precedents    (code/7.Facts_Statutes_Precedents)

across BOTH partitions:
  - --partition single  (n = 4,770 binary cases; 4,962 total summarized)
  - --partition multi   (n = 4,930 multi-appeal summarized cases; binary labels auto-extracted from 1.Base Dataset.zip)

Fixes all upstream script defects (SyntaxError, NameError, char slicing [len(prompt):],
duplicate CSV headers, OOM crashes) and adds:
  - Dual-T4 parallel sharding (--start / --end + --merge)
  - Automatic resume from partial CSVs
  - OOM-safe batch bisection
  - Live unbuffered progress logging every 50 cases
  - ChromaDB (batched) or exact normalized cosine retrieval with all-MiniLM-L6-v2 + self-hit/future-year audit

Example Dual-T4 Kaggle Usage (Single - CaseText + Previous Similar Cases RAG):
  CUDA_VISIBLE_DEVICES=0 python -u kaggle_full14_eval.py --partition single --config casetext_similar_cases --start 0 --end 2385 --out /kaggle/working/s_sim_p1.csv &
  CUDA_VISIBLE_DEVICES=1 python -u kaggle_full14_eval.py --partition single --config casetext_similar_cases --start 2385 --out /kaggle/working/s_sim_p2.csv &
  wait
  python -u kaggle_full14_eval.py --partition single --config casetext_similar_cases --merge /kaggle/working/s_sim_p1.csv /kaggle/working/s_sim_p2.csv --out /kaggle/working/full14_single_casetext_similar_cases_predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import gc
import glob
import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import re
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

HF_BASE = "https://huggingface.co/datasets/L-NLProc/NyayaRAG/resolve/main"
AUX_ZIPS = {
    "2.CaseText_only.zip": f"{HF_BASE}/2.CaseText_only.zip",
    "3.CaseText_Statutes.zip": f"{HF_BASE}/3.CaseText_Statutes.zip",
    "7.Facts Only.zip": f"{HF_BASE}/7.Facts%20Only.zip",
    "8.Facts_Statutes_Precedents.zip": f"{HF_BASE}/8.Facts_Statutes_Precedents.zip",
}
BASE_DATASET_ZIP = ("1.Base Dataset.zip", f"{HF_BASE}/1.Base%20Dataset.zip")
SIMILAR_56K_ZIP = (
    "5.CaseText_Previous_Similar_Cases.zip",
    f"{HF_BASE}/5.CaseText_Previous_Similar_Cases.zip",
)

ALL_CONFIGS = [
    "casetext_only",
    "casetext_statutes",
    "casetext_precedents",
    "casetext_similar_cases",
    "casetext_statutes_precedents",
    "facts_only",
    "facts_statutes_precedents",
]


def resolve_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    if (here / "data").exists() or (here / "outputs").exists():
        return here
    return Path("NyayaRAG_Reproduction").resolve()


def truncate_words(text: str, max_words: int) -> str:
    words = str(text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Prefer huggingface_hub.hf_hub_download (resumable, SHA-256 verified, LFS-safe for multi-GB zips)
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
        import shutil

        print(f"[Download] Fetching {dest.name} via hf_hub_download from L-NLProc/NyayaRAG ...", flush=True)
        cached = hf_hub_download(
            repo_id="L-NLProc/NyayaRAG",
            repo_type="dataset",
            filename=dest.name,
            token=os.environ.get("HF_TOKEN") or None,
        )
        if Path(cached).resolve() != dest.resolve():
            shutil.copyfile(cached, dest)
        print(f"[Download] Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    except Exception as exc:
        print(f"[Download] hf_hub_download unavailable ({exc}); falling back to urllib ...", flush=True)

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[Download] Fetching {dest.name} from L-NLProc/NyayaRAG ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "python-nyayarag-repro"})
    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
        total = 0
        while True:
            chunk = r.read(2 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    tmp.replace(dest)
    print(f"[Download] Saved {dest} ({total / 1e6:.1f} MB)", flush=True)
    return dest


def ensure_aux_zips(data_dir: Path) -> dict[str, Path]:
    cache_dir = data_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}
    for fname, url in AUX_ZIPS.items():
        candidates = [data_dir / fname, cache_dir / fname]
        found = next((p for p in candidates if p.exists() and p.stat().st_size > 1000), None)
        if found is None:
            found = download_file(url, cache_dir / fname)
        resolved[fname] = found
    return resolved


def _extract_label_from_record(rec: dict[str, Any]) -> str:
    """Extract binary disposition (Section 4.2: Multi-appeal accepted if ANY petition is accepted)."""
    for key in ("label", "Label", "labels", "decision", "Decision", "judgment", "binary_label", "outcome", "y"):
        if key in rec and rec[key] is not None:
            raw = rec[key]
            # Handle multi-petition lists or dicts per Section 4.2 ("if even one appeal is accepted -> 1")
            if isinstance(raw, list) and raw:
                vals = [str(x).strip().lower() for x in raw]
                if any(v in ("1", "1.0", "accepted", "allowed", "accept", "true") for v in vals):
                    return "1"
                if any(v in ("0", "0.0", "rejected", "dismissed", "reject", "false") for v in vals):
                    return "0"
            if isinstance(raw, dict) and raw:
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
            # Handle stringified lists like "[0, 1]"
            if "," in val or "[" in val:
                toks = re.findall(r"\b[01]\b", val)
                if toks:
                    return "1" if "1" in toks else "0"
    return "NA"


def load_partition_labels(data_dir: Path, partition: str, allow_download: bool = True) -> dict[str, str]:
    if partition == "single":
        p = data_dir / "single_labels.json"
        if p.exists():
            return {str(k): str(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()}
        raise FileNotFoundError(f"Missing {p}")

    # Multi partition labels
    multi_label_path = data_dir / "multi_labels.json"
    if multi_label_path.exists():
        return {str(k): str(v) for k, v in json.loads(multi_label_path.read_text(encoding="utf-8")).items()}

    cache_zip = data_dir / ".cache" / BASE_DATASET_ZIP[0]
    if not cache_zip.exists():
        if not allow_download:
            print(
                "[Warn] data/multi_labels.json not cached locally (offline dry-run). "
                "On Kaggle it will be auto-extracted from L-NLProc/NyayaRAG/1.Base Dataset.zip.",
                flush=True,
            )
            return {}
        download_file(BASE_DATASET_ZIP[1], cache_zip)

    print(f"[Labels] Extracting multi_labels.json from {cache_zip.name} ...", flush=True)
    labels: dict[str, str] = {}
    with zipfile.ZipFile(cache_zip) as z:
        target = next(
            (n for n in z.namelist() if "updated_sci_56k_multi" in n.lower() and n.endswith(".json")),
            None,
        )
        if target is None:
            raise FileNotFoundError(
                f"Could not find updated_SCI_56k_multi.json inside {cache_zip.name}. Entries: {z.namelist()}"
            )
        raw_data = json.load(z.open(target))
        if isinstance(raw_data, list):
            for rec in raw_data:
                did = str(rec.get("document_id") or rec.get("id") or "")
                if did:
                    labels[did] = _extract_label_from_record(rec)
        elif isinstance(raw_data, dict):
            for did, rec in raw_data.items():
                if isinstance(rec, dict):
                    labels[str(did)] = _extract_label_from_record(rec)
                else:
                    labels[str(did)] = str(rec)

    multi_label_path.write_text(json.dumps(labels), encoding="utf-8")
    counts = {v: sum(1 for x in labels.values() if x == v) for v in sorted(set(labels.values()))}
    print(f"[Labels] Saved {len(labels)} multi labels -> {multi_label_path} (dist: {counts})", flush=True)
    return labels


def _format_sections(secs: Any) -> str:
    if isinstance(secs, dict) and secs:
        return "\n\n".join(f"**{k}** - {v}" for k, v in secs.items())
    if secs:
        return str(secs)
    return "None"


def _format_cited(titles: Any, cdata: Any, sep: str = "\n") -> str:
    titles = titles or []
    cdata = cdata or {}
    if isinstance(cdata, dict) and titles:
        pairs = [f"**{t}**{sep}{cdata[k]}" for t, k in zip(titles, cdata.keys())]
        return "\n\n".join(pairs) if pairs else "None"
    if isinstance(cdata, list) and titles:
        pairs = [f"**{t}**{sep}{v}" for t, v in zip(titles, cdata)]
        return "\n\n".join(pairs) if pairs else "None"
    if titles:
        return "\n\n".join(str(t) for t in titles)
    return "None"


def load_partition_dataset(
    root: Path, partition: str, allow_download: bool = True, binary_only: bool = True
) -> pd.DataFrame:
    data_dir = root / "data"
    zips = ensure_aux_zips(data_dir)
    labels = load_partition_labels(data_dir, partition, allow_download=allow_download)

    if partition == "single":
        # Preserve canonical ordering from CSVS/results_chunk_*.csv if present (exact alignment with E10)
        chunk_paths = sorted(glob.glob(str(root / "CSVS" / "results_chunk_*.csv")))
        if chunk_paths:
            base_df = pd.concat(
                [pd.read_csv(p, dtype=str, keep_default_na=False) for p in chunk_paths],
                ignore_index=True,
            )[["document_id", "summarized_text"]].copy()
        else:
            with zipfile.ZipFile(zips["2.CaseText_only.zip"]) as z:
                rows = json.load(z.open("1.CaseText_only/SCI_56k_single_5k_summarised.json"))
            base_df = pd.DataFrame(rows)[["document_id", "summarized_text"]].astype(str)
        stat_member = "2.CaseText_Statutes/SCI_56k_single_5k_summarised_w_sections.json"
        fact_member = "6.Facts/5k_single_summarised_facts.json"
        prec_member = "7.Facts_Statutes_Precedents/5k_single_summarised_CitedPlusFacts.json"
    else:
        with zipfile.ZipFile(zips["2.CaseText_only.zip"]) as z:
            rows = json.load(z.open("1.CaseText_only/SCI_56k_multi_5k_summarised.json"))
        base_df = pd.DataFrame(rows)[["document_id", "summarized_text"]].astype(str)
        stat_member = "2.CaseText_Statutes/SCI_56k_multi_5k_summarised_w_sections.json"
        fact_member = "6.Facts/5k_multi_summarised_facts.json"
        prec_member = "7.Facts_Statutes_Precedents/5k_multi_summarised_CitedPlusFacts.json"

    base_df["document_id"] = base_df["document_id"].astype(str)
    base_df["y_raw_orig"] = base_df["document_id"].map(lambda x: str(labels.get(x, "NA")))
    if partition == "multi":
        # Section 4.2 (p. 4): In multi-petition cases, partially accepted ('2') is assigned accepted ('1')
        base_df["y_raw"] = base_df["y_raw_orig"].map(
            lambda v: "1" if v in ("1", "2") else ("0" if v == "0" else "NA")
        )
    else:
        base_df["y_raw"] = base_df["y_raw_orig"]

    if binary_only and labels:
        df = base_df[base_df["y_raw"].isin(["0", "1"])].copy().reset_index(drop=True)
    else:
        df = base_df.copy().reset_index(drop=True)

    # 1. Statutes
    statutes_map: dict[str, str] = {}
    with zipfile.ZipFile(zips["3.CaseText_Statutes.zip"]) as z:
        for row in json.load(z.open(stat_member)):
            statutes_map[str(row["document_id"])] = truncate_words(_format_sections(row.get("sections")), 650)

    # 2. Facts
    facts_map: dict[str, str] = {}
    with zipfile.ZipFile(zips["7.Facts Only.zip"]) as z:
        for row in json.load(z.open(fact_member)):
            facts_map[str(row["document_id"])] = truncate_words(str(row.get("facts", "") or "None"), 800)

    # 3. Cited Cases (Precedents)
    cited_prec_map: dict[str, str] = {}
    cited_fsp_map: dict[str, str] = {}
    with zipfile.ZipFile(zips["8.Facts_Statutes_Precedents.zip"]) as z:
        for row in json.load(z.open(prec_member)):
            did = str(row["document_id"])
            cited_prec_map[did] = truncate_words(
                _format_cited(row.get("cited_cases"), row.get("cited_cases_data"), sep="\n"), 650
            )
            cited_fsp_map[did] = truncate_words(
                _format_cited(row.get("cited_cases"), row.get("cited_cases_data"), sep=" - "), 650
            )

    df["facts_text"] = df["document_id"].map(lambda d: facts_map.get(d, "None"))
    df["statutes_text"] = df["document_id"].map(lambda d: statutes_map.get(d, "None"))
    df["cited_prec_text"] = df["document_id"].map(lambda d: cited_prec_map.get(d, "None"))
    df["cited_fsp_text"] = df["document_id"].map(lambda d: cited_fsp_map.get(d, "None"))
    df["similar_cases_text"] = ""
    return df


def _doc_year(doc_id: str) -> int | None:
    m = re.match(r"^(\d{4})_", str(doc_id))
    return int(m.group(1)) if m else None


def load_56k_rag_corpus(data_dir: Path, allow_download: bool = True) -> tuple[list[str], list[str]] | None:
    """Loads the full 56,387-case summarized SCI corpus from 5.CaseText_Previous_Similar_Cases.zip (Section 4.3.4)."""
    cache_zip = data_dir / ".cache" / SIMILAR_56K_ZIP[0]
    alt_zip = data_dir / SIMILAR_56K_ZIP[0]
    zpath = alt_zip if alt_zip.exists() else cache_zip
    try:
        if not zpath.exists():
            if not allow_download:
                print(
                    "[Warn] 5.CaseText_Previous_Similar_Cases.zip not cached locally (offline dry-run); "
                    "falling back to partition pool for dry-run. On Kaggle it auto-downloads the 56,387-doc pool.",
                    flush=True,
                )
                return None
            zpath = download_file(SIMILAR_56K_ZIP[1], cache_zip)

        print(f"[RAG-56k] Reading full SCI_judgements_56k_summarized.json from {zpath.name} ...", flush=True)
        with zipfile.ZipFile(zpath) as z:
            json_names = [n for n in z.namelist() if n.endswith(".json")]
            target = next(
                (n for n in json_names if "56k" in n.lower() and "single" not in n.lower() and "multi" not in n.lower()),
                None,
            )
            if target is None and json_names:
                # Pick the largest JSON file inside the archive
                target = max(json_names, key=lambda n: z.getinfo(n).file_size)
            if target is None:
                raise FileNotFoundError(f"No JSON found in {zpath.name}: {z.namelist()}")
            rows = json.load(z.open(target))
        p_ids, p_texts = [], []
        seen = set()
        for r in rows:
            did = str(r.get("document_id") or r.get("id") or "")
            txt = re.sub(r"[\t\n]+", " ", str(r.get("summarized_text") or r.get("summary") or "")).strip()
            if did and txt and did not in seen:
                seen.add(did)
                p_ids.append(did)
                p_texts.append(txt)
        if not p_ids:
            raise ValueError("0 valid summarized records in 56k JSON")
        print(f"[RAG-56k] Loaded {len(p_ids)} unique summarized SCI judgments for ChromaDB vector store.", flush=True)
        return p_ids, p_texts
    except Exception as exc:
        print(f"[Warn] 56k RAG archive unavailable ({exc}); falling back cleanly to partition corpus.", flush=True)
        return None


def attach_similar_cases_rag(
    df: pd.DataFrame,
    root: Path,
    top_k: int = 3,
    exclude_self: bool = True,
    retrieval_backend: str = "auto",
    rag_pool: str = "partition",
    allow_download: bool = True,
) -> dict[str, Any]:
    """
    Retrieves top-k semantically similar case summaries using all-MiniLM-L6-v2
    (matching Section 4.3.4 & code/4.CaseText_Previous_Similar_Cases/inference_single.py).
    When rag_pool='56k', indexes the full 56,387-case SCI corpus from L-NLProc/NyayaRAG;
    when rag_pool='partition', indexes the active Single/Multi partition (~5k cases).
    """
    doc_ids = df["document_id"].tolist()
    texts = [re.sub(r"[\t\n]+", " ", str(t)).strip() for t in df["summarized_text"].tolist()]

    pool_ids, pool_texts = doc_ids, texts
    pool_label = f"partition_{len(doc_ids)}"
    if rag_pool == "56k":
        loaded = load_56k_rag_corpus(root / "data", allow_download=allow_download)
        if loaded is not None:
            pool_ids, pool_texts = loaded
            pool_label = f"full_56k_{len(pool_ids)}"

    n_query = len(doc_ids)
    n_pool = len(pool_ids)

    use_chroma = False
    if retrieval_backend in ("auto", "chromadb"):
        try:
            import chromadb  # type: ignore

            use_chroma = True
        except ImportError:
            if retrieval_backend == "chromadb":
                raise
            use_chroma = False

    query_k = top_k + (1 if exclude_self else 0)
    retrieved_ids_per_doc: list[list[str]] = []
    retrieved_texts_per_doc: list[list[str]] = []
    id_to_text = dict(zip(pool_ids, pool_texts))

    if use_chroma:
        import chromadb  # type: ignore
        from sentence_transformers import SentenceTransformer  # type: ignore

        local_minilm = root / "data" / ".cache" / "all_minilm_l6_v2"
        model_ref = str(local_minilm) if local_minilm.exists() else "sentence-transformers/all-MiniLM-L6-v2"
        st_dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[RAG] Encoding {n_pool} pool cases with all-MiniLM-L6-v2 on {st_dev} & indexing into ChromaDB ({pool_label}) ...", flush=True)
        st = SentenceTransformer(model_ref, device=st_dev, local_files_only=local_minilm.exists())
        pool_embs = st.encode(
            pool_texts,
            batch_size=256 if st_dev == "cuda" else 64,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        q_embs = (
            pool_embs
            if pool_ids is doc_ids
            else st.encode(
                texts,
                batch_size=256 if st_dev == "cuda" else 64,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
        )
        del st
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        client = chromadb.Client()
        cname = f"nyayarag_sim_{int(time.time())}"
        col = client.create_collection(name=cname, metadata={"hnsw:space": "cosine"})
        batch = 1000
        for i in range(0, n_pool, batch):
            col.add(
                ids=pool_ids[i : i + batch],
                embeddings=pool_embs[i : i + batch].tolist(),
            )
            if (i // batch) % 10 == 0 and n_pool > 10000:
                print(f"[RAG] Indexed {min(i + batch, n_pool)}/{n_pool} vectors into ChromaDB ...", flush=True)
        for i in range(0, n_query, 256):
            res = col.query(query_embeddings=q_embs[i : i + 256].tolist(), n_results=query_k)
            for q_did, r_ids in zip(doc_ids[i : i + 256], res["ids"]):
                kept_ids, kept_docs = [], []
                for rid in r_ids:
                    if exclude_self and rid == q_did:
                        continue
                    kept_ids.append(rid)
                    kept_docs.append(id_to_text[rid])
                    if len(kept_ids) == top_k:
                        break
                retrieved_ids_per_doc.append(kept_ids)
                retrieved_texts_per_doc.append(kept_docs)
        del pool_embs, q_embs, col, client
        gc.collect()
        backend_used = f"chromadb_all_minilm_l6_v2_{pool_label}"
    else:
        from sentence_transformers import SentenceTransformer  # type: ignore

        local_minilm = root / "data" / ".cache" / "all_minilm_l6_v2"
        model_ref = str(local_minilm) if local_minilm.exists() else "sentence-transformers/all-MiniLM-L6-v2"
        print(f"[RAG] Encoding {n_pool} pool + {n_query} query cases with all-MiniLM-L6-v2 ({model_ref}) ...", flush=True)
        st = SentenceTransformer(model_ref, local_files_only=local_minilm.exists())
        pool_embs = st.encode(
            pool_texts,
            batch_size=128,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        if pool_ids is doc_ids:
            q_embs = pool_embs
        else:
            q_embs = st.encode(
                texts,
                batch_size=128,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)

        pool_id_to_idx = {pid: idx for idx, pid in enumerate(pool_ids)}
        chunk = 512
        for i in range(0, n_query, chunk):
            sims = q_embs[i : i + chunk] @ pool_embs.T
            if exclude_self:
                for local_r, q_did in enumerate(doc_ids[i : i + chunk]):
                    pidx = pool_id_to_idx.get(q_did)
                    if pidx is not None:
                        sims[local_r, pidx] = -2.0
            part_idx = np.argpartition(-sims, kth=top_k, axis=1)[:, :top_k]
            for local_r in range(sims.shape[0]):
                cand = part_idx[local_r]
                cand = cand[np.argsort(-sims[local_r, cand])]
                r_ids = [pool_ids[c] for c in cand]
                r_docs = [id_to_text[rid] for rid in r_ids]
                retrieved_ids_per_doc.append(r_ids)
                retrieved_texts_per_doc.append(r_docs)
        backend_used = f"exact_cosine_all_minilm_l6_v2_{pool_label}"

    # Format retrieved summaries and log audit statistics (self-hit & future-year retrieval rates)
    sim_blocks = []
    self_hits = 0
    future_hits = 0
    total_links = 0
    for q_did, r_ids, r_docs in zip(doc_ids, retrieved_ids_per_doc, retrieved_texts_per_doc):
        qy = _doc_year(q_did)
        parts = []
        for idx, (rid, rdoc) in enumerate(zip(r_ids, r_docs), 1):
            total_links += 1
            if rid == q_did:
                self_hits += 1
            ry = _doc_year(rid)
            if qy is not None and ry is not None and ry > qy:
                future_hits += 1
            parts.append(f"Similar Case Summary {idx} ({rid}): {truncate_words(rdoc, 180)}")
        sim_blocks.append("\n\n".join(parts))

    df["similar_cases_text"] = sim_blocks
    audit = {
        "backend": backend_used,
        "top_k": top_k,
        "exclude_self": exclude_self,
        "self_hit_pct": round(self_hits / max(1, total_links) * 100.0, 2),
        "future_year_neighbor_pct": round(future_hits / max(1, total_links) * 100.0, 2),
    }
    print(f"[RAG] Audit: {json.dumps(audit)}", flush=True)
    return audit


def build_prompt(config: str, row: pd.Series) -> str:
    case_text = truncate_words(row["summarized_text"], 450)

    if config == "casetext_only":
        full_case = truncate_words(row["summarized_text"], 800)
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

    if config == "casetext_statutes":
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

    if config == "casetext_precedents":
        # Exact prompt from code/3.CaseText_Precedents/inference_{single,multi}.py
        cited_cases_merged = truncate_words(row["cited_prec_text"], 550)
        return f"""
            You are a legal expert tasked with making a judgment about whether an appeal should be accepted or rejected based on the provided summary of the case and relevant cited cases. Your task is to evaluate whether the appeal should be accepted (1) or rejected (0) based on the legal principles and precedents provided below.

            ### Example 1:
            Case proceedings: "The appellant was denied pension benefits under Rule 30 of the CCS (Pension) Rules, 1977. The authorities rejected his request, stating that his service conditions did not fulfill the necessary criteria."

            Relevant Cited Cases:
            **Government Of Andhra Pradesh & Another vs Dr. R. Murali Babu Rao & Anr.**
            - The court ruled that eligibility for benefits under a special rule requires explicit inclusion in the appointment conditions.
            **A.N. Shashtri vs State Of Punjab & Ors**
            - The court held that mere length of service does not automatically entitle an employee to pension benefits.
            **XYZ Case**
            - Similar pension claims were rejected due to lack of specific eligibility criteria in service rules.

            ##PREDICTION: 0
            ##EXPLANATION: The appeal is rejected because the appellant's service conditions did not explicitly fulfill Rule 30's requirements, as established in past rulings.

            ### Example 2:
            Case proceedings: "The petitioner, an employee of a government research institute, challenged the denial of promotion, arguing that he met all eligibility criteria under the organization's service rules."

            Relevant Cited Cases:
            **ABC vs Union of India**
            - The court ruled that promotions cannot be denied arbitrarily if eligibility criteria are met.
            **DEF vs State of Karnataka**
            - Established that performance and eligibility should take precedence over seniority unless stated otherwise in rules.
            **GHI vs Public Service Commission**
            - Held that the selection process must be transparent and based on merit.

            ##PREDICTION: 1
            ##EXPLANATION: The appeal is accepted because the petitioner met all eligibility criteria, and the selection committee's decision lacked a strong legal basis, making the denial arbitrary.

            ### Now, evaluate the following case:

            Case proceedings: {case_text}

            Relevant Cited Cases:
            {cited_cases_merged}

            Provide your judgment by strictly following this format:

               ##PREDICTION: [Insert your prediction here]
               ##EXPLANATION: [Insert your reasoning here that led you to your prediction.]

            Strictly do not include anything outside this format. Strictly follow the provided format. Do not generate placeholders like [Insert your prediction here]. Just provide the final judgment and explanation. Do not hallucinate/repeat the same sentence again and again.
            """

    if config == "casetext_similar_cases":
        # Combines code/4.CaseText_Previous_Similar_Cases top-3 retrieved summaries + '||||' separator
        # with Table 8 strict ##PREDICTION / ##EXPLANATION format for Llama-3.1-8B-Instruct
        sim_text = truncate_words(row["similar_cases_text"], 580)
        return f"""
        You are an expert court judge tasked with making a judgment about whether an appeal should be accepted (1) or rejected (0) for the main case based on the main case proceedings and top-3 semantically retrieved previous similar cases provided after the '||||' separator. Focus your verdict on the main case before '||||', using the retrieved similar cases for legal reference.

        ### Example 1:
        Main Case proceedings: "The defendant was convicted for assaulting a police officer during a protest. Witnesses testified that the defendant acted in self-defense after being pushed by the officer."
        ||||
        Similar Case Summary 1: "An accused who responded proportionally to unprovoked police force was acquitted; appeal dismissed."
        ##PREDICTION: 0
        ##EXPLANATION: The appeal is rejected because the defendant's actions were a direct response to aggression, consistent with the retrieved similar precedent.

        ### Example 2:
        Main Case proceedings: "The defendant was accused of embezzling funds from a charity. An audit revealed misappropriation and the defendant failed to provide valid financial records."
        ||||
        Similar Case Summary 1: "In a criminal breach of trust case where audited accounts showed unexplained deficit, the appeal against acquittal was allowed."
        ##PREDICTION: 1
        ##EXPLANATION: The appeal is accepted because the audit findings strongly establish misappropriation without credible rebuttal, aligning with the retrieved similar precedent.

        ### Now, evaluate the following case:

        Main Case proceedings: {case_text}

        ||||

        The above text is the main case. Below are summaries of top-3 semantically similar past cases retrieved via all-MiniLM-L6-v2 for your reference:

        {sim_text}

        Provide your judgment by strictly following this format:

           ##PREDICTION: [Insert your prediction here]
           ##EXPLANATION: [Insert your reasoning here that led you to your prediction.]

        Strictly do not include anything outside this format. Strictly follow the provided format. Do not generate placeholders like [Insert your prediction here]. Just provide the final judgment and explanation. Do not hallucinate/repeat the same sentence again and again.
        """

    if config == "casetext_statutes_precedents":
        return f"""
        You are a legal expert tasked with making a judgment about whether an appeal should be accepted or rejected based on the provided case details. Your task is to evaluate whether the appeal should be accepted (1) or rejected (0) solely based on the following legal aspects:

        1. Summary of Case Proceedings: A concise overview of the case proceedings, including arguments, court observations, and key developments.
        2. Cited Cases: Relevant past judgments cited in this case.
        3. Relevant Sections: Applicable laws or legal provisions referenced.

        ### Example 1:
        Summary of Case Proceedings: "The petitioner challenged the termination of employment, arguing that no prior notice was provided despite a contractual obligation. The respondent (employer) contended that termination was due to misconduct, but no official warning or evidence was presented. The lower court found in favor of the petitioner, ruling that termination without notice was unjustified under labor laws."

        Cited Cases: "Ram Singh v. XYZ Ltd. (2020) - Ruled that termination without notice violates contractual obligations unless justified."

        Relevant Sections: "Section 25F of the Industrial Disputes Act - Requires notice or compensation for termination."

        ##PREDICTION: 1
        ##EXPLANATION: The appeal is accepted because the employer failed to justify termination without notice. The cited case establishes precedent that unjustified termination breaches contractual rights, further supported by statutory law.

        ---

        ### Example 2:
        Summary of Case Proceedings: "The plaintiff alleged medical negligence following a surgical procedure, claiming inadequate post-operative care. However, hospital records confirmed that the patient was informed of all potential risks and signed a consent form. The defendant (hospital) provided expert testimony and medical records showing adherence to standard protocols. The lower court dismissed the negligence claim, citing lack of evidence of deviation from standard care."

        Cited Cases: "ABC Hospital v. John Doe (2015) - Held that informed consent negates liability unless negligence is proven."

        Relevant Sections: "Consumer Protection Act, Section 2(1)(g) - Defines medical negligence based on deviation from standard care."

        ##PREDICTION: 0
        ##EXPLANATION: The appeal is rejected because the plaintiff was informed about potential risks before the surgery. The cited case confirms that signing an informed consent form limits negligence claims unless there is clear deviation from medical standards, which was not found here.

        ---

        ### Now, evaluate the following case:

        Summary of Case Proceedings: {case_text}

        Cited Cases: {truncate_words(row["cited_fsp_text"], 350)}

        Relevant Sections: {truncate_words(row["statutes_text"], 350)}

        Provide your judgment by strictly following this format:

           ##PREDICTION: [Insert your prediction here]
           ##EXPLANATION: [Insert your reasoning here that led you to your prediction.]

        Strictly do not include anything outside this format. Strictly follow the provided format. Do not generate placeholders like [Insert your prediction here]. Just provide the final judgment and explanation within 750 tokens. Do not hallucinate/repeat the same sentence again and again.
        """

    if config == "facts_only":
        facts = truncate_words(row["facts_text"], 800)
        return f"""
        You are a legal expert tasked with making a judgment about whether an appeal should be accepted or rejected based on the provided case facts. Your task is to evaluate whether the appeal should be accepted (1) or rejected (0) solely based on the facts outlined below.

        ### Example 1:
        Facts: "The defendant was terminated from employment without prior notice, even though their contract explicitly required a 30-day notice period. The employer failed to provide any documented reason for immediate dismissal."
        ##PREDICTION: 1
        ##EXPLANATION: The appeal is accepted because the employer violated the contractual obligation to provide a 30-day notice. The lack of a documented reason for immediate termination strengthens the defendant's case.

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

    if config == "facts_statutes_precedents":
        # Exact prompt from code/7.Facts_Statutes_Precedents/inference_{single,multi}.py
        facts = truncate_words(row["facts_text"], 450)
        cited = truncate_words(row["cited_fsp_text"], 350)
        statutes = truncate_words(row["statutes_text"], 350)
        return f"""
        You are a legal expert tasked with making a judgment about whether an appeal should be accepted or rejected based on the provided case details. Your task is to evaluate whether the appeal should be accepted (1) or rejected (0) solely based on the following legal aspects:

        1. Facts: The core facts of the case.
        2. Cited Cases: Relevant past judgments cited in this case.
        3. Relevant Sections: Applicable laws or legal provisions referenced.

        ### Example 1:
        Facts: "The defendant was terminated from employment without prior notice, even though their contract explicitly required a 30-day notice period. The employer failed to provide any documented reason for immediate dismissal."
        Cited Cases: "Ram Singh v. XYZ Ltd. (2020) - Ruled that termination without notice violates contractual obligations unless justified."
        Relevant Sections: "Section 25F of the Industrial Disputes Act - Requires notice or compensation for termination."
        ##PREDICTION: 1
        ##EXPLANATION: The appeal is accepted because the employer violated the contractual obligation to provide a 30-day notice. The cited case establishes precedent that unjustified termination breaches contractual rights, further supported by statutory law.

        ### Example 2:
        Facts: "The plaintiff claims medical negligence after a surgical procedure. However, medical records show that the patient signed an informed consent form acknowledging the potential risks. The surgical team followed all standard procedures."
        Cited Cases: "ABC Hospital v. John Doe (2015) - Held that informed consent negates liability unless negligence is proven."
        Relevant Sections: "Consumer Protection Act, Section 2(1)(g) - Defines medical negligence based on deviation from standard care."
        ##PREDICTION: 0
        ##EXPLANATION: The appeal is rejected because the plaintiff was informed about potential risks before the surgery. The cited case confirms that signing an informed consent form limits negligence claims unless there is clear deviation from medical standards, which was not found here.

        ### Now, evaluate the following case:

        Facts: {facts}
        Cited Cases: {cited}
        Relevant Sections: {statutes}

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


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    n = len(y_true)
    acc = (tp + tn) / n * 100.0 if n else 0.0
    p1 = tp / (tp + fp) if (tp + fp) else 0.0
    r1 = tp / (tp + fn) if (tp + fn) else 0.0
    f1_1 = 2 * p1 * r1 / (p1 + r1) if (p1 + r1) else 0.0
    p0 = tn / (tn + fn) if (tn + fn) else 0.0
    r0 = tn / (tn + fp) if (tn + fp) else 0.0
    f1_0 = 2 * p0 * r0 / (p0 + r0) if (p0 + r0) else 0.0
    return {
        "n": int(n),
        "acc": round(acc, 2),
        "macro_p": round((p0 + p1) / 2.0 * 100.0, 2),
        "macro_r": round((r0 + r1) / 2.0 * 100.0, 2),
        "macro_f1": round((f1_0 + f1_1) / 2.0 * 100.0, 2),
        "r0": round(r0 * 100.0, 2),
        "r1": round(r1 * 100.0, 2),
    }


def evaluate_predictions(
    csv_path: str, partition: str, config: str, rag_audit: dict[str, Any] | None = None
) -> dict[str, Any]:
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    valid = df["y_true"].isin(["0", "1"]).to_numpy()
    df_ev = df[valid].copy().reset_index(drop=True)
    y = df_ev["y_true"].astype(int).to_numpy()
    p_strict = df_ev["llama31_pred"].apply(parse_strict)
    mask_s = p_strict.isin(["0", "1"]).to_numpy()
    p_na0 = np.array([int(p) if p in ("0", "1") else 0 for p in p_strict])
    p_rec = np.array([int(p) if p in ("0", "1") else 0 for p in df_ev["llama31_pred"].apply(parse_recovered)])

    summary: dict[str, Any] = {
        "partition": partition,
        "config": config,
        "total_rows": int(len(df)),
        "binary_evaluated": int(len(df_ev)),
        "strict_parsed_n": int(mask_s.sum()),
        "malformed_pct": round(float((~mask_s).mean() * 100.0), 2) if len(df_ev) else 0.0,
        "strict_na0": compute_metrics(y, p_na0) if len(df_ev) else {},
        "recovered": compute_metrics(y, p_rec) if len(df_ev) else {},
    }
    if rag_audit:
        summary["rag_audit"] = rag_audit
    print(f"\n=== Full14 Results [{partition} | {config}] ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    summary_path = os.path.splitext(csv_path)[0] + "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {summary_path}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="14-Pipeline NyayaRAG Kaggle GPU Runner (7 Single + 7 Multi)")
    ap.add_argument("--partition", choices=["single", "multi"], required=True)
    ap.add_argument("--config", choices=ALL_CONFIGS, required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--paper-exact", action="store_true", help="Exact Appendix A.2 + Sec 4.3.4 preset: FP16 device_map=auto, temp=0.2, top_p=0.9, max_new_tokens=750, 56k RAG pool")
    ap.add_argument("--precision", choices=["4bit", "fp16"], default="4bit")
    ap.add_argument("--do-sample", action="store_true", help="Enable sampling (paper Appendix A.2 uses temp=0.2, top_p=0.9)")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=None, help="Defaults to 750 with --paper-exact, else 200; pass explicitly to override")
    ap.add_argument("--max-input-tokens", type=int, default=3072)
    ap.add_argument("--rag-pool", choices=["partition", "56k"], default="partition", help="56k indexes all 56,387 SCI docs per Section 4.3.4")
    ap.add_argument("--retrieval-backend", choices=["auto", "chromadb", "exact"], default="auto")
    ap.add_argument("--allow-self-hit", action="store_true", help="Do not exclude query doc from RAG top-3 (upstream bug)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--merge", nargs="+", help="Merge shard CSVs into --out and evaluate")
    ap.add_argument("--dry-run", action="store_true", help="Verify dataset, RAG, and prompt build without GPU")
    ap.add_argument("--eval-only", action="store_true", help="Evaluate an existing output CSV")
    args = ap.parse_args()

    if args.paper_exact:
        args.precision = "fp16"
        args.do_sample = True
        args.temperature = 0.2
        args.top_p = 0.9
        if args.max_new_tokens is None:
            args.max_new_tokens = 750
        args.rag_pool = "56k"
        args.retrieval_backend = "chromadb" if not args.dry_run else args.retrieval_backend
    elif args.max_new_tokens is None:
        args.max_new_tokens = 200

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    root = resolve_repo_root()
    out_csv = args.out or str(root / "outputs" / f"full14_{args.partition}_{args.config}_predictions.csv")
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    if args.merge:
        df_order = load_partition_dataset(root, args.partition, allow_download=True, binary_only=True)[["document_id"]].copy()
        df_order["_ord"] = np.arange(len(df_order))
        parts = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in args.merge if os.path.exists(p)]
        merged = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["document_id"], keep="first")
        merged = merged.merge(df_order, on="document_id", how="left").sort_values("_ord").drop(columns=["_ord"])
        merged.to_csv(out_csv, index=False)
        print(f"[Merge] Merged {len(parts)} shards -> {out_csv} ({len(merged)} unique rows)", flush=True)
        evaluate_predictions(out_csv, args.partition, args.config)
        return

    if args.eval_only:
        evaluate_predictions(out_csv, args.partition, args.config)
        return

    df_all = load_partition_dataset(
        root,
        args.partition,
        allow_download=not args.dry_run,
        binary_only=True,
    )

    rag_audit: dict[str, Any] | None = None
    if args.config == "casetext_similar_cases":
        rag_audit = attach_similar_cases_rag(
            df_all,
            root,
            top_k=3,
            exclude_self=not args.allow_self_hit,
            retrieval_backend=args.retrieval_backend,
            rag_pool=args.rag_pool,
            allow_download=not args.dry_run,
        )

    subset = df_all.iloc[args.start : args.end].copy().reset_index(drop=True)
    print(
        f"[Full14 {args.partition}/{args.config}] Total={len(df_all)}, "
        f"slice=[{args.start}:{args.end}] -> {len(subset)} cases | "
        f"precision={args.precision}, do_sample={args.do_sample} (T={args.temperature}, p={args.top_p}), "
        f"max_new_tokens={args.max_new_tokens}, rag_pool={args.rag_pool}",
        flush=True,
    )

    if args.dry_run:
        p0 = build_prompt(args.config, subset.iloc[0])
        p_last = build_prompt(args.config, subset.iloc[-1])
        print(f"Sample prompt[0] chars={len(p0)} | last chars={len(p_last)}", flush=True)
        print("Prompt[0] preview:\n", p0[:450], flush=True)
        print("Dry-run OK.", flush=True)
        return

    done_ids: set[str] = set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
        done_ids = set(prev["document_id"])
        print(f"[Resume] Found {len(done_ids)} completed rows in {out_csv}", flush=True)

    todo = subset[~subset["document_id"].isin(done_ids)].copy().reset_index(drop=True)
    if len(todo) == 0:
        print("All cases in slice already completed.", flush=True)
        evaluate_predictions(out_csv, args.partition, args.config, rag_audit=rag_audit)
        return

    todo["_prompt"] = [build_prompt(args.config, row) for _, row in todo.iterrows()]
    todo["_plen"] = todo["_prompt"].str.len()
    todo = todo.sort_values("_plen").reset_index(drop=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    compute_dtype = torch.bfloat16 if major >= 8 else torch.float16
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    # In FP16 across dual-T4 (2 x 16 GB = 32 GB), use device_map="auto" (exact Appendix A.2);
    # in 4-bit single-worker sharding, pin to GPU 0 of CUDA_VISIBLE_DEVICES.
    if args.precision == "fp16" and n_gpus >= 2:
        dev_map: Any = "auto"
    else:
        dev_map = {"": 0} if torch.cuda.is_available() else "auto"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if args.precision == "4bit":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            device_map=dev_map,
            quantization_config=qcfg,
            low_cpu_mem_usage=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            device_map=dev_map,
            torch_dtype=compute_dtype,
            low_cpu_mem_usage=True,
        )
    model.eval()
    print(f"[Model] Loaded {args.model} ({args.precision}, device_map={dev_map}, n_gpus={n_gpus})", flush=True)

    eos_ids = [tokenizer.eos_token_id]
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot_id, int) and eot_id > 0 and eot_id not in eos_ids:
        eos_ids.append(eot_id)

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": eos_ids,
        "use_cache": True,
    }
    if args.do_sample:
        gen_kwargs.update({"do_sample": True, "temperature": args.temperature, "top_p": args.top_p})
    else:
        gen_kwargs["do_sample"] = False

    def generate_oom_safe(prompts_list: list[str]) -> list[str]:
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
                out_ids = model.generate(**enc, **gen_kwargs)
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
    t_start = time.time()
    processed = 0
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["document_id", "y_true", "partition", "config", "llama31_pred"])

        for i in range(0, len(todo), args.batch_size):
            batch = todo.iloc[i : i + args.batch_size]
            decoded = generate_oom_safe(batch["_prompt"].tolist())
            for (_, row), pred_txt in zip(batch.iterrows(), decoded):
                writer.writerow([row["document_id"], row["y_raw"], args.partition, args.config, pred_txt])
            f.flush()
            processed += len(batch)
            if processed % 50 < args.batch_size or processed == len(todo):
                elapsed = time.time() - t_start
                rate = processed / max(0.1, elapsed)
                eta_min = (len(todo) - processed) / max(1e-4, rate) / 60.0
                print(
                    f"[{args.partition}/{args.config}] {processed}/{len(todo)} "
                    f"({processed / len(todo) * 100:.1f}%) | {rate:.2f} cases/s | ETA {eta_min:.1f} min",
                    flush=True,
                )
            if (i // max(1, args.batch_size)) % 25 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

    evaluate_predictions(out_csv, args.partition, args.config, rag_audit=rag_audit)


if __name__ == "__main__":
    main()
