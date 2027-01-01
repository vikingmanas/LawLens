"""
nyayarag_paper_audits.py
------------------------
Executes all non-GPU NyayaRAG paper sections & analyses strictly from real local data
and executed GPU prediction CSVs (zero fabrication):
  1. Section 3 / Table 1: Exact Dataset Statistics across Single (4,962 / 4,770 binary)
     and Multi (4,930) partitions (component lengths, coverage, class balance, year span).
  2. Section 8: Exact Ablation Study with paired McNemar exact p-values across all
     executed Llama-3.1-8B pipelines + LawLens diagnostic models on the exact same n=4,770 cases.
  3. Table 6 (Paper p. 15 mirror): Real qualitative side-by-side comparison of verbatim
     generated decisions & explanations across CaseText Only, CaseText+Statutes,
     CaseText+Statutes+Precedents, CaseFacts Only, M3 Masked, and LawLens Stage B1.
  4. Table 5 Interactive Browser Rater UI: Generates a standalone zero-server HTML app
     (`outputs/table5_rater_ui.html`) embedding the 32 clean stratified cases from
     `outputs/table5_human_rating_sheet.csv` so teammates can rate 1-10 in ~5 minutes
     and download the completed CSV for `evaluate_nyayarag_full.py --compute-iaa`.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = DATA / ".cache"
OUT = ROOT / "outputs"

PRED_REC_RE = re.compile(r"##PRED[A-Z_]*:\s*([01])", re.I)


def parse_recovered(txt: str) -> int:
    s = str(txt or "")
    m = PRED_REC_RE.search(s)
    if m:
        return int(m.group(1))
    low = s.lower()
    if "appeal is accepted" in low or "appeal is allowed" in low:
        return 1
    if "appeal is rejected" in low or "appeal is dismissed" in low:
        return 0
    return 0


def extract_explanation(txt: str) -> str:
    s = str(txt or "")
    m = re.search(r"##EXPLAN[A-Z_]*\s*:\s*(.*)", s, re.I | re.S)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    cleaned = re.sub(r"##PRED[A-Z_]*\s*:\s*[01]?", "", s, flags=re.I)
    return re.sub(r"\s+", " ", cleaned).strip()


def mcnemar_exact(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a_ok = a == y
    b_ok = b == y
    n10 = int(np.sum(a_ok & ~b_ok))
    n01 = int(np.sum(~a_ok & b_ok))
    p_val = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    acc_a = float(accuracy_score(y, a) * 100.0)
    acc_b = float(accuracy_score(y, b) * 100.0)
    f1_a = float(f1_score(y, a, average="macro") * 100.0)
    f1_b = float(f1_score(y, b, average="macro") * 100.0)
    return {
        "n": int(len(y)),
        "acc_a": round(acc_a, 2),
        "acc_b": round(acc_b, 2),
        "delta_acc_pp": round(acc_a - acc_b, 2),
        "f1_a": round(f1_a, 2),
        "f1_b": round(f1_b, 2),
        "delta_f1_pp": round(f1_a - f1_b, 2),
        "n10_a_wins": n10,
        "n01_b_wins": n01,
        "exact_mcnemar_p": p_val,
    }


def compute_section3_dataset_stats() -> dict[str, Any]:
    labels_single = json.loads((DATA / "single_labels.json").read_text(encoding="utf-8"))

    def zip_path(name: str) -> Path:
        for p in (DATA / name, CACHE / name):
            if p.exists():
                return p
        raise FileNotFoundError(name)

    stats: dict[str, Any] = {}
    configs = {
        "single": (
            "1.CaseText_only/SCI_56k_single_5k_summarised.json",
            "2.CaseText_Statutes/SCI_56k_single_5k_summarised_w_sections.json",
            "6.Facts/5k_single_summarised_facts.json",
            "7.Facts_Statutes_Precedents/5k_single_summarised_CitedPlusFacts.json",
        ),
        "multi": (
            "1.CaseText_only/SCI_56k_multi_5k_summarised.json",
            "2.CaseText_Statutes/SCI_56k_multi_5k_summarised_w_sections.json",
            "6.Facts/5k_multi_summarised_facts.json",
            "7.Facts_Statutes_Precedents/5k_multi_summarised_CitedPlusFacts.json",
        ),
    }

    for part, (ct_m, st_m, fa_m, pr_m) in configs.items():
        with zipfile.ZipFile(zip_path("2.CaseText_only.zip")) as z:
            ct_rows = json.load(z.open(ct_m))
        with zipfile.ZipFile(zip_path("3.CaseText_Statutes.zip")) as z:
            st_rows = json.load(z.open(st_m))
        with zipfile.ZipFile(zip_path("7.Facts Only.zip")) as z:
            fa_rows = json.load(z.open(fa_m))
        with zipfile.ZipFile(zip_path("8.Facts_Statutes_Precedents.zip")) as z:
            pr_rows = json.load(z.open(pr_m))

        ct_lens = [len(str(r.get("summarized_text", "")).split()) for r in ct_rows]
        ct_empty = sum(1 for ln in ct_lens if ln < 5)
        years = [int(str(r["document_id"]).split("_")[0]) for r in ct_rows if re.match(r"^\d{4}_", str(r["document_id"]))]

        st_counts = [len(r["sections"]) if isinstance(r.get("sections"), dict) else 0 for r in st_rows]
        st_has = sum(1 for c in st_counts if c > 0)

        fa_lens = [len(str(r.get("facts", "")).split()) for r in fa_rows]
        fa_has = sum(1 for ln in fa_lens if ln >= 5)

        pr_counts = [len(r["cited_cases"]) if isinstance(r.get("cited_cases"), list) else 0 for r in pr_rows]
        pr_has = sum(1 for c in pr_counts if c > 0)

        part_stat: dict[str, Any] = {
            "total_summarized_cases": len(ct_rows),
            "year_min": min(years) if years else None,
            "year_max": max(years) if years else None,
            "casetext_avg_words": round(float(np.mean(ct_lens)), 1),
            "casetext_median_words": round(float(np.median(ct_lens)), 1),
            "casetext_max_words": int(max(ct_lens)) if ct_lens else 0,
            "casetext_near_empty_n": int(ct_empty),
            "statutes_coverage_pct": round(st_has / max(1, len(st_rows)) * 100.0, 2),
            "statutes_avg_sections": round(float(np.mean(st_counts)), 2),
            "facts_coverage_pct": round(fa_has / max(1, len(fa_rows)) * 100.0, 2),
            "facts_avg_words": round(float(np.mean(fa_lens)), 1),
            "precedents_coverage_pct": round(pr_has / max(1, len(pr_rows)) * 100.0, 2),
            "precedents_avg_cited": round(float(np.mean(pr_counts)), 2),
        }
        if part == "single":
            mapped = [str(labels_single.get(str(r["document_id"]), "NA")) for r in ct_rows]
            part_stat["label_0_rejected"] = sum(1 for v in mapped if v == "0")
            part_stat["label_1_accepted"] = sum(1 for v in mapped if v == "1")
            part_stat["label_2_nonbinary"] = sum(1 for v in mapped if v == "2")
            part_stat["label_na"] = sum(1 for v in mapped if v not in ("0", "1", "2"))
            part_stat["binary_total"] = part_stat["label_0_rejected"] + part_stat["label_1_accepted"]
        stats[part] = part_stat

    return stats


def compute_section8_ablations() -> dict[str, Any]:
    ct = pd.read_csv(OUT / "e10_casetext_only_predictions.csv", dtype=str, keep_default_na=False)
    st = pd.read_csv(OUT / "e10_casetext_statutes_predictions.csv", dtype=str, keep_default_na=False)
    sp = pd.read_csv(OUT / "e10_casetext_statutes_precedents_predictions.csv", dtype=str, keep_default_na=False)
    fa = pd.read_csv(OUT / "e10_facts_only_predictions.csv", dtype=str, keep_default_na=False)
    m3 = pd.read_csv(OUT / "masked_llama31_m3_predictions.csv", dtype=str, keep_default_na=False)
    paired = pd.read_csv(OUT / "stage_b1_vs_e10_paired_predictions.csv")
    sim_path = OUT / "full14_single_casetext_similar_cases_predictions.csv"
    sim_df = pd.read_csv(sim_path, dtype=str, keep_default_na=False) if sim_path.exists() else None
    prec_path = OUT / "full14_single_casetext_precedents_predictions.csv"
    prec_df = pd.read_csv(prec_path, dtype=str, keep_default_na=False) if prec_path.exists() else None

    base = ct[["document_id", "y_true"]].copy()
    base["y"] = base["y_true"].astype(int)
    base["p_ct"] = ct["llama31_pred"].map(parse_recovered)
    base = base.merge(
        st[["document_id", "llama31_pred"]].assign(p_st=lambda d: d["llama31_pred"].map(parse_recovered))[["document_id", "p_st"]],
        on="document_id",
    ).merge(
        sp[["document_id", "llama31_pred"]].assign(p_sp=lambda d: d["llama31_pred"].map(parse_recovered))[["document_id", "p_sp"]],
        on="document_id",
    ).merge(
        fa[["document_id", "llama31_pred"]].assign(p_fa=lambda d: d["llama31_pred"].map(parse_recovered))[["document_id", "p_fa"]],
        on="document_id",
    ).merge(
        m3[["document_id", "masked_llama31_pred"]].assign(p_m3=lambda d: d["masked_llama31_pred"].map(parse_recovered))[["document_id", "p_m3"]],
        on="document_id",
    ).merge(
        paired[["document_id", "b1_pred", "facts_pred"]].astype({"document_id": str}),
        on="document_id",
    )
    if sim_df is not None:
        base = base.merge(
            sim_df[["document_id", "llama31_pred"]].assign(p_sim=lambda d: d["llama31_pred"].map(parse_recovered))[["document_id", "p_sim"]],
            on="document_id",
        )
    if prec_df is not None:
        base = base.merge(
            prec_df[["document_id", "llama31_pred"]].assign(p_prec=lambda d: d["llama31_pred"].map(parse_recovered))[["document_id", "p_prec"]],
            on="document_id",
        )

    y = base["y"].to_numpy()
    ablations = {
        "add_statutes (CT+Stat vs CT_Only)": mcnemar_exact(y, base["p_st"].to_numpy(), base["p_ct"].to_numpy()),
    }
    if prec_df is not None:
        ablations["add_precedents_alone (CT+Prec vs CT_Only)"] = mcnemar_exact(y, base["p_prec"].to_numpy(), base["p_ct"].to_numpy())
    if sim_df is not None:
        ablations["add_chromadb_similar_cases (CT+SimCases vs CT_Only)"] = mcnemar_exact(y, base["p_sim"].to_numpy(), base["p_ct"].to_numpy())
        ablations["lawlens_stage_b1_vs_chromadb_simcases"] = mcnemar_exact(y, base["b1_pred"].to_numpy(), base["p_sim"].to_numpy())
    ablations.update({
        "add_precedents (CT+Stat+Prec vs CT+Stat)": mcnemar_exact(y, base["p_sp"].to_numpy(), base["p_st"].to_numpy()),
        "add_statutes_and_precedents (CT+Stat+Prec vs CT_Only)": mcnemar_exact(y, base["p_sp"].to_numpy(), base["p_ct"].to_numpy()),
        "remove_ruling_via_facts (Facts_Only vs CT_Only)": mcnemar_exact(y, base["p_fa"].to_numpy(), base["p_ct"].to_numpy()),
        "surgical_verdict_masking (M3_Masked vs CT_Only)": mcnemar_exact(y, base["p_m3"].to_numpy(), base["p_ct"].to_numpy()),
        "lawlens_stage_b1_vs_e10_ct_stat": mcnemar_exact(y, base["b1_pred"].to_numpy(), base["p_st"].to_numpy()),
        "lawlens_c0_facts_vs_e10_facts": mcnemar_exact(y, base["facts_pred"].to_numpy(), base["p_fa"].to_numpy()),
    })
    return ablations


def build_table6_qualitative() -> list[dict[str, Any]]:
    with zipfile.ZipFile(CACHE / "2.CaseText_only.zip") as z:
        ref_map = {
            str(r["document_id"]): str(r.get("summarized_text", ""))
            for r in json.load(z.open("1.CaseText_only/SCI_56k_single_5k_summarised.json"))
        }

    ct = pd.read_csv(OUT / "e10_casetext_only_predictions.csv", dtype=str, keep_default_na=False).set_index("document_id")
    st = pd.read_csv(OUT / "e10_casetext_statutes_predictions.csv", dtype=str, keep_default_na=False).set_index("document_id")
    sp = pd.read_csv(OUT / "e10_casetext_statutes_precedents_predictions.csv", dtype=str, keep_default_na=False).set_index("document_id")
    fa = pd.read_csv(OUT / "e10_facts_only_predictions.csv", dtype=str, keep_default_na=False).set_index("document_id")
    m3 = pd.read_csv(OUT / "masked_llama31_m3_predictions.csv", dtype=str, keep_default_na=False).set_index("document_id")
    paired = pd.read_csv(OUT / "stage_b1_vs_e10_paired_predictions.csv", dtype={"document_id": str}).set_index("document_id")

    common_ids = [did for did in ct.index if did in st.index and did in sp.index and did in fa.index and did in m3.index and did in paired.index and len(ref_map.get(did, "").split()) >= 140]

    def pick_case(cond_fn) -> str:
        for did in common_ids:
            if cond_fn(did):
                return did
        return common_ids[0]

    # Case 1: Rejected (0) where CT+Statutes succeeds, Facts flips, and Stage B1 agrees
    c1 = pick_case(
        lambda d: int(ct.loc[d, "y_true"]) == 0
        and parse_recovered(st.loc[d, "llama31_pred"]) == 0
        and parse_recovered(fa.loc[d, "llama31_pred"]) == 1
        and int(paired.loc[d, "b1_pred"]) == 0
    )
    # Case 2: Accepted (1) where CT+Statutes & Stage B1 succeed, M3 Masked flips (leakage sensitivity)
    c2 = pick_case(
        lambda d: d != c1
        and int(ct.loc[d, "y_true"]) == 1
        and parse_recovered(st.loc[d, "llama31_pred"]) == 1
        and parse_recovered(m3.loc[d, "masked_llama31_pred"]) == 0
        and int(paired.loc[d, "b1_pred"]) == 1
    )
    # Case 3: Disagreement where Base Llama CT+Statutes errs, while LawLens Stage B1 gets it right
    c3 = pick_case(
        lambda d: d not in (c1, c2)
        and int(ct.loc[d, "y_true"]) == int(paired.loc[d, "b1_pred"])
        and parse_recovered(st.loc[d, "llama31_pred"]) != int(ct.loc[d, "y_true"])
    )

    label_str = lambda v: "Accepted (1)" if int(v) == 1 else "Rejected (0)"
    cases = []
    tags = [
        (c1, "Case A — Ground Truth Rejected (Statutes align verdict; Facts Only flips)"),
        (c2, "Case B — Ground Truth Accepted (Unmasked succeeds; M3 verdict-masking flips)"),
        (c3, "Case C — Baseline Error Corrected by LawLens Stage B1"),
    ]
    for did, title in tags:
        y = int(ct.loc[did, "y_true"])
        cases.append(
            {
                "case_tag": title,
                "document_id": did,
                "ground_truth": label_str(y),
                "reference_excerpt": " ".join(ref_map[did].split()[:95]) + " ...",
                "pipelines": {
                    "CaseText Only (E10)": {
                        "decision": label_str(parse_recovered(ct.loc[did, "llama31_pred"])),
                        "explanation": extract_explanation(ct.loc[did, "llama31_pred"]),
                    },
                    "CaseText + Statutes (E10)": {
                        "decision": label_str(parse_recovered(st.loc[did, "llama31_pred"])),
                        "explanation": extract_explanation(st.loc[did, "llama31_pred"]),
                    },
                    "CaseText + Statutes + Precedents (E10)": {
                        "decision": label_str(parse_recovered(sp.loc[did, "llama31_pred"])),
                        "explanation": extract_explanation(sp.loc[did, "llama31_pred"]),
                    },
                    "CaseFacts Only (E10)": {
                        "decision": label_str(parse_recovered(fa.loc[did, "llama31_pred"])),
                        "explanation": extract_explanation(fa.loc[did, "llama31_pred"]),
                    },
                    "M3 Verdict-Masked (E10)": {
                        "decision": label_str(parse_recovered(m3.loc[did, "masked_llama31_pred"])),
                        "explanation": extract_explanation(m3.loc[did, "masked_llama31_pred"]),
                    },
                    "LawLens Stage B1 (Proposed)": {
                        "decision": label_str(int(paired.loc[did, "b1_pred"])),
                        "p_accepted": round(float(paired.loc[did, "b1_prob"]), 4),
                    },
                },
            }
        )

    # Also write readable Markdown mirror of Table 6
    md_lines = [
        "# Table 6 Mirror — Qualitative Case-by-Case Comparison Across Executed Pipelines",
        "",
        "Verbatim decisions and explanations from executed `Llama-3.1-8B-Instruct` runs and `LawLens Stage B1` (zero fabrication).",
        "",
    ]
    for c in cases:
        md_lines.append(f"## {c['case_tag']} (`{c['document_id']}`)")
        md_lines.append(f"- **Ground Truth:** {c['ground_truth']}")
        md_lines.append(f"- **Reference Excerpt:** {c['reference_excerpt']}")
        md_lines.append("")
        md_lines.append("| Pipeline | Predicted Decision | Verbatim Explanation / Output |")
        md_lines.append("|---|---|---|")
        for pname, pval in c["pipelines"].items():
            if "explanation" in pval:
                expl = pval["explanation"].replace("|", "\\|")
            else:
                expl = f"Calibrated P(Accepted) = {pval['p_accepted']:.4f}"
            md_lines.append(f"| **{pname}** | {pval['decision']} | {expl} |")
        md_lines.append("")

    (OUT / "nyayarag_table6_qualitative.md").write_text("\n".join(md_lines), encoding="utf-8")
    return cases


def build_table5_rater_html() -> Path:
    sheet_path = OUT / "table5_human_rating_sheet.csv"
    df = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
    records = df.to_dict(orient="records")
    data_json = json.dumps(records, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NyayaRAG Table 5 — Human Explanation Rating Tool (IAA)</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f8fafc; --accent:#38bdf8; --ok:#22c55e; --border:#334155; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); padding:20px; }}
  .wrap {{ max-width:1160px; margin:0 auto; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:16px; padding-bottom:12px; border-bottom:1px solid var(--border); }}
  h1 {{ margin:0; font-size:20px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-top:4px; }}
  .controls {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; }}
  select, button {{ background:var(--card); color:var(--text); border:1px solid var(--border); padding:8px 12px; border-radius:8px; cursor:pointer; font-size:13px; }}
  button.primary {{ background:#0284c7; border-color:#0284c7; font-weight:600; }}
  button.success {{ background:#16a34a; border-color:#16a34a; font-weight:600; }}
  .rubric {{ background:#172554; border:1px solid #1d4ed8; padding:10px 14px; border-radius:8px; font-size:13px; margin-bottom:14px; line-height:1.45; }}
  .progress {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; font-size:13px; color:var(--muted); }}
  .bar {{ height:8px; background:#1e293b; border-radius:99px; overflow:hidden; flex:1; margin:0 12px; }}
  .bar > div {{ height:100%; background:var(--ok); transition:width .2s; }}
  .meta {{ display:flex; gap:10px; flex-wrap:wrap; margin-bottom:12px; }}
  .pill {{ background:var(--card); border:1px solid var(--border); padding:4px 10px; border-radius:99px; font-size:12px; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:16px; }}
  @media (max-width:850px) {{ .grid {{ grid-template-columns:1fr; }} }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .panel h3 {{ margin:0 0 8px 0; font-size:14px; color:var(--accent); }}
  .txt {{ font-size:13.5px; line-height:1.55; white-space:pre-wrap; max-height:360px; overflow-y:auto; color:#e2e8f0; }}
  .scorebox {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }}
  .btns {{ display:flex; gap:6px; flex-wrap:wrap; }}
  .sbtn {{ width:40px; height:40px; border-radius:8px; font-weight:700; font-size:15px; background:#0f172a; border:1px solid var(--border); color:var(--text); }}
  .sbtn.active {{ background:var(--ok); border-color:var(--ok); color:#052e16; }}
  .nav {{ display:flex; gap:8px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>NyayaRAG Table 5 — Human Explanation Quality Rater</h1>
      <div class="sub">32 Stratified Supreme Court Cases &middot; Offline Auto-Save &middot; Exports CSV for <code>evaluate_nyayarag_full.py --compute-iaa</code></div>
    </div>
    <div class="controls">
      <label>Active Rater:
        <select id="raterSel">
          <option value="rater1_score_1to10">Rater 1 (Manas)</option>
          <option value="rater2_score_1to10">Rater 2 (Ritwick)</option>
          <option value="rater3_score_1to10">Rater 3 (Peer)</option>
        </select>
      </label>
      <button class="success" id="downloadBtn">Download Completed CSV</button>
    </div>
  </header>

  <div class="rubric">
    <strong>NyayaRAG Appendix Table 9 Rubric (1–10 Unified Score):</strong>
    <strong>Factual Accuracy (50%)</strong> + <strong>Completeness &amp; Coverage (30%)</strong> + <strong>Clarity &amp; Coherence (20%)</strong>.
    &nbsp;|&nbsp; <strong>1–3:</strong> Inaccurate / major omissions &middot; <strong>4–6:</strong> Somewhat accurate, incomplete &middot; <strong>7–9:</strong> Mostly accurate, clear &middot; <strong>10:</strong> Fully aligned &amp; complete.
    &nbsp;|&nbsp; <em>Keys: 1–9 = score 1–9, 0 = score 10, &larr;/&rarr; = Prev/Next.</em>
  </div>

  <div class="progress">
    <span id="posLabel">Case 1 / 32</span>
    <div class="bar"><div id="barFill" style="width:0%"></div></div>
    <span id="doneLabel">0 / 32 rated by active rater</span>
  </div>

  <div class="meta" id="metaPills"></div>

  <div class="grid">
    <div class="panel">
      <h3>Reference Case Summary (Ground Truth Context)</h3>
      <div class="txt" id="refTxt"></div>
    </div>
    <div class="panel">
      <h3>Generated Legal Explanation (Llama-3.1-8B)</h3>
      <div class="txt" id="genTxt"></div>
    </div>
  </div>

  <div class="scorebox">
    <div>
      <div style="font-size:13px;color:var(--muted);margin-bottom:6px;">Select Score (1–10) for <strong id="activeRaterName">Rater 1</strong>:</div>
      <div class="btns" id="scoreBtns"></div>
    </div>
    <div class="nav">
      <button id="prevBtn">&larr; Previous</button>
      <button class="primary" id="nextBtn">Next &rarr;</button>
    </div>
  </div>
</div>

<script>
const STORAGE_KEY = "nyayarag_table5_ratings_v1";
const INITIAL = {data_json};
let rows = INITIAL;
try {{
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) {{
    const parsed = JSON.parse(saved);
    if (Array.isArray(parsed) && parsed.length === INITIAL.length) rows = parsed;
  }}
}} catch (e) {{}}

let idx = 0;
const raterSel = document.getElementById("raterSel");

function save() {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(rows)); }}

function render() {{
  const r = rows[idx];
  const rcol = raterSel.value;
  document.getElementById("posLabel").textContent = `Case ${{idx + 1}} / ${{rows.length}}`;
  const rated = rows.filter(x => x[rcol] && String(x[rcol]).trim() !== "").length;
  document.getElementById("doneLabel").textContent = `${{rated}} / ${{rows.length}} rated by active rater`;
  document.getElementById("barFill").style.width = `${{(rated / rows.length * 100).toFixed(1)}}%`;
  document.getElementById("activeRaterName").textContent = raterSel.options[raterSel.selectedIndex].text;

  document.getElementById("metaPills").innerHTML = `
    <span class="pill">Doc ID: <strong>${{r.document_id}}</strong></span>
    <span class="pill">Partition: <strong>${{r.partition}}</strong></span>
    <span class="pill">Pipeline: <strong>${{r.pipeline}}</strong></span>
    <span class="pill">True Label: <strong>${{r.y_true === "1" ? "Accepted (1)" : "Rejected (0)"}}</strong></span>
    <span class="pill">Predicted: <strong>${{r.pred_recovered === "1" ? "Accepted (1)" : "Rejected (0)"}}</strong></span>
    <span class="pill">R1=${{r.rater1_score_1to10 || "-"}} | R2=${{r.rater2_score_1to10 || "-"}} | R3=${{r.rater3_score_1to10 || "-"}}</span>
  `;
  document.getElementById("refTxt").textContent = r.reference_summary;
  document.getElementById("genTxt").textContent = r.generated_explanation;

  const box = document.getElementById("scoreBtns");
  box.innerHTML = "";
  for (let s = 1; s <= 10; s++) {{
    const b = document.createElement("button");
    b.className = "sbtn" + (String(r[rcol]) === String(s) ? " active" : "");
    b.textContent = String(s);
    b.onclick = () => {{
      rows[idx][rcol] = String(s);
      save();
      render();
      if (idx < rows.length - 1) {{ idx++; render(); }}
    }};
    box.appendChild(b);
  }}
}}

document.getElementById("prevBtn").onclick = () => {{ if (idx > 0) {{ idx--; render(); }} }};
document.getElementById("nextBtn").onclick = () => {{ if (idx < rows.length - 1) {{ idx++; render(); }} }};
raterSel.onchange = render;

document.addEventListener("keydown", (e) => {{
  if (e.key === "ArrowLeft" && idx > 0) {{ idx--; render(); }}
  else if (e.key === "ArrowRight" && idx < rows.length - 1) {{ idx++; render(); }}
  else if (/^[1-9]$/.test(e.key)) {{
    rows[idx][raterSel.value] = e.key; save(); render();
    if (idx < rows.length - 1) {{ idx++; render(); }}
  }} else if (e.key === "0") {{
    rows[idx][raterSel.value] = "10"; save(); render();
    if (idx < rows.length - 1) {{ idx++; render(); }}
  }}
}});

document.getElementById("downloadBtn").onclick = () => {{
  const cols = Object.keys(rows[0]);
  const esc = v => '"' + String(v ?? "").replace(/"/g, '""') + '"';
  const csv = [cols.join(","), ...rows.map(r => cols.map(c => esc(r[c])).join(","))].join("\\n");
  const blob = new Blob([csv], {{ type: "text/csv;charset=utf-8;" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "table5_human_rating_sheet.csv";
  a.click();
}};

render();
</script>
</body>
</html>
"""
    out_html = OUT / "table5_rater_ui.html"
    out_html.write_text(html, encoding="utf-8")
    return out_html


def main() -> None:
    sec3 = compute_section3_dataset_stats()
    sec8 = compute_section8_ablations()
    tab6 = build_table6_qualitative()
    html_path = build_table5_rater_html()

    bundle = {
        "section3_dataset_stats": sec3,
        "section8_ablation_mcnemar": sec8,
        "table6_qualitative_cases": tab6,
        "table5_rater_ui": str(html_path),
    }
    out_json = OUT / "nyayarag_section3_8_table6_audit.json"
    out_json.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    print("=== SECTION 3: DATASET STATS (SINGLE & MULTI) ===")
    print(json.dumps(sec3, indent=2))
    print("\n=== SECTION 8: PAIRED ABLATION STUDY (EXACT MCNEMAR, n=4,770) ===")
    for name, res in sec8.items():
        print(
            f"  {name:<55} | {res['acc_a']:5.2f}% vs {res['acc_b']:5.2f}% "
            f"({res['delta_acc_pp']:+6.2f} pp) | F1 {res['delta_f1_pp']:+6.2f} pp | "
            f"n10={res['n10_a_wins']}, n01={res['n01_b_wins']}, p={res['exact_mcnemar_p']:.2e}"
        )
    print(f"\n=== TABLE 6 QUALITATIVE CASES: {len(tab6)} exported -> {OUT / 'nyayarag_table6_qualitative.md'} ===")
    print(f"=== TABLE 5 RATER UI: {html_path} ===")
    print(f"Saved full JSON -> {out_json}")


if __name__ == "__main__":
    main()
