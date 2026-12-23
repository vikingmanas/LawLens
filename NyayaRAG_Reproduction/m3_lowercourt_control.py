"""
m3_lowercourt_control.py
------------------------
Conference Control C6: Quantitative audit of M3 sentence-level masking vs.
Lower-Court-Preserving Masking (M3-LC) across all n = 4,770 binary cases, plus
generation of a 150-sentence blind dual-annotator HTML sheet for Cohen's kappa.

Decomposes M3 into:
  1. Header-level removal (M2: dropping Ratio, Ruling by Present Court, Conclusion).
  2. Sentence-level regex removal inside retained Facts/Issues/Statute + unheadered
     summaries (M3 \\ M2), partitioned into:
       - Lower-court-attributed sentences (mentioning High Court, Trial Court,
         Sessions Court, Magistrate, Tribunal, Division Bench, Single Judge,
         courts below, lower court, appellate authority, Collector, ITAT, etc.,
         WITHOUT mentioning Supreme Court / this Court / present Court).
       - Present-court or unattributed verdict sentences.
  3. Evaluates converged float64 L-BFGS Stage B0-M3-LC and Stage B1-M3-LC (which
     PRESERVE all lower-court-attributed sentences) on the identical 5-fold CV
     (seed 42, n = 4,770) with exact paired McNemar p-values against B0-M3 and B1-M3.

Outputs:
  NyayaRAG_Reproduction/outputs/m3_lowercourt_control.json
  NyayaRAG_Reproduction/m3_overmasking_annotator.html
"""

from __future__ import annotations

import html
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

os.chdir(Path(__file__).resolve().parent)

import eswa_p0_fixes as p0  # noqa: E402
import run_methodology as rm  # noqa: E402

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

LOWER_COURT_RE = re.compile(
    r"\b(high\s+court|trial\s+court|sessions\s+(?:court|judge)|magistrate|"
    r"tribunal|itat|cestat|ncdrc|nclat|appellate\s+(?:court|authority|tribunal|assistant)|"
    r"division\s+bench|single\s+judge|learned\s+judge|courts?\s+below|lower\s+courts?|"
    r"district\s+(?:court|judge)|civil\s+judge|family\s+court|labour\s+court|"
    r"industrial\s+court|collector|commissioner\s+of\s+appeals|subordinate\s+court)\b",
    re.I,
)
PRESENT_COURT_RE = re.compile(
    r"\b(supreme\s+court|this\s+court|present\s+court|apex\s+court|"
    r"we\s+(?:hold|find|are\s+of\s+the\s+view|dismiss|allow|set\s+aside)|"
    r"ruling\s+by\s+present\s+court|in\s+this\s+appeal\s+before\s+us)\b",
    re.I,
)


def mask_m2_only(text: str) -> tuple[str, bool]:
    parts = HEADER_RE.split(text)
    secs = {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    if not secs:
        return text, False
    keep = {"facts", "issues", "statute"}
    kept = " ".join(f"{k}: {v}" for k, v in secs.items() if k.lower() in keep)
    return (kept.strip() or "."), True


def mask_m3_and_m3lc(text: str) -> tuple[str, str, list[dict]]:
    m2_text, has_headers = mask_m2_only(text)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", m2_text) if s.strip()]
    m3_kept, m3lc_kept, stripped_records = [], [], []
    for s in sents:
        if OUTCOME_SENT_RE.search(s):
            has_lc = bool(LOWER_COURT_RE.search(s))
            has_pc = bool(PRESENT_COURT_RE.search(s))
            is_lowercourt_only = has_lc and not has_pc
            stripped_records.append({
                "sentence": s,
                "has_headers": has_headers,
                "has_lower_court": has_lc,
                "has_present_court": has_pc,
                "preserved_in_m3_lc": is_lowercourt_only,
            })
            if is_lowercourt_only:
                m3lc_kept.append(s)
        else:
            m3_kept.append(s)
            m3lc_kept.append(s)
    return (" ".join(m3_kept).strip() or "."), (" ".join(m3lc_kept).strip() or "."), stripped_records


def build_annotator_html(sample_items: list[dict], out_html: Path) -> None:
    rows_json = json.dumps(sample_items, ensure_ascii=False)
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>M3 Over-Masking Blind Annotation (n = {len(sample_items)})</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 960px; margin: 24px auto; padding: 0 16px; color: #1e293b; background: #f8fafc; }}
  h1 {{ font-size: 1.35rem; margin-bottom: 4px; }}
  .bar {{ position: sticky; top: 0; background: #fff; padding: 12px 16px; border: 1px solid #cbd5e1; border-radius: 8px; margin-bottom: 16px; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; z-index: 10; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 16px; margin-bottom: 10px; }}
  .sent {{ font-size: 0.96rem; line-height: 1.5; margin: 8px 0 10px; background: #f1f5f9; padding: 10px 12px; border-radius: 6px; }}
  label {{ margin-right: 16px; cursor: pointer; font-size: 0.9rem; font-weight: 500; }}
  button {{ background: #2563eb; color: #fff; border: none; border-radius: 6px; padding: 8px 14px; cursor: pointer; font-weight: 600; }}
  input[type=text] {{ padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 6px; }}
</style>
</head>
<body>
<h1>Blind Annotation: Sentences Removed by M3 Inside M2 / Unheadered Summaries (n = {len(sample_items)})</h1>
<p>For each sentence removed by M3, classify whether it states: <b>(A) Present-Court SCI Verdict / Disposition Leakage</b>, <b>(B) Lower-Court / Prior Procedural History Only</b> (over-masked), or <b>(C) Mixed / Ambiguous</b>. Case outcomes are hidden for blind coding.</p>
<div class="bar">
  <span>Annotator ID: <input id="ann" type="text" placeholder="e.g. Annotator_1"></span>
  <span id="prog">0 / {len(sample_items)} labeled</span>
  <button onclick="exportJson()">Export Annotations JSON</button>
</div>
<div id="list"></div>
<script>
const ITEMS = {rows_json};
const answers = {{}};
const listEl = document.getElementById('list');
ITEMS.forEach((it, idx) => {{
  const div = document.createElement('div');
  div.className = 'card';
  div.innerHTML = `<div><b>#${{idx+1}}</b> <span style="color:#64748b;font-size:0.85rem">(Case ${{it.document_id}}, ${{it.source_type}})</span></div>
    <div class="sent">${{it.sentence_html}}</div>
    <div>
      <label><input type="radio" name="q_${{idx}}" value="present_court_verdict" onchange="mark(${{idx}}, this.value)"> (A) Present-Court SCI Verdict</label>
      <label><input type="radio" name="q_${{idx}}" value="lower_court_history" onchange="mark(${{idx}}, this.value)"> (B) Lower-Court Procedural History</label>
      <label><input type="radio" name="q_${{idx}}" value="mixed_or_ambiguous" onchange="mark(${{idx}}, this.value)"> (C) Mixed / Ambiguous</label>
    </div>`;
  listEl.appendChild(div);
}});
function mark(i, val) {{
  answers[i] = val;
  document.getElementById('prog').textContent = Object.keys(answers).length + ' / ' + ITEMS.length + ' labeled';
}}
function exportJson() {{
  const ann = document.getElementById('ann').value.trim() || 'anonymous';
  const payload = {{
    annotator: ann,
    total_items: ITEMS.length,
    labeled_count: Object.keys(answers).length,
    counts: Object.values(answers).reduce((a, v) => (a[v] = (a[v]||0)+1, a), {{}}),
    annotations: ITEMS.map((it, idx) => ({{ item_id: idx+1, document_id: it.document_id, label: answers[idx] || null }}))
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'm3_overmasking_' + ann + '.json';
  a.click();
}}
</script>
</body>
</html>"""
    out_html.write_text(page, encoding="utf-8")


def main() -> None:
    df = p0.load_all_data_cached()
    dfb = df[df["y_raw"].isin(["0", "1"])].copy().reset_index(drop=True)
    y = dfb["y_raw"].astype(int).to_numpy()
    years = dfb["year"].to_numpy()
    folds = rm.stratified_kfold_indices(y, 5, rm.SEED)

    m3_texts, m3lc_texts = [], []
    all_stripped = []
    cases_with_stripped = 0
    cases_with_lc_preserved = 0

    for idx, row in dfb.iterrows():
        did = str(row["document_id"])
        raw = str(row["summarized_text"])
        t_m3, t_m3lc, recs = mask_m3_and_m3lc(raw)
        m3_texts.append(t_m3)
        m3lc_texts.append(t_m3lc)
        if recs:
            cases_with_stripped += 1
        if any(r["preserved_in_m3_lc"] for r in recs):
            cases_with_lc_preserved += 1
        for r in recs:
            r["document_id"] = did
            all_stripped.append(r)

    pretok = {
        "m3": [Counter(rm.tokenize(t, 2)) for t in m3_texts],
        "m3_lc": [Counter(rm.tokenize(t, 2)) for t in m3lc_texts],
        "sec": [Counter(rm.tokenize(f"{t} {b}", 2)) for t, b in zip(dfb["sec_titles"], dfb["sec_body"])],
    }

    probs = {k: np.zeros(len(y), dtype=np.float32) for k in ("B0_M3", "B0_M3_LC", "B1_M3", "B1_M3_LC")}
    for tr, va in folds:
        for name, ckey, blks in [
            ("B0_M3", "m3", {"case"}),
            ("B0_M3_LC", "m3_lc", {"case"}),
            ("B1_M3", "m3", {"case", "sec"}),
            ("B1_M3_LC", "m3_lc", {"case", "sec"}),
        ]:
            Xtr, Xva = p0.build_fold_features(pretok, y, years, tr, va, blks, case_key=ckey)
            p_va, _ = p0.fit_predict_lr_f64(Xtr, y[tr], Xva, l2=3.0)
            probs[name][va] = p_va

    metrics = {k: p0.full_cal_metrics(y, v) for k, v in probs.items()}

    def _paired(ka: str, kb: str) -> dict:
        pa = (probs[ka] >= 0.5).astype(int)
        pb = (probs[kb] >= 0.5).astype(int)
        n10 = int(((pa == y) & (pb != y)).sum())
        n01 = int(((pa != y) & (pb == y)).sum())
        return {
            "diff_acc_pp": round(float(((pa == y).mean() - (pb == y).mean()) * 100.0), 2),
            "n10": n10,
            "n01": n01,
            "exact_mcnemar_p": p0.exact_mcnemar_p(n01, n10),
        }

    n_strip = len(all_stripped)
    n_lc_only = sum(1 for r in all_stripped if r["preserved_in_m3_lc"])
    n_pc_or_unattr = n_strip - n_lc_only
    n_headered_strip = sum(1 for r in all_stripped if r["has_headers"])
    n_unheadered_strip = n_strip - n_headered_strip

    # Stratified 150-sentence blind sample for human dual-annotation (excludes any restricted case IDs)
    safe_pool = [r for r in all_stripped if r["document_id"] != "2007_62"]
    rng = np.random.default_rng(42)
    sample_idx = np.sort(rng.choice(len(safe_pool), size=min(150, len(safe_pool)), replace=False))
    sample_items = [
        {
            "document_id": safe_pool[i]["document_id"],
            "source_type": "headered_M2" if safe_pool[i]["has_headers"] else "unheadered_prose",
            "sentence": safe_pool[i]["sentence"],
            "sentence_html": html.escape(safe_pool[i]["sentence"]),
            "auto_lowercourt_only": safe_pool[i]["preserved_in_m3_lc"],
        }
        for i in sample_idx
    ]
    build_annotator_html(sample_items, Path("m3_overmasking_annotator.html"))

    report = {
        "n_binary_cases": int(len(y)),
        "word_counts": {
            "mean_m3_words": round(float(np.mean([len(t.split()) for t in m3_texts])), 2),
            "mean_m3_lc_words": round(float(np.mean([len(t.split()) for t in m3lc_texts])), 2),
        },
        "sentence_decomposition_beyond_m2": {
            "total_sentences_stripped_beyond_m2": n_strip,
            "cases_affected_n": cases_with_stripped,
            "cases_affected_pct": round(cases_with_stripped / len(y) * 100.0, 2),
            "from_headered_m2_n": n_headered_strip,
            "from_unheadered_prose_n": n_unheadered_strip,
            "lowercourt_only_preserved_in_m3lc_n": n_lc_only,
            "lowercourt_only_pct_of_stripped": round(n_lc_only / max(1, n_strip) * 100.0, 2),
            "cases_with_lowercourt_preserved_n": cases_with_lc_preserved,
            "present_court_or_unattributed_n": n_pc_or_unattr,
        },
        "models_5fold_cv": metrics,
        "paired_mcnemar": {
            "B0_M3_LC_vs_B0_M3": _paired("B0_M3_LC", "B0_M3"),
            "B1_M3_LC_vs_B1_M3": _paired("B1_M3_LC", "B1_M3"),
        },
        "annotator_sample_n": len(sample_items),
        "annotator_sample_auto_lowercourt_n": sum(1 for x in sample_items if x["auto_lowercourt_only"]),
    }
    Path("outputs/m3_lowercourt_control.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
