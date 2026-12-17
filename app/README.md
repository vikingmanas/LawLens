# LawLens Web Application (`app/`)

Source-grounded legal PDF Question-Answering system with split-screen PDF viewing, clickable `[Page X, ¶Y]` citations, and Indian statute & post-ruling decision-cue auditing.

## Features
- **Page & Paragraph Indexing (`pdf_processor.py`):** Uses PyMuPDF (`fitz`) to extract every paragraph with exact page number, paragraph index, and PDF bounding-box coordinates.
- **Hybrid Legal Retrieval (`retriever.py`):** Combines sublinear TF-IDF cosine similarity, saturating BM25, Indian legal synonym expansion (paraphrased query support), and statutory section number boosting.
- **Strictly Source-Grounded Q&A (`llm_engine.py`):**
  - Supports **Google Gemini API** (`gemini-2.0-flash`), **Groq API** (`openai/gpt-oss-120b`), and a zero-API **Local Extractive Grounded** fallback mode.
  - Enforces a domain-agnostic similarity + content-term refusal guard (*"Not found in the uploaded document."*) to prevent hallucinations on unsupported queries.
- **Split-Screen Interactive UI (`static/`):**
  - Left pane renders the actual PDF via PDF.js and draws a highlight box around the exact cited paragraph when any `[Page X, ¶Y]` badge is clicked.
  - Right pane provides Q&A chat + a **Legal & Leakage Audit** tab showing detected Indian statutes and post-ruling verdict cues (directly implementing the M3 leakage audit from our paper).
  - Includes a **1-click Sample Supreme Court Judgment** generator for live demos.

## Quick Start

From the repository root (`LawLens/`):

```powershell
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Evaluation (`Objective 5`)

Run the formal 12-question evaluation suite (4 direct answerable, 4 paraphrased answerable, 4 unanswerable hallucination traps) from the repository root:

```powershell
python -m app.evaluate_lawlens
```

Latest verified results saved in [evaluation_results.json](evaluation_results.json):
- **Retrieval (`n = 8` answerable):** `Hit@1 = 87.5%`, `Hit@3 = 100.0%`, `MRR = 0.9375`
- **Generation (`local_extractive`):** `100.0%` Grounded Answer Rate (`8/8`), `100.0%` Citation Presence, `100.0%` Citation Validity, `100.0%` Expected-Paragraph Cited, `100.0%` Unanswerable Refusal (`4/4`), `0` warnings
- **Generation (`groq / openai/gpt-oss-120b`):** `100.0%` Grounded Answer Rate (`8/8`), `100.0%` Citation Presence, `100.0%` Citation Validity, `100.0%` Expected-Paragraph Cited, `100.0%` Unanswerable Refusal (`4/4`), `0` fallback warnings

Then open **http://127.0.0.1:8000** in your browser.

### Optional API Keys
You can either paste a free **Gemini** or **Groq** API key inside the UI **Settings** modal (stored only in your browser) or set environment variables before launching:

```powershell
$env:GEMINI_API_KEY="your-key-here"
# or
$env:GROQ_API_KEY="your-key-here"
uvicorn app.main:app --reload
```

## Evaluation (`Objective 5`)

Run the formal 12-question evaluation suite (4 direct answerable, 4 paraphrased answerable, 4 unanswerable hallucination traps) from the repository root:

```powershell
python -m app.evaluate_lawlens
```

Latest verified results saved in [evaluation_results.json](evaluation_results.json):
- **Retrieval (`n = 8` answerable):** `Hit@1 = 87.5%`, `Hit@3 = 100.0%`, `MRR = 0.9375`
- **Generation (`local_extractive`):** `100.0%` Grounded Answer Rate (`8/8`), `100.0%` Citation Presence, `100.0%` Citation Validity, `100.0%` Expected-Paragraph Cited, `100.0%` Unanswerable Refusal (`4/4`), `0` warnings
- **Generation (`groq / openai/gpt-oss-120b`):** `100.0%` Grounded Answer Rate (`8/8`), `100.0%` Citation Presence, `100.0%` Citation Validity, `100.0%` Expected-Paragraph Cited, `100.0%` Unanswerable Refusal (`4/4`), `0` fallback warnings
