# LawLens Web Application (`lawlens_app/`)

Source-grounded legal PDF Question-Answering system with split-screen PDF viewing, clickable `[Page X, ¶Y]` citations, and Indian statute & post-ruling decision-cue auditing.

## Features
- **Page & Paragraph Indexing (`pdf_processor.py`):** Uses PyMuPDF (`fitz`) to extract every paragraph with exact page number, paragraph index, and PDF bounding-box coordinates.
- **Hybrid Legal Retrieval (`retriever.py`):** Combines sublinear TF-IDF cosine similarity, BM25, and statutory section number boosting.
- **Strictly Source-Grounded Q&A (`llm_engine.py`):**
  - Supports **Google Gemini API** (`gemini-2.0-flash`), **Groq API** (`llama-3.3-70b-versatile`), and a zero-API **Local Extractive Grounded** fallback mode.
  - Enforces a similarity refusal guard (*"Not found in the uploaded document."*) to prevent hallucinations on unsupported queries.
- **Split-Screen Interactive UI (`static/`):**
  - Left pane renders the actual PDF via PDF.js and draws a highlight box around the exact cited paragraph when any `[Page X, ¶Y]` badge is clicked.
  - Right pane provides Q&A chat + a **Legal & Leakage Audit** tab showing detected Indian statutes and post-ruling verdict cues (directly implementing the M3 leakage audit from our paper).
  - Includes a **1-click Sample Supreme Court Judgment** generator for live demos.

## Quick Start

From the repository root (`LawLens/`):

```powershell
pip install -r requirements.txt
uvicorn lawlens_app.main:app --reload
```

Then open **http://127.0.0.1:8000** in your browser.

### Optional API Keys
You can either paste a free **Gemini** or **Groq** API key inside the UI **Settings** modal (stored only in your browser) or set environment variables before launching:

```powershell
$env:GEMINI_API_KEY="your-key-here"
# or
$env:GROQ_API_KEY="your-key-here"
uvicorn lawlens_app.main:app --reload
```
