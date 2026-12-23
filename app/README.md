# LawLens Web Application (`app/`)

Source-grounded legal PDF Question-Answering system with split-screen PDF viewing, clickable `[Page X, ¶Y]` citations, and Indian statute & post-ruling decision-cue auditing.

The app also includes a **NyayaRAG paper-style judgment prediction demo**. It uses the paper's few-shot Llama prompt with CaseText + Statutes and returns both a binary prediction and explanation. This is separate from document QA.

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
- **Generation (`groq / openai/gpt-oss-120b`):** The latest local run had `8` connection failures and fell back to Local Grounded Mode. Its returned answers still passed the groundedness, citation, and refusal checks, but this run does **not** verify live Groq behavior.

Then open **http://127.0.0.1:8000** in your browser.

## NyayaRAG Paper Prediction Demo

The prediction endpoint loads `meta-llama/Llama-3.1-8B-Instruct` through Transformers and uses the CaseText + Statutes prompt. It loads the model on first prediction, so suitable GPU memory and authorized Hugging Face access to the gated model are required.

```powershell
$env:HF_TOKEN="your-authorized-huggingface-token"
$env:NYAYARAG_MODEL_ID="meta-llama/Llama-3.1-8B-Instruct"
uvicorn app.main:app --reload
```

Open **NyayaRAG Prediction**, enter a case summary and the cited statutes, and run the paper prompt. The endpoint returns the model's generated prediction and explanation. It does not return a calibrated probability because the paper's LLM prompting pipeline does not define one.

The audit's Stage B1 TF-IDF/logistic variant is kept as a separate experiment and is not the app's prediction model. Its results must not be presented as the score of this Llama endpoint. The source paper's summary inputs can contain post-ruling cues, so the app is a research demonstration and not a leakage-free forecast or legal advice.

The paper reports full-case evaluation metrics across multiple input configurations and explanation-quality metrics. The app currently provides one interactive CaseText + Statutes inference path; it does not reproduce the paper's full G-Eval/expert evaluation interface.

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
- **Generation (`groq / openai/gpt-oss-120b`):** The latest local run had `8` connection failures and fell back to Local Grounded Mode. Its returned answers still passed the groundedness, citation, and refusal checks, but this run does **not** verify live Groq behavior.
