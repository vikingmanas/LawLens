"""FastAPI server for LawLens: Source-grounded legal PDF Q&A with clickable citations."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .llm_engine import generate_grounded_answer
from .nyayarag_llm import NyayaRAGPaperModel
from .nyayarag_prediction import NyayaRAGStageB1
from .pdf_processor import ParagraphChunk, has_m3_outcome_cue, parse_pdf_bytes
from .retriever import HybridLegalIndex
from .sample_pdf import build_sample_judgment_pdf

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def _load_dotenv() -> None:
    """Load key=value pairs from repo-root .env if present (gitignored)."""
    env_path = BASE_DIR.parent / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv()


@dataclass
class DocumentSession:
    doc_id: str
    filename: str
    pdf_bytes: bytes
    chunks: List[ParagraphChunk]
    metadata: Dict
    index: HybridLegalIndex


DOCUMENTS: Dict[str, DocumentSession] = {}
PREDICTOR_LLAMA: Optional[NyayaRAGPaperModel] = None
PREDICTOR_B1: Optional[NyayaRAGStageB1] = None


class AskRequest(BaseModel):
    doc_id: str
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    provider: str = Field(default="auto")
    api_key: Optional[str] = None
    model: Optional[str] = None


class PredictRequest(BaseModel):
    case_text: str = Field(..., min_length=20, max_length=200000)
    statutes_text: str = Field(default="", max_length=100000)
    engine: str = Field(default="proposed_stage_b1")


app = FastAPI(
    title="LawLens — NyayaRAG Prediction, Leakage Audit & Grounded PDF Review",
    version="1.1.0",
    description="Dual-mode judgment outcome prediction (Proposed Stage B1 live local + Base Paper Llama-3.1-8B GPU) with Source-Grounded Legal PDF Review & Q&A.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _register_pdf(filename: str, pdf_bytes: bytes) -> Dict:
    chunks, metadata = parse_pdf_bytes(pdf_bytes)
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No selectable text found in this PDF. Scanned image-only PDFs require OCR first.",
        )
    doc_id = uuid.uuid4().hex[:12]
    index = HybridLegalIndex(chunks)
    DOCUMENTS[doc_id] = DocumentSession(
        doc_id=doc_id,
        filename=filename,
        pdf_bytes=pdf_bytes,
        chunks=chunks,
        metadata=metadata,
        index=index,
    )
    return {
        "doc_id": doc_id,
        "filename": filename,
        "metadata": metadata,
        "chunks": [c.to_dict() for c in chunks],
    }


@app.get("/")
async def serve_home() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health() -> Dict:
    configured = "local"
    if os.getenv("GROQ_API_KEY", "").strip():
        configured = "groq"
    elif os.getenv("GEMINI_API_KEY", "").strip():
        configured = "gemini"
    return {
        "status": "ok",
        "documents_loaded": len(DOCUMENTS),
        "configured_provider": configured,
    }


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)) -> Dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")
    pdf_bytes = await file.read()
    if len(pdf_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF exceeds 25 MB size limit.")
    return _register_pdf(file.filename, pdf_bytes)


@app.post("/api/load-sample")
async def load_sample_pdf() -> Dict:
    pdf_bytes = build_sample_judgment_pdf()
    return _register_pdf("State_of_Maharashtra_v_Arjun_Deshmukh_2023_SCI.pdf", pdf_bytes)


@app.get("/api/documents/{doc_id}/pdf")
async def get_pdf_file(doc_id: str) -> Response:
    session = DOCUMENTS.get(doc_id)
    if not session:
        raise HTTPException(status_code=404, detail="Document not found.")
    return Response(
        content=session.pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{session.filename}"'},
    )


@app.get("/api/documents/{doc_id}")
async def get_document_info(doc_id: str) -> Dict:
    session = DOCUMENTS.get(doc_id)
    if not session:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "doc_id": session.doc_id,
        "filename": session.filename,
        "metadata": session.metadata,
        "chunks": [c.to_dict() for c in session.chunks],
    }


@app.post("/api/ask")
async def ask_question(req: AskRequest) -> Dict:
    session = DOCUMENTS.get(req.doc_id)
    if not session:
        raise HTTPException(status_code=404, detail="Document not found. Please upload a PDF first.")

    retrieved = session.index.search(req.question, top_k=req.top_k)
    gen = await generate_grounded_answer(
        query=req.question,
        retrieved=retrieved,
        provider=req.provider,
        api_key=req.api_key,
        model=req.model,
    )

    citations = [
        {
            "chunk_id": ch.chunk_id,
            "page": ch.page,
            "paragraph": ch.paragraph,
            "label": f"[Page {ch.page}, ¶{ch.paragraph}]",
            "score": score,
            "text": ch.text,
            "has_ruling_cue": ch.has_ruling_cue,
            "statutes": ch.statutes,
        }
        for ch, score in retrieved
    ]

    return {
        "doc_id": req.doc_id,
        "question": req.question,
        "answer": gen["answer"],
        "grounded": gen["grounded"],
        "provider_used": gen["provider_used"],
        "warning": gen["warning"],
        "top_score": retrieved[0][1] if retrieved else 0.0,
        "citations": citations,
    }


@app.post("/api/predict-outcome")
async def predict_outcome(req: PredictRequest) -> Dict:
    """Run either our Proposed Stage B1 model (live local) or the Base Paper Llama-3.1-8B prompt (GPU/HF)."""
    global PREDICTOR_LLAMA, PREDICTOR_B1

    has_cue = has_m3_outcome_cue(req.case_text)
    if req.engine == "base_paper_llama":
        if PREDICTOR_LLAMA is None:
            try:
                PREDICTOR_LLAMA = NyayaRAGPaperModel()
            except (RuntimeError, OSError, ValueError) as exc:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Base Paper Llama-3.1-8B requires authorized HF_TOKEN and GPU memory. "
                        "Switch to 'Proposed Method: Stage B1 (Live Local)' for instant CPU execution. "
                        "Details: " + str(exc)
                    ),
                ) from exc
        result = PREDICTOR_LLAMA.predict(req.case_text, req.statutes_text)
    else:
        if PREDICTOR_B1 is None:
            try:
                PREDICTOR_B1 = NyayaRAGStageB1()
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        result = PREDICTOR_B1.predict(req.case_text, req.statutes_text)
        cue_note = (
            "Post-ruling verdict language detected in input summary (M3 audit alert)."
            if has_cue
            else "No explicit M3 verdict phrase detected in input text."
        )
        result["explanation"] = (
            f"OOF Platt-calibrated float64 Stage B1 (CaseText + Statutes, ECE-15=0.0230) predicts {result['label']} "
            f"(P(Accepted)={result['accepted_probability']*100:.1f}%, "
            f"P(Rejected)={result['rejected_probability']*100:.1f}%; "
            f"raw uncalibrated P(Acc)={result.get('raw_accepted_probability', result['accepted_probability'])*100:.1f}%). {cue_note}"
        )

    result["ruling_cue_detected"] = has_cue
    result["warning"] = (
        "Research demonstration only. CaseText summaries may include post-ruling decision cues "
        "(85.7% in NyayaRAG); treat as benchmark analysis, not legal advice."
    )
    return result
