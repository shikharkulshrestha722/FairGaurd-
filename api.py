# api.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: FastAPI server that exposes the audit pipeline
# to the React frontend over HTTP.
#
# Two endpoints:
#   POST /audit   — upload a CSV, get back metrics + report
#   POST /chat    — ask follow-up questions about existing metrics
#
# Run with: uvicorn api:app --reload --port 8000
# ─────────────────────────────────────────────────────────────

import io
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from audit_pipeline import run_full_audit
from rag_agent import get_audit_chain


# ── APP SETUP ──────────────────────────────────────────────────
app = FastAPI(
    title="FairGuard AI API",
    description="Bias audit API powered by Fairlearn + Gemini RAG",
    version="1.0.0",
)

# Allow the React frontend (localhost:3000) to call this API
# In production, replace "*" with your Firebase Hosting URL
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],            # restrict in production
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


# ── REQUEST / RESPONSE MODELS ──────────────────────────────────
class ChatRequest(BaseModel):
    """
    Body for the /chat endpoint.
    The frontend sends the bias_metrics dict it received from
    /audit so the RAG chain has context for follow-up questions.
    """
    question:     str             # the user's follow-up question
    bias_metrics: dict            # the metrics from the previous /audit call


class AuditResponse(BaseModel):
    bias_metrics: dict
    audit_report: dict
    status:       str


class ChatResponse(BaseModel):
    question: str
    answer:   str
    status:   str


# ── ENDPOINT 1: FULL AUDIT ─────────────────────────────────────
@app.post("/audit", response_model=AuditResponse)
async def run_audit(
    file:             UploadFile = File(...),      # the CSV file
    label_col:        str        = Form(...),      # e.g. "two_year_recid"
    protected_attr:   str        = Form(...),      # e.g. "race"
    prediction_col:   str | None = Form(None),     # e.g. "prediction"
    privileged_value: int        = Form(1),        # which value is privileged
    favorable_label:  int        = Form(1),        # which label is the good outcome
):
    """
    Accepts a CSV upload and runs the full audit pipeline:
    1. Parses the CSV into a DataFrame
    2. Computes bias metrics with Fairlearn
    3. Generates a cited audit report with the RAG agent
    4. Returns both as JSON

    The React frontend calls this when the user clicks "Run Audit".
    """

    # Read the uploaded file bytes and parse as CSV
    contents = await file.read()

    try:
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    # Validate that the required columns exist
    if label_col not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Column '{label_col}' not found. Available: {list(df.columns)}"
        )
    if protected_attr not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Column '{protected_attr}' not found. Available: {list(df.columns)}"
        )
    if prediction_col and prediction_col not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Column '{prediction_col}' not found. Available: {list(df.columns)}"
        )

    try:
        bias_metrics, audit_report = run_full_audit(
            df=df,
            label_col=label_col,
            protected_attr=protected_attr,
            prediction_col=prediction_col,
            privileged_value=privileged_value,
            favorable_label=favorable_label,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audit failed: {e}")

    return AuditResponse(
        bias_metrics=bias_metrics,
        audit_report=audit_report,
        status="success",
    )


# ── ENDPOINT 2: FOLLOW-UP CHAT ─────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Lets the user ask follow-up questions about their audit results.
    The frontend sends the bias_metrics from the /audit response
    so Gemini has the same numerical context.

    Example questions the frontend might send:
        "Can you explain the equalized odds difference more simply?"
        "What would happen if we applied reweighing?"
        "Which EU AI Act article is most relevant here?"
    """

    try:
        chain  = get_audit_chain(req.bias_metrics)
        answer = chain.invoke(req.question)
    except FileNotFoundError as e:
        # ingest.py hasn't been run
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG agent error: {e}")

    return ChatResponse(
        question=req.question,
        answer=answer,
        status="success",
    )


# ── HEALTH CHECK ───────────────────────────────────────────────
@app.get("/health")
def health():
    """Simple health check for Cloud Run startup probes."""
    return {"status": "ok", "service": "fairguard-api"}
