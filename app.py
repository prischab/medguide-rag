"""
app.py — FastAPI web service for MedGuide RAG.

Exposes:
  GET  /            -> the web page (static/index.html)
  POST /ask         -> JSON: {"question": "..."} returns {"answer": ..., "sources": [...]}
  GET  /health      -> simple health check

Run it:
    uvicorn app:app --reload

Then open http://127.0.0.1:8000 in your browser.
"""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

import rag  # our reusable RAG core

app = FastAPI(title="MedGuide RAG", description="Clinical guideline assistant (educational demo)")


class Query(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(query: Query):
    """Take a question, return a grounded answer with sources."""
    answer, sources = rag.answer_question(query.question)
    return {"answer": answer, "sources": sources}


# Serve the front-end page at the root URL
@app.get("/")
def home():
    return FileResponse("static/index.html")


# Serve any other static assets (css/js) if you add them later
app.mount("/static", StaticFiles(directory="static"), name="static")