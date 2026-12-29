"""FastAPI service: uvicorn api:app --reload  then POST /ask {"question": "..."}"""
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from scripts.ask import load_pipeline

STATIC_DIR = Path(__file__).parent / "static"      # the web UI: index.html, style.css, app.js

app = FastAPI(title="Trustworthy RAG", version="1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
_pipeline = None


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = load_pipeline()
    return _pipeline


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(q: Question):
    try:
        return asdict(get_pipeline().ask(q.question))
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Index not built. Run: python -m scripts.build_index")
