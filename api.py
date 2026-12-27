"""FastAPI service: uvicorn api:app --reload  then POST /ask {"question": "..."}"""
from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from scripts.ask import load_pipeline

app = FastAPI(title="Trustworthy RAG", version="1.0")
_pipeline = None


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = load_pipeline()
    return _pipeline


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(q: Question):
    try:
        return asdict(get_pipeline().ask(q.question))
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Index not built. Run: python -m scripts.build_index")
