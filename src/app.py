"""Phase 7: Lightweight FastAPI server connecting ui/index.html to Movie Buddy."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.embed_store import get_embedding_model
from src.generate import generate_recommendations

BASE_DIR = Path(__file__).resolve().parent.parent
UI_DIR = BASE_DIR / "ui"
UI_INDEX_PATH = UI_DIR / "index.html"

app = FastAPI(title="Movie Buddy", version="1.0.0")

if UI_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(UI_DIR)), name="ui")


class RecommendRequest(BaseModel):
    query: str


@lru_cache(maxsize=1)
def get_cached_embedder():
    """Load FastEmbed ONNX model once per process to fit Render's 512 MB RAM cap."""
    return get_embedding_model()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    html = UI_INDEX_PATH.read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@app.post("/api/recommend")
def recommend(payload: RecommendRequest) -> dict[str, Any]:
    return generate_recommendations(
        query=payload.query,
        model=get_cached_embedder(),
    )
