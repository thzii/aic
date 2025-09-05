"""FastAPI backend exposing search endpoints for KIS, Q&A, TRAKE.
Run with:
    uvicorn src.api:app --reload --port 8000
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .search_kis_fvmr import KISSearcher
from .llm_utils import answer_question
from .trake_pipeline import TrakeEngine

app = FastAPI(title="AVSS-LLM Backend", version="0.1.0")

# Serve static files under /static
STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR, html=False), name="static")

# Allow all origins during dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Startup singleton searcher
SEARCHER: KISSearcher | None = None


@app.on_event("startup")
def _init_searcher():
    global SEARCHER
    SEARCHER = KISSearcher()


# --- Pydantic Schemas ---
class KISRequest(BaseModel):
    query: str = Field(..., max_length=500)
    top: int = Field(10, ge=1, le=100)


class KISResult(BaseModel):
    rank: int
    video_id: str
    frame_idx: int
    score: float


class KISResponse(BaseModel):
    results: List[KISResult]


class QARequest(BaseModel):
    question: str = Field(..., max_length=500)
    top: int = Field(5, ge=1, le=20)


class QAResponse(BaseModel):
    video_id: str
    frame_idx: int
    answer: str

class TrakeRequest(BaseModel):
    query_text: str = Field(..., max_length=2000)

class TrakeResponse(BaseModel):
    video_id: str
    frame_ids: List[int]


# --- Endpoints ---
@app.post("/kis", response_model=KISResponse)
async def kis_search(req: KISRequest):
    assert SEARCHER is not None, "Searcher not initialised"
    results = SEARCHER.search(req.query, req.top)
    return {"results": results}


@app.post("/qa", response_model=QAResponse)
async def qa_search(req: QARequest):
    assert SEARCHER is not None, "Searcher not initialised"
    results = SEARCHER.search(req.question, req.top)

    if not results:
        raise HTTPException(status_code=404, detail="No frame found")

    best = results[0]
    answer = answer_question(req.question)
    return {
        "video_id": best["video_id"],
        "frame_idx": best["frame_idx"],
        "answer": answer,
    }


@app.post("/trake", response_model=TrakeResponse)
async def trake_search(req: TrakeRequest):
    engine = TrakeEngine()
    try:
        video_id, frame_ids = engine.ground(req.query_text)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"video_id": video_id, "frame_ids": frame_ids}

@app.get("/")
async def root_page():
    """Serve index.html"""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


# Optional CLI entry: `python -m src.api`
if __name__ == "__main__":
    import uvicorn, os

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.api:app", host="0.0.0.0", port=port, reload=True)
