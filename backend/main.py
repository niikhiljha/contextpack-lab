"""FastAPI backend for ContextPack Lab (local / self-hosted use).

Run:  uvicorn backend.main:app --reload
The deployed site uses api/pack.py (Vercel serverless) with the same engine.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .engine import pack

app = FastAPI(title="ContextPack Lab", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])


class Item(BaseModel):
    name: str
    kind: str = "document"
    tokens: int
    relevance: int
    pinned: bool = False
    group: str = ""


class PackRequest(BaseModel):
    window_tokens: int = Field(gt=0)
    system_tokens: int = Field(default=0, ge=0)
    output_reserve: int = Field(default=0, ge=0)
    mmr_lambda: float = Field(default=0.35, ge=0, le=1)
    price_per_million: float = Field(default=3.0, ge=0)
    items: list[Item]


@app.get("/health")
def health():
    return {"status": "ok", "service": "contextpack-lab"}


@app.post("/pack")
def pack_context(req: PackRequest):
    try:
        return pack(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
