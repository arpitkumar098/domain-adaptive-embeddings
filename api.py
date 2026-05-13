"""
FastAPI Inference Server
=========================
Production-grade REST API for the embedding pipeline.

Endpoints:
    POST /embed     — Embed text using base or fine-tuned model
    POST /search    — Semantic search over the medical corpus
    POST /rag       — Full RAG: retrieve + generate answer
    GET  /health    — Health check
    GET  /metrics   — Model metadata and benchmark results

Run:
    uvicorn api:app --host 0.0.0.0 --port 8000
"""

import json
import os
import sys
import time
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

load_dotenv()

# ── Structured Logging ───────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("results/api.log", mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger("embedding_api")

# ── Global State ─────────────────────────────────────────────────────────────
_state = {
    "base_model": None,
    "ft_model": None,
    "ft_path": None,
    "index": None,
    "chunk_ids": [],
    "chunk_texts": [],
    "chunks": [],
    "benchmark_results": None,
}


# ── Startup / Shutdown ───────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and build index on startup."""
    import faiss
    from sentence_transformers import SentenceTransformer

    logger.info("Starting embedding API server...")

    # Load base model
    logger.info("Loading base model: all-MiniLM-L6-v2")
    _state["base_model"] = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load fine-tuned model (latest)
    ft_dir = Path("models/finetuned")
    model_dirs = sorted(ft_dir.glob("domain-embedding-v1_*"))
    if model_dirs:
        ft_path = str(model_dirs[-1])
        logger.info(f"Loading fine-tuned model: {ft_path}")
        _state["ft_model"] = SentenceTransformer(ft_path)
        _state["ft_path"] = ft_path
    else:
        logger.warning("No fine-tuned model found. Only base model available.")

    # Load corpus and build FAISS index
    chunks_path = Path("data/processed/chunks.jsonl")
    if chunks_path.exists():
        chunks = []
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))

        _state["chunks"] = chunks
        _state["chunk_ids"] = [c["chunk_id"] for c in chunks]
        _state["chunk_texts"] = [c["text"] for c in chunks]

        # Build index with fine-tuned model (or base)
        model = _state["ft_model"] or _state["base_model"]
        logger.info(f"Embedding {len(chunks)} corpus chunks...")
        embeddings = model.encode(
            _state["chunk_texts"],
            batch_size=256,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        dim = embeddings.shape[1]
        _state["index"] = faiss.IndexFlatIP(dim)
        _state["index"].add(embeddings.astype(np.float32))
        logger.info(f"FAISS index built: {len(chunks)} vectors, {dim}d")

    # Load benchmark results
    bench_path = Path("results/metrics/benchmark_results.json")
    if bench_path.exists():
        with open(bench_path) as f:
            _state["benchmark_results"] = json.load(f)

    Path("results").mkdir(exist_ok=True)
    logger.info("API server ready.")
    yield
    logger.info("Shutting down API server.")


# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Domain-Adaptive Embedding API",
    description="Semantic search and RAG over medical literature using fine-tuned embeddings",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request/Response Models ──────────────────────────────────────────────────
class EmbedRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Text to embed")
    model: str = Field("finetuned", description="'base' or 'finetuned'")

class EmbedResponse(BaseModel):
    embedding: list[float]
    model: str
    dimensions: int
    latency_ms: float

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(5, ge=1, le=50)
    model: str = Field("finetuned", description="'base' or 'finetuned'")

class SearchResult(BaseModel):
    chunk_id: str
    text: str
    score: float
    doc_id: str = ""

class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    model: str
    latency_ms: float

class RAGRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(5, ge=1, le=20)

class RAGResponse(BaseModel):
    question: str
    answer: str
    sources: list[SearchResult]
    model: str
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    base_model_loaded: bool
    finetuned_model_loaded: bool
    corpus_indexed: bool
    corpus_size: int
    index_dimensions: int


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        base_model_loaded=_state["base_model"] is not None,
        finetuned_model_loaded=_state["ft_model"] is not None,
        corpus_indexed=_state["index"] is not None,
        corpus_size=len(_state["chunk_ids"]),
        index_dimensions=_state["index"].d if _state["index"] else 0,
    )


@app.post("/embed", response_model=EmbedResponse)
async def embed(req: EmbedRequest):
    """Embed text using base or fine-tuned model."""
    model = _state["ft_model"] if req.model == "finetuned" else _state["base_model"]
    if model is None:
        raise HTTPException(404, f"Model '{req.model}' not loaded")

    t0 = time.time()
    emb = model.encode([req.text], normalize_embeddings=True)
    latency = (time.time() - t0) * 1000

    logger.info(f"Embed: model={req.model}, len={len(req.text)}, latency={latency:.1f}ms")

    return EmbedResponse(
        embedding=emb[0].tolist(),
        model=req.model,
        dimensions=len(emb[0]),
        latency_ms=round(latency, 2),
    )


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    """Semantic search over the medical corpus."""
    if _state["index"] is None:
        raise HTTPException(503, "Corpus not indexed. Run the data pipeline first.")

    model = _state["ft_model"] if req.model == "finetuned" else _state["base_model"]
    if model is None:
        raise HTTPException(404, f"Model '{req.model}' not loaded")

    t0 = time.time()
    query_emb = model.encode([req.query], normalize_embeddings=True).astype(np.float32)
    scores, indices = _state["index"].search(query_emb, req.top_k)
    latency = (time.time() - t0) * 1000

    results = []
    for idx, score in zip(indices[0], scores[0]):
        if idx >= 0:
            chunk = _state["chunks"][idx]
            results.append(SearchResult(
                chunk_id=_state["chunk_ids"][idx],
                text=_state["chunk_texts"][idx][:500],
                score=round(float(score), 4),
                doc_id=chunk.get("doc_id", ""),
            ))

    logger.info(f"Search: query='{req.query[:50]}...', k={req.top_k}, model={req.model}, latency={latency:.1f}ms")

    return SearchResponse(
        query=req.query,
        results=results,
        model=req.model,
        latency_ms=round(latency, 2),
    )


@app.post("/rag", response_model=RAGResponse)
async def rag(req: RAGRequest):
    """Full RAG pipeline: retrieve + generate answer."""
    if _state["index"] is None:
        raise HTTPException(503, "Corpus not indexed")

    model = _state["ft_model"] or _state["base_model"]
    t0 = time.time()

    # Retrieve
    query_emb = model.encode([req.question], normalize_embeddings=True).astype(np.float32)
    scores, indices = _state["index"].search(query_emb, req.top_k)

    sources = []
    context_parts = []
    for idx, score in zip(indices[0], scores[0]):
        if idx >= 0:
            chunk = _state["chunks"][idx]
            sources.append(SearchResult(
                chunk_id=_state["chunk_ids"][idx],
                text=_state["chunk_texts"][idx][:500],
                score=round(float(score), 4),
                doc_id=chunk.get("doc_id", ""),
            ))
            context_parts.append(f"[Source {len(sources)}]: {_state['chunk_texts'][idx]}")

    # Generate answer
    context = "\n\n---\n\n".join(context_parts)
    answer = _generate_answer(req.question, context)
    latency = (time.time() - t0) * 1000

    logger.info(f"RAG: question='{req.question[:50]}...', sources={len(sources)}, latency={latency:.1f}ms")

    return RAGResponse(
        question=req.question,
        answer=answer,
        sources=sources,
        model=_state["ft_path"] or "base",
        latency_ms=round(latency, 2),
    )


@app.get("/metrics")
async def metrics():
    """Return benchmark results and model metadata."""
    return {
        "benchmark_results": _state["benchmark_results"],
        "models": {
            "base": "sentence-transformers/all-MiniLM-L6-v2",
            "finetuned": _state["ft_path"],
        },
        "corpus_size": len(_state["chunk_ids"]),
    }


def _generate_answer(question: str, context: str) -> str:
    """Generate answer using Groq LLM."""
    try:
        from groq import Groq
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "Answer based ONLY on the provided context. If insufficient, say so."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            temperature=0.1,
            max_tokens=500,
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        return f"[Generation unavailable: {e}]"
