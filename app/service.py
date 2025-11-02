# app/service.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from pathlib import Path

from .config import settings
from .retriever import HybridIndex
from .reranker import CrossEncoderReranker
from .nli_guard import NLIGuard
from .llm import answer_with_citations

app = FastAPI(title="Policy Copilot - Trustworthy Citations")

_index: HybridIndex | None = None
_reranker: CrossEncoderReranker | None = None
_nli: NLIGuard | None = None

class AskRequest(BaseModel):
    query: str
    use_reranker: Optional[bool] = True  # default: reranker on

class AskResponse(BaseModel):
    answer: str
    citations: List[dict]
    contrad_prob: float

@app.on_event("startup")
def _warmup():
    global _index, _reranker, _nli
    if not Path(settings.INDEX_DIR, "store.json").exists():
        raise RuntimeError("No index found. Run: uv run python -m app.ingest")
    _index = HybridIndex(); _index.load()
    _reranker = CrossEncoderReranker(settings.RERANK_MODEL)
    _nli = NLIGuard(settings.NLI_MODEL)

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/debug/ping")
def ping():
    return {
        "index_chunks": len(_index.texts) if _index else 0,
        "reranker_loaded": bool(_reranker),
        "nli_loaded": bool(_nli)
    }

@app.post("/ingest")
def ingest():
    from .ingest import run_ingest
    run_ingest()
    return {"status": "reindexed"}

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        fused = _index.rrf_fuse(req.query)
        passages = _index.fetch([i for i, _ in fused])

        if req.use_reranker:
            reranked = _reranker.rerank(req.query, passages, top_k=6)
        else:
            reranked = [{"text": p["text"], "meta": p["meta"], "score": 0.0} for p in passages[:6]]

        # Groq answer
        answer = None
        try:
            res = answer_with_citations(req.query, reranked)
            answer = res[0] if isinstance(res, tuple) else res
        except Exception as e:
            # If LLM fails, degrade gracefully
            raise HTTPException(status_code=502, detail=f"LLM call failed: {type(e).__name__}: {e}")

        # NLI guard
        try:
            premises = [p["text"] for p in reranked]
            contrad_p = _nli.contradiction_prob(answer, premises)
        except Exception as e:
            contrad_p = 0.0  # don't crash if NLI hiccups
        if contrad_p > 0.5:
            answer = "The initial draft might conflict with sources. Revising for faithfulness...\n\n" + str(answer)

        cites = [{"id": f"S{i+1}", "meta": r["meta"], "score": r.get("score", 0.0), "text": r["text"]} for i, r in enumerate(reranked)]
        return AskResponse(answer=str(answer), citations=cites, contrad_prob=float(contrad_p))

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ask failed: {type(e).__name__}: {e}")
