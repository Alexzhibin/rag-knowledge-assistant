"""FastAPI backend: ingest documents, query with streamed grounded answers."""

import json
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .db import init_db
from .generate import stream_answer
from .ingest import ingest_document
from .loaders import extract_text
from .retrieve import retrieve

app = FastAPI(title="RAG Knowledge Assistant")

WIDGET = Path(__file__).resolve().parent.parent / "widget" / "chat-widget.html"


@app.on_event("startup")
def _startup() -> None:
    init_db()


class IngestRequest(BaseModel):
    doc_id: str
    text: str
    metadata: dict | None = None


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None
    mode: str | None = None  # "hybrid" | "vector"; falls back to RETRIEVAL_MODE


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    n = ingest_document(req.doc_id, req.text, req.metadata)
    return {"doc_id": req.doc_id, "chunks_ingested": n}


@app.post("/ingest_file")
async def ingest_file(file: UploadFile = File(...), doc_id: str | None = Form(None)) -> dict:
    text = extract_text(file.filename, await file.read())
    did = doc_id or file.filename
    n = ingest_document(did, text, {"filename": file.filename})
    return {"doc_id": did, "chunks_ingested": n}


@app.post("/retrieve")
def retrieve_only(req: QueryRequest) -> dict:
    return {"results": retrieve(req.question, req.top_k, req.mode)}


@app.post("/query")
def query(req: QueryRequest) -> StreamingResponse:
    """Stream a grounded answer as SSE. Sources are sent first, then answer tokens."""
    chunks = retrieve(req.question, req.top_k, req.mode)

    def event_stream():
        sources = [
            {"n": i + 1, "doc_id": c["doc_id"], "chunk_index": c["chunk_index"], "score": c["score"]}
            for i, c in enumerate(chunks)
        ]
        yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
        for token in stream_answer(req.question, chunks):
            yield f"event: token\ndata: {json.dumps(token)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/")
def widget() -> FileResponse:
    return FileResponse(WIDGET)
