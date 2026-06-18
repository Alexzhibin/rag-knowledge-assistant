"""Document ingestion: chunk -> embed -> upsert into the active store."""

import json
import re

from .config import settings
from .embeddings import get_embedder
from .store import get_store


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    size = size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    step = max(1, size - overlap)
    while start < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def ingest_document(doc_id: str, text: str, metadata: dict | None = None) -> int:
    """(Re)ingest a document. Re-ingesting the same doc_id replaces its chunks."""
    chunks = chunk_text(text)
    if not chunks:
        return 0
    vectors = get_embedder().embed_documents(chunks)
    meta_json = json.dumps(metadata or {})
    rows = [(i, chunk, vec) for i, (chunk, vec) in enumerate(zip(chunks, vectors))]
    get_store().add_document(doc_id, rows, meta_json)
    return len(chunks)
