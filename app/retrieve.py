"""Retrieval. Vector search, full-text search, and a hybrid of the two.

Pure vector search misses exact keyword/code-token matches; full-text misses
paraphrases. Hybrid runs both and fuses the rankings with Reciprocal Rank Fusion,
which needs no score normalization between the two very different score scales.
"""

from .config import settings
from .db import connect
from .embeddings import get_embedder

RRF_K = 60


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Fuse several ranked id lists into one score per id. Higher is better."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def _row_to_record(r) -> dict:
    return {"id": r[0], "doc_id": r[1], "chunk_index": r[2], "content": r[3]}


def retrieve(query: str, top_k: int | None = None, mode: str | None = None) -> list[dict]:
    top_k = top_k or settings.top_k
    mode = mode or settings.retrieval_mode
    pool = max(top_k * 4, 20)  # pull a wider pool, then fuse/trim
    qvec = get_embedder().embed_query(query)

    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, doc_id, chunk_index, content, 1 - (embedding <=> %s::vector) AS score
            FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s
            """,
            (qvec, qvec, pool),
        )
        vec_rows = cur.fetchall()

        if mode == "vector":
            return [{**_row_to_record(r), "score": float(r[4])} for r in vec_rows[:top_k]]

        cur.execute(
            """
            SELECT id, doc_id, chunk_index, content
            FROM chunks
            WHERE content_tsv @@ plainto_tsquery('english', %s)
            ORDER BY ts_rank(content_tsv, plainto_tsquery('english', %s)) DESC
            LIMIT %s
            """,
            (query, query, pool),
        )
        fts_rows = cur.fetchall()

    records = {r[0]: _row_to_record(r) for r in vec_rows}
    records.update({r[0]: _row_to_record(r) for r in fts_rows})
    fused = reciprocal_rank_fusion([[r[0] for r in vec_rows], [r[0] for r in fts_rows]])
    ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [{**records[cid], "score": round(score, 4)} for cid, score in ranked]
