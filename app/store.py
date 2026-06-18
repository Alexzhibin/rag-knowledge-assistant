"""Vector + full-text storage behind one interface, with two backends.

local    -> SQLite + FTS5, cosine similarity in NumPy. Zero services, runs fully
            offline, persists to a single file. This is the default.
pgvector -> Postgres + pgvector HNSW. For production / larger corpora.

Switch with STORE_BACKEND in .env. Callers (ingest, retrieve) don't know which
backend is active — they only see add_document / vector_search / fts_search.
Records are returned as tuples: (id, doc_id, chunk_index, content[, score]).
"""

import json
import re
import sqlite3
from functools import lru_cache

from .config import settings


class Store:
    def init(self) -> None:
        raise NotImplementedError

    def add_document(self, doc_id: str, rows: list[tuple], metadata_json: str) -> None:
        """(Re)ingest a document. rows: list of (chunk_index, content, embedding)."""
        raise NotImplementedError

    def vector_search(self, qvec: list[float], limit: int) -> list[tuple]:
        """Return (id, doc_id, chunk_index, content, score) ordered by cosine, best first."""
        raise NotImplementedError

    def fts_search(self, query: str, limit: int) -> list[tuple]:
        """Return (id, doc_id, chunk_index, content) ordered by full-text relevance."""
        raise NotImplementedError


class LocalStore(Store):
    """SQLite-backed store. Vector search runs cosine in NumPy over all chunks
    (fine for demo-scale corpora); full-text uses SQLite's FTS5 when available,
    falling back to a simple term-overlap scorer otherwise."""

    def __init__(self, path: str):
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    @staticmethod
    def _has_fts(conn: sqlite3.Connection) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'chunks_fts'"
        ).fetchone()
        return row is not None

    def init(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id      TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content     TEXT NOT NULL,
                    embedding   TEXT NOT NULL,
                    metadata    TEXT DEFAULT '{}'
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS chunks_doc_id_idx ON chunks (doc_id)")
            try:
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(content)"
                )
            except sqlite3.OperationalError:
                pass  # FTS5 not compiled in — fts_search falls back to term overlap
            conn.commit()

    def add_document(self, doc_id: str, rows: list[tuple], metadata_json: str) -> None:
        with self._connect() as conn:
            has_fts = self._has_fts(conn)
            old_ids = [r[0] for r in conn.execute(
                "SELECT id FROM chunks WHERE doc_id = ?", (doc_id,)
            ).fetchall()]
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            if has_fts and old_ids:
                conn.executemany(
                    "DELETE FROM chunks_fts WHERE rowid = ?", [(i,) for i in old_ids]
                )
            for chunk_index, content, embedding in rows:
                cur = conn.execute(
                    "INSERT INTO chunks (doc_id, chunk_index, content, embedding, metadata) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (doc_id, chunk_index, content, json.dumps(embedding), metadata_json),
                )
                if has_fts:
                    conn.execute(
                        "INSERT INTO chunks_fts (rowid, content) VALUES (?, ?)",
                        (cur.lastrowid, content),
                    )
            conn.commit()

    def vector_search(self, qvec: list[float], limit: int) -> list[tuple]:
        import numpy as np

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, doc_id, chunk_index, content, embedding FROM chunks"
            ).fetchall()
        if not rows:
            return []
        mat = np.array([json.loads(r[4]) for r in rows], dtype="float32")
        q = np.array(qvec, dtype="float32")
        # Embeddings are L2-normalized at embed time, so the dot product is cosine.
        sims = mat @ q
        order = np.argsort(-sims)[:limit]
        return [
            (rows[i][0], rows[i][1], rows[i][2], rows[i][3], float(sims[i])) for i in order
        ]

    def fts_search(self, query: str, limit: int) -> list[tuple]:
        with self._connect() as conn:
            if self._has_fts(conn):
                terms = re.findall(r"\w+", query.lower())
                if not terms:
                    return []
                match = " OR ".join(terms)
                try:
                    return conn.execute(
                        "SELECT c.id, c.doc_id, c.chunk_index, c.content "
                        "FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
                        "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
                        (match, limit),
                    ).fetchall()
                except sqlite3.OperationalError:
                    pass  # malformed match query — fall through to term overlap
            return self._term_overlap_search(conn, query, limit)

    @staticmethod
    def _term_overlap_search(conn: sqlite3.Connection, query: str, limit: int) -> list[tuple]:
        terms = re.findall(r"\w+", query.lower())
        if not terms:
            return []
        scored = []
        for r in conn.execute(
            "SELECT id, doc_id, chunk_index, content FROM chunks"
        ).fetchall():
            text = r[3].lower()
            score = sum(text.count(t) for t in terms)
            if score:
                scored.append((score, r))
        scored.sort(key=lambda x: -x[0])
        return [r for _, r in scored[:limit]]


class PgVectorStore(Store):
    """Postgres + pgvector backend. psycopg/pgvector are imported lazily so the
    local backend needs neither installed."""

    def _connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(settings.database_url)
        register_vector(conn)
        return conn

    def init(self) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        with psycopg.connect(settings.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.commit()
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS chunks (
                        id          BIGSERIAL PRIMARY KEY,
                        doc_id      TEXT NOT NULL,
                        chunk_index INT  NOT NULL,
                        content     TEXT NOT NULL,
                        embedding   vector({settings.embedding_dim}) NOT NULL,
                        content_tsv tsvector GENERATED ALWAYS AS
                                    (to_tsvector('english', content)) STORED,
                        metadata    JSONB DEFAULT '{{}}'::jsonb,
                        created_at  TIMESTAMPTZ DEFAULT now()
                    )
                    """
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS chunks_embedding_idx "
                    "ON chunks USING hnsw (embedding vector_cosine_ops)"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (content_tsv)"
                )
                cur.execute("CREATE INDEX IF NOT EXISTS chunks_doc_id_idx ON chunks (doc_id)")
            conn.commit()

    def add_document(self, doc_id: str, rows: list[tuple], metadata_json: str) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
                for chunk_index, content, embedding in rows:
                    cur.execute(
                        "INSERT INTO chunks (doc_id, chunk_index, content, embedding, metadata) "
                        "VALUES (%s, %s, %s, %s, %s)",
                        (doc_id, chunk_index, content, embedding, metadata_json),
                    )
            conn.commit()

    def vector_search(self, qvec: list[float], limit: int) -> list[tuple]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id, doc_id, chunk_index, content, 1 - (embedding <=> %s::vector) AS score "
                "FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s",
                (qvec, qvec, limit),
            )
            return [(r[0], r[1], r[2], r[3], float(r[4])) for r in cur.fetchall()]

    def fts_search(self, query: str, limit: int) -> list[tuple]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id, doc_id, chunk_index, content FROM chunks "
                "WHERE content_tsv @@ plainto_tsquery('english', %s) "
                "ORDER BY ts_rank(content_tsv, plainto_tsquery('english', %s)) DESC LIMIT %s",
                (query, query, limit),
            )
            return cur.fetchall()


@lru_cache(maxsize=1)
def get_store() -> Store:
    if settings.store_backend == "pgvector":
        return PgVectorStore()
    return LocalStore(settings.local_store_path)
