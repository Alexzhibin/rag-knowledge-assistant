# rag-knowledge-assistant

A small but complete Retrieval-Augmented Generation service. Ingest documents,
ask questions, get answers that are grounded in the retrieved text and cite their
sources. Comes with a retrieval-evaluation script so you can actually measure
whether a change to chunking or embeddings helped.

Stack: FastAPI, a pluggable vector store (local SQLite by default, Postgres/pgvector
for production), Anthropic Claude for generation. It runs **fully offline out of the
box** — no database server, no API key — and upgrades to pgvector + Claude by flipping
two settings. Embeddings run locally (sentence-transformers, no API key) or against
Voyage AI.

## Design notes

A few decisions worth calling out, since they're the parts I'd expect questions on:

- Answers are generated from the retrieved passages only, with `[n]` citations back
  to the source doc. When `ANTHROPIC_API_KEY` is set, Claude synthesizes the answer; with
  no key the service stays online with an extractive answer stitched from the top
  passages (same citations), so the demo runs with zero cost. The system prompt tells
  the model to say it doesn't know rather than fill gaps from memory.
- The vector store is behind a small interface (`app/store.py`) so the backend is a
  config switch (`STORE_BACKEND`). `local` uses SQLite (FTS5 for full-text, NumPy cosine
  for vectors) and needs no services; `pgvector` uses Postgres + pgvector HNSW for
  production. Same retrieval code either way.
- Embeddings are behind the same kind of interface (`app/embeddings.py`). The local
  backend means the whole thing can run with no outbound calls at all, which matters for
  clients who don't want their docs leaving their network.
- Retrieval is hybrid by default: vector search for semantic matches plus full-text
  search for exact keyword/code-token matches, fused with Reciprocal Rank Fusion. RRF
  avoids having to normalize the two very different score scales. Set
  `RETRIEVAL_MODE=vector` to compare against vector-only.
- `eval/eval.py` reports Recall@k / Precision@k / MRR over a labeled question set.
  Without this you're guessing whether retrieval is any good.

## Layout

```
app/
  config.py      settings from env / .env
  store.py       local (SQLite) | pgvector backends
  db.py          init the active backend's schema
  embeddings.py  local | voyage backends
  loaders.py     pdf / html / text -> plain text
  ingest.py      chunk -> embed -> upsert
  retrieve.py    hybrid vector + full-text, RRF fusion
  generate.py    Claude or extractive, streamed answer
  main.py        FastAPI routes
eval/eval.py     recall / precision / MRR
tests/           chunking + fusion unit tests
widget/          a minimal chat UI for the API
```

## Running it

Default: fully local, no database server and no API key.

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Chat UI at http://localhost:8000. Embeddings download a small model on first run;
everything else is in-process. Answers come back in extractive mode; set
`ANTHROPIC_API_KEY` (copy `.env.example` to `.env`) to switch generation to Claude.

### Production: Postgres + pgvector

For larger corpora or a shared store, flip the backend on and point at any Postgres
with pgvector — local Docker or a managed instance (Neon, Supabase, RDS, ...). They
ship pgvector, and `CREATE EXTENSION vector` runs on first start:

```env
STORE_BACKEND=pgvector
DATABASE_URL=postgresql://user:pass@host/dbname?sslmode=require
```

Install the optional driver (uncomment `psycopg`/`pgvector` in `requirements.txt`),
then `pip install` and `uvicorn` as above. A `docker-compose.yml` for local pgvector
is included (`docker compose up -d`).

Ingest something:

```bash
curl -X POST localhost:8000/ingest -H 'Content-Type: application/json' -d '{
  "doc_id": "returns-policy",
  "text": "Customers may return items within 30 days of delivery for a full refund..."
}'
```

Ask (streamed, with sources):

```bash
curl -N -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question": "What is the refund window?"}'
```

Ingest a file (PDF/HTML/text) instead of raw text:

```bash
curl -X POST localhost:8000/ingest_file -F 'file=@handbook.pdf'
```

Check retrieval quality. First load the sample corpus so the eval questions have
matching documents, then score:

```bash
python -m eval.seed --corpus eval/sample_corpus.example.jsonl
python -m eval.eval --dataset eval/qa_dataset.example.jsonl --k 3
```

The bundled sample set is deliberately easy, so hybrid and vector-only score the
same on it; the gap shows up on real corpora with keyword/code-token matches. Switch
modes with `RETRIEVAL_MODE=vector` to compare on your own data.

Run the tests:

```bash
pytest
```

## Using Voyage embeddings instead of local

```env
EMBEDDING_PROVIDER=voyage
VOYAGE_API_KEY=...
VOYAGE_MODEL=voyage-3
EMBEDDING_DIM=1024
```

## Things I'd add next

- A cross-encoder re-ranker over the fused candidates; RRF gets you most of the way
  but a re-ranker squeezes out more precision on the top few.
- Span-level citations using Claude's document citation blocks, instead of `[n]` markers.
- Incremental re-indexing instead of delete-and-reinsert per document.

## License

MIT
