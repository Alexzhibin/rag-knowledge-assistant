# rag-knowledge-assistant

A small but complete Retrieval-Augmented Generation service. Ingest documents,
ask questions, get answers that are grounded in the retrieved text and cite their
sources. Comes with a retrieval-evaluation script so you can actually measure
whether a change to chunking or embeddings helped.

Stack: FastAPI, PostgreSQL/pgvector, Anthropic Claude for generation. Embeddings
can run locally (sentence-transformers, no API key) or against Voyage AI.

## Design notes

A few decisions worth calling out, since they're the parts I'd expect questions on:

- Answers are generated from the retrieved passages only, with `[n]` citations back
  to the source doc. The system prompt tells the model to say it doesn't know rather
  than fill gaps from memory. Not perfect, but it keeps hallucination low.
- Embeddings are behind a small interface (`app/embeddings.py`) so the provider is a
  config switch. The local backend means the whole thing can run with no outbound
  calls except generation, which matters for clients who don't want their docs
  leaving their network.
- Retrieval is hybrid by default: pgvector (HNSW, cosine) for semantic matches plus
  Postgres full-text search for exact keyword/code-token matches, fused with Reciprocal
  Rank Fusion. RRF avoids having to normalize the two very different score scales. Set
  `RETRIEVAL_MODE=vector` to compare against vector-only.
- Postgres for both because most clients already run it and don't want another moving part.
- `eval/eval.py` reports Recall@k / Precision@k / MRR over a labeled question set.
  Without this you're guessing whether retrieval is any good.

## Layout

```
app/
  config.py      settings from env / .env
  db.py          pgvector connection + schema
  embeddings.py  local | voyage backends
  loaders.py     pdf / html / text -> plain text
  ingest.py      chunk -> embed -> upsert
  retrieve.py    hybrid vector + full-text, RRF fusion
  generate.py    Claude call, streamed answer
  main.py        FastAPI routes
eval/eval.py     recall / precision / MRR
tests/           chunking + fusion unit tests
widget/          a minimal chat UI for the API
```

## Running it

```bash
docker compose up -d                 # postgres + pgvector
pip install -r requirements.txt
cp .env.example .env                 # set ANTHROPIC_API_KEY
uvicorn app.main:app --reload
```

Chat UI at http://localhost:8000.

### Without local Docker

Any Postgres with the pgvector extension works, so you can skip Docker entirely and
point `DATABASE_URL` at a managed instance (Neon, Supabase, RDS, ...). They ship
pgvector, and `CREATE EXTENSION vector` runs on first start:

```env
DATABASE_URL=postgresql://user:pass@host/dbname?sslmode=require
```

Then `pip install` and `uvicorn` as above — no `docker compose` needed.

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
