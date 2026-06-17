"""Ingest a JSONL corpus so /query and the eval script have something to work with.

Each line is {"doc_id": "...", "text": "..."}.

    python -m eval.seed --corpus eval/sample_corpus.example.jsonl
"""

import argparse
import json

from app.db import init_db
from app.ingest import ingest_document


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="eval/sample_corpus.example.jsonl")
    args = ap.parse_args()

    init_db()
    total = 0
    with open(args.corpus, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            n = ingest_document(doc["doc_id"], doc["text"])
            total += n
            print(f"ingested {doc['doc_id']}: {n} chunk(s)")
    print(f"done: {total} chunks total")


if __name__ == "__main__":
    main()
