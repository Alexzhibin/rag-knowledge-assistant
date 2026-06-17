"""Retrieval quality evaluation.

Labeled QA set is JSONL, one object per line:
    {"question": "...", "relevant_doc_ids": ["doc-a", "doc-b"]}

Reports Recall@k, Precision@k, MRR. Run after ingesting the docs:
    python -m eval.eval --dataset eval/qa_dataset.example.jsonl --k 5
"""

import argparse
import json

from app.retrieve import retrieve


def evaluate(dataset_path: str, k: int) -> dict:
    rows = [json.loads(line) for line in open(dataset_path, encoding="utf-8") if line.strip()]
    recall_sum = precision_sum = rr_sum = 0.0

    for row in rows:
        relevant = set(row["relevant_doc_ids"])
        retrieved = retrieve(row["question"], top_k=k)
        retrieved_ids = [r["doc_id"] for r in retrieved]
        hits = [d for d in retrieved_ids if d in relevant]

        recall_sum += len(set(hits)) / len(relevant) if relevant else 0.0
        precision_sum += len(hits) / k
        rr = next((1.0 / i for i, d in enumerate(retrieved_ids, 1) if d in relevant), 0.0)
        rr_sum += rr

    n = len(rows) or 1
    return {
        "questions": len(rows),
        "k": k,
        f"recall@{k}": round(recall_sum / n, 4),
        f"precision@{k}": round(precision_sum / n, 4),
        "mrr": round(rr_sum / n, 4),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/qa_dataset.example.jsonl")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    print(json.dumps(evaluate(args.dataset, args.k), indent=2))
