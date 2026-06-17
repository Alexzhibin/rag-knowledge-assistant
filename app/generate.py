"""Answer generation with Claude, grounded in retrieved passages."""

from collections.abc import Iterator

import anthropic

from .config import settings

_client = (
    anthropic.Anthropic(api_key=settings.anthropic_api_key)
    if settings.anthropic_api_key
    else anthropic.Anthropic()
)

SYSTEM = (
    "You are a knowledge-base assistant. Answer the user's question using ONLY the "
    "provided context passages. Cite the passages you used inline with [n] markers that "
    "refer to the passage numbers. If the answer is not contained in the context, say you "
    "don't have enough information rather than guessing. Be concise and factual."
)


def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i + 1}] (source: {c['doc_id']}#{c['chunk_index']})\n{c['content']}"
        for i, c in enumerate(chunks)
    )


def stream_answer(question: str, chunks: list[dict]) -> Iterator[str]:
    """Yield answer text token-by-token. Streaming keeps long answers under HTTP timeouts."""
    user = f"Context passages:\n{build_context(chunks)}\n\nQuestion: {question}"
    with _client.messages.stream(
        model=settings.generation_model,
        max_tokens=1024,
        system=SYSTEM,
        messages=[{"role": "user", "content": user}],
    ) as stream:
        yield from stream.text_stream
