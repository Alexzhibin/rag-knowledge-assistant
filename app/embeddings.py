"""Embedding backends. local = sentence-transformers (offline), voyage = Voyage AI.

Same interface either way so callers don't care which is active; switch with
EMBEDDING_PROVIDER in .env.
"""

from functools import lru_cache

from .config import settings


class Embedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError


class LocalEmbedder(Embedder):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


class VoyageEmbedder(Embedder):
    def __init__(self, api_key: str, model: str):
        import voyageai

        self.client = voyageai.Client(api_key=api_key)
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.client.embed(texts, model=self.model, input_type="document").embeddings

    def embed_query(self, text: str) -> list[float]:
        return self.client.embed([text], model=self.model, input_type="query").embeddings[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    if settings.embedding_provider == "voyage":
        if not settings.voyage_api_key:
            raise RuntimeError("EMBEDDING_PROVIDER=voyage but VOYAGE_API_KEY is unset")
        return VoyageEmbedder(settings.voyage_api_key, settings.voyage_model)
    return LocalEmbedder(settings.embedding_model)
