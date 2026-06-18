from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, loaded from environment / .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Storage backend — pluggable so the same stack runs with zero services
    # ("local": SQLite + FTS5, the default) or against Postgres + pgvector
    # ("pgvector") for production / larger corpora.
    store_backend: str = "local"  # "local" | "pgvector"
    local_store_path: str = "rag_store.db"
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"  # pgvector backend only

    # Generation — Claude when ANTHROPIC_API_KEY is set, otherwise an offline
    # extractive answer composed from the retrieved passages (no key required).
    anthropic_api_key: str | None = None
    generation_model: str = "claude-opus-4-8"

    # Embeddings — provider is pluggable so the same stack runs fully offline
    # (local) or against Voyage AI (Anthropic's recommended embeddings partner).
    embedding_provider: str = "local"  # "local" | "voyage"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    voyage_api_key: str | None = None
    voyage_model: str = "voyage-3"

    # Retrieval / chunking
    retrieval_mode: str = "hybrid"  # "hybrid" (vector + full-text) | "vector"
    top_k: int = 5
    chunk_size: int = 800
    chunk_overlap: int = 120


settings = Settings()
