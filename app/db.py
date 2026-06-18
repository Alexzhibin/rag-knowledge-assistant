"""Database initialization — delegates to the active storage backend.

Kept as a thin module so callers (FastAPI startup, the seed script) can depend on
a stable `init_db` regardless of which backend (local SQLite or pgvector) is set.
"""

from .store import get_store


def init_db() -> None:
    get_store().init()
