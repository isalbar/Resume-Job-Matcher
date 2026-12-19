"""Database connection pool and schema initialization."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from app.config import get_settings

if TYPE_CHECKING:
    import psycopg
    from psycopg_pool import ConnectionPool

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    """Return a lazily initialized psycopg connection pool."""
    global _pool
    if _pool is None:
        from psycopg_pool import ConnectionPool

        settings = get_settings()
        _pool = ConnectionPool(conninfo=settings.database_url, open=True, timeout=5.0)
    return _pool


def close_pool() -> None:
    """Close the global connection pool if it has been initialized."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def get_conn() -> Iterator[psycopg.Connection]:
    """Yield a connection from the pool."""
    pool = get_pool()
    with pool.connection() as conn:
        yield conn


def init_db() -> None:
    """Create the pgvector extension and all tables defined in schema.sql."""
    import psycopg

    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(schema_sql)
        conn.commit()


if __name__ == "__main__":
    init_db()
    print("Database schema initialized successfully.")
