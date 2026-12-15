"""Lazy-loaded sentence-transformers embedding wrapper."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from app.config import get_settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

EMBEDDING_DIM = 384
_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """Return the lazily initialized SentenceTransformer singleton."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        settings = get_settings()
        _model = SentenceTransformer(settings.embedding_model)
    return _model


def job_embedding_text(title: str, description: str) -> str:
    """Format a job's title and truncated description for embedding."""
    return f"{title.strip()}\n{description[:2000]}"


def embed(texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
    """Encode texts into L2-normalized float32 embeddings of shape (N, 384)."""
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    model = get_model()
    vectors = model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)
