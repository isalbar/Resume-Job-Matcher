"""Lazy-loaded sentence-transformers wrapper with lightweight 384-dim hashing fallback."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from app.config import get_settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384
_model: SentenceTransformer | None = None
_model_unavailable: bool = False


def get_model() -> SentenceTransformer | None:
    """Return lazily initialized SentenceTransformer, or None if unavailable."""
    global _model, _model_unavailable
    if _model_unavailable:
        return None
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer

            settings = get_settings()
            _model = SentenceTransformer(settings.embedding_model)
        except (ImportError, OSError) as exc:
            logger.warning(
                "SentenceTransformer unavailable (%s); using lightweight 384-dim fallback.",
                exc,
            )
            _model_unavailable = True
            return None
    return _model


def _hash_embed_one(text: str) -> np.ndarray:
    """Compute a deterministic 384-dim L2-normalized feature-hashing vector."""
    vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9_+#.]+", text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec

    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % EMBEDDING_DIM
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec


def job_embedding_text(title: str, description: str) -> str:
    """Format a job's title and truncated description for embedding."""
    return f"{title.strip()}\n{description[:2000]}"


def embed(texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
    """Encode texts into L2-normalized float32 embeddings of shape (N, 384)."""
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    model = get_model()
    if model is not None:
        vectors = model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    return np.vstack([_hash_embed_one(t) for t in texts]).astype(np.float32)
