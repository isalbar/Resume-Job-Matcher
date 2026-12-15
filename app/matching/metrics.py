"""Pure ranking evaluation metrics: Precision@K, Recall@K, NDCG@K, and MRR."""

import math
from collections.abc import Sequence
from collections.abc import Set as AbstractSet


def precision_at_k(
    ranked_ids: Sequence[int],
    relevant_ids: AbstractSet[int],
    k: int,
) -> float:
    """Compute Precision@k over the top `k` ranked job IDs."""
    if k <= 0 or not ranked_ids:
        return 0.0
    hits = sum(1 for jid in ranked_ids[:k] if jid in relevant_ids)
    return hits / k


def recall_at_k(
    ranked_ids: Sequence[int],
    relevant_ids: AbstractSet[int],
    k: int,
) -> float:
    """Compute Recall@k over the set of known relevant job IDs."""
    if k <= 0 or not relevant_ids:
        return 0.0
    hits = sum(1 for jid in ranked_ids[:k] if jid in relevant_ids)
    return hits / len(relevant_ids)


def ndcg_at_k(
    ranked_ids: Sequence[int],
    relevant_ids: AbstractSet[int],
    k: int,
) -> float:
    """Compute binary-gain Normalized Discounted Cumulative Gain at `k`."""
    if k <= 0 or not ranked_ids or not relevant_ids:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, jid in enumerate(ranked_ids[:k], start=1)
        if jid in relevant_ids
    )
    ideal_hits = min(k, len(relevant_ids))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def mrr(ranked_ids: Sequence[int], relevant_ids: AbstractSet[int]) -> float:
    """Compute Mean Reciprocal Rank for the first relevant job ID."""
    for rank, jid in enumerate(ranked_ids, start=1):
        if jid in relevant_ids:
            return 1.0 / rank
    return 0.0
