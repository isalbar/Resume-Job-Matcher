"""Unit tests for ranking evaluation metrics and missing-labels guard."""

import math
from pathlib import Path

import pytest

from app.matching.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k
from eval.run_eval import format_results_markdown, load_labels_or_fail


def test_precision_and_recall_hand_computed() -> None:
    """Verify precision_at_k and recall_at_k against hand-computed values."""
    ranked = [10, 20, 30, 40, 50]
    relevant = {10, 30, 60}

    assert precision_at_k(ranked, relevant, 5) == pytest.approx(0.4)
    assert precision_at_k(ranked, relevant, 2) == pytest.approx(0.5)
    assert precision_at_k(ranked, relevant, 0) == 0.0

    assert recall_at_k(ranked, relevant, 5) == pytest.approx(2 / 3)
    assert recall_at_k(ranked, set(), 5) == 0.0


def test_ndcg_at_k_hand_computed() -> None:
    """Verify ndcg_at_k for perfect, imperfect, and zero-hit rankings."""
    assert ndcg_at_k([1, 2, 3], {1, 2, 3}, 3) == pytest.approx(1.0)
    assert ndcg_at_k([4, 5, 6], {1, 2}, 3) == 0.0

    # Ranked [99, 1, 2] with relevant {1, 2}: hits at ranks 2 and 3
    dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(4))
    idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert ndcg_at_k([99, 1, 2], {1, 2}, 3) == pytest.approx(dcg / idcg)


def test_mrr_hand_computed() -> None:
    """Verify mrr returns reciprocal rank of first hit or 0.0."""
    assert mrr([99, 88, 10, 20], {10, 20}) == pytest.approx(1 / 3)
    assert mrr([10, 20], {10}) == pytest.approx(1.0)
    assert mrr([99, 88], {10}) == 0.0


def test_run_eval_requires_real_labels(tmp_path: Path) -> None:
    """Verify missing labels.json raises FileNotFoundError with instructions."""
    missing = tmp_path / "labels.json"
    with pytest.raises(FileNotFoundError, match="eval.label_tool"):
        load_labels_or_fail(missing)


def test_format_results_markdown_notes_unlabelled() -> None:
    """Verify formatted report states that unlabelled jobs count as not relevant."""
    md = format_results_markdown(
        [("A. Semantic only", 0.2, 0.3, 0.25, 0.5)],
        total_labelled=25,
        eval_date="2026-12-16",
    )
    assert "Unlabelled jobs are counted as not relevant." in md
    assert "| A. Semantic only | 0.200 | 0.300 | 0.250 | 0.500 |" in md
