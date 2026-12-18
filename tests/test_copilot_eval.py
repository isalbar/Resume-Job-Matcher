"""Unit tests for Phase 15 Career Copilot evaluation and reproducible demo."""

from pathlib import Path

import numpy as np
import pytest

from app.models import EvidenceMap, RequirementEvidence
from eval.copilot_eval import (
    measure_evidence_grounding_rate,
    percentile,
    run_copilot_eval,
)
from eval.demo import run_demo


def test_percentile_calculations() -> None:
    """Verify percentile handles empty, single-element, median, and p95."""
    assert percentile([], 50) == 0.0
    assert percentile([12.5], 95) == 12.5
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == pytest.approx(38.5)


def test_measure_evidence_grounding_rate() -> None:
    """Verify grounding rate counts only verified resume quotes over supported/partial items."""
    ev_map = EvidenceMap(
        job_id=1,
        resume_hash="h",
        requirements=[
            RequirementEvidence(
                requirement="Python",
                status="supported",
                resume_quote="Built Python APIs",
            ),
            RequirementEvidence(
                requirement="Docker",
                status="partially_supported",
                resume_quote="invented quote not in resume",
            ),
            RequirementEvidence(
                requirement="Kubernetes",
                status="unverified",
                resume_quote=None,
            ),
        ],
    )
    rate = measure_evidence_grounding_rate([(ev_map, "Built Python APIs with FastAPI.")])
    assert rate == pytest.approx(0.5)


def test_run_copilot_eval_and_demo(monkeypatch, tmp_path: Path) -> None:
    """Verify run_copilot_eval and run_demo produce complete reports offline."""
    monkeypatch.setattr(
        "app.matching.simulator.embed",
        lambda texts: np.ones((len(texts), 384), dtype=np.float32),
    )

    out_path = tmp_path / "copilot_results.md"
    report = run_copilot_eval(output_path=out_path)
    assert out_path.is_file()
    assert "Evidence grounding rate:" in report
    assert "| evidence_map |" in report
    assert "| simulate |" in report

    demo_out = run_demo()
    assert "1) Top 3 Matches:" in demo_out
    assert "2) Evidence Map" in demo_out
    assert "3) Career Simulator (is_simulated=True):" in demo_out
    assert "4) Personalized Project Plan:" in demo_out
    assert "5) Interview Coach:" in demo_out
