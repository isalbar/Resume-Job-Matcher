"""Unit tests for SQL filter building and candidate retrieval."""

from datetime import UTC, datetime

from app.matching.retrieve import retrieve_candidates
from app.models import Preferences
from app.repository import build_search_query


def test_build_search_query_defaults() -> None:
    """Verify baseline SQL query filters active embedded jobs and orders by cosine distance."""
    vec = [0.1, 0.2, 0.3]
    sql, params = build_search_query(vec, filters=None, k=50)
    assert "is_active = TRUE" in sql
    assert "embedding IS NOT NULL" in sql
    assert "ORDER BY embedding <=> %s::vector" in sql
    assert "LIMIT %s" in sql
    assert params[0].startswith("[0.1")
    assert params[-1] == 50


def test_build_search_query_all_hard_filters() -> None:
    """Verify all Preferences hard filters and never_job feedback exclusion are included."""
    prefs = Preferences(
        resume_id=7,
        remote_only=True,
        locations=["India", "USA"],
        never_keywords=["sales", "unpaid"],
        never_companies=["BadCorp"],
        min_seniority="mid",
        max_seniority="senior",
    )
    sql, params = build_search_query([0.0] * 3, filters=prefs, k=200)

    assert "is_remote = TRUE" in sql
    assert "location ILIKE ANY(%s)" in sql
    assert ["%India%", "%USA%", "%worldwide%", "%anywhere%"] in params
    assert sql.count("NOT (title ILIKE %s OR description ILIKE %s)") == 2
    assert "%sales%" in params
    assert "%unpaid%" in params
    assert "NOT (LOWER(company) = ANY(%s))" in sql
    assert ["badcorp"] in params
    assert "seniority = ANY(%s)" in sql
    assert ["mid", "senior"] in params
    assert "f.signal = 'never_job'" in sql
    assert 7 in params


class _FakeCursor:
    def __init__(self, rows: list[tuple]) -> None:
        self._rows = rows

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: list) -> None:
        self.last_sql = sql
        self.last_params = params

    def fetchall(self) -> list[tuple]:
        return self._rows


class _FakeConn:
    def __init__(self, rows: list[tuple]) -> None:
        self._rows = rows

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._rows)


def test_retrieve_candidates_maps_rows() -> None:
    """Verify retrieve_candidates maps SQL rows into (Job, similarity) tuples."""
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    fake_rows = [
        (
            101,
            "seed",
            "seed-001",
            "Backend Engineer",
            "Acme",
            "Worldwide",
            True,
            "mid",
            ["python", "postgresql"],
            "Build APIs",
            "https://example.invalid/1",
            now,
            "hash123",
            0.875,
        )
    ]
    conn = _FakeConn(fake_rows)
    results = retrieve_candidates(conn, [0.1] * 384, filters=Preferences(), k=10)
    assert len(results) == 1
    job, sim = results[0]
    assert job.id == 101
    assert job.title == "Backend Engineer"
    assert job.skills == ["python", "postgresql"]
    assert sim == 0.875
