"""Unit tests for skill normalization, extraction, and overlap scoring."""

from app.nlp.skills import extract_skills, normalize, skill_overlap


def test_normalize_aliases_and_punctuation() -> None:
    """Verify aliases, casing, and outer punctuation normalize to canonical skill names."""
    assert normalize("JS") == "javascript"
    assert normalize("React.js,") == "react"
    assert normalize("psql") == "postgresql"
    assert normalize("C++") == "c++"
    assert normalize("nonexistent_skill_xyz") is None
    assert normalize("   ") is None


def test_extract_skills_special_tokens_and_boundaries() -> None:
    """Verify extraction handles C++, C#, Node.js, .NET without substring false positives."""
    text = (
        "Looking for a developer with C++, C#, Node.js, and .NET experience. "
        "Good communication and great teamwork are required."
    )
    found = extract_skills(text)
    assert "c++" in found
    assert "c#" in found
    assert "node.js" in found
    assert ".net" in found
    # "Good" and "great" must not trigger "go" or "r".
    assert "go" not in found
    assert "r" not in found
    # "C++" must not trigger standalone "c".
    assert "c" not in found


def test_extract_skills_single_letter_languages() -> None:
    """Verify standalone C and R are extracted when genuinely mentioned."""
    text = "Experience with R, Python, and C systems programming."
    found = extract_skills(text)
    assert "r" in found
    assert "python" in found
    assert "c" in found


def test_skill_overlap_maths() -> None:
    """Verify skill_overlap returns (score, matched, missing) accurately."""
    score, matched, missing = skill_overlap(
        ["python", "fastapi", "docker"],
        ["python", "postgresql", "fastapi", "kubernetes"],
    )
    assert score == 0.5
    assert matched == ["python", "fastapi"]
    assert missing == ["postgresql", "kubernetes"]

    assert skill_overlap(["python"], []) == (0.0, [], [])
