"""Unit tests for title-based seniority detection and seniority fit scoring."""

from app.nlp.seniority import from_title, seniority_fit


def test_from_title_rules() -> None:
    """Verify ordered regex rules map job titles to expected seniority levels."""
    assert from_title("Backend Engineer Intern") == "intern"
    assert from_title("Software Trainee") == "intern"
    assert from_title("Junior Python Developer") == "junior"
    assert from_title("Jr. Frontend Engineer") == "junior"
    assert from_title("Graduate Data Analyst") == "junior"
    assert from_title("Associate Product Manager") == "junior"
    assert from_title("Backend Software Engineer") == "mid"
    assert from_title("Senior Backend Engineer") == "senior"
    assert from_title("Sr. DevOps Engineer") == "senior"
    assert from_title("Lead Platform Engineer") == "lead"
    assert from_title("Principal Architect") == "lead"
    assert from_title("Staff Software Engineer") == "lead"
    assert from_title("Head of Engineering") == "lead"


def test_seniority_fit_distances() -> None:
    """Verify seniority_fit scores exact, adjacent, distant, and unknown pairs."""
    assert seniority_fit("mid", "mid") == 1.0
    assert seniority_fit("junior", "mid") == 0.6
    assert seniority_fit("senior", "mid") == 0.6
    assert seniority_fit("junior", "senior") == 0.2
    assert seniority_fit("intern", "senior") == 0.0
    assert seniority_fit("intern", "lead") == 0.0
    assert seniority_fit("unknown", "senior") == 0.5
    assert seniority_fit("mid", "unknown") == 0.5
