"""Interactive CLI tool for labelling persona match relevance into eval/labels.json."""

import json
from pathlib import Path

from app.config import get_settings
from app.db import close_pool, get_conn
from app.matching.pipeline import match
from app.matching.rank import RankingWeights
from app.models import Match
from app.nlp.embeddings import embed
from app.repository import save_resume
from app.resume.profile import build_profile, resume_embedding_text

PERSONAS_DIR = Path(__file__).resolve().parent / "personas"
LABELS_PATH = Path(__file__).resolve().parent / "labels.json"


def load_labels(path: Path = LABELS_PATH) -> dict[str, dict[str, int]]:
    """Load existing relevance labels from disk, or return an empty mapping."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): {str(jk): int(jv) for jk, jv in v.items()} for k, v in data.items()}


def save_labels(labels: dict[str, dict[str, int]], path: Path = LABELS_PATH) -> None:
    """Persist relevance labels atomically to disk."""
    path.write_text(json.dumps(labels, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _union_top_10(conn, resume_id: int) -> list[Match]:
    """Run Configs A, B, and C and return the deduplicated union of their top-10 matches."""
    settings = get_settings()
    sem_only = RankingWeights(semantic=1.0, skills=0.0, seniority=0.0, recency=0.0)
    hybrid = RankingWeights.from_settings(settings)

    runs = [
        match(conn, resume_id, settings=settings, weights=sem_only)[:10],
        match(conn, resume_id, settings=settings, weights=hybrid)[:10],
        match(conn, resume_id, settings=settings, weights=hybrid, use_llm_rerank=True)[:10],
    ]
    seen: set[int] = set()
    union: list[Match] = []
    for batch in runs:
        for m in batch:
            if m.job.id is not None and m.job.id not in seen:
                seen.add(m.job.id)
                union.append(m)
    return union


def main() -> int:
    """Prompt the user to label unlabelled top-10 candidates per synthetic persona."""
    persona_files = sorted(PERSONAS_DIR.glob("*.txt"))
    if not persona_files:
        print(f"No persona files found in {PERSONAS_DIR}.")
        return 1

    labels = load_labels()
    try:
        with get_conn() as conn:
            for pfile in persona_files:
                persona_name = pfile.stem
                persona_labels = labels.setdefault(persona_name, {})
                raw_text = pfile.read_text(encoding="utf-8")
                profile = build_profile(raw_text)
                vec = embed([resume_embedding_text(profile)])[0].tolist()
                resume_id = save_resume(conn, raw_text, profile, embedding=vec)

                candidates = _union_top_10(conn, resume_id)
                pending = [m for m in candidates if str(m.job.id) not in persona_labels]
                print(
                    f"\n=== Persona: {persona_name} ({profile.headline}) | "
                    f"{len(pending)} unlabelled of {len(candidates)} ==="
                )

                for m in pending:
                    jid = str(m.job.id)
                    print("-" * 70)
                    print(
                        f"Job #{jid}: {m.job.title} @ {m.job.company} "
                        f"[{m.job.location or 'Remote'} | {m.job.seniority}]"
                    )
                    print(f"Skills: {', '.join(m.job.skills)}")
                    print(m.job.description[:500])
                    while True:
                        ans = input("Relevant? [y=yes / n=no / s=skip / q=quit]: ").strip().lower()
                        if ans == "y":
                            persona_labels[jid] = 1
                            save_labels(labels)
                            break
                        if ans == "n":
                            persona_labels[jid] = 0
                            save_labels(labels)
                            break
                        if ans == "s":
                            break
                        if ans == "q":
                            save_labels(labels)
                            print(f"Saved progress to {LABELS_PATH}.")
                            return 0
                        print("Please enter y, n, s, or q.")
        save_labels(labels)
        print(f"\nAll done! Labels saved to {LABELS_PATH}.")
        return 0
    finally:
        close_pool()


if __name__ == "__main__":
    raise SystemExit(main())
