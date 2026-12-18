"""Evaluate three ranking configurations against human labels in eval/labels.json."""

import json
import sys
from datetime import date
from pathlib import Path

from app.config import get_settings
from app.db import close_pool, get_conn
from app.matching.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k
from app.matching.pipeline import match
from app.matching.rank import RankingWeights
from app.nlp.embeddings import embed
from app.repository import save_resume
from app.resume.profile import build_profile, resume_embedding_text
from eval.copilot_eval import run_copilot_eval

EVAL_DIR = Path(__file__).resolve().parent
PERSONAS_DIR = EVAL_DIR / "personas"
LABELS_PATH = EVAL_DIR / "labels.json"
RESULTS_PATH = EVAL_DIR / "results.md"


def load_labels_or_fail(path: Path = LABELS_PATH) -> dict[str, dict[str, int]]:
    """Load labels.json or raise FileNotFoundError with instructions."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run `python -m eval.label_tool` first to create real labels."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    total_labels = sum(len(v) for v in data.values() if isinstance(v, dict))
    if total_labels == 0:
        raise ValueError(
            f"{path} contains 0 labels. Run `python -m eval.label_tool` to label jobs first."
        )
    return {str(k): {str(jk): int(jv) for jk, jv in v.items()} for k, v in data.items()}


def format_results_markdown(
    rows: list[tuple[str, float, float, float, float]],
    total_labelled: int,
    eval_date: str | None = None,
) -> str:
    """Format evaluation metrics as a Markdown report."""
    today = eval_date or date.today().isoformat()
    lines = [
        "# Evaluation Results",
        "",
        f"- **Date:** {today}",
        f"- **Labelled (persona, job) pairs:** {total_labelled}",
        "- **Note:** Unlabelled jobs are counted as not relevant.",
        "",
        "| Configuration | Precision@5 | Recall@10 | NDCG@10 | MRR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, p5, r10, n10, mrr_val in rows:
        lines.append(f"| {name} | {p5:.3f} | {r10:.3f} | {n10:.3f} | {mrr_val:.3f} |")
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    labels_path: Path = LABELS_PATH,
    results_path: Path = RESULTS_PATH,
) -> str:
    """Run Configs A, B, and C over labelled personas and write eval/results.md."""
    labels = load_labels_or_fail(labels_path)
    settings = get_settings()

    configs = [
        (
            "A. Semantic only",
            RankingWeights(semantic=1.0, skills=0.0, seniority=0.0, recency=0.0),
            False,
        ),
        (
            "B. Hybrid",
            RankingWeights.from_settings(settings),
            False,
        ),
        (
            "C. Hybrid + LLM re-rank",
            RankingWeights.from_settings(settings),
            True,
        ),
    ]

    persona_files = sorted(PERSONAS_DIR.glob("*.txt"))
    scores: dict[str, list[tuple[float, float, float, float]]] = {
        name: [] for name, _, _ in configs
    }
    total_labelled = sum(len(v) for v in labels.values())

    with get_conn() as conn:
        for pfile in persona_files:
            persona_name = pfile.stem
            persona_labels = labels.get(persona_name, {})
            if not persona_labels:
                continue
            relevant_ids = {int(jid) for jid, val in persona_labels.items() if val == 1}

            raw_text = pfile.read_text(encoding="utf-8")
            profile = build_profile(raw_text)
            vec = embed([resume_embedding_text(profile)])[0].tolist()
            resume_id = save_resume(conn, raw_text, profile, embedding=vec)

            for cfg_name, weights, use_rerank in configs:
                matches = match(
                    conn,
                    resume_id,
                    settings=settings,
                    weights=weights,
                    use_llm_rerank=use_rerank,
                )
                ranked_ids = [m.job.id for m in matches if m.job.id is not None]
                scores[cfg_name].append(
                    (
                        precision_at_k(ranked_ids, relevant_ids, 5),
                        recall_at_k(ranked_ids, relevant_ids, 10),
                        ndcg_at_k(ranked_ids, relevant_ids, 10),
                        mrr(ranked_ids, relevant_ids),
                    )
                )

    summary_rows: list[tuple[str, float, float, float, float]] = []
    for cfg_name, _, _ in configs:
        vals = scores[cfg_name]
        n = len(vals) or 1
        summary_rows.append(
            (
                cfg_name,
                sum(v[0] for v in vals) / n,
                sum(v[1] for v in vals) / n,
                sum(v[2] for v in vals) / n,
                sum(v[3] for v in vals) / n,
            )
        )

    report = format_results_markdown(summary_rows, total_labelled=total_labelled)
    copilot_section = run_copilot_eval(output_path=None)
    full_report = report + "\n" + copilot_section
    results_path.write_text(full_report, encoding="utf-8")
    return full_report


def main() -> int:
    """CLI entrypoint for `python -m eval.run_eval`."""
    try:
        report = run_evaluation()
        print(report)
        return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"Cannot run evaluation: {exc}", file=sys.stderr)
        return 1
    finally:
        close_pool()


if __name__ == "__main__":
    raise SystemExit(main())
