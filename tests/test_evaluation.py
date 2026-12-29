import csv
from pathlib import Path

import pytest

from notes_assistant.chunking import Chunk, chunk_markdown
from notes_assistant.evaluation import (
    UNANSWERABLE,
    GradingError,
    Outcome,
    Question,
    compute_metrics,
    load_questions,
    total_grades,
    write_answers,
)
from notes_assistant.generation import Answer
from notes_assistant.retrieval import SearchResult

ROOT = Path(__file__).parent.parent


def outcome(id_, relevant, retrieved, sources=(), refused=False):
    reference = "yes" if relevant else UNANSWERABLE
    return Outcome(
        Question(
            id=id_, question="q", reference_answer=reference, relevant_sections=relevant
        ),
        [SearchResult(Chunk(s, f"Title > {h}", "text", 0), 1.0) for s, h in retrieved],
        Answer("an answer", sources=list(sources), refused=refused),
    )


OUTCOMES = [
    outcome(1, ["a.md#One"], [("a.md", "One")], sources=["a.md"]),  # rank 1
    outcome(2, ["a.md#One"], [("a.md", "Two"), ("a.md", "One")], sources=["b.md"]),
    outcome(3, ["a.md#One"], [("b.md", "One")], refused=True),  # not found
    outcome(4, [], [("b.md", "One")], refused=True),
    outcome(5, [], [("b.md", "One")], sources=["b.md"]),
]


def test_metrics():
    metrics = compute_metrics(OUTCOMES)

    assert metrics["hit_rate@4"] == {"value": 0.667, "count": 2, "total": 3}
    assert metrics["mrr@4"] == pytest.approx((1 + 1 / 2 + 0) / 3)
    assert metrics["refusal_accuracy"]["value"] == 0.5
    assert metrics["wrong_refusals"] == {"value": 0.333, "count": 1, "total": 3}
    assert metrics["source_accuracy"] == {"value": 0.5, "count": 1, "total": 2}


def grade_sheet(tmp_path, grades):
    """Write a sheet for one mode, then fill in (correct, failure_reason) pairs."""
    path = tmp_path / "answers.csv"
    write_answers({"hybrid": OUTCOMES}, path)
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    for row, grade in zip(rows[1:], grades):
        row[-2:] = grade
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows(rows)
    return path


def test_grades_are_totalled_and_blanks_are_not_counted_as_wrong(tmp_path):
    grades = [("y", ""), ("N ", "wrong_answer"), ("", ""), ("y", ""), ("n", "")]
    total = total_grades(grade_sheet(tmp_path, grades))["hybrid"]

    assert total["answerable"] == {"y": 1, "n": 1, "ungraded": 1}
    assert total["unanswerable"] == {"y": 1, "n": 1}
    assert total["failure_reasons"] == {"wrong_answer": 1, "no reason given": 1}


def test_unknown_grade_names_the_row(tmp_path):
    with pytest.raises(GradingError, match="Row 3"):
        total_grades(grade_sheet(tmp_path, [("y", ""), ("maybe", "")]))


def test_question_file_matches_the_sample_notes():
    notes = ROOT / "sample_notes"
    sections = {
        f"{chunk.source}#{chunk.heading.split(' > ')[-1]}"
        for path in notes.rglob("*.md")
        for chunk in chunk_markdown(
            path.read_text(encoding="utf-8"), path.relative_to(notes).as_posix(), 1200
        )
    }
    questions = load_questions(ROOT / "evals/questions.json")

    assert len(questions) == 20
    assert sum(not q.relevant_sections for q in questions) == 4
    for question in questions:
        assert set(question.relevant_sections) <= sections
        is_unanswerable = question.reference_answer == UNANSWERABLE
        assert is_unanswerable == (not question.relevant_sections)
