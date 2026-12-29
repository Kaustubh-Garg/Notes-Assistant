"""Measure retrieval and answers on the sample notes, and total hand grades.

Always uses sample_notes/ and its own database, never the configured notes
folder, so private notes cannot end up in the saved results.
"""

import csv
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import get_args

from pydantic import BaseModel

from notes_assistant.config import RetrievalMode, Settings
from notes_assistant.embeddings import OllamaEmbedder
from notes_assistant.generation import Answer, GenerationError, Generator
from notes_assistant.indexing import index_notes
from notes_assistant.retrieval import Retriever, SearchResult

QUESTIONS_FILE = Path("evals/questions.json")
RESULTS_DIR = Path("evals/results")
SAMPLE_NOTES = Path("sample_notes")
EVAL_DB = Path(".chroma-eval")
HIT_K = 4  # retrieval metrics look at this many results, whatever TOP_K is

UNANSWERABLE = "I don't know"
CSV_COLUMNS = [
    "question_id",
    "mode",
    "question",
    "reference_answer",
    "generated_answer",
    "sources",
    "correct",
    "failure_reason",
]


class GradingError(Exception):
    """The grading CSV cannot be totalled."""


class Question(BaseModel):
    id: int
    question: str
    reference_answer: str
    relevant_sections: list[str]  # "note.md#Heading"; empty when unanswerable


@dataclass(frozen=True)
class Outcome:
    question: Question
    results: list[SearchResult]
    answer: Answer


def load_questions(path: Path = QUESTIONS_FILE) -> list[Question]:
    return [Question(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


def run_eval(settings: Settings) -> tuple[dict, Path, Path]:
    """Run every question in every mode. Returns (summary, json path, csv path)."""
    settings = settings.model_copy(
        update={"notes_dir": SAMPLE_NOTES, "db_dir": EVAL_DB}
    )
    questions = load_questions()
    embedder = OllamaEmbedder(settings)
    index_notes(settings, embedder)
    retriever = Retriever(settings, embedder)
    generator = Generator(settings)

    outcomes = {}
    for mode in get_args(RetrievalMode):
        found = [retriever.search(q.question, mode, settings.top_k) for q in questions]
        outcomes[mode] = [
            Outcome(question, results, _answer(generator, question, results))
            for question, results in zip(questions, found)
        ]

    now = datetime.now()
    summary = {
        "run_at": now.isoformat(timespec="seconds"),
        "chat_model": settings.chat_model,
        "embed_model": settings.embed_model,
        "chunk_size": settings.chunk_size,
        "top_k": settings.top_k,
        "metrics": {mode: compute_metrics(rows) for mode, rows in outcomes.items()},
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Timestamped, so a new run never overwrites a graded file.
    name = now.strftime("%Y-%m-%d_%H%M%S")
    json_path = RESULTS_DIR / f"{name}_metrics.json"
    csv_path = RESULTS_DIR / f"{name}_answers.csv"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_answers(outcomes, csv_path)
    return summary, json_path, csv_path


def _answer(generator: Generator, question: Question, results) -> Answer:
    try:
        return generator.answer(question.question, results)
    except GenerationError as error:
        return Answer(f"[error] {error}", sources=[], refused=False)


def section_rank(results: list[SearchResult], relevant: list[str]) -> int | None:
    """Position of the first relevant section in the top HIT_K, counted from 1."""
    for rank, result in enumerate(results[:HIT_K], start=1):
        heading = result.chunk.heading.split(" > ")[-1]
        if f"{result.chunk.source}#{heading}" in relevant:
            return rank
    return None


def compute_metrics(outcomes: list[Outcome]) -> dict:
    """Each metric is stored with its counts, since the question set is small."""
    answerable = [o for o in outcomes if o.question.relevant_sections]
    unanswerable = [o for o in outcomes if not o.question.relevant_sections]
    answered = [o for o in answerable if not o.answer.refused]
    ranks = [section_rank(o.results, o.question.relevant_sections) for o in answerable]

    return {
        "hit_rate@4": _share(sum(rank is not None for rank in ranks), len(ranks)),
        "mrr@4": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 3),
        "refusal_accuracy": _share(
            sum(o.answer.refused for o in unanswerable), len(unanswerable)
        ),
        "wrong_refusals": _share(len(answerable) - len(answered), len(answerable)),
        "source_accuracy": _share(sum(map(_names_right_note, answered)), len(answered)),
    }


def _names_right_note(outcome: Outcome) -> bool:
    expected = {s.split("#")[0] for s in outcome.question.relevant_sections}
    return bool(expected & set(outcome.answer.sources))


def _share(count: int, total: int) -> dict:
    return {
        "value": round(count / total, 3) if total else None,
        "count": count,
        "total": total,
    }


def write_answers(outcomes: dict[str, list[Outcome]], path: Path) -> None:
    """Write the grading sheet, with both modes of a question next to each other."""
    rows = [(o, mode) for mode, items in outcomes.items() for o in items]
    rows.sort(key=lambda row: row[0].question.id)
    # utf-8-sig lets Excel recognise the encoding.
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)
        for o, mode in rows:
            q = o.question
            sources = "; ".join(o.answer.sources)
            writer.writerow(
                [
                    q.id,
                    mode,
                    q.question,
                    q.reference_answer,
                    o.answer.text,
                    sources,
                    "",
                    "",
                ]
            )


def total_grades(path: Path) -> dict[str, dict]:
    """Total the hand grades per mode. Blank grades are counted as ungraded."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if missing := set(CSV_COLUMNS) - set(reader.fieldnames or []):
            raise GradingError(f"Missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    totals: dict[str, dict] = {}
    for number, row in enumerate(rows, start=2):  # row 1 is the header
        grade = (row["correct"] or "").strip().lower()
        if grade not in ("y", "n", ""):
            raise GradingError(f"Row {number}: 'correct' must be y or n, not '{grade}'")
        total = totals.setdefault(
            row["mode"],
            {
                "answerable": Counter(),
                "unanswerable": Counter(),
                "failure_reasons": Counter(),
            },
        )
        is_covered = row["reference_answer"] != UNANSWERABLE
        total["answerable" if is_covered else "unanswerable"][grade or "ungraded"] += 1
        if grade == "n":
            reason = (row["failure_reason"] or "").strip() or "no reason given"
            total["failure_reasons"][reason] += 1
    return totals
