"""Command line: notes-assistant index | ask | eval | grade."""

import argparse
import sys
from pathlib import Path
from typing import get_args

import ollama
from pydantic import ValidationError

from notes_assistant.config import RetrievalMode, Settings
from notes_assistant.embeddings import OllamaEmbedder
from notes_assistant.evaluation import GradingError, run_eval, total_grades
from notes_assistant.generation import GenerationError, Generator
from notes_assistant.indexing import index_notes
from notes_assistant.retrieval import IndexNotReadyError, Retriever


def main() -> None:
    args = _build_parser().parse_args()
    try:
        args.run(Settings(), args)
    except ValidationError as error:
        problems = [f"{e['loc'][0]}: {e['msg']}" for e in error.errors()]
        sys.exit("Invalid setting. " + "; ".join(problems))
    except ConnectionError:
        sys.exit("Cannot reach Ollama. Is it running, and is OLLAMA_URL correct?")
    except ollama.ResponseError as error:
        sys.exit(f"Ollama error: {error.error}")
    except (
        FileNotFoundError,
        IndexNotReadyError,
        GenerationError,
        GradingError,
    ) as error:
        sys.exit(str(error))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="notes-assistant",
        description="Answer questions from a folder of Markdown notes.",
    )
    commands = parser.add_subparsers(required=True, metavar="command")

    index = commands.add_parser("index", help="index new, changed and deleted notes")
    index.set_defaults(run=_index)

    ask = commands.add_parser("ask", help="ask a question about the notes")
    ask.add_argument("question")
    ask.add_argument(
        "--mode",
        choices=get_args(RetrievalMode),
        help="retrieval mode (default: RETRIEVAL_MODE from the settings)",
    )
    ask.add_argument(
        "--verbose", action="store_true", help="also list the chunks that were found"
    )
    ask.set_defaults(run=_ask)

    evaluate = commands.add_parser("eval", help="evaluate on the sample notes")
    evaluate.set_defaults(run=_eval)

    grade = commands.add_parser("grade", help="total the grades in an answers CSV")
    grade.add_argument("file", type=Path)
    grade.set_defaults(run=_grade)
    return parser


def _index(settings: Settings, args: argparse.Namespace) -> None:
    print(f"Indexing {settings.notes_dir} ...", flush=True)
    report = index_notes(settings, OllamaEmbedder(settings))
    print(
        f"Added {report.added}, updated {report.updated}, removed {report.removed}, "
        f"unchanged {report.unchanged}. Total chunks: {report.total_chunks}."
    )


def _ask(settings: Settings, args: argparse.Namespace) -> None:
    retriever = Retriever(settings, OllamaEmbedder(settings))
    results = retriever.search(
        args.question, args.mode or settings.retrieval_mode, settings.top_k
    )
    if args.verbose:
        print("Chunks found, best first:")
        for result in results:
            print(f"  - {result.chunk.source} | {result.chunk.heading}")
        print()
    answer = Generator(settings).answer(args.question, results)
    print(answer.text)
    if answer.refused:
        print(f"Notes folder searched: {settings.notes_dir}")
    if answer.sources:
        print("\nSources:")
        for source in answer.sources:
            print(f"  - {source}")


def _eval(settings: Settings, args: argparse.Namespace) -> None:
    print("Running the eval on sample_notes ...", flush=True)
    summary, json_path, csv_path = run_eval(settings)
    metrics = summary["metrics"]
    print(f"\n{'':18}" + "".join(f"{mode:>16}" for mode in metrics))
    for name in next(iter(metrics.values())):
        cells = [_format_metric(values[name]) for values in metrics.values()]
        print(f"{name:18}" + "".join(f"{cell:>16}" for cell in cells))
    print(f"\nMetrics: {json_path}\nAnswers to grade: {csv_path}")


def _format_metric(value: float | dict) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    if value["value"] is None:
        return "n/a"
    return f"{value['value']:.0%} ({value['count']}/{value['total']})"


def _grade(settings: Settings, args: argparse.Namespace) -> None:
    for mode, total in total_grades(args.file).items():
        print(f"{mode}")
        for group in ("answerable", "unanswerable"):
            counts = total[group]
            graded = counts["y"] + counts["n"]
            share = f" ({counts['y'] / graded:.0%})" if graded else ""
            print(f"  {group}: {counts['y']}/{graded} correct{share}", end="")
            print(f", {counts['ungraded']} ungraded" if counts["ungraded"] else "")
        for reason, count in total["failure_reasons"].most_common():
            print(f"    {reason}: {count}")
