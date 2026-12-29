# notes-assistant

Ask questions about a folder of Markdown notes and get answers that name their source notes. Everything runs locally with [Ollama](https://ollama.com), so the notes never leave your computer.

![The web page answering a question from the sample notes](docs/screenshot.png)

## Features

- **Two search modes:** vector search, or hybrid search that merges BM25 and vector results with reciprocal rank fusion.
- **Sources and refusals:** answers name the notes they came from, and the app says "I don't know" when the notes don't cover a question.
- **Incremental indexing:** only new and changed notes are embedded again, and deleted notes are removed.
- **Three ways to use it:** command line, HTTP API and a small web page.
- **Built-in evaluation:** 20 questions on the included sample notes, with a sheet for grading answers by hand.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/download).

```bash
git clone https://github.com/Kaustubh-Garg/Notes-Assistant.git
cd Notes-Assistant
uv sync

ollama pull llama3.2:3b
ollama pull nomic-embed-text

uv run notes-assistant index
uv run notes-assistant ask "What is early stopping?"
```

This uses the notes in `sample_notes/`. To use your own, copy `.env.example` to `.env`, set `NOTES_DIR`, and run `index` again. Your notes are only read, never changed.

### Commands

| Command | What it does |
|---|---|
| `notes-assistant index` | Index new, changed and deleted notes |
| `notes-assistant ask "..."` | Answer a question. Options: `--mode vector\|hybrid`, `--verbose` |
| `notes-assistant eval` | Run the evaluation on the sample notes |
| `notes-assistant grade <file.csv>` | Total the hand grades in an answers sheet |

### Web page and API

```bash
uv run uvicorn --factory notes_assistant.api:create_app
```

Open http://localhost:8000 for the web page, or http://localhost:8000/docs to try the API.

| Endpoint | What it does |
|---|---|
| `GET /health` | Check that Ollama can be reached |
| `POST /index` | Update the index |
| `POST /query` | Answer `{"question": "...", "mode": "hybrid"}` |

The API has no login and is meant for local use only.

## How it works

```mermaid
flowchart LR
    notes[Markdown notes] --> chunk[Split by heading, then size]
    chunk --> embed[Embed changed notes]
    embed --> db[(ChromaDB)]
    question[Question] --> vector[Vector search]
    question --> bm25[BM25 search]
    db --> vector
    db --> bm25
    vector --> rrf[Rank fusion]
    bm25 --> rrf
    rrf --> answer[Answer from the top 8 chunks]
    answer --> check[Check the reply]
    check --> result[Answer with sources, or I don't know]
```

Design choices:

- **Chunks follow headings**, so each stays on one topic. The note title and heading path are added to the searchable text.
- **Fusion uses ranks, not scores**, because BM25 scores and cosine similarities are on different scales.
- **The model picks excerpt numbers, not file names**, so it cannot name a note that doesn't exist.
- **A second model call checks each reply**, because small models often give an unrelated answer instead of refusing.

| Module | Role |
|---|---|
| `config.py` | Settings from `.env` |
| `chunking.py` | Heading-aware splitting |
| `embeddings.py` | Embeddings from Ollama |
| `indexing.py` | Incremental sync with ChromaDB |
| `retrieval.py` | Vector and hybrid search |
| `generation.py` | Answers, sources and refusals |
| `evaluation.py` | Metrics and hand grading |
| `api.py`, `cli.py` | Web page, API and command line |

## Evaluation

The [question set](evals/questions.json) has 16 questions the sample notes answer and 4 they don't. A retrieval hit means the section containing the answer was found, not just the right note.

Results with `llama3.2:3b` and `nomic-embed-text`:

| Metric | Vector, first version | Vector, current | Hybrid, first version | Hybrid, current |
|---|---|---|---|---|
| Hit rate@4 | 16/16 | 16/16 | 16/16 | 16/16 |
| MRR | 1.000 | 1.000 | 1.000 | 1.000 |
| Unanswerable questions refused | 2/4 | 3/4 | 2/4 | 4/4 |
| Answerable questions wrongly refused | 1/16 | 2/16 | 3/16 | 3/16 |
| Answered questions naming the right note | 14/15 | 13/14 | 13/13 | 12/13 |

The current version gives the model 8 chunks instead of 4, asks for fuller answers and adds the reply check.

What this shows:

- **Retrieval is not the bottleneck here.** Both modes put the right section first every time, so this set is too easy to show which one is better.
- **The current version refuses more of the questions it should**, but still refuses some it could answer. Two of the three that hybrid refuses are yes/no questions.
- **The set is small.** One question moves a score by 6 points, or 25 for the unanswerable ones, so small differences may be chance.
- **It is not a fully unseen test.** Prompts were tuned on other questions, but one change was rejected after it lowered these scores.

The metrics above are automatic and do not measure whether answers are correct. For that, `eval` saves every answer next to a reference answer in a CSV. Fill in the `correct` column with `y` or `n`, then run `grade`. The saved runs are in [evals/results](evals/results).

## Limitations

- The 3B chat model can give wrong or incomplete answers, so check the source note. Yes/no questions are the weakest.
- Only Markdown text is indexed, not images or PDFs.
- Keyword search has no stemming: "chunk" and "chunks" are different words to it.
- The keyword index is held in memory, which suits thousands of chunks rather than millions.

## Tests

```bash
uv run pytest
```

The tests use fake models, so Ollama does not need to be running.
