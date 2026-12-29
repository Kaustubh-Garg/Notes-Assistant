"""Keep the vector database in sync with the notes folder."""

import hashlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from threading import Lock

import chromadb
from chromadb.errors import NotFoundError

from notes_assistant.chunking import chunk_markdown
from notes_assistant.config import Settings
from notes_assistant.embeddings import OllamaEmbedder

COLLECTION = "notes"
# Increase when the chunking logic changes, to re-index every note.
CHUNKER_VERSION = 1


@dataclass
class IndexReport:
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    total_chunks: int = 0


_open_lock = Lock()


def open_database(db_dir: Path) -> chromadb.ClientAPI:
    # Chroma fails if two threads open the same database at the same moment.
    with _open_lock:
        return _create_client(str(db_dir.resolve()))


@cache
def _create_client(path: str) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=path, settings=chromadb.Settings(anonymized_telemetry=False)
    )


def index_notes(settings: Settings, embedder: OllamaEmbedder) -> IndexReport:
    """Embed new and changed notes, and remove notes that no longer exist."""
    # Otherwise a mistyped or unmounted folder would empty the database.
    if not settings.notes_dir.is_dir():
        raise FileNotFoundError(f"Notes folder not found: {settings.notes_dir}")

    collection = _open_collection(settings)
    stored = {
        metadata["source"]: metadata["note_hash"]
        for metadata in collection.get(include=["metadatas"])["metadatas"]
    }
    report = IndexReport()
    current = set()

    for path in _find_notes(settings.notes_dir):
        source = path.relative_to(settings.notes_dir).as_posix()
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        chunks = chunk_markdown(text, source, settings.chunk_size)
        if not chunks:
            continue
        current.add(source)

        note_hash = _hash_note(text, settings.chunk_size)
        if stored.get(source) == note_hash:
            report.unchanged += 1
            continue

        # Embed before deleting, so a failure keeps the old version.
        vectors = embedder.embed_documents([chunk.content for chunk in chunks])
        if source in stored:
            collection.delete(where={"source": source})
            report.updated += 1
        else:
            report.added += 1
        collection.add(
            ids=[f"{source}#{chunk.position}" for chunk in chunks],
            embeddings=vectors,
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {
                    "source": source,
                    "heading": chunk.heading,
                    "position": chunk.position,
                    "note_hash": note_hash,
                }
                for chunk in chunks
            ],
        )

    for source in stored.keys() - current:
        collection.delete(where={"source": source})
        report.removed += 1

    report.total_chunks = collection.count()
    return report


def _open_collection(settings: Settings) -> chromadb.Collection:
    """Open the collection, starting again if the embedding model has changed.

    Vectors from different models cannot be compared, so they must not mix.
    """
    database = open_database(settings.db_dir)
    try:
        collection = database.get_collection(COLLECTION, embedding_function=None)
        if collection.metadata["embed_model"] == settings.embed_model:
            return collection
        database.delete_collection(COLLECTION)
    except NotFoundError:
        pass
    return database.create_collection(
        COLLECTION,
        embedding_function=None,
        metadata={"embed_model": settings.embed_model},
        configuration={"hnsw": {"space": "cosine"}},
    )


def _find_notes(notes_dir: Path) -> list[Path]:
    """All Markdown files, skipping hidden folders such as .obsidian and .trash."""
    return sorted(
        path
        for path in notes_dir.rglob("*.md")
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(notes_dir).parts)
    )


def _hash_note(text: str, chunk_size: int) -> str:
    """Changes when the note, or the way it would be chunked, changes."""
    return hashlib.sha256(f"{CHUNKER_VERSION}:{chunk_size}:{text}".encode()).hexdigest()
