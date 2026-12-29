from concurrent.futures import ThreadPoolExecutor

import pytest

from notes_assistant.config import Settings
from notes_assistant.indexing import COLLECTION, index_notes, open_database


class FakeEmbedder:
    """Records what it was asked to embed, so tests don't need Ollama."""

    def __init__(self):
        self.texts = []

    def embed_documents(self, texts):
        self.texts.extend(texts)
        return [[float(len(text)), 1.0] for text in texts]


@pytest.fixture
def settings(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("# A\nalpha")
    (notes / "b.md").write_text("# B\nbeta")
    return Settings(_env_file=None, notes_dir=notes, db_dir=tmp_path / "db")


def run(settings):
    """Index once and return (report, texts that were embedded)."""
    embedder = FakeEmbedder()
    return index_notes(settings, embedder), embedder.texts


def stored_texts(settings):
    collection = open_database(settings.db_dir).get_collection(
        COLLECTION, embedding_function=None
    )
    return sorted(collection.get()["documents"])


def test_second_run_embeds_nothing(settings):
    first, _ = run(settings)
    second, embedded = run(settings)

    assert (first.added, first.total_chunks) == (2, 2)
    assert (second.unchanged, second.added, second.updated) == (2, 0, 0)
    assert embedded == []


def test_only_the_changed_note_is_embedded_and_old_chunks_go(settings):
    (settings.notes_dir / "a.md").write_text("# A\nalpha\n## More\nextra")
    run(settings)
    (settings.notes_dir / "a.md").write_text("# A\nnew alpha")
    report, embedded = run(settings)

    assert (report.updated, report.unchanged) == (1, 1)
    assert embedded == ["a > A\n\nnew alpha"]
    assert stored_texts(settings) == ["beta", "new alpha"]


@pytest.mark.parametrize("deleted", [True, False], ids=["deleted", "emptied"])
def test_deleted_or_emptied_note_is_removed(settings, deleted):
    run(settings)
    note = settings.notes_dir / "b.md"
    note.unlink() if deleted else note.write_text("")
    report, embedded = run(settings)

    assert report.removed == 1
    assert embedded == []
    assert stored_texts(settings) == ["alpha"]


@pytest.mark.parametrize("change", [{"chunk_size": 500}, {"embed_model": "other"}])
def test_changing_index_settings_embeds_everything_again(settings, change):
    run(settings)
    _, embedded = run(settings.model_copy(update=change))

    assert len(embedded) == 2
    assert stored_texts(settings) == ["alpha", "beta"]


def test_missing_folder_is_an_error_and_keeps_the_index(settings):
    run(settings)
    missing = settings.model_copy(update={"notes_dir": settings.notes_dir / "typo"})

    with pytest.raises(FileNotFoundError):
        run(missing)
    assert stored_texts(settings) == ["alpha", "beta"]


def test_hidden_folders_are_skipped(settings):
    trash = settings.notes_dir / ".trash"
    trash.mkdir()
    (trash / "old.md").write_text("deleted note")

    assert run(settings)[0].added == 2


def test_failed_embedding_keeps_the_old_version(settings):
    run(settings)
    (settings.notes_dir / "a.md").write_text("# A\nnew alpha")

    class BrokenEmbedder:
        def embed_documents(self, texts):
            raise ConnectionError

    with pytest.raises(ConnectionError):
        index_notes(settings, BrokenEmbedder())
    assert stored_texts(settings) == ["alpha", "beta"]


def test_database_can_be_opened_by_several_threads_at_once(tmp_path):
    for attempt in range(5):
        path = tmp_path / str(attempt)
        with ThreadPoolExecutor(8) as pool:
            clients = list(pool.map(open_database, [path] * 8))
        assert all(client.count_collections() == 0 for client in clients)
