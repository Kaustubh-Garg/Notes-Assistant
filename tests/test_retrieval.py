import pytest

from notes_assistant.config import Settings
from notes_assistant.indexing import index_notes
from notes_assistant.retrieval import (
    IndexNotReadyError,
    Retriever,
    reciprocal_rank_fusion,
    tokenize,
)

NOTES = {
    "cars.md": "An automobile needs fuel.",
    "errors.md": "Fix for code E4012 in the build.",
    "food.md": "Bread needs flour and water.",
}


class FakeEmbedder:
    """Stands in for Ollama: texts about the same topic get the same direction."""

    TOPICS = (("automobile", "car"), ("code", "build"), ("bread", "baking"))

    def _embed(self, text):
        text = text.lower()
        # The small constant keeps a text with no known topic from being all zeros.
        return [float(any(w in text for w in words)) + 0.01 for words in self.TOPICS]

    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        return self._embed(text)


@pytest.fixture
def settings(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    for name, text in NOTES.items():
        (notes / name).write_text(text)
    return Settings(_env_file=None, notes_dir=notes, db_dir=tmp_path / "db")


@pytest.fixture
def retriever(settings):
    index_notes(settings, FakeEmbedder())
    return Retriever(settings, FakeEmbedder())


def sources(results):
    return [result.chunk.source for result in results]


def test_rrf_scores_use_rank_only():
    merged = dict(reciprocal_rank_fusion([["a", "b"], ["b"]], k=60))

    assert merged["a"] == pytest.approx(1 / 61)
    assert merged["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_prefers_agreement_over_one_first_place():
    merged = reciprocal_rank_fusion([["a", "b"], ["c", "b"]])

    assert merged[0][0] == "b"


def test_tokenize_drops_stopwords_and_keeps_identifiers():
    assert tokenize("What is Q4_K_M?") == ["q4_k_m"]


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_finds_a_synonym(retriever, mode):
    # "car" appears in no note, so only the embeddings can match it.
    results = retriever.search("car", mode, top_k=1)

    assert sources(results) == ["cars.md"]
    assert results[0].chunk.text == NOTES["cars.md"]


def test_hybrid_finds_an_exact_term_that_vector_search_ranks_wrongly(retriever):
    # The embedder sees only "baking" here; E4012 means nothing to it.
    question = "E4012 while baking"

    assert sources(retriever.search(question, "vector", top_k=1)) == ["food.md"]
    assert sources(retriever.search(question, "hybrid", top_k=1)) == ["errors.md"]


def test_vector_score_is_cosine_similarity(retriever):
    assert retriever.search("car", "vector", top_k=1)[0].score == pytest.approx(1.0)


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_top_k_limits_results(retriever, mode):
    assert len(retriever.search("bread code", mode, top_k=2)) == 2
    assert len(retriever.search("bread code", mode, top_k=50)) == 3


@pytest.mark.parametrize("question", ["", "what is the"])
def test_hybrid_works_when_no_keyword_is_left(retriever, question):
    assert len(retriever.search(question, "hybrid", top_k=2)) == 2


def test_empty_index_returns_nothing(settings):
    for name in NOTES:
        (settings.notes_dir / name).unlink()
    index_notes(settings, FakeEmbedder())

    assert Retriever(settings, FakeEmbedder()).search("car", "hybrid", top_k=4) == []


def test_searching_before_indexing_is_a_clear_error(settings):
    with pytest.raises(IndexNotReadyError):
        Retriever(settings, FakeEmbedder())


def test_index_from_another_embedding_model_is_rejected(settings):
    index_notes(settings, FakeEmbedder())

    with pytest.raises(IndexNotReadyError):
        Retriever(settings.model_copy(update={"embed_model": "other"}), FakeEmbedder())


def test_note_indexed_after_loading_does_not_break_search(settings, retriever):
    (settings.notes_dir / "new.md").write_text("A new car.")
    index_notes(settings, FakeEmbedder())

    assert "new.md" not in sources(retriever.search("car", "vector", top_k=3))
