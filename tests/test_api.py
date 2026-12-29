from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from notes_assistant import api
from notes_assistant.config import Settings
from notes_assistant.generation import Answer


class FakeEmbedder:
    def __init__(self, settings):
        pass

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class FakeGenerator:
    """Answers with the names of the notes it was given."""

    def __init__(self, settings):
        pass

    def answer(self, question, results):
        if question == "ollama down":
            raise ConnectionError
        sources = sorted(result.chunk.source for result in results)
        return Answer("text", sources=sources, refused=False)


@pytest.fixture
def notes(tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "a.md").write_text("alpha")
    return folder


@pytest.fixture
def client(notes, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OllamaEmbedder", FakeEmbedder)
    monkeypatch.setattr(api, "Generator", FakeGenerator)
    settings = Settings(_env_file=None, notes_dir=notes, db_dir=tmp_path / "db")
    return TestClient(api.create_app(settings), base_url="http://localhost")


def test_query_before_index_is_a_conflict(client):
    assert client.post("/query", json={"question": "hi"}).status_code == 409


def test_query_sees_notes_added_by_a_later_index(client, notes):
    client.post("/index")
    before = client.post("/query", json={"question": "hi"}).json()
    (notes / "b.md").write_text("beta")
    report = client.post("/index").json()
    after = client.post("/query", json={"question": "hi", "mode": "vector"}).json()

    assert (before["sources"], before["mode"]) == (["a.md"], "hybrid")
    assert (report["added"], report["unchanged"]) == (1, 1)
    assert (after["sources"], after["mode"]) == (["a.md", "b.md"], "vector")


@pytest.mark.parametrize(
    "body", [{}, {"question": "  "}, {"question": "hi", "mode": "magic"}]
)
def test_invalid_requests_are_rejected(client, body):
    assert client.post("/query", json=body).status_code == 422


def test_ollama_being_down_is_reported_as_unavailable(client):
    client.post("/index")

    assert client.post("/query", json={"question": "ollama down"}).status_code == 503


def test_requests_for_another_host_are_rejected(client):
    response = client.post("/index", headers={"host": "evil.example"})

    assert response.status_code == 400


def test_web_page_is_served(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "Ask your notes" in response.text


def test_health_names_the_notes_folder(client, monkeypatch):
    fake = SimpleNamespace(list=lambda: [])
    monkeypatch.setattr(api.ollama, "Client", lambda **kwargs: fake)

    assert client.get("/health").json() == {"status": "ok", "notes_folder": "notes"}
