"""Turn text into vectors with a local Ollama model."""

import ollama

from notes_assistant.config import Settings

BATCH_SIZE = 32


class OllamaEmbedder:
    def __init__(self, settings: Settings) -> None:
        self._client = ollama.Client(host=settings.ollama_url)
        self._model = settings.embed_model
        # nomic models are trained with task prefixes; other models are not.
        is_nomic = "nomic-embed-text" in self._model
        self._document_prefix = "search_document: " if is_nomic else ""
        self._query_prefix = "search_query: " if is_nomic else ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self._document_prefix + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._query_prefix + text])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            response = self._client.embed(model=self._model, input=batch)
            vectors.extend(list(vector) for vector in response.embeddings)
        return vectors
