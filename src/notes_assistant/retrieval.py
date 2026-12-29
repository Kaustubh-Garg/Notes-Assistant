"""Find the chunks that best match a question."""

import re
from collections import defaultdict
from dataclasses import dataclass

from chromadb.errors import NotFoundError
from rank_bm25 import BM25Okapi

from notes_assistant.chunking import Chunk
from notes_assistant.config import RetrievalMode, Settings
from notes_assistant.embeddings import OllamaEmbedder
from notes_assistant.indexing import COLLECTION, open_database

CANDIDATES = 20  # results each search contributes to the merge
RRF_K = 60  # standard value; dampens the lead of a single first place

# Question words are rare in notes, so BM25 would treat them as important.
STOPWORDS = frozenset(
    "a an and are as at be by can could did do does for from had has have how i if in "
    "is it its me my of on or should so that the their them then there these they this "
    "to was we were what when where which who why will with would you your".split()
)


class IndexNotReadyError(Exception):
    """The notes have not been indexed with the current embedding model."""


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity in vector mode, RRF score in hybrid mode


class Retriever:
    """Searches the index as it was when this object was created."""

    def __init__(self, settings: Settings, embedder: OllamaEmbedder) -> None:
        self._embedder = embedder
        self._collection = _open_index(settings)

        rows = self._collection.get(include=["documents", "metadatas"])
        self._chunks = {
            chunk_id: Chunk(
                source=metadata["source"],
                heading=metadata["heading"],
                text=text,
                position=metadata["position"],
            )
            for chunk_id, text, metadata in zip(
                rows["ids"], rows["documents"], rows["metadatas"]
            )
        }
        self._tokens = {
            chunk_id: tokenize(chunk.content)
            for chunk_id, chunk in self._chunks.items()
        }
        self._bm25 = BM25Okapi(list(self._tokens.values())) if self._chunks else None

    def search(
        self, question: str, mode: RetrievalMode, top_k: int
    ) -> list[SearchResult]:
        if not self._chunks:
            return []
        if mode == "vector":
            ranked = self._vector_search(question, top_k)
        else:
            candidates = max(CANDIDATES, top_k)
            vector_ids = [id_ for id_, _ in self._vector_search(question, candidates)]
            keyword_ids = self._keyword_search(question, candidates)
            ranked = reciprocal_rank_fusion([vector_ids, keyword_ids])[:top_k]
        return [SearchResult(self._chunks[id_], score) for id_, score in ranked]

    def _vector_search(self, question: str, limit: int) -> list[tuple[str, float]]:
        response = self._collection.query(
            query_embeddings=[self._embedder.embed_query(question)],
            n_results=min(limit, len(self._chunks)),
            include=["distances"],
        )
        # Chroma returns cosine distance, which is 1 - cosine similarity.
        # Unknown ids were indexed after this object was created.
        return [
            (id_, 1 - distance)
            for id_, distance in zip(response["ids"][0], response["distances"][0])
            if id_ in self._chunks
        ]

    def _keyword_search(self, question: str, limit: int) -> list[str]:
        query = tokenize(question)
        scores = dict(zip(self._tokens, self._bm25.get_scores(query)))
        # Chunks sharing no word with the question must not earn a rank.
        matches = [
            id_ for id_, tokens in self._tokens.items() if set(query) & set(tokens)
        ]
        return sorted(matches, key=scores.__getitem__, reverse=True)[:limit]


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Merge ranked lists using only positions, since their scores aren't comparable."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, id_ in enumerate(ranking, start=1):
            scores[id_] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def tokenize(text: str) -> list[str]:
    """Lowercase words without stopwords. Keeps names like q4_k_m in one piece."""
    return [word for word in re.findall(r"\w+", text.lower()) if word not in STOPWORDS]


def _open_index(settings: Settings):
    try:
        collection = open_database(settings.db_dir).get_collection(
            COLLECTION, embedding_function=None
        )
    except NotFoundError:
        raise IndexNotReadyError(
            "No index found. Run the index command first."
        ) from None
    if collection.metadata["embed_model"] != settings.embed_model:
        raise IndexNotReadyError(
            "The index was built with a different embedding model. "
            "Run the index command again."
        )
    return collection
