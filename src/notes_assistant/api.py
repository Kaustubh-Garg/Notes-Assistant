"""HTTP API and web page. Run with: uvicorn --factory notes_assistant.api:create_app"""

from pathlib import Path
from threading import Lock
from typing import Annotated

import ollama
from chromadb.errors import NotFoundError
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, StringConstraints

from notes_assistant.config import RetrievalMode, Settings
from notes_assistant.embeddings import OllamaEmbedder
from notes_assistant.generation import GenerationError, Generator
from notes_assistant.indexing import IndexReport, index_notes
from notes_assistant.retrieval import IndexNotReadyError, Retriever

WEB_PAGE = Path(__file__).parent / "static" / "index.html"

Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


class HealthResponse(BaseModel):
    status: str
    notes_folder: str


class QueryRequest(BaseModel):
    question: Question
    mode: RetrievalMode | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    refused: bool
    mode: RetrievalMode


class NotesService:
    """Keeps the loaded index in memory between requests."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._embedder = OllamaEmbedder(settings)
        self._generator = Generator(settings)
        self._retriever: Retriever | None = None
        self._load_lock = Lock()
        self._index_lock = Lock()

    def index(self) -> IndexReport:
        if not self._index_lock.acquire(blocking=False):
            raise HTTPException(409, "Indexing is already running.")
        try:
            report = index_notes(self.settings, self._embedder)
            self._retriever = Retriever(self.settings, self._embedder)
            return report
        finally:
            self._index_lock.release()

    def query(self, question: str, mode: RetrievalMode) -> QueryResponse:
        results = self._get_retriever().search(question, mode, self.settings.top_k)
        answer = self._generator.answer(question, results)
        return QueryResponse(
            answer=answer.text,
            sources=answer.sources,
            refused=answer.refused,
            mode=mode,
        )

    def _get_retriever(self) -> Retriever:
        with self._load_lock:
            if self._retriever is None:
                self._retriever = Retriever(self.settings, self._embedder)
            return self._retriever


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    service = NotesService(settings)
    app = FastAPI(title="notes-assistant")
    # Prevents DNS rebinding: a website reading private notes through the browser.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    errors = {
        ConnectionError: (503, "Cannot reach Ollama."),
        ollama.ResponseError: (502, None),
        GenerationError: (502, None),
        IndexNotReadyError: (409, None),
        NotFoundError: (409, "The index was replaced. Call /index to reload it."),
        FileNotFoundError: (500, None),
    }
    for error_type, (status, message) in errors.items():
        app.add_exception_handler(error_type, _error_handler(status, message))

    @app.get("/", include_in_schema=False)
    def web_page() -> FileResponse:
        return FileResponse(WEB_PAGE)

    @app.get("/health")
    def health() -> HealthResponse:
        ollama.Client(host=settings.ollama_url, timeout=3).list()
        return HealthResponse(
            status="ok", notes_folder=settings.notes_dir.resolve().name
        )

    @app.post("/index")
    def index() -> IndexReport:
        return service.index()

    @app.post("/query")
    def query(request: QueryRequest) -> QueryResponse:
        return service.query(request.question, request.mode or settings.retrieval_mode)

    return app


def _error_handler(status: int, message: str | None):
    def handle(request: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": message or str(error)}, status_code=status)

    return handle
