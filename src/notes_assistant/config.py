"""Application settings, read from environment variables or a .env file."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrievalMode = Literal["vector", "hybrid"]


class Settings(BaseSettings):
    """Relative paths are resolved from the directory the app is run in."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    notes_dir: Path = Path("sample_notes")
    db_dir: Path = Path(".chroma")

    ollama_url: str = "http://localhost:11434"
    chat_model: str = "llama3.2:3b"
    embed_model: str = "nomic-embed-text"

    chunk_size: int = Field(default=1200, ge=200)
    top_k: int = Field(default=8, ge=1)
    retrieval_mode: RetrievalMode = "hybrid"
