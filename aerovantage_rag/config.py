"""Configuration management for the AeroVantage X9 Technical Manual RAG system."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_PDF_PATH = "./data/aerovantage_x9_drone_manual_50p.pdf"
DEFAULT_CHROMA_DIR = "./chroma_db"
DEFAULT_COLLECTION_NAME = "aerovantage_x9_manual"
DEFAULT_CHAT_MODEL = "gemini-2.5-flash"
DEFAULT_GOOGLE_EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _parse_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


@dataclass(frozen=True)
class Settings:
    """Runtime settings resolved from environment variables and `.env`."""

    pdf_path: Path = field(default_factory=lambda: Path(DEFAULT_PDF_PATH))
    chroma_dir: Path = field(default_factory=lambda: Path(DEFAULT_CHROMA_DIR))
    collection_name: str = DEFAULT_COLLECTION_NAME
    google_api_key: str | None = None
    embedding_provider: str = "google"
    llm_model: str = DEFAULT_CHAT_MODEL
    embedding_model: str = DEFAULT_GOOGLE_EMBEDDING_MODEL
    local_embedding_model: str = DEFAULT_LOCAL_EMBEDDING_MODEL
    temperature: float = 0.0
    chunk_size: int = 750
    chunk_overlap: int = 100
    top_k: int = 5
    fetch_k: int = 25
    mmr_lambda: float = 0.65
    min_relevance_score: float = 0.25
    dense_weight: float = 0.55
    lexical_weight: float = 0.45

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> Settings:
        """Load configuration from `.env` (if present) and process environment."""
        if env_file is not None:
            load_dotenv(dotenv_path=Path(env_file), override=False)
        else:
            load_dotenv(override=False)

        api_key = (
            os.getenv("GOOGLE_API_KEY", "").strip()
            or os.getenv("GEMINI_API_KEY", "").strip()
            or None
        )
        provider = os.getenv("EMBEDDING_PROVIDER", "google").strip().lower() or "google"
        if provider not in {"google", "local"}:
            raise ValueError(
                f"Unsupported EMBEDDING_PROVIDER={provider!r}. Expected 'google' or 'local'."
            )

        return cls(
            pdf_path=Path(os.getenv("PDF_PATH", DEFAULT_PDF_PATH).strip() or DEFAULT_PDF_PATH),
            chroma_dir=Path(
                os.getenv("CHROMA_DIR", DEFAULT_CHROMA_DIR).strip() or DEFAULT_CHROMA_DIR
            ),
            collection_name=(
                os.getenv("CHROMA_COLLECTION", DEFAULT_COLLECTION_NAME).strip()
                or DEFAULT_COLLECTION_NAME
            ),
            google_api_key=api_key,
            embedding_provider=provider,
            llm_model=os.getenv("GEMINI_CHAT_MODEL", DEFAULT_CHAT_MODEL).strip()
            or DEFAULT_CHAT_MODEL,
            embedding_model=(
                os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_GOOGLE_EMBEDDING_MODEL).strip()
                or DEFAULT_GOOGLE_EMBEDDING_MODEL
            ),
            local_embedding_model=(
                os.getenv("LOCAL_EMBEDDING_MODEL", DEFAULT_LOCAL_EMBEDDING_MODEL).strip()
                or DEFAULT_LOCAL_EMBEDDING_MODEL
            ),
            temperature=_parse_float("LLM_TEMPERATURE", 0.0),
            chunk_size=_parse_int("CHUNK_SIZE", 750),
            chunk_overlap=_parse_int("CHUNK_OVERLAP", 100),
            top_k=_parse_int("TOP_K", 5),
            fetch_k=_parse_int("FETCH_K", 25),
            mmr_lambda=_parse_float("MMR_LAMBDA", 0.65),
            min_relevance_score=_parse_float("MIN_RELEVANCE_SCORE", 0.25),
            dense_weight=_parse_float("DENSE_WEIGHT", 0.55),
            lexical_weight=_parse_float("LEXICAL_WEIGHT", 0.45),
        )

    def require_google_api_key(self) -> str:
        """Return the configured Gemini API key or raise a clear configuration error."""
        if not self.google_api_key:
            raise RuntimeError(
                "Missing Gemini API key. Set GOOGLE_API_KEY (or fallback GEMINI_API_KEY) "
                "in your environment or .env file."
            )
        return self.google_api_key


def get_settings(env_file: str | Path | None = None) -> Settings:
    """Convenience helper to load Settings from environment."""
    return Settings.from_env(env_file=env_file)
