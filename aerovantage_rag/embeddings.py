"""Embedding provider factory supporting Google Gemini and optional local models."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from aerovantage_rag.config import Settings


class LocalSentenceTransformerEmbeddings(Embeddings):
    """Optional local embedding wrapper powered by `sentence-transformers`."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode([text], normalize_embeddings=True)[0]
        return vector.tolist()


def create_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the configured LangChain Embeddings implementation."""
    if settings.embedding_provider == "local":
        return LocalSentenceTransformerEmbeddings(model_name=settings.local_embedding_model)

    api_key = settings.require_google_api_key()
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=api_key,
    )
