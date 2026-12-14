"""End-to-end RAG pipeline and required `answer(question)` contract."""

from __future__ import annotations

from threading import Lock
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from aerovantage_rag.config import Settings, get_settings
from aerovantage_rag.embeddings import create_embeddings
from aerovantage_rag.generator import NOT_FOUND_TOKEN, GroundedGenerator, create_chat_model
from aerovantage_rag.retriever import HybridManualRetriever
from aerovantage_rag.vectorstore import IndexBuildResult, build_or_load_index

_PIPELINE_LOCK = Lock()
_DEFAULT_PIPELINE: RAGPipeline | None = None


class RAGPipeline:
    """Orchestrates PDF indexing, hybrid MMR retrieval, and grounded Gemini generation."""

    def __init__(
        self,
        settings: Settings | None = None,
        embeddings: Embeddings | None = None,
        llm: BaseChatModel | None = None,
        rebuild_index: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.embeddings = embeddings or create_embeddings(self.settings)
        self.llm = llm or create_chat_model(self.settings)
        self.vectorstore, self.documents, self.index_result = build_or_load_index(
            settings=self.settings,
            embeddings=self.embeddings,
            rebuild=rebuild_index,
        )
        self.retriever = HybridManualRetriever(
            vectorstore=self.vectorstore,
            documents=self.documents,
            settings=self.settings,
        )
        self.generator = GroundedGenerator(llm=self.llm)

    def answer(self, question: str) -> dict[str, Any]:
        """Answer a technical question strictly from the indexed manual PDF."""
        if not isinstance(question, str) or not question.strip():
            return {"answer": NOT_FOUND_TOKEN, "sources": []}

        chunks = self.retriever.retrieve(question)
        if not chunks:
            return {"answer": NOT_FOUND_TOKEN, "sources": []}

        return self.generator.generate(question=question, chunks=chunks)


def get_pipeline(rebuild_index: bool = False) -> RAGPipeline:
    """Return a lazily initialized process-wide default RAGPipeline instance."""
    global _DEFAULT_PIPELINE
    with _PIPELINE_LOCK:
        if _DEFAULT_PIPELINE is None or rebuild_index:
            _DEFAULT_PIPELINE = RAGPipeline(rebuild_index=rebuild_index)
        return _DEFAULT_PIPELINE


def reset_pipeline_cache() -> None:
    """Clear the cached default pipeline (useful in tests or after config changes)."""
    global _DEFAULT_PIPELINE
    with _PIPELINE_LOCK:
        _DEFAULT_PIPELINE = None


def build_index(
    rebuild: bool = True,
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
) -> IndexBuildResult:
    """Build or refresh the persistent ChromaDB vector index from the PDF corpus."""
    active_settings = settings or get_settings()
    active_embeddings = embeddings or create_embeddings(active_settings)
    _, _, result = build_or_load_index(
        settings=active_settings,
        embeddings=active_embeddings,
        rebuild=rebuild,
    )
    return result


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    if not isinstance(question, str) or not question.strip():
        return {"answer": NOT_FOUND_TOKEN, "sources": []}
    pipeline = get_pipeline()
    return pipeline.answer(question)
