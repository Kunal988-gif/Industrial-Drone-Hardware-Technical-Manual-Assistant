"""Top-level pipeline entrypoint exposing the required `answer(question)` contract."""

from aerovantage_rag.pipeline import (
    RAGPipeline,
    answer,
    build_index,
    get_pipeline,
    reset_pipeline_cache,
)

__all__ = [
    "RAGPipeline",
    "answer",
    "build_index",
    "get_pipeline",
    "reset_pipeline_cache",
]
