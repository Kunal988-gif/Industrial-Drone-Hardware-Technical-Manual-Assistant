"""Persistent ChromaDB vector store management."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from aerovantage_rag.config import Settings
from aerovantage_rag.ingestion import compute_file_sha256, load_and_chunk_pdf

MANIFEST_FILENAME = "index_manifest.json"


@dataclass(frozen=True)
class IndexBuildResult:
    """Summary of a vector index build or load operation."""

    collection_name: str
    chunk_count: int
    pdf_sha256: str
    rebuilt: bool


def _manifest_path(chroma_dir: Path) -> Path:
    return chroma_dir / MANIFEST_FILENAME


def _read_manifest(chroma_dir: Path) -> dict | None:
    path = _manifest_path(chroma_dir)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_manifest(chroma_dir: Path, payload: dict) -> None:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    _manifest_path(chroma_dir).write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def create_persistent_client(chroma_dir: Path) -> chromadb.ClientAPI:
    """Create a ChromaDB PersistentClient rooted at `chroma_dir`."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_dir))


def load_vectorstore(
    settings: Settings,
    embeddings: Embeddings,
    client: chromadb.ClientAPI | None = None,
) -> Chroma:
    """Open the persistent Chroma vector store without modifying its contents."""
    active_client = client or create_persistent_client(settings.chroma_dir)
    return Chroma(
        client=active_client,
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_or_load_index(
    settings: Settings,
    embeddings: Embeddings,
    rebuild: bool = False,
    client: chromadb.ClientAPI | None = None,
) -> tuple[Chroma, list[Document], IndexBuildResult]:
    """Build or reuse the persistent ChromaDB index for the configured PDF manual.

    When `rebuild=False` and the manifest matches the current PDF SHA-256, embedding
    provider/model, and chunk settings, existing vectors are reused without re-embedding.
    """
    active_client = client or create_persistent_client(settings.chroma_dir)
    documents = load_and_chunk_pdf(
        settings.pdf_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    pdf_hash = compute_file_sha256(settings.pdf_path)
    expected_embedding_id = (
        settings.local_embedding_model
        if settings.embedding_provider == "local"
        else settings.embedding_model
    )

    manifest = _read_manifest(settings.chroma_dir)
    existing_collections = {c.name for c in active_client.list_collections()}
    collection_exists = settings.collection_name in existing_collections

    if (
        not rebuild
        and collection_exists
        and manifest is not None
        and manifest.get("pdf_sha256") == pdf_hash
        and manifest.get("collection_name") == settings.collection_name
        and manifest.get("embedding_provider") == settings.embedding_provider
        and manifest.get("embedding_model") == expected_embedding_id
        and manifest.get("chunk_size") == settings.chunk_size
        and manifest.get("chunk_overlap") == settings.chunk_overlap
        and manifest.get("chunk_count") == len(documents)
    ):
        vectorstore = load_vectorstore(settings, embeddings, client=active_client)
        if vectorstore._collection.count() == len(documents):
            return (
                vectorstore,
                documents,
                IndexBuildResult(
                    collection_name=settings.collection_name,
                    chunk_count=len(documents),
                    pdf_sha256=pdf_hash,
                    rebuilt=False,
                ),
            )

    if collection_exists:
        active_client.delete_collection(name=settings.collection_name)

    vectorstore = load_vectorstore(settings, embeddings, client=active_client)
    ids = [doc.metadata["chunk_id"] for doc in documents]
    batch_size = 50
    for start in range(0, len(documents), batch_size):
        batch_docs = documents[start : start + batch_size]
        batch_ids = ids[start : start + batch_size]
        vectorstore.add_documents(documents=batch_docs, ids=batch_ids)

    _write_manifest(
        settings.chroma_dir,
        {
            "collection_name": settings.collection_name,
            "pdf_path": str(settings.pdf_path),
            "pdf_sha256": pdf_hash,
            "embedding_provider": settings.embedding_provider,
            "embedding_model": expected_embedding_id,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "chunk_count": len(documents),
        },
    )

    return (
        vectorstore,
        documents,
        IndexBuildResult(
            collection_name=settings.collection_name,
            chunk_count=len(documents),
            pdf_sha256=pdf_hash,
            rebuilt=True,
        ),
    )
