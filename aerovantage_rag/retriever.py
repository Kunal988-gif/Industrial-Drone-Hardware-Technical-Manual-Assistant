"""Hybrid dense (Chroma MMR + cosine) and sparse (TF-IDF) retriever."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from langchain_chroma import Chroma
from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from aerovantage_rag.config import Settings


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved manual chunk with provenance and relevance scores."""

    chunk_id: str
    page: int
    content: str
    score: float
    dense_score: float
    lexical_score: float
    metadata: dict


class HybridManualRetriever:
    """Combines ChromaDB MMR + cosine similarity with TF-IDF lexical scoring.

    Using TF-IDF alongside dense embeddings prevents repetitive boilerplate clauses
    across the 50-page manual from drowning out page-specific technical thresholds
    and diagnostic codes.
    """

    def __init__(
        self,
        vectorstore: Chroma,
        documents: list[Document],
        settings: Settings,
    ) -> None:
        self.vectorstore = vectorstore
        self.documents = documents
        self.settings = settings
        self._doc_by_id: dict[str, Document] = {
            doc.metadata["chunk_id"]: doc for doc in documents
        }
        self._chunk_ids: list[str] = [doc.metadata["chunk_id"] for doc in documents]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
        )
        corpus_texts = [doc.page_content for doc in documents]
        self._tfidf_matrix = (
            self._vectorizer.fit_transform(corpus_texts) if corpus_texts else None
        )

    def _lexical_scores(self, query: str) -> dict[str, float]:
        """Compute TF-IDF cosine similarity between the query and every chunk."""
        if self._tfidf_matrix is None or not query.strip():
            return {}
        query_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self._tfidf_matrix).ravel()
        return {
            self._chunk_ids[idx]: float(max(0.0, sims[idx]))
            for idx in np.where(sims > 0.0)[0]
        }

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_relevance_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the top-k relevant chunks above the relevance threshold."""
        cleaned_query = query.strip()
        if not cleaned_query or not self.documents:
            return []

        k = top_k or self.settings.top_k
        threshold = (
            self.settings.min_relevance_score
            if min_relevance_score is None
            else min_relevance_score
        )
        total_docs = len(self.documents)
        fetch_k = min(max(self.settings.fetch_k, k * 3), total_docs)

        # 1. Raw cosine distance search from Chroma (avoids L2 relevance_score warnings)
        dense_results = self.vectorstore.similarity_search_with_score(
            cleaned_query,
            k=fetch_k,
        )
        dense_scores: dict[str, float] = {}
        for doc, distance in dense_results:
            cid = doc.metadata.get("chunk_id")
            if cid:
                # For Chroma cosine space, distance = 1 - cosine_similarity in [0, 2]
                dense_scores[cid] = max(0.0, min(1.0, 1.0 - float(distance)))

        # 2. MMR search for diversity across repetitive module pages
        mmr_docs = self.vectorstore.max_marginal_relevance_search(
            cleaned_query,
            k=min(fetch_k, total_docs),
            fetch_k=min(fetch_k * 2, total_docs),
            lambda_mult=self.settings.mmr_lambda,
        )
        mmr_ranks: dict[str, int] = {}
        for rank, doc in enumerate(mmr_docs):
            cid = doc.metadata.get("chunk_id")
            if cid and cid not in mmr_ranks:
                mmr_ranks[cid] = rank

        # 3. Lexical TF-IDF scores (naturally down-weights 47-page boilerplate terms)
        lexical_scores = self._lexical_scores(cleaned_query)

        # 4. Candidate pool = union of dense, MMR, and top lexical hits
        top_lexical_ids = sorted(
            lexical_scores,
            key=lexical_scores.__getitem__,
            reverse=True,
        )[:fetch_k]
        candidate_ids = set(dense_scores) | set(mmr_ranks) | set(top_lexical_ids)

        ranked: list[RetrievedChunk] = []
        mmr_pool_size = max(1, len(mmr_ranks))
        for cid in candidate_ids:
            doc = self._doc_by_id.get(cid)
            if doc is None:
                continue

            d_score = dense_scores.get(cid, 0.0)
            l_score = lexical_scores.get(cid, 0.0)
            mmr_bonus = (
                0.05 * (1.0 - (mmr_ranks[cid] / mmr_pool_size))
                if cid in mmr_ranks
                else 0.0
            )

            combined = (
                self.settings.dense_weight * d_score
                + self.settings.lexical_weight * l_score
                + mmr_bonus
            )
            # Mildly de-prioritize pure boilerplate paragraphs when technical chunks exist
            if doc.metadata.get("is_boilerplate", False):
                combined *= 0.90

            if combined < threshold and l_score < threshold:
                continue

            ranked.append(
                RetrievedChunk(
                    chunk_id=cid,
                    page=int(doc.metadata.get("page", 0)),
                    content=doc.page_content,
                    score=round(combined, 6),
                    dense_score=round(d_score, 6),
                    lexical_score=round(l_score, 6),
                    metadata=dict(doc.metadata),
                )
            )

        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:k]
