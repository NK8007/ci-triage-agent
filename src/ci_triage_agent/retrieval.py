"""BM25 and reciprocal-rank-fusion retrieval."""

import math
import re
from collections import Counter
from collections.abc import Sequence

from ci_triage_agent.embeddings import Embedding, EmbeddingsProvider
from ci_triage_agent.indexing import TextChunk
from ci_triage_agent.vector_store import QdrantVectorStore, SearchResult

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


class BM25Index:
    """Small in-memory BM25 index for frozen corpus chunks."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one")
        self.k1 = k1
        self.b = b
        self._chunks: dict[str, TextChunk] = {}
        self._terms: dict[str, Counter[str]] = {}
        self._document_frequency: Counter[str] = Counter()
        self._average_length = 0.0

    def upsert(self, chunks: Sequence[TextChunk]) -> None:
        """Insert or replace chunks and rebuild corpus statistics."""
        for chunk in chunks:
            previous = self._terms.get(chunk.chunk_id)
            if previous is not None:
                self._document_frequency.subtract(previous.keys())
            tokens = _tokenize(chunk.text)
            terms = Counter(tokens)
            self._chunks[chunk.chunk_id] = chunk
            self._terms[chunk.chunk_id] = terms
            self._document_frequency.update(terms.keys())
        self._average_length = (
            sum(sum(terms.values()) for terms in self._terms.values()) / len(self._terms)
            if self._terms
            else 0.0
        )

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        repository: str | None = None,
        source_type: str | None = None,
        revision: str | None = None,
    ) -> tuple[SearchResult, ...]:
        """Rank matching chunks by BM25 with provenance filters."""
        if limit < 1:
            raise ValueError("limit must be positive")
        query_terms = _tokenize(query)
        if not query_terms or self._average_length == 0:
            return ()

        scored: list[SearchResult] = []
        document_count = len(self._terms)
        for chunk_id, terms in self._terms.items():
            chunk = self._chunks[chunk_id]
            if not _matches_filters(chunk, repository, source_type, revision):
                continue
            length = sum(terms.values())
            score = sum(
                self._term_score(term, terms[term], length, document_count)
                for term in set(query_terms)
                if terms[term]
            )
            if score > 0:
                scored.append(
                    SearchResult(
                        score=min(score, 1.0),
                        chunk=chunk,
                    )
                )
        return tuple(
            sorted(scored, key=lambda result: (-result.score, result.chunk.chunk_id))[:limit]
        )

    def _term_score(
        self,
        term: str,
        frequency: int,
        document_length: int,
        document_count: int,
    ) -> float:
        document_frequency = self._document_frequency[term]
        inverse_document_frequency = math.log(
            1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
        )
        length_ratio = document_length / self._average_length
        denominator = frequency + self.k1 * (1 - self.b + self.b * length_ratio)
        return inverse_document_frequency * (frequency * (self.k1 + 1) / denominator)


class HybridRetriever:
    """Fuse dense and lexical rankings without combining raw scores."""

    def __init__(
        self,
        dense_store: QdrantVectorStore,
        *,
        rrf_k: int = 60,
        candidate_multiplier: int = 4,
    ) -> None:
        if rrf_k < 0:
            raise ValueError("rrf_k must be non-negative")
        if candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be positive")
        self.dense_store = dense_store
        self.bm25 = BM25Index()
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier

    def upsert(
        self,
        chunks: Sequence[TextChunk],
        vectors: Sequence[Embedding],
    ) -> None:
        """Index chunks in both dense and lexical stores."""
        self.dense_store.upsert(chunks, vectors)
        self.bm25.upsert(chunks)

    def search(
        self,
        query: str,
        query_vector: Embedding,
        *,
        limit: int = 5,
        repository: str | None = None,
        source_type: str | None = None,
        revision: str | None = None,
    ) -> tuple[SearchResult, ...]:
        """Fuse dense and BM25 top candidates using reciprocal rank fusion."""
        if limit < 1:
            raise ValueError("limit must be positive")
        if not query.strip():
            raise ValueError("query must not be blank")
        candidate_limit = limit * self.candidate_multiplier
        filters = {
            "repository": repository,
            "source_type": source_type,
            "revision": revision,
        }
        dense = self.dense_store.search(
            query_vector,
            limit=candidate_limit,
            **filters,
        )
        lexical = self.bm25.search(
            query,
            limit=candidate_limit,
            **filters,
        )
        scores: dict[str, float] = {}
        chunks: dict[str, TextChunk] = {}
        for ranking in (dense, lexical):
            for rank, result in enumerate(ranking, start=1):
                chunk_id = result.chunk.chunk_id
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (self.rrf_k + rank)
                chunks[chunk_id] = result.chunk
        ranked = sorted(
            scores,
            key=lambda chunk_id: (-scores[chunk_id], chunk_id),
        )[:limit]
        return tuple(
            SearchResult(score=scores[chunk_id], chunk=chunks[chunk_id]) for chunk_id in ranked
        )


def search_similar_issues(
    retriever: HybridRetriever,
    embeddings: EmbeddingsProvider,
    query: str,
    *,
    repository: str,
    limit: int = 3,
) -> tuple[SearchResult, ...]:
    """Search issue chunks with one read-only query embedding."""
    if not query.strip():
        raise ValueError("query must not be blank")
    query_vectors = embeddings.embed_queries((query,))
    if len(query_vectors) != 1:
        raise ValueError("embedding provider returned an unexpected query count")
    return retriever.search(
        query,
        query_vectors[0],
        limit=limit,
        repository=repository,
        source_type="issue",
    )


def search_docs(
    retriever: HybridRetriever,
    embeddings: EmbeddingsProvider,
    query: str,
    *,
    repository: str | None = None,
    path: str | None = None,
    limit: int = 3,
) -> tuple[SearchResult, ...]:
    """Search documentation chunks with optional repository and path filters."""
    if not query.strip():
        raise ValueError("query must not be blank")
    query_vectors = embeddings.embed_queries((query,))
    if len(query_vectors) != 1:
        raise ValueError("embedding provider returned an unexpected query count")
    results = retriever.search(
        query,
        query_vectors[0],
        limit=limit if path is None else limit * 4,
        repository=repository,
        source_type="documentation",
    )
    if path is not None:
        normalized_path = path.strip("/")
        results = tuple(
            result
            for result in results
            if result.chunk.source.path is not None
            and result.chunk.source.path.strip("/") == normalized_path
        )
    return results[:limit]


def _tokenize(text: str) -> tuple[str, ...]:
    return tuple(match.group(0).casefold() for match in _TOKEN_PATTERN.finditer(text))


def _matches_filters(
    chunk: TextChunk,
    repository: str | None,
    source_type: str | None,
    revision: str | None,
) -> bool:
    return (
        (repository is None or chunk.source.repository == repository)
        and (source_type is None or chunk.source.source_type == source_type)
        and (revision is None or chunk.source.revision == revision)
    )
