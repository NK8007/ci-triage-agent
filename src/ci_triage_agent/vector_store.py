"""In-memory Qdrant storage for validated RAG chunks."""

import math
from collections.abc import Sequence
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Condition,
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from ci_triage_agent.embeddings import Embedding
from ci_triage_agent.indexing import IndexManifest, TextChunk

_POINT_NAMESPACE = "ci-triage-agent/index/"


class SearchResult(BaseModel):
    """One dense-search result with full provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    score: float = Field(ge=0.0, le=1.0)
    chunk: TextChunk


class QdrantVectorStore:
    """Version-checked Qdrant store for dense chunk retrieval."""

    collection_name = "ci-triage-chunks"

    def __init__(
        self,
        manifest: IndexManifest,
        *,
        collection_name: str = collection_name,
        client: QdrantClient | None = None,
    ) -> None:
        if not collection_name:
            raise ValueError("collection_name must not be empty")
        self.manifest = manifest
        self.collection_name = collection_name
        self._client = client or QdrantClient(location=":memory:")
        if self._client.collection_exists(self.collection_name):
            raise ValueError(f"collection already exists: {self.collection_name}")
        self._client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=manifest.dimension,
                distance=Distance.COSINE,
            ),
        )

    def upsert(
        self,
        chunks: Sequence[TextChunk],
        vectors: Sequence[Embedding],
    ) -> None:
        """Insert or replace chunks with validated normalized vectors."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return

        points = [
            PointStruct(
                id=str(uuid5(NAMESPACE_URL, _POINT_NAMESPACE + chunk.chunk_id)),
                vector=_validate_vector(vector, self.manifest.dimension),
                payload={
                    "chunk": chunk.model_dump(mode="json"),
                    "manifest": self.manifest.model_dump(mode="json"),
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(collection_name=self.collection_name, points=points, wait=True)

    def search(
        self,
        query_vector: Embedding,
        *,
        limit: int = 5,
        repository: str | None = None,
        source_type: str | None = None,
        revision: str | None = None,
    ) -> tuple[SearchResult, ...]:
        """Search nearest chunks with optional provenance filters."""
        if limit < 1:
            raise ValueError("limit must be positive")
        conditions: list[Condition] = [
            FieldCondition(
                key=f"chunk.source.{field}",
                match=MatchValue(value=value),
            )
            for field, value in (
                ("repository", repository),
                ("source_type", source_type),
                ("revision", revision),
            )
            if value is not None
        ]
        response = self._client.query_points(
            collection_name=self.collection_name,
            query=list(_validate_vector(query_vector, self.manifest.dimension)),
            query_filter=Filter(must=conditions) if conditions else None,
            limit=limit,
            with_payload=True,
        )
        return tuple(
            SearchResult(
                score=point.score,
                chunk=TextChunk.model_validate(point.payload["chunk"]),
            )
            for point in response.points
            if point.payload is not None
        )

    def count(self) -> int:
        """Return the number of indexed points."""
        return self._client.count(collection_name=self.collection_name, exact=True).count


def _validate_vector(vector: Embedding, dimension: int) -> list[float]:
    values = [float(value) for value in vector]
    if len(values) != dimension:
        raise ValueError(f"vector dimension must be {dimension}, got {len(values)}")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("vector must contain only finite values")
    norm = math.sqrt(sum(value * value for value in values))
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-5):
        raise ValueError(f"vector must be L2 normalized, got norm {norm}")
    return values
