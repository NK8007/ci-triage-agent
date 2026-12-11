"""Deterministic retrieval evaluation for frozen golden queries."""

import json
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ci_triage_agent.embeddings import EmbeddingsProvider
from ci_triage_agent.fixtures import load_fixture, validate_fixture_collection
from ci_triage_agent.indexing import IndexManifest, TextChunk
from ci_triage_agent.ingest import load_retriever
from ci_triage_agent.models import FailureCategory


class GoldenQuery(BaseModel):
    """One manually labelled retrieval case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    relevant_chunk_ids: tuple[str, ...] = Field(min_length=1)
    repository: str = Field(pattern=r"^[^/]+/[^/]+$")
    source_type: str | None = None
    revision: str | None = None
    fixture_run_id: int = Field(gt=0)
    expected_category: FailureCategory
    split: Literal["validation", "test"]

    @model_validator(mode="after")
    def validate_unique_relevance(self) -> Self:
        """Reject accidental duplicate expected chunk IDs."""
        if len(self.relevant_chunk_ids) != len(set(self.relevant_chunk_ids)):
            raise ValueError("relevant_chunk_ids must be unique")
        return self


class QueryEvaluation(BaseModel):
    """Per-query deterministic retrieval metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_id: str
    recall_at_k: float = Field(ge=0.0, le=1.0)
    reciprocal_rank: float = Field(ge=0.0, le=1.0)
    retrieved_chunk_ids: tuple[str, ...]


class EvaluationReport(BaseModel):
    """Aggregate report bound to one exact index manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = Field(default=1)
    manifest: IndexManifest
    k: int = Field(gt=0)
    query_count: int = Field(gt=0)
    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    queries: tuple[QueryEvaluation, ...]


def load_golden(path: Path) -> tuple[GoldenQuery, ...]:
    """Load and validate a non-empty JSONL golden dataset."""
    if not path.is_file():
        raise ValueError(f"golden dataset not found: {path}")
    queries: list[GoldenQuery] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            queries.append(GoldenQuery.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(f"invalid golden query on line {line_number}") from exc
    if not queries:
        raise ValueError("golden dataset must contain at least one query")
    if len({query.query_id for query in queries}) != len(queries):
        raise ValueError("golden query IDs must be unique")
    if len({query.fixture_run_id for query in queries}) != len(queries):
        raise ValueError("golden fixture run IDs must be unique")
    return tuple(queries)


def validate_golden_collection(
    golden_path: Path,
    fixture_dir: Path,
    fixture_manifest_path: Path,
    index_dir: Path,
) -> tuple[GoldenQuery, ...]:
    """Validate labels, provenance, split separation and retrieval targets."""
    queries = load_golden(golden_path)
    manifest = validate_fixture_collection(fixture_dir, fixture_manifest_path)
    entries = {(entry.repository, entry.run_id): entry for entry in manifest.fixtures}
    fixtures = {
        (fixture.source.repository, fixture.source.run_id): fixture
        for fixture in (load_fixture(fixture_dir / entry.filename) for entry in manifest.fixtures)
    }
    chunks = _load_chunks(index_dir / "chunks.jsonl")
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}

    split_dates: dict[str, list[datetime]] = {"validation": [], "test": []}
    for query in queries:
        entry = entries.get((query.repository, query.fixture_run_id))
        fixture = fixtures.get((query.repository, query.fixture_run_id))
        if entry is None or fixture is None:
            raise ValueError(f"golden query {query.query_id} references an unregistered fixture")
        if entry.category is not query.expected_category:
            raise ValueError(f"golden query {query.query_id} category does not match fixture")

        for chunk_id in query.relevant_chunk_ids:
            chunk = chunks_by_id.get(chunk_id)
            if chunk is None:
                raise ValueError(
                    f"golden query {query.query_id} references unknown chunk {chunk_id}"
                )
            if chunk.source.repository != query.repository:
                raise ValueError(
                    f"golden query {query.query_id} repository filter excludes {chunk_id}"
                )
            if query.source_type is not None and chunk.source.source_type != query.source_type:
                raise ValueError(
                    f"golden query {query.query_id} source_type filter excludes {chunk_id}"
                )
            if query.revision is not None and chunk.source.revision != query.revision:
                raise ValueError(
                    f"golden query {query.query_id} revision filter excludes {chunk_id}"
                )
            if (
                chunk.source.url == fixture.source.run_url
                or chunk.source.revision == fixture.source.head_sha
            ):
                raise ValueError(f"golden query {query.query_id} leaks its fixture into the corpus")
        split_dates[query.split].append(fixture.source.created_at)

    validation_dates = split_dates["validation"]
    test_dates = split_dates["test"]
    if validation_dates and test_dates and max(validation_dates) >= min(test_dates):
        raise ValueError("validation fixtures must predate test fixtures")
    return queries


def evaluate_retrieval(
    index_dir: Path,
    golden_path: Path,
    *,
    embeddings: EmbeddingsProvider,
    k: int = 5,
) -> EvaluationReport:
    """Evaluate recall@k and MRR with the same manifest-bound index."""
    if k < 1:
        raise ValueError("k must be positive")
    golden = load_golden(golden_path)
    retriever = load_retriever(index_dir)
    query_vectors = embeddings.embed_queries(tuple(item.query for item in golden))
    if len(query_vectors) != len(golden):
        raise ValueError("embedding provider returned an unexpected query count")

    results = []
    for query, vector in zip(golden, query_vectors, strict=True):
        retrieved = retriever.search(
            query.query,
            vector,
            limit=k,
            repository=query.repository,
            source_type=query.source_type,
            revision=query.revision,
        )
        retrieved_ids = tuple(item.chunk.chunk_id for item in retrieved)
        relevant = set(query.relevant_chunk_ids)
        found = sum(chunk_id in relevant for chunk_id in retrieved_ids)
        reciprocal_rank = next(
            (
                1 / rank
                for rank, chunk_id in enumerate(retrieved_ids, start=1)
                if chunk_id in relevant
            ),
            0.0,
        )
        results.append(
            QueryEvaluation(
                query_id=query.query_id,
                recall_at_k=found / len(relevant),
                reciprocal_rank=reciprocal_rank,
                retrieved_chunk_ids=retrieved_ids,
            )
        )

    count = len(results)
    return EvaluationReport(
        manifest=retriever.dense_store.manifest,
        k=k,
        query_count=count,
        recall_at_k=sum(item.recall_at_k for item in results) / count,
        mrr=sum(item.reciprocal_rank for item in results) / count,
        queries=tuple(results),
    )


def write_evaluation_report(report: EvaluationReport, output_path: Path) -> None:
    """Write an evaluation report as deterministic JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _load_chunks(path: Path) -> tuple[TextChunk, ...]:
    if not path.is_file():
        raise ValueError(f"index chunks not found: {path}")
    return tuple(
        TextChunk.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
