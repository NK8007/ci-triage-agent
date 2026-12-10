from collections.abc import Sequence

import pytest

from ci_triage_agent.indexing import (
    DocumentSource,
    IndexDocument,
    IndexManifest,
    TextChunk,
    corpus_version,
)
from ci_triage_agent.retrieval import BM25Index, HybridRetriever, search_docs, search_similar_issues
from ci_triage_agent.vector_store import QdrantVectorStore


def _source(repository: str = "home-assistant/core") -> DocumentSource:
    return DocumentSource(
        repository=repository,
        url=f"https://github.com/{repository}/issues/1",
        source_type="issue",
        license="MIT",
        attribution="Public project",
        revision="abc123",
    )


def _chunk(chunk_id: str, text: str, repository: str = "home-assistant/core") -> TextChunk:
    return TextChunk(
        chunk_id=chunk_id,
        document_id=chunk_id.split(":")[0],
        index=0,
        text=text,
        token_count=len(text.split()),
        source=_source(repository),
    )


def _vector(index: int) -> tuple[float, ...]:
    values = [0.0] * 768
    values[index] = 1.0
    return tuple(values)


@pytest.fixture
def chunks() -> tuple[TextChunk, TextChunk, TextChunk]:
    return (
        _chunk("ha:0", "undefined name in Home Assistant sensor test"),
        _chunk("ha:1", "connection timeout while downloading package"),
        _chunk("airflow:0", "undefined package symbol", "apache/airflow"),
    )


@pytest.fixture
def manifest() -> IndexManifest:
    document = IndexDocument.create(
        document_id="doc",
        title="Doc",
        text="corpus",
        source=_source(),
    )
    return IndexManifest(
        runtime="sentence-transformers",
        runtime_version="5.7.0",
        corpus_version=corpus_version((document,)),
    )


def test_bm25_prefers_exact_terms(chunks: Sequence[TextChunk]) -> None:
    index = BM25Index()
    index.upsert(chunks)

    results = index.search("undefined sensor", limit=2)

    assert [item.chunk.chunk_id for item in results] == ["ha:0", "airflow:0"]


def test_bm25_applies_provenance_filters(chunks: Sequence[TextChunk]) -> None:
    index = BM25Index()
    index.upsert(chunks)

    results = index.search("undefined", repository="apache/airflow")

    assert [item.chunk.chunk_id for item in results] == ["airflow:0"]


def test_bm25_replaces_existing_chunk(chunks: Sequence[TextChunk]) -> None:
    index = BM25Index()
    index.upsert(chunks)
    index.upsert((chunks[0].model_copy(update={"text": "entirely replaced content"}),))

    assert index.search("undefined", repository="home-assistant/core") == ()
    assert index.search("replaced")[0].chunk.chunk_id == "ha:0"


def test_rrf_combines_dense_and_lexical_rankings(
    manifest: IndexManifest,
    chunks: Sequence[TextChunk],
) -> None:
    dense = QdrantVectorStore(manifest)
    retriever = HybridRetriever(dense)
    retriever.upsert(chunks, (_vector(1), _vector(0), _vector(2)))

    results = retriever.search("undefined sensor", _vector(0), limit=3)

    assert results[0].chunk.chunk_id == "ha:0"
    assert results[0].score > 1 / 61
    assert [item.chunk.chunk_id for item in results] == ["ha:0", "airflow:0", "ha:1"]


def test_rrf_uses_filters_in_both_sources(
    manifest: IndexManifest,
    chunks: Sequence[TextChunk],
) -> None:
    retriever = HybridRetriever(QdrantVectorStore(manifest))
    retriever.upsert(chunks, (_vector(0), _vector(1), _vector(2)))

    results = retriever.search(
        "undefined",
        _vector(0),
        repository="apache/airflow",
    )

    assert [item.chunk.chunk_id for item in results] == ["airflow:0"]


def test_search_similar_issues_is_read_only_and_repository_scoped(
    manifest: IndexManifest,
    chunks: Sequence[TextChunk],
) -> None:
    retriever = HybridRetriever(QdrantVectorStore(manifest))
    retriever.upsert(chunks, (_vector(0), _vector(1), _vector(2)))

    class QueryEmbeddings:
        def embed_documents(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
            del texts
            return ()

        def embed_queries(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
            assert len(texts) == 1
            return (_vector(0),)

    results = search_similar_issues(
        retriever,
        QueryEmbeddings(),
        "undefined package",
        repository="apache/airflow",
    )

    assert [item.chunk.chunk_id for item in results] == ["airflow:0"]
    assert retriever.dense_store.count() == 3


def test_search_docs_filters_documentation_and_path(
    manifest: IndexManifest,
) -> None:
    source = _source()
    docs = source.model_copy(
        update={
            "source_type": "documentation",
            "path": "README.md",
            "url": "https://github.com/home-assistant/core/blob/dev/README.md",
        }
    )
    chunk = TextChunk(
        chunk_id="docs:0",
        document_id="docs",
        index=0,
        text="How to configure the CLI and review a diagnosis",
        token_count=9,
        source=docs,
    )
    retriever = HybridRetriever(QdrantVectorStore(manifest))
    retriever.upsert((chunk,), (_vector(0),))

    class QueryEmbeddings:
        def embed_documents(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
            del texts
            return ()

        def embed_queries(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
            del texts
            return (_vector(0),)

    results = search_docs(
        retriever,
        QueryEmbeddings(),
        "review diagnosis",
        repository="home-assistant/core",
        path="README.md",
    )

    assert [item.chunk.chunk_id for item in results] == ["docs:0"]


def test_rrf_is_deterministic_for_ties(
    manifest: IndexManifest,
    chunks: Sequence[TextChunk],
) -> None:
    retriever = HybridRetriever(QdrantVectorStore(manifest))
    retriever.upsert(chunks, (_vector(0), _vector(0), _vector(0)))

    first = retriever.search("zzzz", _vector(0), limit=3)
    second = retriever.search("zzzz", _vector(0), limit=3)

    assert [item.chunk.chunk_id for item in first] == [item.chunk.chunk_id for item in second]


def test_bm25_handles_empty_query(chunks: Sequence[TextChunk]) -> None:
    index = BM25Index()
    index.upsert(chunks)

    assert index.search("") == ()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"k1": 0}, "k1"),
        ({"b": -0.1}, "b"),
        ({"b": 1.1}, "b"),
    ],
)
def test_bm25_rejects_invalid_parameters(
    kwargs: dict[str, float],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        BM25Index(**kwargs)


def test_hybrid_retriever_rejects_invalid_parameters(
    manifest: IndexManifest,
) -> None:
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetriever(QdrantVectorStore(manifest), rrf_k=-1)
    with pytest.raises(ValueError, match="candidate_multiplier"):
        HybridRetriever(QdrantVectorStore(manifest), candidate_multiplier=0)


def test_hybrid_retriever_rejects_blank_query(manifest: IndexManifest) -> None:
    retriever = HybridRetriever(QdrantVectorStore(manifest))

    with pytest.raises(ValueError, match="query"):
        retriever.search(" ", _vector(0))
