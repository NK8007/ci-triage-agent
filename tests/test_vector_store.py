import pytest

from ci_triage_agent.indexing import (
    DocumentSource,
    IndexDocument,
    IndexManifest,
    TextChunk,
    corpus_version,
)
from ci_triage_agent.vector_store import QdrantVectorStore


def _vector(index: int) -> tuple[float, ...]:
    values = [0.0] * 768
    values[index] = 1.0
    return tuple(values)


@pytest.fixture
def manifest() -> IndexManifest:
    source = DocumentSource(
        repository="home-assistant/core",
        url="https://github.com/home-assistant/core/blob/dev/README.md",
        source_type="documentation",
        license="MIT",
        attribution="Home Assistant project",
        revision="abc123",
    )
    document = IndexDocument.create(
        document_id="doc",
        title="Documentation",
        text="text",
        source=source,
    )
    return IndexManifest(
        runtime="sentence-transformers",
        runtime_version="5.7.0",
        corpus_version=corpus_version((document,)),
    )


@pytest.fixture
def chunks() -> tuple[TextChunk, TextChunk]:
    first_source = DocumentSource(
        repository="home-assistant/core",
        url="https://github.com/home-assistant/core/issues/1",
        source_type="issue",
        license="MIT",
        attribution="Home Assistant project",
        revision="abc123",
    )
    second_source = first_source.model_copy(
        update={
            "repository": "apache/airflow",
            "url": "https://github.com/apache/airflow/issues/2",
            "revision": "def456",
        }
    )
    return (
        TextChunk(
            chunk_id="ha:0",
            document_id="ha",
            index=0,
            text="Home Assistant failure",
            token_count=3,
            source=first_source,
        ),
        TextChunk(
            chunk_id="airflow:0",
            document_id="airflow",
            index=0,
            text="Airflow failure",
            token_count=2,
            source=second_source,
        ),
    )


def test_upsert_and_dense_search(
    manifest: IndexManifest,
    chunks: tuple[TextChunk, TextChunk],
) -> None:
    store = QdrantVectorStore(manifest)
    store.upsert(chunks, (_vector(0), _vector(1)))

    result = store.search(_vector(0), limit=1)

    assert store.count() == 2
    assert len(result) == 1
    assert result[0].chunk == chunks[0]
    assert result[0].score == pytest.approx(1.0)


def test_upsert_replaces_same_chunk_id(
    manifest: IndexManifest,
    chunks: tuple[TextChunk, TextChunk],
) -> None:
    store = QdrantVectorStore(manifest)
    replacement = chunks[0].model_copy(update={"text": "Replacement text"})

    store.upsert((chunks[0],), (_vector(0),))
    store.upsert((replacement,), (_vector(1),))

    assert store.count() == 1
    assert store.search(_vector(1), limit=1)[0].chunk == replacement


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"repository": "home-assistant/core"}, "Home Assistant failure"),
        ({"source_type": "issue"}, "Home Assistant failure"),
        ({"revision": "def456"}, "Airflow failure"),
    ],
)
def test_search_filters_provenance(
    manifest: IndexManifest,
    chunks: tuple[TextChunk, TextChunk],
    filters: dict[str, str],
    expected: str,
) -> None:
    store = QdrantVectorStore(manifest)
    store.upsert(chunks, (_vector(0), _vector(1)))

    result = store.search(_vector(0), limit=5, **filters)

    assert [item.chunk.text for item in result] == (
        [expected]
        if filters.get("source_type") != "issue"
        else ["Home Assistant failure", "Airflow failure"]
    )


def test_rejects_mismatched_chunk_and_vector_counts(
    manifest: IndexManifest,
    chunks: tuple[TextChunk, TextChunk],
) -> None:
    store = QdrantVectorStore(manifest)

    with pytest.raises(ValueError, match="same length"):
        store.upsert(chunks, (_vector(0),))


@pytest.mark.parametrize(
    ("vector", "message"),
    [
        ((1.0,), "dimension"),
        ((*([0.0] * 767), float("nan")), "finite"),
        ((2.0, *([0.0] * 767)), "L2 normalized"),
    ],
)
def test_rejects_invalid_vectors(
    manifest: IndexManifest,
    vector: tuple[float, ...],
    message: str,
) -> None:
    store = QdrantVectorStore(manifest)

    with pytest.raises(ValueError, match=message):
        store.search(vector)


def test_rejects_invalid_limit(manifest: IndexManifest) -> None:
    with pytest.raises(ValueError, match="limit"):
        QdrantVectorStore(manifest).search(_vector(0), limit=0)


def test_rejects_duplicate_collection(manifest: IndexManifest) -> None:
    from qdrant_client import QdrantClient

    client = QdrantClient(location=":memory:")
    QdrantVectorStore(manifest, collection_name="existing", client=client)

    with pytest.raises(ValueError, match="already exists"):
        QdrantVectorStore(manifest, collection_name="existing", client=client)
