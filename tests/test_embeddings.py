import math
from collections.abc import Sequence

import pytest

from ci_triage_agent.embeddings import SentenceTransformersEmbeddings
from ci_triage_agent.indexing import DOCUMENT_PREFIX, MODEL_ID, MODEL_REVISION, QUERY_PREFIX


class StubModel:
    def __init__(self) -> None:
        self.sentences: list[str] = []
        self.calls: list[dict[str, object]] = []
        self.rows: list[list[float]] | None = None

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> Sequence[Sequence[float]]:
        self.sentences.extend(sentences)
        self.calls.append(
            {
                "batch_size": batch_size,
                "convert_to_numpy": convert_to_numpy,
                "normalize_embeddings": normalize_embeddings,
                "show_progress_bar": show_progress_bar,
            }
        )
        if self.rows is not None:
            return self.rows
        return [_unit_vector() for _ in sentences]


def _unit_vector() -> list[float]:
    return [1.0, *(0.0 for _ in range(767))]


def test_loads_pinned_model_once_and_embeds_batches() -> None:
    model = StubModel()
    loaded: list[tuple[str, str]] = []

    def loader(model_id: str, revision: str) -> StubModel:
        loaded.append((model_id, revision))
        return model

    provider = SentenceTransformersEmbeddings(
        batch_size=4,
        model_loader=loader,
    )

    documents = provider.embed_documents(("first", "second"))
    queries = provider.embed_queries(("question",))

    assert loaded == [(MODEL_ID, MODEL_REVISION)]
    assert len(documents) == 2
    assert len(queries) == 1
    assert model.sentences == [
        f"{DOCUMENT_PREFIX}first",
        f"{DOCUMENT_PREFIX}second",
        f"{QUERY_PREFIX}question",
    ]
    assert all(call["batch_size"] == 4 for call in model.calls)
    assert all(call["normalize_embeddings"] is True for call in model.calls)


def test_runtime_version_comes_from_installed_package() -> None:
    provider = SentenceTransformersEmbeddings()

    assert provider.runtime_version


def test_empty_input_does_not_load_model() -> None:
    loaded = False

    def loader(model_id: str, revision: str) -> StubModel:
        nonlocal loaded
        del model_id, revision
        loaded = True
        return StubModel()

    provider = SentenceTransformersEmbeddings(model_loader=loader)

    assert provider.embed_documents(()) == ()
    assert loaded is False


def test_rejects_blank_input_without_model_call() -> None:
    model = StubModel()
    provider = SentenceTransformersEmbeddings(model_loader=lambda *_: model)

    with pytest.raises(ValueError, match="blank text"):
        provider.embed_queries((" ",))
    assert model.sentences == []


def test_rejects_invalid_dimension() -> None:
    model = StubModel()
    model.rows = [[1.0]]
    provider = SentenceTransformersEmbeddings(model_loader=lambda *_: model)

    with pytest.raises(ValueError, match="dimension must be 768"):
        provider.embed_documents(("text",))


def test_rejects_non_finite_vector() -> None:
    model = StubModel()
    model.rows = [[math.nan, *(0.0 for _ in range(767))]]
    provider = SentenceTransformersEmbeddings(model_loader=lambda *_: model)

    with pytest.raises(ValueError, match="finite values"):
        provider.embed_documents(("text",))


def test_rejects_non_normalized_vector() -> None:
    model = StubModel()
    model.rows = [[2.0, *(0.0 for _ in range(767))]]
    provider = SentenceTransformersEmbeddings(model_loader=lambda *_: model)

    with pytest.raises(ValueError, match="L2 normalized"):
        provider.embed_documents(("text",))


def test_rejects_wrong_result_count() -> None:
    model = StubModel()
    model.rows = []
    provider = SentenceTransformersEmbeddings(model_loader=lambda *_: model)

    with pytest.raises(ValueError, match="row count"):
        provider.embed_documents(("text",))


def test_rejects_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        SentenceTransformersEmbeddings(batch_size=0)


@pytest.mark.integration
def test_real_nomic_revision_contract() -> None:
    provider = SentenceTransformersEmbeddings(batch_size=2)

    documents = provider.embed_documents(("Ruff reported an undefined name.",))
    queries = provider.embed_queries(("undefined import in lint",))

    assert len(documents) == 1
    assert len(queries) == 1
    assert len(documents[0]) == 768
    assert len(queries[0]) == 768
    assert math.isclose(
        math.sqrt(sum(value * value for value in documents[0])),
        1.0,
        abs_tol=1e-5,
    )
    similar = provider.embed_queries(
        (
            "undefined import in lint",
            "checkout action returned too many requests",
        )
    )
    lint_similarity = sum(
        left * right for left, right in zip(similar[0], documents[0], strict=True)
    )
    infra_similarity = sum(
        left * right for left, right in zip(similar[1], documents[0], strict=True)
    )
    assert lint_similarity > infra_similarity
