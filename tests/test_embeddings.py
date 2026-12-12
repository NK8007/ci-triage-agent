import json
import math
import os
from collections.abc import Sequence

import httpx
import pytest

from ci_triage_agent.config import EmbeddingRuntimeName, Settings
from ci_triage_agent.embedding_factory import create_embeddings
from ci_triage_agent.embeddings import (
    SentenceTransformersEmbeddings,
    TeiConfiguration,
    TeiEmbeddings,
    TeiEmbeddingsError,
)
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


def _tei_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/info":
        return httpx.Response(
            200,
            json={
                "model_id": MODEL_ID,
                "model_sha": MODEL_REVISION,
                "version": "1.10.1",
                "max_input_length": 2048,
            },
        )
    payload = json.loads(request.content)
    return httpx.Response(200, json=[_unit_vector() for _ in payload["inputs"]])


def test_tei_uses_pinned_runtime_and_contract() -> None:
    provider = TeiEmbeddings(
        TeiConfiguration(base_url="https://tei.example"),
        transport=httpx.MockTransport(_tei_handler),
    )

    documents = provider.embed_documents(("first", "second"))
    queries = provider.embed_queries(("question",))

    assert provider.runtime_version == "1.10.1"
    assert len(documents) == 2
    assert len(queries) == 1


def test_tei_rejects_mismatched_runtime() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "model_id": MODEL_ID,
                "model_sha": MODEL_REVISION,
                "version": "1.9.0",
                "max_input_length": 2048,
            },
        )

    provider = TeiEmbeddings(
        TeiConfiguration(base_url="https://tei.example"),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(TeiEmbeddingsError, match=r"must be 1\.10\.1"):
        provider.embed_documents(("text",))


def test_tei_rejects_mismatched_model_revision() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "model_id": MODEL_ID,
                "model_sha": "a" * 40,
                "version": "1.10.1",
                "max_input_length": 2048,
            },
        )

    provider = TeiEmbeddings(
        TeiConfiguration(base_url="https://tei.example"),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(TeiEmbeddingsError, match="model revision"):
        provider.embed_documents(("text",))


def test_tei_validates_info_once_before_embedding() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return _tei_handler(request)

    provider = TeiEmbeddings(
        TeiConfiguration(base_url="https://tei.example"),
        transport=httpx.MockTransport(handler),
    )

    provider.embed_documents(("one",))
    provider.embed_queries(("two",))

    assert calls == ["/info", "/embed", "/embed"]


def test_tei_sends_pinned_prefixes_and_normalization() -> None:
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/embed":
            requests.append(json.loads(request.content))
        return _tei_handler(request)

    provider = TeiEmbeddings(
        TeiConfiguration(base_url="https://tei.example"),
        transport=httpx.MockTransport(handler),
    )

    provider.embed_documents(("document",))
    provider.embed_queries(("query",))

    assert requests == [
        {"inputs": [f"{DOCUMENT_PREFIX}document"], "normalize": True},
        {"inputs": [f"{QUERY_PREFIX}query"], "normalize": True},
    ]


def test_factory_selects_embedding_runtime_independently() -> None:
    settings = Settings(embedding_runtime=EmbeddingRuntimeName.TEI)

    provider = create_embeddings(settings)

    assert isinstance(provider, TeiEmbeddings)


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


@pytest.mark.integration
def test_real_tei_runtime_contract() -> None:
    base_url = os.environ.get("CTA_TEST_TEI_BASE_URL")
    if base_url is None:
        pytest.skip("CTA_TEST_TEI_BASE_URL is not configured")
    provider = TeiEmbeddings(TeiConfiguration(base_url=base_url))

    with provider:
        documents = provider.embed_documents(("Ruff reported an undefined name.",))
        queries = provider.embed_queries(("undefined import in lint",))

    assert len(documents[0]) == 768
    assert len(queries[0]) == 768
