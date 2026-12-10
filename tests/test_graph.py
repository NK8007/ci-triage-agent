from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ci_triage_agent.config import (
    OpenAICompatibleProfile,
    ProviderProfileName,
    Settings,
)
from ci_triage_agent.fixtures import TriageFixture, load_fixture
from ci_triage_agent.github_client import CommitDiff, FailedRunSummary, FileAtCommit
from ci_triage_agent.graph import (
    get_triage_status,
    resume_triage,
    run_triage,
    start_triage,
)
from ci_triage_agent.indexing import (
    DocumentSource,
    IndexDocument,
    IndexManifest,
    TextChunk,
    corpus_version,
)
from ci_triage_agent.log_reduction import ReducedLog, extract_error_path
from ci_triage_agent.models import FailureCategory
from ci_triage_agent.retrieval import HybridRetriever
from ci_triage_agent.review import ReviewAction, ReviewDecision
from ci_triage_agent.triage_model import (
    FakeTriageModel,
    OpenAICompatibleTriageModel,
    create_triage_model,
)
from ci_triage_agent.vector_store import QdrantVectorStore, SearchResult

FIXTURE_PATH = Path(__file__).parents[1] / "data" / "fixtures" / "home-assistant-47639557296.json"


def test_fake_graph_triages_fixture_offline() -> None:
    result = run_triage(load_fixture(FIXTURE_PATH), FakeTriageModel())

    assert result.category is FailureCategory.LINT
    assert result.owner == "@BookCatKid"
    assert result.confidence == 0.9
    assert {evidence.detail for evidence in result.evidence} == {
        "tests/components/any_list/test_todo.py",
        "homeassistant/components/meteoalarm/config_flow.py",
    }


def test_fake_model_is_default_provider() -> None:
    model = create_triage_model(Settings())

    assert isinstance(model, FakeTriageModel)


@pytest.mark.parametrize(
    "profile",
    [ProviderProfileName.LOCAL, ProviderProfileName.API, ProviderProfileName.SELFHOSTED],
)
def test_openai_compatible_provider_profiles_share_adapter(
    profile: ProviderProfileName,
) -> None:
    remote = OpenAICompatibleProfile(
        base_url="http://localhost:9000/v1",
        model="triage-model",
    )
    if profile is ProviderProfileName.LOCAL:
        settings = Settings(profile=profile, local=remote)
    elif profile is ProviderProfileName.API:
        settings = Settings(profile=profile, api=remote)
    else:
        settings = Settings(profile=profile, selfhosted=remote)

    assert isinstance(create_triage_model(settings), OpenAICompatibleTriageModel)


def test_graph_rejects_non_failure_runs() -> None:
    fixture = load_fixture(FIXTURE_PATH).model_copy(
        update={
            "source": load_fixture(FIXTURE_PATH).source.model_copy(update={"conclusion": "success"})
        }
    )

    with pytest.raises(ValueError, match="failed runs only"):
        run_triage(fixture, FakeTriageModel())


def test_graph_rejects_invalid_recursion_limit() -> None:
    with pytest.raises(ValueError, match="recursion_limit"):
        run_triage(load_fixture(FIXTURE_PATH), FakeTriageModel(), recursion_limit=0)


def test_graph_routes_investigation_categories_through_context() -> None:
    fixture = TriageFixture.model_validate(load_fixture(FIXTURE_PATH).model_dump(mode="python"))

    class TestModel(FakeTriageModel):
        def classify(self, reduced_log: object) -> FailureCategory:
            return FailureCategory.TEST

    result = run_triage(fixture, TestModel())

    assert result.category is FailureCategory.TEST


def test_extracts_owner_path_from_pytest_signature() -> None:
    assert (
        extract_error_path("pytest:failed:tests/components/example/test_api.py::test_call")
        == "tests/components/example/test_api.py"
    )


def test_openai_adapter_validates_structured_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class StubCompletions:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"category":"lint"}'))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3),
            )

    stub_client = SimpleNamespace(
        chat=SimpleNamespace(completions=StubCompletions()),
    )
    monkeypatch.setattr(
        "ci_triage_agent.triage_model.OpenAI",
        lambda **_: stub_client,
    )
    model = OpenAICompatibleTriageModel(
        OpenAICompatibleProfile(
            base_url="http://localhost:9000/v1",
            model="triage-model",
        )
    )

    category = model.classify(
        ReducedLog(
            lines=("tests/test_api.py:10: error",),
            error_signatures=("ruff:E000:tests/test_api.py",),
            truncated=False,
        )
    )

    assert category is FailureCategory.LINT
    assert calls[0]["model"] == "triage-model"
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert model.last_usage is not None
    assert model.last_usage.input_tokens == 10
    assert model.last_usage.output_tokens == 3


def test_graph_interrupts_and_resumes_approval_from_sqlite(tmp_path: Path) -> None:
    database_path = tmp_path / "checkpoints" / "triage.sqlite"
    pending = start_triage(
        load_fixture(FIXTURE_PATH),
        FakeTriageModel(),
        database_path=database_path,
        thread_id="run-47639557296",
    )

    assert pending.awaiting_review is True
    assert database_path.is_file()

    resumed = resume_triage(
        FakeTriageModel(),
        database_path=database_path,
        thread_id=pending.thread_id,
        decision=ReviewDecision(action=ReviewAction.APPROVE),
    )

    assert resumed.awaiting_review is False
    assert resumed.result == pending.result


def test_graph_applies_edited_diagnosis(tmp_path: Path) -> None:
    pending = start_triage(
        load_fixture(FIXTURE_PATH),
        FakeTriageModel(),
        database_path=tmp_path / "triage.sqlite",
        thread_id="edit-run",
    )
    edited_result = pending.result.model_copy(
        update={"suggested_steps": ("Run the corrected lint check.",)}
    )

    resumed = resume_triage(
        FakeTriageModel(),
        database_path=tmp_path / "triage.sqlite",
        thread_id=pending.thread_id,
        decision=ReviewDecision(action=ReviewAction.EDIT, result=edited_result),
    )

    assert resumed.awaiting_review is False
    assert resumed.result == edited_result


def test_rejected_review_returns_to_investigation_and_interrupts_again(
    tmp_path: Path,
) -> None:
    pending = start_triage(
        load_fixture(FIXTURE_PATH),
        FakeTriageModel(),
        database_path=tmp_path / "triage.sqlite",
        thread_id="reject-run",
    )

    retried = resume_triage(
        FakeTriageModel(),
        database_path=tmp_path / "triage.sqlite",
        thread_id=pending.thread_id,
        decision=ReviewDecision(
            action=ReviewAction.REJECT,
            feedback="Check the exact owner for the second diagnostic.",
        ),
    )

    assert retried.awaiting_review is True
    assert retried.thread_id == pending.thread_id
    assert retried.result.suggested_steps == (
        "Address the review feedback and inspect the diagnostics.",
    )


def test_get_triage_status_reads_pending_checkpoint(tmp_path: Path) -> None:
    database_path = tmp_path / "triage.sqlite"
    pending = start_triage(
        load_fixture(FIXTURE_PATH),
        FakeTriageModel(),
        database_path=database_path,
        thread_id="mcp-status",
    )

    status = get_triage_status(
        FakeTriageModel(),
        database_path=database_path,
        thread_id=pending.thread_id,
    )

    assert status == pending


class StubEmbeddings:
    def embed_queries(self, texts: object) -> tuple[tuple[float, ...], ...]:
        del texts
        values = [0.0] * 768
        values[0] = 1.0
        return (tuple(values),)

    def embed_documents(self, texts: object) -> tuple[tuple[float, ...], ...]:
        del texts
        return ()


def test_graph_uses_retrieval_context_in_diagnosis() -> None:
    source = DocumentSource(
        repository="home-assistant/core",
        url="https://github.com/home-assistant/core/issues/123",
        source_type="issue",
        license="MIT",
        attribution="Public issue #123",
        revision="abc123",
    )
    document = IndexDocument.create(
        document_id="similar",
        title="Similar CI failure",
        text="Undefined Ruff name",
        source=source,
    )
    manifest = IndexManifest(
        runtime="sentence-transformers",
        runtime_version="test",
        corpus_version=corpus_version((document,)),
    )
    chunk = TextChunk(
        chunk_id="similar:0",
        document_id="similar",
        index=0,
        text="Undefined Ruff name",
        token_count=4,
        source=source,
    )
    vector = StubEmbeddings().embed_queries(())[0]
    retriever = HybridRetriever(QdrantVectorStore(manifest))
    retriever.upsert((chunk,), (vector,))

    result = run_triage(
        load_fixture(FIXTURE_PATH),
        FakeTriageModel(),
        retriever=retriever,
        embeddings=StubEmbeddings(),
    )

    assert any(item.source == source.url for item in result.evidence)
    assert any("Public issue #123" in item.detail for item in result.evidence)


def test_graph_includes_documentation_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = load_fixture(FIXTURE_PATH)
    documentation = SearchResult(
        score=0.5,
        chunk=TextChunk(
            chunk_id="docs:0",
            document_id="docs",
            index=0,
            text="Review is required before reporting.",
            token_count=6,
            source=DocumentSource(
                repository="NK8007/ci-triage-agent",
                url="https://github.com/NK8007/ci-triage-agent/blob/main/README.md",
                source_type="documentation",
                license="MIT",
                attribution="README",
                revision="v0.5.0",
                path="README.md",
            ),
        ),
    )
    monkeypatch.setattr(
        "ci_triage_agent.graph.search_similar_issues",
        lambda *args, **kwargs: (),
    )
    monkeypatch.setattr(
        "ci_triage_agent.graph.search_docs",
        lambda *args, **kwargs: (documentation,),
    )

    class Model(FakeTriageModel):
        captured: tuple[SearchResult, ...] = ()

        def diagnose(self, *args: Any, **kwargs: Any) -> Any:
            self.captured = args[5] if len(args) > 5 else ()
            return super().diagnose(*args, **kwargs)

    model = Model()
    retriever = HybridRetriever(
        QdrantVectorStore(
            IndexManifest(
                runtime="sentence-transformers",
                runtime_version="test",
                corpus_version=0x0.to_bytes(32, "big").hex(),
            )
        )
    )
    run_triage(fixture, model, retriever=retriever, embeddings=StubEmbeddings())

    assert model.captured == (documentation,)


def test_graph_adds_bounded_github_investigation_context() -> None:
    fixture = load_fixture(FIXTURE_PATH)

    class RecordingModel(FakeTriageModel):
        context: tuple[str, ...] = ()

        def diagnose(self, *args: Any, **kwargs: Any) -> Any:
            self.context = kwargs.get("investigation_context", args[6] if len(args) > 6 else ())
            return super().diagnose(*args, **kwargs)

    class FakeClient:
        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: object) -> None:
            del args

        async def get_commit_diff(self, repository: str, ref: str, **kwargs: Any) -> CommitDiff:
            del kwargs
            return CommitDiff(
                sha=fixture.source.head_sha,
                files=fixture.changed_files,
                patch="diff --git a/file b/file\n+change",
            )

        async def get_file_at_commit(
            self, repository: str, path: str, ref: str, **kwargs: Any
        ) -> FileAtCommit:
            del kwargs
            return FileAtCommit(
                path=path,
                ref=ref,
                content=f"content of {path}",
                sha=fixture.source.head_sha,
            )

        async def get_previous_runs(
            self, repository: str, **kwargs: Any
        ) -> tuple[FailedRunSummary, ...]:
            del repository, kwargs
            return (
                FailedRunSummary(
                    repository=fixture.source.repository,
                    run_id=fixture.source.run_id - 1,
                    workflow=fixture.source.workflow,
                    title="Previous failure",
                    branch=fixture.source.branch,
                    head_sha=fixture.source.head_sha,
                    url=fixture.source.run_url.replace(
                        str(fixture.source.run_id),
                        str(fixture.source.run_id - 1),
                    ),
                    created_at=fixture.source.created_at,
                    updated_at=fixture.source.updated_at,
                ),
            )

    model = RecordingModel()
    result = run_triage(
        fixture,
        model,
        github_client_factory=FakeClient,
    )

    assert result.category is FailureCategory.LINT
    assert any(item.startswith("commit diff") for item in model.context)
    assert any(item.startswith("file ") for item in model.context)
    assert any(item.startswith("previous failed runs") for item in model.context)


def test_graph_rejects_partial_retrieval_configuration() -> None:
    with pytest.raises(ValueError, match="provided together"):
        run_triage(
            load_fixture(FIXTURE_PATH),
            FakeTriageModel(),
            embeddings=StubEmbeddings(),
        )
