from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from ci_triage_agent.fixtures import load_fixture
from ci_triage_agent.github_client import FailedRunSummary
from ci_triage_agent.indexing import DocumentSource, TextChunk
from ci_triage_agent.log_reduction import ReducedLog
from ci_triage_agent.mcp_server import (
    create_http_app,
    get_log_excerpt,
    get_triage_run_status,
    list_failed_runs,
    review_triage_run,
    search_docs,
    search_similar_issues,
    server,
    triage_run,
)
from ci_triage_agent.models import FailureCategory
from ci_triage_agent.review import ReviewSnapshot
from ci_triage_agent.triage_model import FakeTriageModel
from ci_triage_agent.vector_store import SearchResult


@pytest.mark.asyncio
async def test_list_failed_runs_tool_uses_read_only_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = FailedRunSummary(
        repository="example/repo",
        run_id=123,
        workflow="CI",
        title="Failed run",
        branch="main",
        head_sha="a" * 40,
        url="https://github.com/example/repo/actions/runs/123",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        updated_at=datetime(2026, 1, 1, 0, 1, tzinfo=UTC),
    )
    calls: list[tuple[str, str | None, int]] = []

    class FakeClient:
        def __init__(self, token: object) -> None:
            del token

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: object) -> None:
            del args

        async def list_failed_runs(
            self,
            repository: str,
            *,
            branch: str | None,
            limit: int,
        ) -> tuple[FailedRunSummary, ...]:
            calls.append((repository, branch, limit))
            return (expected,)

    monkeypatch.setattr("ci_triage_agent.mcp_server.GitHubActionsClient", FakeClient)

    result = await list_failed_runs("example/repo", "main", 5)

    assert result == (expected,)
    assert calls == [("example/repo", "main", 5)]


def test_server_exposes_read_and_triage_tools() -> None:
    assert server.name == "ci-triage-agent"
    assert {
        "list_failed_runs",
        "get_log_excerpt",
        "search_similar_issues",
        "triage_run",
        "search_docs",
        "get_triage_run_status",
        "review_triage_run",
    }.issubset({tool.name for tool in server._tool_manager.list_tools()})


@pytest.mark.asyncio
async def test_get_log_excerpt_tool_uses_bounded_client_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = ReducedLog(
        lines=("src/file.py:1:1: F821 Undefined name `VALUE`",),
        error_signatures=("ruff:F821:src/file.py",),
        truncated=False,
    )
    calls: list[tuple[str, int, int]] = []

    class FakeClient:
        def __init__(self, token: object) -> None:
            del token

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: object) -> None:
            del args

        async def get_log_excerpt(
            self,
            repository: str,
            run_id: int,
            *,
            max_lines: int,
        ) -> ReducedLog:
            calls.append((repository, run_id, max_lines))
            return expected

    monkeypatch.setattr("ci_triage_agent.mcp_server.GitHubActionsClient", FakeClient)

    result = await get_log_excerpt("example/repo", 123, 12)

    assert result == expected
    assert calls == [("example/repo", 123, 12)]


@pytest.mark.asyncio
async def test_search_similar_issues_uses_index_and_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = DocumentSource(
        repository="example/repo",
        url="https://github.com/example/repo/issues/1",
        source_type="issue",
        license="MIT",
        attribution="Example project",
        revision="abc123",
    )
    expected = SearchResult(
        score=0.5,
        chunk=TextChunk(
            chunk_id="doc:0",
            document_id="doc",
            index=0,
            text="Restore the missing import.",
            token_count=5,
            source=source,
        ),
    )
    calls: list[tuple[str, tuple[float, ...], int, str | None, str | None]] = []

    class Retriever:
        def search(
            self,
            query: str,
            query_vector: tuple[float, ...],
            *,
            limit: int,
            repository: str | None,
            source_type: str | None,
            revision: str | None = None,
        ) -> tuple[SearchResult, ...]:
            del revision
            calls.append((query, query_vector, limit, repository, source_type))
            return (expected,)

    class Embeddings:
        def embed_queries(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
            assert texts == ("undefined name",)
            return ((1.0, *([0.0] * 767)),)

    monkeypatch.setattr("ci_triage_agent.mcp_server.load_retriever", lambda path: Retriever())
    monkeypatch.setattr(
        "ci_triage_agent.mcp_server.create_embeddings",
        lambda settings: Embeddings(),
    )

    result = await search_similar_issues(
        "undefined name",
        repository="example/repo",
        source_type="issue",
        limit=2,
    )

    assert result == (expected,)
    assert calls == [
        (
            "undefined name",
            (1.0, *([0.0] * 767)),
            2,
            "example/repo",
            "issue",
        )
    ]


@pytest.mark.asyncio
async def test_triage_run_stops_at_human_review_without_publishing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = load_fixture(
        Path(__file__).parents[1] / "data" / "fixtures" / "home-assistant-47639557296.json"
    )

    class FakeClient:
        def __init__(self, token: object) -> None:
            del token

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: object) -> None:
            del args

        async def fetch_fixture(self, repository: str, run_id: int) -> object:
            assert (repository, run_id) == ("home-assistant/core", 47639557296)
            return fixture

    started: list[tuple[Path, str]] = []

    async def fake_to_thread(
        function: Any,
        *args: object,
        **kwargs: Any,
    ) -> object:
        assert function.__name__ == "start_triage"
        started.append((kwargs["database_path"], kwargs["thread_id"]))
        return ReviewSnapshot(
            thread_id=str(kwargs["thread_id"]),
            awaiting_review=True,
            result=FakeTriageModel().diagnose(
                fixture,
                ReducedLog(
                    lines=("error",),
                    error_signatures=(),
                    truncated=False,
                ),
                FailureCategory.UNKNOWN,
                None,
            ),
        )

    monkeypatch.setattr("ci_triage_agent.mcp_server.GitHubActionsClient", FakeClient)
    monkeypatch.setattr("ci_triage_agent.mcp_server.asyncio.to_thread", fake_to_thread)
    monkeypatch.setattr(
        "ci_triage_agent.mcp_server.Settings",
        lambda: SimpleNamespace(
            github_token=None,
            profile="fake",
            mcp_database_path=tmp_path / "mcp.sqlite",
        ),
    )
    monkeypatch.setattr(
        "ci_triage_agent.mcp_server.create_triage_model",
        lambda settings: FakeTriageModel(),
    )

    snapshot = await triage_run("home-assistant/core", 47639557296)

    assert snapshot.awaiting_review is True
    assert snapshot.thread_id == "mcp-home-assistant-core-47639557296"
    assert started == [(tmp_path / "mcp.sqlite", "mcp-home-assistant-core-47639557296")]


@pytest.mark.asyncio
async def test_http_app_exposes_health_and_mcp_endpoint() -> None:
    app = create_http_app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8001",
        ) as client,
    ):
        health = await client.get("/health")
        initialize = await client.post(
            "/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
        )

    assert health.json() == {"status": "ok"}
    assert initialize.status_code in {200, 202, 406}


def test_http_app_reuses_same_tools() -> None:
    app = create_http_app()

    assert server.name == "ci-triage-agent"
    assert app is not None
    assert len(server._tool_manager.list_tools()) == 7


@pytest.mark.asyncio
async def test_search_docs_tool_uses_index(monkeypatch: pytest.MonkeyPatch) -> None:
    source = DocumentSource(
        repository="NK8007/ci-triage-agent",
        url="https://github.com/NK8007/ci-triage-agent/blob/main/README.md",
        source_type="documentation",
        license="MIT",
        attribution="ci-triage-agent README",
        revision="v0.5.0",
        path="README.md",
    )
    expected = SearchResult(
        score=0.5,
        chunk=TextChunk(
            chunk_id="docs:0",
            document_id="docs",
            index=0,
            text="Run triage and review.",
            token_count=4,
            source=source,
        ),
    )
    monkeypatch.setattr(
        "ci_triage_agent.mcp_server.load_retriever",
        lambda path: object(),
    )
    monkeypatch.setattr(
        "ci_triage_agent.mcp_server.create_embeddings",
        lambda settings: object(),
    )
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        "ci_triage_agent.mcp_server.retrieve_docs",
        lambda retriever, embeddings, query, **kwargs: _record_docs_call(
            calls, query, kwargs, expected
        ),
    )

    result = await search_docs(
        "human review",
        repository="NK8007/ci-triage-agent",
        path="README.md",
        limit=2,
    )

    assert result == (expected,)
    assert calls == [
        {
            "query": "human review",
            "repository": "NK8007/ci-triage-agent",
            "path": "README.md",
            "limit": 2,
        }
    ]


def _record_docs_call(
    calls: list[dict[str, object]],
    query: str,
    kwargs: dict[str, object],
    result: SearchResult,
) -> tuple[SearchResult, ...]:
    calls.append({"query": query, **kwargs})
    return (result,)


@pytest.mark.asyncio
async def test_get_triage_status_rejects_non_mcp_thread() -> None:
    with pytest.raises(ValueError, match="does not belong"):
        await get_triage_run_status("ordinary-thread")


@pytest.mark.asyncio
async def test_review_triage_run_requires_pending_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = SimpleNamespace(mcp_database_path=tmp_path / "mcp.sqlite")
    snapshot = ReviewSnapshot(
        thread_id="mcp-run",
        awaiting_review=False,
        result=FakeTriageModel().diagnose(
            load_fixture(
                Path(__file__).parents[1] / "data" / "fixtures" / "home-assistant-47639557296.json"
            ),
            ReducedLog(lines=("error",), error_signatures=(), truncated=False),
            FailureCategory.UNKNOWN,
            None,
        ),
    )
    monkeypatch.setattr("ci_triage_agent.mcp_server.Settings", lambda: settings)
    monkeypatch.setattr(
        "ci_triage_agent.mcp_server._get_mcp_status",
        lambda current, thread_id: snapshot,
    )
    with pytest.raises(ValueError, match="not awaiting review"):
        await review_triage_run("mcp-run", "approve")
