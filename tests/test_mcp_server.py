from datetime import UTC, datetime

import pytest

from ci_triage_agent.github_client import FailedRunSummary
from ci_triage_agent.indexing import DocumentSource, TextChunk
from ci_triage_agent.log_reduction import ReducedLog
from ci_triage_agent.mcp_server import (
    get_log_excerpt,
    list_failed_runs,
    search_similar_issues,
    server,
)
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


def test_server_has_only_read_only_tools() -> None:
    assert server.name == "ci-triage-agent"
    assert {"list_failed_runs", "get_log_excerpt", "search_similar_issues"}.issubset(
        {tool.name for tool in server._tool_manager.list_tools()}
    )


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
        "ci_triage_agent.mcp_server.SentenceTransformersEmbeddings",
        Embeddings,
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
