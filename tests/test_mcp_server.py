from datetime import UTC, datetime

import pytest

from ci_triage_agent.github_client import FailedRunSummary
from ci_triage_agent.mcp_server import list_failed_runs, server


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


def test_server_has_only_read_only_failed_run_tool() -> None:
    assert server.name == "ci-triage-agent"
    assert "list_failed_runs" in {tool.name for tool in server._tool_manager.list_tools()}
