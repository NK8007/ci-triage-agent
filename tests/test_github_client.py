import base64
import io
import zipfile

import httpx
import pytest
from pydantic import SecretStr

from ci_triage_agent.github_client import GitHubActionsClient, GitHubClientError


def _archive() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "Run prek/4_Run prek.txt",
            "tests/test_sample.py:1:1: F821 Undefined name `VALUE`\n"
            "Process completed with exit code 1.\n",
        )
    return buffer.getvalue()


def _handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/runs/123"):
        return httpx.Response(
            200,
            json={
                "id": 123,
                "html_url": "https://github.com/example/repo/actions/runs/123",
                "name": "CI",
                "event": "push",
                "head_branch": "main",
                "head_sha": "a" * 40,
                "display_title": "Fix CI",
                "conclusion": "failure",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:01:00Z",
            },
        )
    if request.url.path.endswith("/runs/123/jobs"):
        assert request.url.params["per_page"] == "100"
        return httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": 456,
                        "name": "lint",
                        "conclusion": "failure",
                        "started_at": "2026-01-01T00:00:10Z",
                        "completed_at": "2026-01-01T00:00:50Z",
                        "steps": [{"number": 4, "name": "Run lint", "conclusion": "failure"}],
                    }
                ]
            },
        )
    if request.url.path.endswith("/runs/123/logs"):
        return httpx.Response(200, content=_archive())
    if request.url.path.endswith("/commits/" + "a" * 40):
        return httpx.Response(
            200,
            json={
                "sha": "a" * 40,
                "files": [
                    {
                        "filename": "tests/test_sample.py",
                        "status": "modified",
                        "additions": 2,
                        "deletions": 1,
                        "patch": "@@ -1 +1,2 @@\n+VALUE",
                    }
                ],
            },
        )
    if request.url.path.endswith("/contents/CODEOWNERS"):
        return httpx.Response(
            200,
            json={"content": base64.b64encode(b"/tests/ @core-team\n").decode()},
        )
    return httpx.Response(404, json={"message": "not found"})


@pytest.mark.asyncio
async def test_fetches_failed_run_as_fixture() -> None:
    transport = httpx.MockTransport(_handler)
    async with GitHubActionsClient(transport=transport) as client:
        fixture = await client.fetch_fixture("example/repo", 123)

    assert fixture.source.repository == "example/repo"
    assert fixture.jobs[0].failed_steps[0].name == "Run lint"
    assert fixture.error_signatures == ("ruff:F821:tests/test_sample.py",)
    assert fixture.changed_files[0].path == "tests/test_sample.py"
    assert fixture.codeowners == ("/tests/ @core-team",)


@pytest.mark.asyncio
async def test_fetch_fixture_adds_generic_signature_without_diagnostic() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        response = _handler(request)
        if request.url.path.endswith("/runs/123/logs"):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr(
                    "job/setup.txt",
                    "Failed to download action archive after 3 attempts.\n",
                )
            return httpx.Response(200, content=buffer.getvalue())
        return response

    async with GitHubActionsClient(transport=httpx.MockTransport(handler)) as client:
        fixture = await client.fetch_fixture("example/repo", 123)

    assert fixture.error_signatures == ("github-actions:job-failure:123",)


@pytest.mark.asyncio
async def test_retries_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    async def no_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr("ci_triage_agent.github_client.asyncio.sleep", no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"ok": True})

    async with GitHubActionsClient(
        transport=httpx.MockTransport(handler),
        max_retries=1,
    ) as client:
        payload = await client._get_json("/test")

    assert payload == {"ok": True}
    assert calls == 2


@pytest.mark.asyncio
async def test_does_not_retry_client_error() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(403, json={"message": "forbidden"})

    async with GitHubActionsClient(
        transport=httpx.MockTransport(handler),
        max_retries=2,
    ) as client:
        with pytest.raises(GitHubClientError, match="HTTP 403"):
            await client._get_json("/test")

    assert calls == 1


@pytest.mark.asyncio
async def test_rejects_successful_run() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"conclusion": "success"})

    async with GitHubActionsClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(GitHubClientError, match="did not fail"):
            await client.fetch_fixture("example/repo", 123)


def test_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="owner/name"):
        asyncio_test_run("bad")


def asyncio_test_run(repository: str) -> None:
    from ci_triage_agent.github_client import _split_repository

    _split_repository(repository)


@pytest.mark.asyncio
async def test_rejects_oversized_log() -> None:
    async with GitHubActionsClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"1234")),
        max_log_bytes=3,
    ) as client:
        with pytest.raises(GitHubClientError, match="safety limit"):
            await client._get_bytes("/logs", max_bytes=3)


@pytest.mark.asyncio
async def test_sends_bearer_token_without_exposing_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer read-only-token"
        return httpx.Response(200, json={"ok": True})

    async with GitHubActionsClient(
        token=SecretStr("read-only-token"),
        transport=httpx.MockTransport(handler),
    ) as client:
        await client._get_json("/test")


@pytest.mark.asyncio
async def test_rejects_invalid_log_archive() -> None:
    async with GitHubActionsClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"not-zip"))
    ) as client:
        archive = await client._get_bytes("/logs", max_bytes=100)
        with pytest.raises(GitHubClientError, match="invalid log archive"):
            client._extract_log_lines(archive)


@pytest.mark.asyncio
async def test_lists_failed_runs_without_logs() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        assert request.url.params["status"] == "failure"
        assert request.url.params["branch"] == "dev"
        return httpx.Response(
            200,
            json={
                "workflow_runs": [
                    {
                        "id": 123,
                        "name": "CI",
                        "display_title": "Fix CI",
                        "head_branch": "dev",
                        "head_sha": "a" * 40,
                        "html_url": "https://github.com/example/repo/actions/runs/123",
                        "created_at": "2026-01-01T00:00:00Z",
                        "updated_at": "2026-01-01T00:01:00Z",
                    }
                ]
            },
        )

    async with GitHubActionsClient(transport=httpx.MockTransport(handler)) as client:
        runs = await client.list_failed_runs("example/repo", branch="dev", limit=5)

    assert len(runs) == 1
    assert runs[0].run_id == 123
    assert calls == ["/repos/example/repo/actions/runs"]


@pytest.mark.asyncio
async def test_get_log_excerpt_only_fetches_log_archive() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, content=_archive())

    async with GitHubActionsClient(transport=httpx.MockTransport(handler)) as client:
        excerpt = await client.get_log_excerpt("example/repo", 123, max_lines=2)

    assert len(excerpt.lines) <= 2
    assert excerpt.error_signatures == ("ruff:F821:tests/test_sample.py",)
    assert calls == ["/repos/example/repo/actions/runs/123/logs"]


@pytest.mark.asyncio
async def test_get_log_excerpt_rejects_invalid_line_limit() -> None:
    async with GitHubActionsClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(500))
    ) as client:
        with pytest.raises(ValueError, match="max_lines"):
            await client.get_log_excerpt("example/repo", 123, max_lines=101)


@pytest.mark.asyncio
async def test_get_file_at_commit_returns_bounded_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["ref"] == "abc123"
        return httpx.Response(
            200,
            json={
                "type": "file",
                "encoding": "base64",
                "sha": "a" * 40,
                "content": base64.b64encode(b"hello\n").decode(),
            },
        )

    async with GitHubActionsClient(transport=httpx.MockTransport(handler)) as client:
        result = await client.get_file_at_commit(
            "example/repo",
            "src/example.py",
            "abc123",
            max_bytes=20,
        )

    assert result.content == "hello\n"
    assert result.path == "src/example.py"


@pytest.mark.asyncio
async def test_get_file_at_commit_rejects_binary_or_large_content() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "type": "file",
                "encoding": "base64",
                "sha": "a" * 40,
                "content": base64.b64encode(b"\xff").decode(),
            },
        )

    async with GitHubActionsClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(GitHubClientError, match="UTF-8"):
            await client.get_file_at_commit("example/repo", "file.bin", "abc123")


@pytest.mark.asyncio
async def test_get_file_at_commit_rejects_path_traversal() -> None:
    async with GitHubActionsClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(500))
    ) as client:
        with pytest.raises(ValueError, match="repository-relative"):
            await client.get_file_at_commit("example/repo", "../secret", "abc123")


@pytest.mark.asyncio
async def test_get_commit_diff_returns_files_and_patch() -> None:
    async with GitHubActionsClient(transport=httpx.MockTransport(_handler)) as client:
        result = await client.get_commit_diff("example/repo", "a" * 40)

    assert result.files[0].path == "tests/test_sample.py"
    assert "+VALUE" in result.patch


@pytest.mark.asyncio
async def test_get_previous_runs_filters_older_failures() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "workflow_runs": [
                    {
                        "id": run_id,
                        "name": "CI",
                        "display_title": str(run_id),
                        "head_branch": "main",
                        "head_sha": "a" * 40,
                        "html_url": f"https://github.com/example/repo/actions/runs/{run_id}",
                        "created_at": "2026-01-01T00:00:00Z",
                        "updated_at": "2026-01-01T00:01:00Z",
                    }
                    for run_id in (130, 120, 110)
                ]
            },
        )

    async with GitHubActionsClient(transport=httpx.MockTransport(handler)) as client:
        runs = await client.get_previous_runs(
            "example/repo",
            before_run_id=125,
            limit=1,
        )

    assert [run.run_id for run in runs] == [120]
