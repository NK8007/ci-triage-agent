from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from ci_triage_agent.a2a import A2ATask
from ci_triage_agent.api import ApiDependencies, create_app
from ci_triage_agent.config import CheckpointBackend, Settings
from ci_triage_agent.fixtures import load_fixture
from ci_triage_agent.github_client import GitHubClientError
from ci_triage_agent.log_reduction import reduce_log
from ci_triage_agent.models import FailureCategory
from ci_triage_agent.review import ReviewAction
from ci_triage_agent.triage_model import FakeTriageModel

FIXTURE_PATH = Path(__file__).parents[1] / "data" / "fixtures" / "home-assistant-47639557296.json"


@pytest.mark.asyncio
async def test_start_and_approve_triage(tmp_path: Path) -> None:
    fixture = load_fixture(FIXTURE_PATH)
    app = create_app(
        ApiDependencies(
            database_path=tmp_path / "api.sqlite",
            model=FakeTriageModel(),
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        started = await client.post(
            "/triage",
            json={
                "repository": fixture.source.repository,
                "run_id": fixture.source.run_id,
                "fixture": fixture.model_dump(mode="json"),
            },
        )

        assert started.status_code == 202
        assert started.json()["awaiting_review"] is True
        reviewed = await client.post(
            f"/triage/{started.json()['thread_id']}/review",
            json={"action": ReviewAction.APPROVE},
        )

    assert reviewed.status_code == 200
    assert reviewed.json()["awaiting_review"] is False


@pytest.mark.asyncio
async def test_sse_exposes_review_snapshot(tmp_path: Path) -> None:
    fixture = load_fixture(FIXTURE_PATH)
    app = create_app(
        ApiDependencies(
            database_path=tmp_path / "api.sqlite",
            model=FakeTriageModel(),
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        started = await client.post(
            "/triage",
            json={
                "repository": fixture.source.repository,
                "run_id": fixture.source.run_id,
                "fixture": fixture.model_dump(mode="json"),
            },
        )
        events = await client.get(f"/triage/{started.json()['thread_id']}/events")

    assert events.headers["content-type"].startswith("text/event-stream")
    assert "event: review" in events.text
    assert "awaiting_review" in events.text


@pytest.mark.asyncio
async def test_missing_thread_returns_404(tmp_path: Path) -> None:
    app = create_app(
        ApiDependencies(database_path=tmp_path / "api.sqlite", model=FakeTriageModel())
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        reviewed = await client.post(
            "/triage/missing/review",
            json={"action": ReviewAction.APPROVE},
        )

    assert reviewed.status_code == 404


@pytest.mark.asyncio
async def test_health() -> None:
    app = create_app(ApiDependencies(model=FakeTriageModel()))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_agent_card_is_a2a_discoverable() -> None:
    app = create_app(ApiDependencies(model=FakeTriageModel()))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://agent.example",
    ) as client:
        response = await client.get("/.well-known/agent-card.json")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "public, max-age=3600"
    assert response.headers["etag"]
    card = response.json()
    assert card["name"] == "ci-triage-agent"
    assert card["supportedInterfaces"] == [
        {
            "url": "http://agent.example/a2a/v1",
            "protocolBinding": "HTTP+JSON",
            "protocolVersion": "1.0",
        }
    ]
    assert card["capabilities"] == {
        "streaming": True,
        "pushNotifications": False,
        "extendedAgentCard": False,
    }
    assert {skill["id"] for skill in card["skills"]} == {
        "ci-triage",
        "retrieval",
        "release-readiness",
        "human-review",
    }
    assert "never publishes automatically" in card["description"]


@pytest.mark.asyncio
async def test_agent_card_supports_etag_not_modified() -> None:
    app = create_app(ApiDependencies(model=FakeTriageModel()))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://agent.example",
    ) as client:
        first = await client.get("/.well-known/agent-card.json")
        second = await client.get(
            "/.well-known/agent-card.json",
            headers={"If-None-Match": first.headers["etag"]},
        )

    assert second.status_code == 304


@pytest.mark.asyncio
async def test_a2a_release_checker_returns_completed_task(
    monkeypatch: Any,
) -> None:
    expected = A2ATask.model_validate(
        {
            "id": "release-task",
            "status": {"state": "TASK_STATE_COMPLETED"},
            "metadata": {"read_only": True, "publishing": "disabled"},
        }
    )

    class FakeAgent:
        def check(self, request: object, **kwargs: object) -> A2ATask:
            assert kwargs["ci_passed"] is True
            assert kwargs["repository"] == Path.cwd()
            return expected

    monkeypatch.setattr(
        "ci_triage_agent.api.ReleaseCheckerAgent",
        FakeAgent,
    )
    app = create_app(
        ApiDependencies(
            model=FakeTriageModel(),
            repository_root=Path.cwd(),
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://agent.example",
    ) as client:
        response = await client.post(
            "/a2a/v1/release-check",
            json={
                "version": "0.1.0",
                "commit": "a" * 40,
                "ci_passed": True,
                "tests_passed": True,
                "coverage_percent": 90,
            },
        )

    assert response.status_code == 200
    assert response.json()["id"] == "release-task"


@pytest.mark.asyncio
async def test_supervisor_endpoint_is_disabled_by_default(
    tmp_path: Path,
) -> None:
    fixture = load_fixture(FIXTURE_PATH)
    app = create_app(
        ApiDependencies(
            database_path=tmp_path / "api.sqlite",
            model=FakeTriageModel(),
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/experiments/supervisor",
            json={
                "version": "0.1.0",
                "commit": "a" * 40,
                "ci_passed": True,
                "tests_passed": True,
                "coverage_percent": 90,
                "fixture": fixture.model_dump(mode="json"),
            },
        )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_release_endpoints_reject_client_repository_path() -> None:
    app = create_app(ApiDependencies(model=FakeTriageModel()))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/a2a/v1/release-check",
            json={
                "version": "0.1.0",
                "commit": "a" * 40,
                "repository": "C:\\secret",
                "ci_passed": True,
                "tests_passed": True,
                "coverage_percent": 90,
            },
        )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_a2a_send_message_and_get_task(tmp_path: Path) -> None:
    fixture = load_fixture(FIXTURE_PATH)
    app = create_app(
        ApiDependencies(
            database_path=tmp_path / "api.sqlite",
            model=FakeTriageModel(),
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://agent.example",
    ) as client:
        sent = await client.post(
            "/a2a/v1/message:send",
            json={
                "message": {
                    "messageId": "message-1",
                    "contextId": "context-1",
                    "role": "ROLE_USER",
                    "parts": [
                        {
                            "data": {
                                "repository": fixture.source.repository,
                                "run_id": fixture.source.run_id,
                                "fixture": fixture.model_dump(mode="json"),
                            }
                        }
                    ],
                }
            },
        )
        task = await client.get(f"/a2a/v1/tasks/{sent.json()['task']['id']}")

    assert sent.status_code == 202
    assert sent.json()["task"]["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    assert sent.json()["task"]["metadata"]["publication"] == "disabled"
    assert sent.json()["task"]["artifacts"][0]["parts"][0]["data"]["category"] == "lint"
    assert task.json() == sent.json()["task"]


@pytest.mark.asyncio
async def test_a2a_approve_and_reject_review_cycle(tmp_path: Path) -> None:
    fixture = load_fixture(FIXTURE_PATH)
    app = create_app(
        ApiDependencies(
            database_path=tmp_path / "api.sqlite",
            model=FakeTriageModel(),
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://agent.example",
    ) as client:
        started = await client.post(
            "/a2a/v1/message:send",
            json={
                "message": {
                    "role": "ROLE_USER",
                    "parts": [
                        {
                            "data": {
                                "repository": fixture.source.repository,
                                "run_id": fixture.source.run_id,
                                "fixture": fixture.model_dump(mode="json"),
                            }
                        }
                    ],
                }
            },
        )
        task_id = started.json()["task"]["id"]
        rejected = await client.post(
            "/a2a/v1/message:send",
            json={
                "message": {
                    "taskId": task_id,
                    "role": "ROLE_USER",
                    "parts": [
                        {
                            "data": {
                                "action": "reject",
                                "feedback": "Check the owner again.",
                            }
                        }
                    ],
                }
            },
        )
        approved = await client.post(
            "/a2a/v1/message:send",
            json={
                "message": {
                    "taskId": task_id,
                    "role": "ROLE_USER",
                    "parts": [{"data": {"action": "approve"}}],
                }
            },
        )

    assert rejected.json()["task"]["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    assert len(rejected.json()["task"]["history"]) == 3
    assert approved.json()["task"]["status"]["state"] == "TASK_STATE_COMPLETED"
    assert approved.json()["task"]["metadata"]["publication"] == "disabled"


@pytest.mark.asyncio
async def test_a2a_rejects_review_for_unknown_or_closed_task(tmp_path: Path) -> None:
    app = create_app(
        ApiDependencies(
            database_path=tmp_path / "api.sqlite",
            model=FakeTriageModel(),
        )
    )
    runtime = app.state.runtime
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://agent.example",
    ) as client:
        missing = await client.post(
            "/a2a/v1/message:send",
            json={
                "message": {
                    "taskId": "missing",
                    "role": "ROLE_USER",
                    "parts": [{"data": {"action": "approve"}}],
                }
            },
        )
        runtime.a2a_tasks["closed"] = A2ATask.model_validate(
            {
                "id": "closed",
                "status": {"state": "TASK_STATE_COMPLETED"},
                "artifacts": [],
                "history": [],
                "metadata": {},
            }
        )
        closed = await client.post(
            "/a2a/v1/message:send",
            json={
                "message": {
                    "taskId": "closed",
                    "role": "ROLE_USER",
                    "parts": [{"data": {"action": "approve"}}],
                }
            },
        )

    assert missing.status_code == 404
    assert closed.status_code == 409


@pytest.mark.asyncio
async def test_a2a_rejects_non_user_and_missing_data() -> None:
    app = create_app(ApiDependencies(model=FakeTriageModel()))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://agent.example",
    ) as client:
        wrong_role = await client.post(
            "/a2a/v1/message:send",
            json={
                "message": {
                    "role": "ROLE_AGENT",
                    "parts": [{"data": {"repository": "example/repo", "run_id": 1}}],
                }
            },
        )
        wrong_part = await client.post(
            "/a2a/v1/message:send",
            json={
                "message": {
                    "role": "ROLE_USER",
                    "parts": [{"text": "diagnose it"}],
                }
            },
        )

    assert wrong_role.status_code == 422
    assert wrong_part.status_code == 422


@pytest.mark.asyncio
async def test_start_maps_github_errors_to_422(tmp_path: Path) -> None:
    class FailingClient:
        def __init__(self, token: object) -> None:
            del token

        async def __aenter__(self) -> "FailingClient":
            return self

        async def __aexit__(self, *args: object) -> None:
            del args

        async def fetch_fixture(self, repository: str, run_id: int) -> object:
            del repository, run_id
            raise GitHubClientError("run unavailable")

    app = create_app(
        ApiDependencies(
            database_path=tmp_path / "api.sqlite",
            model=FakeTriageModel(),
            github_factory=FailingClient,
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/triage",
            json={"repository": "example/repo", "run_id": 42},
        )

    assert response.status_code == 422
    assert response.json() == {"detail": "run unavailable"}


@pytest.mark.asyncio
async def test_api_uses_async_postgres_checkpoint_backend(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    fixture = load_fixture(FIXTURE_PATH)
    settings = Settings(
        checkpoint_backend=CheckpointBackend.POSTGRES,
        database_url=SecretStr("postgresql://example"),
    )
    app = create_app(
        ApiDependencies(
            settings=settings,
            database_path=tmp_path / "unused.sqlite",
            model=FakeTriageModel(),
        )
    )
    snapshot = SimpleNamespace(
        thread_id="example-thread",
        awaiting_review=True,
        result=FakeTriageModel().diagnose(
            fixture,
            reduce_log(fixture.log_excerpt),
            FailureCategory.LINT,
            "@owner",
        ),
        model_dump_json=lambda: "{}",
    )

    async def fake_start(*args: object, **kwargs: object) -> object:
        del args
        assert kwargs["database_url"] == "postgresql://example"
        return snapshot

    monkeypatch.setattr("ci_triage_agent.api.start_triage_async", fake_start)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/triage",
            json={
                "repository": fixture.source.repository,
                "run_id": fixture.source.run_id,
                "fixture": fixture.model_dump(mode="json"),
            },
        )

    assert response.status_code == 202
    assert response.json()["thread_id"] == "example-thread"
