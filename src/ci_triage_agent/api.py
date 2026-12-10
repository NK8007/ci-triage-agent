"""FastAPI service for CI triage and human review."""

import asyncio
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, cast
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ci_triage_agent.a2a import (
    A2AMessage,
    A2ARole,
    A2ATask,
    AgentCard,
    Artifact,
    ReviewMessageData,
    SendMessageRequest,
    SendMessageResponse,
    TaskState,
    TaskStatus,
    build_agent_card,
)
from ci_triage_agent.config import CheckpointBackend, Settings
from ci_triage_agent.fixtures import TriageFixture
from ci_triage_agent.github_client import GitHubActionsClient, GitHubClientError
from ci_triage_agent.graph import (
    resume_triage,
    resume_triage_async,
    start_triage,
    start_triage_async,
)
from ci_triage_agent.release_agent import ReleaseCheckerAgent
from ci_triage_agent.release_checker import ReleaseCheckRequest
from ci_triage_agent.review import ReviewDecision, ReviewSnapshot
from ci_triage_agent.supervisor import SupervisorResult, run_supervisor_experiment
from ci_triage_agent.triage_model import TriageModel, create_triage_model


class ApiDependencies:
    """Runtime dependencies replaceable in application tests."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        database_path: Path = Path(".cta/api.sqlite"),
        repository_root: Path | None = None,
        model: TriageModel | None = None,
        github_factory: Any = GitHubActionsClient,
    ) -> None:
        self.settings = settings or Settings()
        self.database_path = database_path
        self.repository_root = repository_root or Path.cwd()
        self.model = model or create_triage_model(self.settings)
        self.github_factory = github_factory
        self.snapshots: dict[str, ReviewSnapshot] = {}
        self.a2a_tasks: dict[str, A2ATask] = {}
        self.github_investigators: dict[str, Any] = {}


class TriageStartRequest(BaseModel):
    """Request to start one failed-run triage."""

    model_config = ConfigDict(extra="forbid")

    repository: str = Field(pattern=r"^[^/]+/[^/]+$")
    run_id: int = Field(gt=0)
    fixture: TriageFixture | None = None


class TriageStartResponse(BaseModel):
    """The current review snapshot created by the start request."""

    thread_id: str
    awaiting_review: bool
    result: object


class ReviewResponse(BaseModel):
    """The snapshot after a human-review decision."""

    thread_id: str
    awaiting_review: bool
    result: object


class ReleaseCheckPayload(BaseModel):
    """Caller-provided evidence for release readiness."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    expected_branch: str = Field(default="main", min_length=1)
    ci_passed: bool
    tests_passed: bool
    coverage_percent: float = Field(ge=0, le=100)


class SupervisorPayload(ReleaseCheckPayload):
    """Inputs for the opt-in supervisor experiment."""

    fixture: TriageFixture


def create_app(dependencies: ApiDependencies | None = None) -> FastAPI:
    """Create an API application with replaceable runtime dependencies."""
    runtime = dependencies or ApiDependencies()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.runtime = runtime
        yield

    app = FastAPI(title="ci-triage-agent", version="0.3.0", lifespan=lifespan)
    app.state.runtime = runtime
    app.include_router(_router())
    return app


def _router() -> Any:
    from fastapi import APIRouter

    router = APIRouter()

    @router.get("/health")
    async def health(request: Request) -> dict[str, str]:
        del request
        return {"status": "ok"}

    @router.get(
        "/.well-known/agent-card.json",
        response_model=AgentCard,
        response_model_by_alias=True,
    )
    async def agent_card(request: Request) -> JSONResponse:
        card = build_agent_card(str(request.base_url))
        body = card.model_dump_json(by_alias=True).encode("utf-8")
        etag = f'"{hashlib.sha256(body).hexdigest()}"'
        if request.headers.get("If-None-Match") == etag:
            return JSONResponse(status_code=304, content=None)
        return JSONResponse(
            content=card.model_dump(mode="json", by_alias=True),
            headers={
                "Cache-Control": "public, max-age=3600",
                "ETag": etag,
            },
        )

    @router.post(
        "/a2a/v1/message:send",
        response_model=SendMessageResponse,
        response_model_by_alias=True,
        status_code=202,
    )
    async def a2a_send_message(
        payload: SendMessageRequest,
        runtime: Annotated[ApiDependencies, Depends(_runtime)],
    ) -> SendMessageResponse:
        if payload.message.task_id is not None:
            return await _continue_a2a_task(payload.message, runtime)
        _validate_new_a2a_message(payload.message)
        data = _a2a_data_part(payload.message, "triage requires")
        start_payload = TriageStartRequest.model_validate(data)
        fixture = start_payload.fixture or await _fetch_fixture(runtime, start_payload)
        investigation_factory = (
            None
            if start_payload.fixture is not None
            else lambda: GitHubActionsClient(runtime.settings.github_token)
        )
        task_id = str(uuid4())
        thread_id = f"a2a-{task_id}"
        snapshot = await _start_snapshot(
            runtime,
            fixture,
            thread_id,
            investigation_factory,
        )
        runtime.snapshots[thread_id] = snapshot
        if investigation_factory is not None:
            runtime.github_investigators[thread_id] = investigation_factory
        task = _a2a_task_from_snapshot(
            task_id,
            payload.message.context_id,
            payload.message,
            snapshot,
            start_payload,
        )
        runtime.a2a_tasks[task_id] = task
        return SendMessageResponse(task=task)

    @router.get(
        "/a2a/v1/tasks/{task_id}",
        response_model=A2ATask,
        response_model_by_alias=True,
    )
    async def a2a_get_task(
        task_id: str,
        runtime: Annotated[ApiDependencies, Depends(_runtime)],
    ) -> A2ATask:
        task = runtime.a2a_tasks.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="A2A task not found")
        return task

    @router.post(
        "/a2a/v1/release-check",
        response_model=A2ATask,
        response_model_by_alias=True,
    )
    async def a2a_release_check(
        payload: ReleaseCheckPayload,
        runtime: Annotated[ApiDependencies, Depends(_runtime)],
    ) -> A2ATask:
        request = ReleaseCheckRequest(
            version=payload.version,
            commit=payload.commit,
            expected_branch=payload.expected_branch,
        )
        return ReleaseCheckerAgent().check(
            request,
            repository=runtime.repository_root,
            ci_passed=payload.ci_passed,
            tests_passed=payload.tests_passed,
            coverage_percent=payload.coverage_percent,
        )

    @router.post("/experiments/supervisor", response_model=SupervisorResult)
    async def supervisor_experiment(
        payload: SupervisorPayload,
        runtime: Annotated[ApiDependencies, Depends(_runtime)],
    ) -> SupervisorResult:
        settings = runtime.settings
        if not settings.supervisor_enabled:
            raise HTTPException(status_code=404, detail="supervisor experiment is disabled")
        return await asyncio.to_thread(
            run_supervisor_experiment,
            payload.fixture,
            runtime.model,
            ReleaseCheckRequest(
                version=payload.version,
                commit=payload.commit,
                expected_branch=payload.expected_branch,
            ),
            repository=runtime.repository_root,
            baseline_database_path=runtime.database_path.with_name("supervisor-baseline.sqlite"),
            supervisor_database_path=runtime.database_path.with_name("supervisor.sqlite"),
            ci_passed=payload.ci_passed,
            tests_passed=payload.tests_passed,
            coverage_percent=payload.coverage_percent,
            enabled=settings.supervisor_enabled,
            max_steps=settings.supervisor_max_steps,
            timeout_seconds=settings.supervisor_timeout_seconds,
        )

    @router.post("/triage", response_model=TriageStartResponse, status_code=202)
    async def start(
        payload: TriageStartRequest,
        runtime: Annotated[ApiDependencies, Depends(_runtime)],
    ) -> TriageStartResponse:
        fixture = payload.fixture or await _fetch_fixture(runtime, payload)
        investigation_factory = (
            None
            if payload.fixture is not None
            else lambda: GitHubActionsClient(runtime.settings.github_token)
        )
        thread_id = f"{payload.repository.replace('/', '-')}-{payload.run_id}"
        snapshot = await _start_snapshot(
            runtime,
            fixture,
            thread_id,
            investigation_factory,
        )
        if investigation_factory is not None:
            runtime.github_investigators[thread_id] = investigation_factory
        runtime.snapshots[thread_id] = snapshot
        return _response(snapshot)

    @router.post("/triage/{thread_id}/review", response_model=ReviewResponse)
    async def review(
        thread_id: str,
        decision: ReviewDecision,
        runtime: Annotated[ApiDependencies, Depends(_runtime)],
    ) -> ReviewResponse:
        if thread_id not in runtime.snapshots:
            raise HTTPException(status_code=404, detail="triage thread not found")
        snapshot = await _resume_snapshot(
            runtime,
            thread_id,
            decision,
            runtime.github_investigators.get(thread_id),
        )
        runtime.snapshots[thread_id] = snapshot
        return _review_response(snapshot)

    @router.get("/triage/{thread_id}/events")
    async def events(
        thread_id: str,
        runtime: Annotated[ApiDependencies, Depends(_runtime)],
    ) -> StreamingResponse:
        snapshot = runtime.snapshots.get(thread_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="triage thread not found")
        return StreamingResponse(
            _snapshot_events(thread_id, runtime),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    return router


def _runtime(request: Request) -> ApiDependencies:
    return cast("ApiDependencies", request.app.state.runtime)


async def _start_snapshot(
    runtime: ApiDependencies,
    fixture: TriageFixture,
    thread_id: str,
    github_client_factory: Any = None,
) -> ReviewSnapshot:
    if runtime.settings.checkpoint_backend is CheckpointBackend.POSTGRES:
        if runtime.settings.database_url is None:
            raise RuntimeError("postgres backend requires database_url")
        return await start_triage_async(
            fixture,
            runtime.model,
            database_url=runtime.settings.database_url.get_secret_value(),
            thread_id=thread_id,
            github_client_factory=github_client_factory,
        )
    return await asyncio.to_thread(
        start_triage,
        fixture,
        runtime.model,
        database_path=runtime.database_path,
        thread_id=thread_id,
        github_client_factory=github_client_factory,
    )


async def _resume_snapshot(
    runtime: ApiDependencies,
    thread_id: str,
    decision: ReviewDecision,
    github_client_factory: Any = None,
) -> ReviewSnapshot:
    if runtime.settings.checkpoint_backend is CheckpointBackend.POSTGRES:
        if runtime.settings.database_url is None:
            raise RuntimeError("postgres backend requires database_url")
        return await resume_triage_async(
            runtime.model,
            database_url=runtime.settings.database_url.get_secret_value(),
            thread_id=thread_id,
            decision=decision,
            github_client_factory=github_client_factory,
        )
    return await asyncio.to_thread(
        resume_triage,
        runtime.model,
        database_path=runtime.database_path,
        thread_id=thread_id,
        decision=decision,
        github_client_factory=github_client_factory,
    )


async def _fetch_fixture(
    runtime: ApiDependencies,
    payload: TriageStartRequest,
) -> TriageFixture:
    try:
        async with runtime.github_factory(runtime.settings.github_token) as client:
            return cast(
                "TriageFixture",
                await client.fetch_fixture(payload.repository, payload.run_id),
            )
    except (GitHubClientError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _snapshot_events(
    thread_id: str,
    runtime: ApiDependencies,
) -> AsyncIterator[str]:
    snapshot = runtime.snapshots[thread_id]
    event = "review" if snapshot.awaiting_review else "complete"
    yield "event: status\ndata: started\n\n"
    yield f"event: {event}\ndata: {snapshot.model_dump_json()}\n\n"


def _response(snapshot: ReviewSnapshot) -> TriageStartResponse:
    return TriageStartResponse(
        thread_id=snapshot.thread_id,
        awaiting_review=snapshot.awaiting_review,
        result=snapshot.result.model_dump(mode="json"),
    )


def _review_response(snapshot: ReviewSnapshot) -> ReviewResponse:
    return ReviewResponse(
        thread_id=snapshot.thread_id,
        awaiting_review=snapshot.awaiting_review,
        result=snapshot.result.model_dump(mode="json"),
    )


def _validate_new_a2a_message(message: A2AMessage) -> None:
    if message.role is not A2ARole.USER:
        raise HTTPException(status_code=422, detail="send-message requires ROLE_USER")


def _a2a_data_part(message: A2AMessage, prefix: str) -> dict[str, Any]:
    data_parts = [part.data for part in message.parts if part.data is not None]
    if len(data_parts) != 1 or data_parts[0] is None:
        raise HTTPException(
            status_code=422,
            detail=f"{prefix} exactly one structured data part",
        )
    return data_parts[0]


async def _continue_a2a_task(
    message: A2AMessage,
    runtime: ApiDependencies,
) -> SendMessageResponse:
    if message.role is not A2ARole.USER:
        raise HTTPException(status_code=422, detail="follow-up requires ROLE_USER")
    task_id = message.task_id
    task = runtime.a2a_tasks.get(cast("str", task_id))
    if task is None:
        raise HTTPException(status_code=404, detail="A2A task not found")
    if task.status.state is not TaskState.INPUT_REQUIRED:
        raise HTTPException(status_code=409, detail="A2A task is not awaiting review")
    if message.context_id is not None and message.context_id != task.context_id:
        raise HTTPException(status_code=422, detail="A2A context does not match task")
    data = ReviewMessageData.model_validate(_a2a_data_part(message, "review requires"))
    decision = ReviewDecision.model_validate(data.model_dump())
    thread_id = str((task.metadata or {}).get("thread_id", ""))
    snapshot = await _resume_snapshot(
        runtime,
        thread_id,
        decision,
        runtime.github_investigators.get(thread_id),
    )
    runtime.snapshots[thread_id] = snapshot
    updated = _updated_a2a_task(task, message, snapshot)
    runtime.a2a_tasks[task.id] = updated
    return SendMessageResponse(task=updated)


def _updated_a2a_task(
    task: A2ATask,
    review_message: A2AMessage,
    snapshot: ReviewSnapshot,
) -> A2ATask:
    state = TaskState.INPUT_REQUIRED if snapshot.awaiting_review else TaskState.COMPLETED
    status = TaskStatus(
        state=state,
        message=A2AMessage.model_validate(
            {
                "role": A2ARole.AGENT,
                "contextId": task.context_id,
                "taskId": task.id,
                "parts": [
                    {
                        "text": (
                            "Human review is required after rejection."
                            if snapshot.awaiting_review
                            else "Diagnosis review completed without publication."
                        )
                    }
                ],
            }
        ),
        timestamp=datetime.now(UTC),
    )
    artifact = Artifact.model_validate(
        {
            "artifactId": f"{task.id}-diagnosis",
            "name": "CI diagnosis",
            "description": "Reviewed diagnosis; publication remains disabled.",
            "parts": [
                {
                    "data": snapshot.result.model_dump(mode="json"),
                    "mediaType": "application/json",
                }
            ],
        }
    )
    return A2ATask.model_validate(
        {
            **task.model_dump(mode="json", by_alias=True),
            "status": status,
            "artifacts": [artifact],
            "history": [*task.history, review_message, status.message],
        }
    )


def _a2a_task_from_snapshot(
    task_id: str,
    context_id: str | None,
    request: A2AMessage,
    snapshot: ReviewSnapshot,
    payload: TriageStartRequest,
) -> A2ATask:
    state = TaskState.INPUT_REQUIRED if snapshot.awaiting_review else TaskState.COMPLETED
    status_message = A2AMessage.model_validate(
        {
            "role": A2ARole.AGENT,
            "contextId": context_id,
            "taskId": task_id,
            "parts": [
                {
                    "text": (
                        "Human review is required before publication."
                        if snapshot.awaiting_review
                        else "Diagnosis completed."
                    )
                }
            ],
        }
    )
    artifact = Artifact.model_validate(
        {
            "artifactId": f"{task_id}-diagnosis",
            "name": "CI diagnosis",
            "description": "Diagnosis awaiting explicit human review.",
            "parts": [
                {
                    "data": snapshot.result.model_dump(mode="json"),
                    "mediaType": "application/json",
                }
            ],
        }
    )
    return A2ATask.model_validate(
        {
            "id": task_id,
            "contextId": context_id,
            "status": TaskStatus(
                state=state,
                message=status_message,
                timestamp=datetime.now(UTC),
            ),
            "artifacts": [artifact],
            "history": [request],
            "metadata": {
                "repository": payload.repository,
                "run_id": payload.run_id,
                "thread_id": snapshot.thread_id,
                "publication": "disabled",
            },
        }
    )


app = create_app()
