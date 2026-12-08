"""FastAPI service for CI triage and human review."""

import asyncio
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, cast

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ci_triage_agent.a2a import AgentCard, build_agent_card
from ci_triage_agent.config import CheckpointBackend, Settings
from ci_triage_agent.fixtures import TriageFixture
from ci_triage_agent.github_client import GitHubActionsClient, GitHubClientError
from ci_triage_agent.graph import (
    resume_triage,
    resume_triage_async,
    start_triage,
    start_triage_async,
)
from ci_triage_agent.review import ReviewDecision, ReviewSnapshot
from ci_triage_agent.triage_model import TriageModel, create_triage_model


class ApiDependencies:
    """Runtime dependencies replaceable in application tests."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        database_path: Path = Path(".cta/api.sqlite"),
        model: TriageModel | None = None,
        github_factory: Any = GitHubActionsClient,
    ) -> None:
        self.settings = settings or Settings()
        self.database_path = database_path
        self.model = model or create_triage_model(self.settings)
        self.github_factory = github_factory
        self.snapshots: dict[str, ReviewSnapshot] = {}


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

    @router.post("/triage", response_model=TriageStartResponse, status_code=202)
    async def start(
        payload: TriageStartRequest,
        runtime: Annotated[ApiDependencies, Depends(_runtime)],
    ) -> TriageStartResponse:
        fixture = payload.fixture or await _fetch_fixture(runtime, payload)
        thread_id = f"{payload.repository.replace('/', '-')}-{payload.run_id}"
        snapshot = await _start_snapshot(runtime, fixture, thread_id)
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
        snapshot = await _resume_snapshot(runtime, thread_id, decision)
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
) -> ReviewSnapshot:
    if runtime.settings.checkpoint_backend is CheckpointBackend.POSTGRES:
        if runtime.settings.database_url is None:
            raise RuntimeError("postgres backend requires database_url")
        return await start_triage_async(
            fixture,
            runtime.model,
            database_url=runtime.settings.database_url.get_secret_value(),
            thread_id=thread_id,
        )
    return await asyncio.to_thread(
        start_triage,
        fixture,
        runtime.model,
        database_path=runtime.database_path,
        thread_id=thread_id,
    )


async def _resume_snapshot(
    runtime: ApiDependencies,
    thread_id: str,
    decision: ReviewDecision,
) -> ReviewSnapshot:
    if runtime.settings.checkpoint_backend is CheckpointBackend.POSTGRES:
        if runtime.settings.database_url is None:
            raise RuntimeError("postgres backend requires database_url")
        return await resume_triage_async(
            runtime.model,
            database_url=runtime.settings.database_url.get_secret_value(),
            thread_id=thread_id,
            decision=decision,
        )
    return await asyncio.to_thread(
        resume_triage,
        runtime.model,
        database_path=runtime.database_path,
        thread_id=thread_id,
        decision=decision,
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


app = create_app()
