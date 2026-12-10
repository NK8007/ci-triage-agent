"""MCP server exposing read-only CI triage tools over stdio."""

import asyncio
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route

from ci_triage_agent.config import Settings
from ci_triage_agent.embeddings import SentenceTransformersEmbeddings
from ci_triage_agent.github_client import FailedRunSummary, GitHubActionsClient
from ci_triage_agent.graph import get_triage_status, resume_triage, start_triage
from ci_triage_agent.ingest import load_retriever
from ci_triage_agent.log_reduction import ReducedLog
from ci_triage_agent.models import TriageResult
from ci_triage_agent.retrieval import search_docs as retrieve_docs
from ci_triage_agent.review import ReviewAction, ReviewDecision, ReviewSnapshot
from ci_triage_agent.triage_model import create_triage_model
from ci_triage_agent.vector_store import SearchResult

server = FastMCP(
    "ci-triage-agent",
    instructions=(
        "Access to public or token-authorized failed GitHub Actions runs. "
        "triage_run stops at human review; tools never publish, approve or modify "
        "repository data."
    ),
)


@server.tool()
async def list_failed_runs(
    repository: Annotated[
        str,
        Field(
            pattern=r"^[^/]+/[^/]+$",
            description="GitHub repository in owner/name form.",
        ),
    ],
    branch: Annotated[str | None, Field(description="Optional branch filter.")] = None,
    limit: Annotated[
        int,
        Field(ge=1, le=100, description="Maximum failed runs to return."),
    ] = 10,
) -> tuple[FailedRunSummary, ...]:
    """List recent failed workflow runs without reading full logs."""
    settings = Settings()
    async with GitHubActionsClient(settings.github_token) as client:
        return await client.list_failed_runs(repository, branch=branch, limit=limit)


@server.tool()
async def get_log_excerpt(
    repository: Annotated[
        str,
        Field(
            pattern=r"^[^/]+/[^/]+$",
            description="GitHub repository in owner/name form.",
        ),
    ],
    run_id: Annotated[int, Field(gt=0, description="GitHub Actions run ID.")],
    max_lines: Annotated[
        int,
        Field(ge=1, le=100, description="Maximum output lines."),
    ] = 40,
) -> ReducedLog:
    """Return a bounded, deduplicated log excerpt for one run."""
    settings = Settings()
    async with GitHubActionsClient(settings.github_token) as client:
        return await client.get_log_excerpt(
            repository,
            run_id,
            max_lines=max_lines,
        )


@server.tool()
async def search_similar_issues(
    query: Annotated[
        str,
        Field(min_length=1, description="Failure description or reduced error text."),
    ],
    repository: Annotated[
        str | None,
        Field(
            pattern=r"^[^/]+/[^/]+$",
            description="Optional repository filter in owner/name form.",
        ),
    ] = None,
    source_type: Annotated[
        str | None,
        Field(description="Optional source type filter, for example issue or documentation."),
    ] = None,
    limit: Annotated[
        int,
        Field(ge=1, le=20, description="Maximum retrieved chunks."),
    ] = 5,
) -> tuple[SearchResult, ...]:
    """Search the local hybrid index and return chunks with full provenance."""
    settings = Settings()
    retriever = load_retriever(settings.index_dir)
    query_vectors = SentenceTransformersEmbeddings().embed_queries((query,))
    if len(query_vectors) != 1:
        raise ValueError("embedding provider returned an unexpected query count")
    return retriever.search(
        query,
        query_vectors[0],
        limit=limit,
        repository=repository,
        source_type=source_type,
    )


@server.tool()
async def search_docs(
    query: Annotated[
        str, Field(min_length=1, description="Documentation question or failure context.")
    ],
    repository: Annotated[
        str | None,
        Field(pattern=r"^[^/]+/[^/]+$", description="Optional source repository filter."),
    ] = None,
    path: Annotated[str | None, Field(description="Optional exact repository path filter.")] = None,
    limit: Annotated[int, Field(ge=1, le=20)] = 5,
) -> tuple[SearchResult, ...]:
    """Search locally indexed documentation with source attribution."""
    settings = Settings()
    retriever = load_retriever(settings.index_dir)
    return retrieve_docs(
        retriever,
        SentenceTransformersEmbeddings(),
        query,
        repository=repository,
        path=path,
        limit=limit,
    )


@server.tool()
async def triage_run(
    repository: Annotated[
        str,
        Field(
            pattern=r"^[^/]+/[^/]+$",
            description="GitHub repository in owner/name form.",
        ),
    ],
    run_id: Annotated[int, Field(gt=0, description="Failed GitHub Actions run ID.")],
) -> ReviewSnapshot:
    """Fetch and diagnose a run, stopping at human review without publishing."""
    settings = Settings()
    async with GitHubActionsClient(settings.github_token) as client:
        fixture = await client.fetch_fixture(repository, run_id)
    thread_id = f"mcp-{repository.replace('/', '-')}-{run_id}"
    return await asyncio.to_thread(
        start_triage,
        fixture,
        create_triage_model(settings),
        database_path=settings.mcp_database_path,
        thread_id=thread_id,
    )


@server.tool()
async def get_triage_run_status(
    thread_id: Annotated[str, Field(min_length=1, description="MCP triage thread ID.")],
) -> ReviewSnapshot:
    """Read an MCP triage checkpoint without advancing it."""
    settings = Settings()
    return await asyncio.to_thread(
        _get_mcp_status,
        settings,
        thread_id,
    )


@server.tool()
async def review_triage_run(
    thread_id: Annotated[str, Field(min_length=1, description="MCP triage thread ID.")],
    action: ReviewAction,
    result: Annotated[
        TriageResult | None,
        Field(description="Complete edited diagnosis, required for edit."),
    ] = None,
    feedback: Annotated[
        str | None,
        Field(min_length=1, description="Required feedback for reject."),
    ] = None,
) -> ReviewSnapshot:
    """Resume an MCP triage only with an explicit human-review decision."""
    settings = Settings()
    decision = ReviewDecision(action=action, result=result, feedback=feedback)
    return await asyncio.to_thread(
        _review_mcp_triage,
        settings,
        thread_id,
        decision,
    )


def _get_mcp_status(settings: Settings, thread_id: str) -> ReviewSnapshot:
    _validate_mcp_thread(thread_id)
    return get_triage_status(
        create_triage_model(settings),
        database_path=settings.mcp_database_path,
        thread_id=thread_id,
    )


def _review_mcp_triage(
    settings: Settings,
    thread_id: str,
    decision: ReviewDecision,
) -> ReviewSnapshot:
    snapshot = _get_mcp_status(settings, thread_id)
    if not snapshot.awaiting_review:
        raise ValueError(f"triage thread is not awaiting review: {thread_id}")
    return resume_triage(
        create_triage_model(settings),
        database_path=settings.mcp_database_path,
        thread_id=thread_id,
        decision=decision,
    )


def _validate_mcp_thread(thread_id: str) -> None:
    if not thread_id.startswith("mcp-"):
        raise ValueError("thread_id does not belong to the MCP triage checkpoint")


def main() -> None:
    """Run the MCP stdio server."""
    server.run(transport="stdio")


def create_http_app() -> Starlette:
    """Create an ASGI app exposing MCP and a simple health endpoint."""
    settings = Settings()
    server.settings.host = settings.mcp_http_host
    server.settings.port = settings.mcp_http_port
    server.settings.streamable_http_path = settings.mcp_http_path
    server.settings.session_idle_timeout = settings.mcp_session_idle_timeout
    mcp_app = server.streamable_http_app()

    async def health(request: Request) -> JSONResponse:
        del request
        return JSONResponse({"status": "ok"})

    return Starlette(
        lifespan=mcp_app.router.lifespan_context,
        routes=[
            Route("/health", health),
            Mount("/", app=mcp_app),
        ],
    )


def main_http() -> None:
    """Run the MCP streamable-HTTP server."""
    import uvicorn

    settings = Settings()
    uvicorn.run(
        create_http_app(),
        host=settings.mcp_http_host,
        port=settings.mcp_http_port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
