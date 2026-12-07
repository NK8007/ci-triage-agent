"""MCP server exposing read-only CI triage tools over stdio."""

from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from ci_triage_agent.config import Settings
from ci_triage_agent.github_client import FailedRunSummary, GitHubActionsClient
from ci_triage_agent.log_reduction import ReducedLog

server = FastMCP(
    "ci-triage-agent",
    instructions=(
        "Read-only access to public or token-authorized failed GitHub Actions runs. "
        "Tools never publish, approve or modify repository data."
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


def main() -> None:
    """Run the MCP stdio server."""
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
