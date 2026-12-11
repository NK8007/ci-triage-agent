"""Read-only asynchronous GitHub Actions client."""

import asyncio
import base64
import io
import zipfile
from datetime import datetime
from types import TracebackType
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ci_triage_agent.fixtures import (
    ChangedFile,
    FixtureJob,
    FixtureSource,
    FixtureStep,
    TriageFixture,
)
from ci_triage_agent.log_reduction import ReducedLog, reduce_log


class GitHubClientError(RuntimeError):
    """A safe, actionable GitHub API failure."""


class FailedRunSummary(BaseModel):
    """Minimal failed workflow-run metadata exposed to MCP clients."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    repository: str = Field(pattern=r"^[^/]+/[^/]+$")
    run_id: int = Field(gt=0)
    workflow: str = Field(min_length=1)
    title: str = Field(min_length=1)
    branch: str = Field(min_length=1)
    head_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    url: str = Field(pattern=r"^https://")
    created_at: datetime
    updated_at: datetime


class CommitDiff(BaseModel):
    """Bounded textual commit diff returned to investigation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    files: tuple[ChangedFile, ...]
    patch: str = Field(min_length=1)


class FileAtCommit(BaseModel):
    """Bounded UTF-8 file content at one immutable ref."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1)
    ref: str = Field(min_length=1)
    content: str = Field(min_length=1)
    sha: str = Field(pattern=r"^[0-9a-f]{40}$")


class GitHubActionsClient:
    """Minimal read-only client for failed GitHub Actions runs."""

    def __init__(
        self,
        token: SecretStr | None = None,
        *,
        base_url: str = "https://api.github.com",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        max_log_bytes: int = 5_000_000,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if max_log_bytes < 1:
            raise ValueError("max_log_bytes must be positive")
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ci-triage-agent",
        }
        if token is not None:
            headers["Authorization"] = f"Bearer {token.get_secret_value()}"
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout_seconds,
            follow_redirects=True,
            transport=transport,
        )
        self._max_retries = max_retries
        self._max_log_bytes = max_log_bytes

    async def __aenter__(self) -> "GitHubActionsClient":
        await self._client.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self._client.__aexit__(exc_type, exc_value, traceback)

    async def fetch_fixture(
        self,
        repository: str,
        run_id: int,
    ) -> TriageFixture:
        """Fetch a failed run and map it to the frozen fixture contract."""
        owner, name = _split_repository(repository)
        if run_id < 1:
            raise ValueError("run_id must be positive")

        run = await self._get_json(f"/repos/{owner}/{name}/actions/runs/{run_id}")
        if run.get("conclusion") != "failure":
            raise GitHubClientError(f"run {run_id} did not fail")
        jobs_payload = await self._get_json(
            f"/repos/{owner}/{name}/actions/runs/{run_id}/jobs",
            params={"per_page": "100"},
        )
        jobs = tuple(
            self._map_job(job)
            for job in jobs_payload.get("jobs", ())
            if job.get("conclusion") == "failure"
        )
        if not jobs:
            raise GitHubClientError(f"run {run_id} has no failed jobs")

        log_archive = await self._get_bytes(
            f"/repos/{owner}/{name}/actions/runs/{run_id}/logs",
            max_bytes=self._max_log_bytes,
        )
        log_lines = self._extract_log_lines(log_archive)
        reduced = reduce_log(log_lines, max_lines=40)
        error_signatures = reduced.error_signatures or (f"github-actions:job-failure:{run_id}",)

        head_sha = str(run["head_sha"])
        commit = await self._get_json(f"/repos/{owner}/{name}/commits/{head_sha}")
        codeowners_payload = await self._get_json(
            f"/repos/{owner}/{name}/contents/CODEOWNERS",
            params={"ref": head_sha},
        )
        codeowners = base64.b64decode(str(codeowners_payload["content"])).decode("utf-8")
        changed_files = tuple(
            ChangedFile(
                path=str(item["filename"]),
                status=str(item["status"]),
                additions=int(item["additions"]),
                deletions=int(item["deletions"]),
            )
            for item in commit.get("files", ())
        )
        return TriageFixture(
            source=FixtureSource(
                repository=repository,
                run_id=run_id,
                run_url=str(run["html_url"]),
                workflow=str(run["name"]),
                event=str(run["event"]),
                branch=str(run["head_branch"]),
                head_sha=head_sha,
                title=str(run["display_title"]),
                conclusion=str(run["conclusion"]),
                created_at=_parse_datetime(str(run["created_at"])),
                updated_at=_parse_datetime(str(run["updated_at"])),
            ),
            jobs=jobs,
            log_excerpt=reduced.lines,
            error_signatures=error_signatures,
            changed_files=changed_files,
            diff_excerpt=_render_diff(commit.get("files", ())),
            codeowners=tuple(
                line
                for line in codeowners.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ),
        )

    async def list_failed_runs(
        self,
        repository: str,
        *,
        branch: str | None = None,
        limit: int = 10,
    ) -> tuple[FailedRunSummary, ...]:
        """List recent failed workflow runs without fetching logs."""
        owner, name = _split_repository(repository)
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        params = {"status": "failure", "per_page": str(limit)}
        if branch is not None:
            if not branch.strip():
                raise ValueError("branch must not be blank")
            params["branch"] = branch
        payload = await self._get_json(
            f"/repos/{owner}/{name}/actions/runs",
            params=params,
        )
        return tuple(
            FailedRunSummary(
                repository=repository,
                run_id=int(run["id"]),
                workflow=str(run["name"]),
                title=str(run["display_title"]),
                branch=str(run["head_branch"]),
                head_sha=str(run["head_sha"]),
                url=str(run["html_url"]),
                created_at=_parse_datetime(str(run["created_at"])),
                updated_at=_parse_datetime(str(run["updated_at"])),
            )
            for run in payload.get("workflow_runs", ())
        )

    async def get_log_excerpt(
        self,
        repository: str,
        run_id: int,
        *,
        max_lines: int = 40,
    ) -> ReducedLog:
        """Fetch and reduce failed-run logs without accessing repository files."""
        owner, name = _split_repository(repository)
        if run_id < 1:
            raise ValueError("run_id must be positive")
        if max_lines < 1 or max_lines > 100:
            raise ValueError("max_lines must be between 1 and 100")
        archive = await self._get_bytes(
            f"/repos/{owner}/{name}/actions/runs/{run_id}/logs",
            max_bytes=self._max_log_bytes,
        )
        return reduce_log(self._extract_log_lines(archive), max_lines=max_lines)

    async def get_file_at_commit(
        self,
        repository: str,
        path: str,
        ref: str,
        *,
        max_bytes: int = 200_000,
    ) -> FileAtCommit:
        """Read one UTF-8 file at an immutable commit or ref."""
        owner, name = _split_repository(repository)
        normalized_path = _validate_repository_path(path)
        if not ref.strip():
            raise ValueError("ref must not be blank")
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        payload = await self._get_json(
            f"/repos/{owner}/{name}/contents/{normalized_path}",
            params={"ref": ref},
        )
        if payload.get("type") != "file" or payload.get("encoding") != "base64":
            raise GitHubClientError(f"GitHub content is not a text file: {normalized_path}")
        raw = base64.b64decode(str(payload["content"]))
        if len(raw) > max_bytes:
            raise GitHubClientError(f"GitHub file exceeded the {max_bytes}-byte safety limit")
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GitHubClientError(f"GitHub file is not valid UTF-8: {normalized_path}") from exc
        return FileAtCommit(
            path=normalized_path,
            ref=ref,
            content=content,
            sha=str(payload["sha"]),
        )

    async def get_commit_diff(
        self,
        repository: str,
        ref: str,
        *,
        max_bytes: int = 500_000,
    ) -> CommitDiff:
        """Read a bounded textual patch for one commit."""
        owner, name = _split_repository(repository)
        if not ref.strip():
            raise ValueError("ref must not be blank")
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        payload = await self._get_json(f"/repos/{owner}/{name}/commits/{ref}")
        changed_files = tuple(
            ChangedFile(
                path=str(item["filename"]),
                status=str(item["status"]),
                additions=int(item["additions"]),
                deletions=int(item["deletions"]),
            )
            for item in payload.get("files", ())
        )
        patch = _render_diff(payload.get("files", ()))
        if len(patch.encode("utf-8")) > max_bytes:
            raise GitHubClientError(
                f"GitHub commit diff exceeded the {max_bytes}-byte safety limit"
            )
        return CommitDiff(
            sha=str(payload["sha"]),
            files=changed_files,
            patch=patch,
        )

    async def get_previous_runs(
        self,
        repository: str,
        *,
        before_run_id: int,
        branch: str | None = None,
        limit: int = 5,
    ) -> tuple[FailedRunSummary, ...]:
        """List failed runs older than one known run."""
        if before_run_id < 1:
            raise ValueError("before_run_id must be positive")
        runs = await self.list_failed_runs(
            repository,
            branch=branch,
            limit=min(limit + 25, 100),
        )
        return tuple(run for run in runs if run.run_id < before_run_id)[:limit]

    async def _get_json(
        self,
        path: str,
        *,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        response = await self._request("GET", path, params=params)
        payload = response.json()
        if not isinstance(payload, dict):
            raise GitHubClientError("GitHub returned an unexpected JSON payload")
        return payload

    async def _get_bytes(
        self,
        path: str,
        *,
        max_bytes: int,
    ) -> bytes:
        response = await self._request("GET", path)
        content = await response.aread()
        if len(content) > max_bytes:
            raise GitHubClientError(f"GitHub response exceeded the {max_bytes}-byte safety limit")
        return content

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
    ) -> httpx.Response:
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.request(method, path, params=params)
            except httpx.RequestError as exc:
                if attempt == self._max_retries:
                    raise GitHubClientError(
                        f"GitHub request failed after retries: {type(exc).__name__}"
                    ) from exc
                await asyncio.sleep(2**attempt)
                continue
            if response.status_code not in {429, 500, 502, 503, 504}:
                if response.is_error:
                    raise GitHubClientError(f"GitHub request returned HTTP {response.status_code}")
                return response
            if attempt == self._max_retries:
                raise GitHubClientError(
                    f"GitHub request returned HTTP {response.status_code} after retries"
                )
            delay = _retry_delay(response, attempt)
            await response.aclose()
            await asyncio.sleep(delay)
        raise AssertionError("retry loop exhausted unexpectedly")

    @staticmethod
    def _map_job(payload: dict[str, Any]) -> FixtureJob:
        return FixtureJob(
            id=int(payload["id"]),
            name=str(payload["name"]),
            started_at=_parse_datetime(str(payload["started_at"])),
            completed_at=_parse_datetime(str(payload["completed_at"])),
            failed_steps=tuple(
                FixtureStep(number=int(step["number"]), name=str(step["name"]))
                for step in payload.get("steps", ())
                if step.get("conclusion") == "failure"
            ),
        )

    @staticmethod
    def _extract_log_lines(archive: bytes) -> tuple[str, ...]:
        try:
            with zipfile.ZipFile(io.BytesIO(archive)) as logs:
                lines: list[str] = []
                for name in sorted(logs.namelist()):
                    if name.endswith("/"):
                        continue
                    lines.extend(logs.read(name).decode("utf-8", errors="replace").splitlines())
                return tuple(lines)
        except zipfile.BadZipFile as exc:
            raise GitHubClientError("GitHub returned an invalid log archive") from exc


def _split_repository(repository: str) -> tuple[str, str]:
    parts = repository.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError("repository must use owner/name format")
    return parts[0], parts[1]


def _validate_repository_path(path: str) -> str:
    normalized = path.replace("\\", "/").strip("/")
    if not normalized or any(part in {"", ".", ".."} for part in normalized.split("/")):
        raise ValueError("path must be a repository-relative file path")
    return normalized


def _parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _render_diff(files: Any) -> str:
    patches = [
        f"diff --git a/{item['filename']} b/{item['filename']}\n{item['patch']}"
        for item in files
        if item.get("patch")
    ]
    if not patches:
        raise GitHubClientError("commit has no textual diff")
    return "\n".join(patches)


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    retry_after = response.headers.get("Retry-After")
    if retry_after is not None and retry_after.isdigit():
        return max(0.0, float(retry_after))
    return float(2**attempt)
