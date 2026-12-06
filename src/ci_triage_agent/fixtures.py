"""Models and loading helpers for frozen CI fixtures."""

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FixtureStep(BaseModel):
    """A failed step in a GitHub Actions job."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    number: int = Field(gt=0)
    name: str = Field(min_length=1)


class FixtureJob(BaseModel):
    """A failed job captured for offline triage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int = Field(gt=0)
    name: str = Field(min_length=1)
    started_at: datetime
    completed_at: datetime
    failed_steps: tuple[FixtureStep, ...] = Field(min_length=1)


class ChangedFile(BaseModel):
    """One file changed by the commit that triggered the run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1)
    status: str = Field(min_length=1)
    additions: int = Field(ge=0)
    deletions: int = Field(ge=0)


class FixtureSource(BaseModel):
    """Provenance of a frozen public GitHub Actions run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    repository: str = Field(pattern=r"^[^/]+/[^/]+$")
    run_id: int = Field(gt=0)
    run_url: str = Field(pattern=r"^https://github\.com/[^/]+/[^/]+/actions/runs/\d+$")
    workflow: str = Field(min_length=1)
    event: str = Field(min_length=1)
    branch: str = Field(min_length=1)
    head_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    title: str = Field(min_length=1)
    conclusion: str = Field(min_length=1)
    created_at: datetime
    updated_at: datetime


class TriageFixture(BaseModel):
    """A reproducible input for offline CI triage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    source: FixtureSource
    jobs: tuple[FixtureJob, ...] = Field(min_length=1)
    log_excerpt: tuple[str, ...] = Field(min_length=1)
    error_signatures: tuple[str, ...] = Field(min_length=1)
    changed_files: tuple[ChangedFile, ...] = Field(min_length=1)
    diff_excerpt: str = Field(min_length=1)
    codeowners: tuple[str, ...] = Field(min_length=1)


def load_fixture(path: Path) -> TriageFixture:
    """Load and validate a fixture from JSON."""
    return TriageFixture.model_validate_json(path.read_text(encoding="utf-8"))
