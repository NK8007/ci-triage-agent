"""Models and loading helpers for frozen CI fixtures."""

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ci_triage_agent.models import FailureCategory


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


class FixtureManifestEntry(BaseModel):
    """One registered frozen fixture."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    filename: str = Field(min_length=1)
    repository: str = Field(pattern=r"^[^/]+/[^/]+$")
    run_id: int = Field(gt=0)
    category: FailureCategory
    content_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class FixtureManifest(BaseModel):
    """Reproducible inventory for the frozen fixture collection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    fixtures: tuple[FixtureManifestEntry, ...] = ()

    @model_validator(mode="after")
    def validate_unique_entries(self) -> Self:
        """Reject duplicate files and source run IDs."""
        filenames = [entry.filename for entry in self.fixtures]
        runs = [(entry.repository, entry.run_id) for entry in self.fixtures]
        if len(filenames) != len(set(filenames)):
            raise ValueError("fixture filenames must be unique")
        if len(runs) != len(set(runs)):
            raise ValueError("fixture run IDs must be unique per repository")
        return self


def fixture_digest(fixture: TriageFixture) -> str:
    """Return the canonical content digest of a fixture model."""
    payload = fixture.model_dump_json().encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_fixture_manifest(path: Path) -> FixtureManifest:
    """Load a manifest or return an empty one when collection is new."""
    if not path.exists():
        return FixtureManifest()
    return FixtureManifest.model_validate_json(path.read_text(encoding="utf-8"))


def write_fixture(
    fixture: TriageFixture,
    category: FailureCategory,
    *,
    directory: Path,
    manifest_path: Path,
    overwrite: bool = False,
) -> tuple[Path, FixtureManifest]:
    """Freeze one run, register it and validate the resulting collection."""
    directory.mkdir(parents=True, exist_ok=True)
    repository_name = fixture.source.repository.split("/", maxsplit=1)[0]
    fixture_path = directory / f"{repository_name}-{fixture.source.run_id}.json"
    if fixture_path.exists() and not overwrite:
        raise FileExistsError(f"fixture already exists: {fixture_path}")

    payload = fixture.model_dump_json(indent=2) + "\n"
    fixture_path.write_text(payload, encoding="utf-8", newline="\n")
    entry = FixtureManifestEntry(
        filename=fixture_path.name,
        repository=fixture.source.repository,
        run_id=fixture.source.run_id,
        category=category,
        content_digest=fixture_digest(fixture),
    )
    manifest = load_fixture_manifest(manifest_path)
    remaining = tuple(
        existing
        for existing in manifest.fixtures
        if (existing.repository, existing.run_id) != (entry.repository, entry.run_id)
        and existing.filename != entry.filename
    )
    updated = FixtureManifest(fixtures=(*remaining, entry))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        updated.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return fixture_path, updated


def validate_fixture_collection(directory: Path, manifest_path: Path) -> FixtureManifest:
    """Verify every registered fixture exists and matches its content digest."""
    manifest = load_fixture_manifest(manifest_path)
    for entry in manifest.fixtures:
        fixture_path = directory / entry.filename
        if not fixture_path.is_file():
            raise ValueError(f"registered fixture is missing: {entry.filename}")
        fixture = load_fixture(fixture_path)
        if fixture.source.repository != entry.repository or fixture.source.run_id != entry.run_id:
            raise ValueError(f"fixture source does not match manifest: {entry.filename}")
        if fixture_digest(fixture) != entry.content_digest:
            raise ValueError(f"fixture digest does not match manifest: {entry.filename}")
    registered = {entry.filename for entry in manifest.fixtures}
    unregistered = {
        path.name
        for path in directory.glob("*.json")
        if path.name not in registered and path.name != "manifest.json"
    }
    if unregistered:
        names = ", ".join(sorted(unregistered))
        raise ValueError(f"unregistered fixture files: {names}")
    return manifest


def fixture_category_counts(manifest: FixtureManifest) -> dict[FailureCategory, int]:
    """Count registered fixtures by manually reviewed category."""
    counts = {category: 0 for category in FailureCategory}
    for entry in manifest.fixtures:
        counts[entry.category] += 1
    return counts
