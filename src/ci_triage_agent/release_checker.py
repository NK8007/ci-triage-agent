"""Read-only release readiness checks."""

import subprocess
from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ReleaseEvidence(BaseModel):
    """Evidence for one readiness criterion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    check: str = Field(min_length=1)
    passed: bool
    detail: str = Field(min_length=1)


class ReleaseDecision(StrEnum):
    """Release readiness result."""

    READY = "ready"
    BLOCKED = "blocked"


class ReleaseCheckRequest(BaseModel):
    """Declared release candidate to inspect locally."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    expected_branch: str = Field(default="main", min_length=1)


class ReleaseReadiness(BaseModel):
    """Read-only release readiness decision with evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str
    commit: str
    decision: ReleaseDecision
    evidence: tuple[ReleaseEvidence, ...]

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        failed = any(not item.passed for item in self.evidence)
        expected = ReleaseDecision.BLOCKED if failed else ReleaseDecision.READY
        if self.decision is not expected:
            raise ValueError("decision does not match evidence")
        return self


def check_release_readiness(
    request: ReleaseCheckRequest,
    *,
    repository: Path,
    ci_passed: bool,
    tests_passed: bool,
    coverage_percent: float,
) -> ReleaseReadiness:
    """Evaluate declared local readiness without mutating Git or GitHub."""
    if coverage_percent < 0 or coverage_percent > 100:
        raise ValueError("coverage_percent must be between 0 and 100")
    head = _git(repository, "rev-parse", "HEAD")
    branch = _git(repository, "branch", "--show-current")
    pyproject = (repository / "pyproject.toml").read_text(encoding="utf-8")
    lock = (repository / "uv.lock").read_text(encoding="utf-8")
    evidence = (
        ReleaseEvidence(
            check="commit",
            passed=head == request.commit,
            detail=f"HEAD={head}",
        ),
        ReleaseEvidence(
            check="branch",
            passed=branch == request.expected_branch,
            detail=f"branch={branch}",
        ),
        ReleaseEvidence(
            check="version",
            passed=f'version = "{request.version}"' in pyproject,
            detail=f"expected={request.version}",
        ),
        ReleaseEvidence(
            check="lockfile",
            passed=bool(lock.strip()) and 'name = "ci-triage-agent"' in lock,
            detail="uv.lock exists and contains the project package",
        ),
        ReleaseEvidence(
            check="readme",
            passed=(repository / "README.md").is_file(),
            detail="README.md presence",
        ),
        ReleaseEvidence(
            check="changelog",
            passed=(repository / "CHANGELOG.md").is_file(),
            detail="CHANGELOG.md presence",
        ),
        ReleaseEvidence(
            check="ci",
            passed=ci_passed,
            detail="CI result supplied by caller",
        ),
        ReleaseEvidence(
            check="tests",
            passed=tests_passed,
            detail="test result supplied by caller",
        ),
        ReleaseEvidence(
            check="coverage",
            passed=coverage_percent >= 80,
            detail=f"{coverage_percent:.2f}% branch coverage",
        ),
    )
    return ReleaseReadiness(
        version=request.version,
        commit=request.commit,
        decision=(
            ReleaseDecision.BLOCKED
            if any(not item.passed for item in evidence)
            else ReleaseDecision.READY
        ),
        evidence=evidence,
    )


def _git(repository: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()
