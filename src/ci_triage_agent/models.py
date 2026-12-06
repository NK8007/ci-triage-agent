"""Domain models for CI triage results."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class FailureCategory(StrEnum):
    """Supported CI failure categories."""

    LINT = "lint"
    FORMAT = "format"
    TEST = "test"
    TYPES = "types"
    DEPENDENCIES = "dependencies"
    BUILD = "build"
    FLAKY = "flaky"
    INFRA = "infra"
    UNKNOWN = "unknown"


class Evidence(BaseModel):
    """Evidence supporting a diagnosis."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    line_reference: int | None = Field(default=None, ge=1)


class TriageResult(BaseModel):
    """Structured result produced by the triage graph."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: FailureCategory
    cause: str = Field(min_length=1)
    evidence: tuple[Evidence, ...] = Field(min_length=1)
    suggested_steps: tuple[str, ...] = Field(min_length=1)
    owner: str | None = Field(default=None, min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
