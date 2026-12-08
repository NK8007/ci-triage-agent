"""A2A Agent Card models and construction."""

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal, Self
from uuid import uuid4

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, model_validator

from ci_triage_agent import __version__


class AgentInterface(BaseModel):
    """A protocol interface advertised by the agent."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    url: AnyHttpUrl
    protocol_binding: Literal["HTTP+JSON"] = Field(alias="protocolBinding")
    protocol_version: Literal["1.0"] = Field(alias="protocolVersion")


class AgentCapabilities(BaseModel):
    """Optional A2A protocol capabilities."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    streaming: bool = False
    push_notifications: bool = Field(default=False, alias="pushNotifications")
    extended_agent_card: bool = Field(default=False, alias="extendedAgentCard")


class AgentSkill(BaseModel):
    """One focused task exposed by the agent."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    tags: tuple[str, ...] = Field(min_length=1)
    examples: tuple[str, ...] = Field(default=())
    input_modes: tuple[str, ...] | None = Field(default=None, alias="inputModes")
    output_modes: tuple[str, ...] | None = Field(default=None, alias="outputModes")


class AgentCard(BaseModel):
    """A2A 1.0 public discovery document."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    supported_interfaces: tuple[AgentInterface, ...] = Field(
        min_length=1,
        alias="supportedInterfaces",
    )
    version: str = Field(min_length=1)
    documentation_url: AnyHttpUrl | None = Field(default=None, alias="documentationUrl")
    capabilities: AgentCapabilities
    default_input_modes: tuple[str, ...] = Field(
        min_length=1,
        alias="defaultInputModes",
    )
    default_output_modes: tuple[str, ...] = Field(
        min_length=1,
        alias="defaultOutputModes",
    )
    skills: tuple[AgentSkill, ...] = Field(min_length=1)


class A2ARole(StrEnum):
    """A2A message sender role."""

    USER = "ROLE_USER"
    AGENT = "ROLE_AGENT"


class TaskState(StrEnum):
    """A2A task lifecycle state."""

    SUBMITTED = "TASK_STATE_SUBMITTED"
    WORKING = "TASK_STATE_WORKING"
    COMPLETED = "TASK_STATE_COMPLETED"
    FAILED = "TASK_STATE_FAILED"
    CANCELED = "TASK_STATE_CANCELED"
    INPUT_REQUIRED = "TASK_STATE_INPUT_REQUIRED"


class MessagePart(BaseModel):
    """One A2A text, URL or structured-data part."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    text: str | None = None
    raw: str | None = None
    url: AnyHttpUrl | None = None
    data: dict[str, Any] | None = None
    filename: str | None = None
    media_type: str | None = Field(default=None, alias="mediaType")

    @model_validator(mode="after")
    def validate_exact_content(self) -> Self:
        """Require exactly one supported part payload."""
        fields = (self.text, self.raw, self.url, self.data)
        if sum(value is not None for value in fields) != 1:
            raise ValueError("part must contain exactly one of text, raw, url or data")
        return self


class A2AMessage(BaseModel):
    """A2A protocol message."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    message_id: str = Field(default_factory=lambda: str(uuid4()), alias="messageId")
    context_id: str | None = Field(default=None, alias="contextId")
    task_id: str | None = Field(default=None, alias="taskId")
    role: A2ARole
    parts: tuple[MessagePart, ...] = Field(min_length=1)
    metadata: dict[str, Any] | None = None


class TaskStatus(BaseModel):
    """Current A2A task state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    state: TaskState
    message: A2AMessage | None = None
    timestamp: datetime | None = None


class Artifact(BaseModel):
    """Structured output attached to an A2A task."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    artifact_id: str = Field(alias="artifactId")
    name: str | None = None
    description: str | None = None
    parts: tuple[MessagePart, ...] = Field(min_length=1)
    metadata: dict[str, Any] | None = None


class A2ATask(BaseModel):
    """A2A task returned by triage send/get operations."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    id: str
    context_id: str | None = Field(default=None, alias="contextId")
    status: TaskStatus
    artifacts: tuple[Artifact, ...] = Field(default=())
    history: tuple[A2AMessage, ...] = Field(default=())
    metadata: dict[str, Any] | None = None


class SendMessageRequest(BaseModel):
    """A2A request for the send-message operation."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    message: A2AMessage


class ReviewMessageData(BaseModel):
    """Structured A2A human-review decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: str
    result: dict[str, Any] | None = None
    feedback: str | None = Field(default=None, min_length=1)


class SendMessageResponse(BaseModel):
    """A2A response wrapping a created task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: A2ATask


def build_agent_card(base_url: str) -> AgentCard:
    """Build the public Agent Card for the current HTTP service."""
    return AgentCard.model_validate(
        {
            "name": "ci-triage-agent",
            "description": (
                "Diagnoses failed GitHub Actions runs, uses read-only retrieval for context, "
                "and always stops for human review. It never publishes automatically."
            ),
            "supportedInterfaces": [
                {
                    "url": f"{base_url.rstrip('/')}/a2a/v1",
                    "protocolBinding": "HTTP+JSON",
                    "protocolVersion": "1.0",
                }
            ],
            "version": __version__,
            "documentationUrl": "https://github.com/NK8007/ci-triage-agent",
            "capabilities": {
                "streaming": True,
                "pushNotifications": False,
                "extendedAgentCard": False,
            },
            "defaultInputModes": ["application/json", "text/plain"],
            "defaultOutputModes": ["application/json", "text/markdown"],
            "skills": [
                {
                    "id": "ci-triage",
                    "name": "GitHub Actions CI triage",
                    "description": (
                        "Reduces failed-run logs, classifies the failure, identifies evidence "
                        "and ownership, and prepares a diagnosis for explicit human review."
                    ),
                    "tags": ["github-actions", "ci", "diagnosis", "human-review"],
                    "examples": ["Diagnose failed run 47639557296 in home-assistant/core"],
                    "inputModes": ["application/json"],
                    "outputModes": ["application/json", "text/markdown"],
                },
                {
                    "id": "retrieval",
                    "name": "Similar failure retrieval",
                    "description": (
                        "Searches a validated local index for related CI cases with source "
                        "attribution and read-only provenance filters."
                    ),
                    "tags": ["rag", "bm25", "vector-search", "read-only"],
                    "examples": ["Find similar undefined-name lint failures"],
                },
                {
                    "id": "release-readiness",
                    "name": "Release readiness check",
                    "description": (
                        "Checks commit, branch, version, lockfile, docs, CI, tests and "
                        "coverage. It cannot merge, push or publish a release."
                    ),
                    "tags": ["release", "read-only", "evidence"],
                    "examples": ["Check readiness for commit abc123 and version 0.1.0"],
                },
                {
                    "id": "human-review",
                    "name": "Human review checkpoint",
                    "description": (
                        "Pauses a diagnosis until a human explicitly approves, edits or "
                        "rejects it. Publication is outside the card's advertised capabilities."
                    ),
                    "tags": ["human-in-the-loop", "approval", "checkpoint"],
                    "examples": ["Review the pending diagnosis for thread mcp-example-repo-123"],
                },
            ],
        }
    )
