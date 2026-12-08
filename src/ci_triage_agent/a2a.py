"""A2A Agent Card models and construction."""

from typing import Literal

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field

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
                    "url": f"{base_url.rstrip('/')}/a2a",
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
