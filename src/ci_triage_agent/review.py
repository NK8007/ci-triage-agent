"""Human-review decisions for interrupted triage runs."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ci_triage_agent.models import TriageResult


class ReviewAction(StrEnum):
    """Supported human-review actions."""

    APPROVE = "approve"
    EDIT = "edit"
    REJECT = "reject"


class ReviewDecision(BaseModel):
    """A validated decision used to resume an interrupted graph."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: ReviewAction
    result: TriageResult | None = None
    feedback: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_action_payload(self) -> Self:
        """Require only payload fields relevant to the selected action."""
        if self.action is ReviewAction.EDIT and self.result is None:
            raise ValueError("edit requires an edited result")
        if self.action is ReviewAction.REJECT and self.feedback is None:
            raise ValueError("reject requires feedback")
        if self.action is not ReviewAction.EDIT and self.result is not None:
            raise ValueError("only edit accepts a result")
        if self.action is not ReviewAction.REJECT and self.feedback is not None:
            raise ValueError("only reject accepts feedback")
        return self


class ReviewRequest(BaseModel):
    """Payload exposed to a human while the graph is interrupted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    result: TriageResult
    actions: tuple[ReviewAction, ...] = (
        ReviewAction.APPROVE,
        ReviewAction.EDIT,
        ReviewAction.REJECT,
    )


class ReviewSnapshot(BaseModel):
    """Current state of a reviewable triage run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: str = Field(min_length=1)
    awaiting_review: bool
    result: TriageResult
