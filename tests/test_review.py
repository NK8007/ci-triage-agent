import pytest
from pydantic import ValidationError

from ci_triage_agent.models import Evidence, FailureCategory, TriageResult
from ci_triage_agent.review import ReviewAction, ReviewDecision


@pytest.fixture
def result() -> TriageResult:
    return TriageResult(
        category=FailureCategory.LINT,
        cause="Ruff reported an undefined name.",
        evidence=(Evidence(source="reduced_log", detail="test_todo.py"),),
        suggested_steps=("Restore the removed imports.",),
        confidence=0.9,
    )


@pytest.mark.parametrize(
    "decision",
    [
        {"action": ReviewAction.APPROVE, "feedback": "Not applicable"},
        {"action": ReviewAction.EDIT},
        {"action": ReviewAction.REJECT},
    ],
)
def test_rejects_invalid_action_payload(decision: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ReviewDecision.model_validate(decision)


def test_approve_rejects_edited_result(result: TriageResult) -> None:
    with pytest.raises(ValidationError, match="only edit accepts a result"):
        ReviewDecision(action=ReviewAction.APPROVE, result=result)


def test_edit_accepts_result(result: TriageResult) -> None:
    decision = ReviewDecision(action=ReviewAction.EDIT, result=result)

    assert decision.result == result


def test_reject_accepts_feedback() -> None:
    decision = ReviewDecision(
        action=ReviewAction.REJECT,
        feedback="Confirm the owner against CODEOWNERS.",
    )

    assert decision.feedback == "Confirm the owner against CODEOWNERS."
