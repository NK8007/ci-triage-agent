import pytest
from pydantic import ValidationError

from ci_triage_agent.models import Evidence, FailureCategory, TriageResult


def test_triage_result_accepts_valid_diagnosis() -> None:
    result = TriageResult(
        category=FailureCategory.TEST,
        cause="The assertion compares an outdated expected value.",
        evidence=(
            Evidence(
                source="job:test",
                detail="Expected 1 but received 2.",
                line_reference=42,
            ),
        ),
        suggested_steps=("Update the fixture after verifying the behavior change.",),
        owner="@core-team",
        confidence=0.9,
    )

    assert result.category is FailureCategory.TEST
    assert result.evidence[0].line_reference == 42


def test_triage_result_requires_evidence() -> None:
    with pytest.raises(ValidationError):
        TriageResult(
            category=FailureCategory.UNKNOWN,
            cause="The log did not identify a clear cause.",
            evidence=(),
            suggested_steps=("Collect a complete log.",),
            confidence=0.2,
        )


def test_models_reject_extra_fields() -> None:
    with pytest.raises(ValidationError):
        Evidence.model_validate({"source": "log", "detail": "failure", "unexpected": True})


def test_confidence_must_be_a_probability() -> None:
    with pytest.raises(ValidationError):
        TriageResult(
            category=FailureCategory.INFRA,
            cause="A runner disconnected.",
            evidence=(Evidence(source="runner", detail="Connection closed."),),
            suggested_steps=("Retry the job.",),
            confidence=1.1,
        )
