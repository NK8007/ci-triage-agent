from pathlib import Path

import pytest

from ci_triage_agent.evaluation import GoldenQuery
from ci_triage_agent.fixtures import TriageFixture
from ci_triage_agent.model_evaluation import (
    JudgeScore,
    calibrate_judge,
    evaluate_triage_model,
    write_model_evaluation_report,
)
from ci_triage_agent.models import TriageResult
from ci_triage_agent.tracing import ModelUsage
from ci_triage_agent.triage_model import FakeTriageModel

ROOT = Path(__file__).parents[1]
FIXTURES = ROOT / "data" / "fixtures"


class FakeJudge:
    model = "test-judge"

    def __init__(self) -> None:
        self.last_usage = ModelUsage(
            model=self.model,
            input_tokens=100,
            output_tokens=10,
        )

    def score(
        self,
        query: GoldenQuery,
        fixture: TriageFixture,
        result: TriageResult,
    ) -> JudgeScore:
        del query, fixture, result
        return JudgeScore(cause=0.8, grounding=0.9, rationale="test rubric")


def test_evaluates_frozen_model_cases() -> None:
    report = evaluate_triage_model(
        ROOT / "eval" / "golden.jsonl",
        FIXTURES,
        FIXTURES / "manifest.json",
        model=FakeTriageModel(),
        model_name="fake",
        judge=FakeJudge(),
        judge_model="test-judge",
        max_cases=3,
    )

    assert report.case_count == 3
    assert report.judge_cause == pytest.approx(0.8)
    assert report.judge_grounding == pytest.approx(0.9)
    assert 0.0 <= report.category_accuracy <= 1.0
    assert report.judge_input_tokens == 300
    assert report.judge_output_tokens == 30


def test_model_report_is_deterministic_json(tmp_path: Path) -> None:
    report = evaluate_triage_model(
        ROOT / "eval" / "golden.jsonl",
        FIXTURES,
        FIXTURES / "manifest.json",
        model=FakeTriageModel(),
        model_name="fake",
        max_cases=1,
    )
    output = tmp_path / "report.json"

    write_model_evaluation_report(report, output)

    assert output.read_text(encoding="utf-8").endswith("\n")
    assert report.judge_model is None
    assert report.judge_cause is None


def test_judge_budget_is_enforced() -> None:
    with pytest.raises(ValueError, match="budget exceeded"):
        evaluate_triage_model(
            ROOT / "eval" / "golden.jsonl",
            FIXTURES,
            FIXTURES / "manifest.json",
            model=FakeTriageModel(),
            model_name="fake",
            judge=FakeJudge(),
            judge_model="test-judge",
            max_cases=1,
            max_judge_cost_usd=0.01,
            judge_input_cost_per_million_tokens=100.0,
            judge_output_cost_per_million_tokens=100.0,
        )


def test_judge_calibration_uses_human_scores() -> None:
    report = calibrate_judge(
        ROOT / "eval" / "judge-calibration.jsonl",
        ROOT / "eval" / "golden.jsonl",
        FIXTURES,
        FIXTURES / "manifest.json",
        judge=FakeJudge(),
        judge_model="test-judge",
    )

    assert report.case_count == 4
    assert report.cases[0].case_id == "good-lint"
    assert report.mean_absolute_cause_error > 0
    assert report.mean_absolute_grounding_error > 0
