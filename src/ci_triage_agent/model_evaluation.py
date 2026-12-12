"""End-to-end evaluation of triage models on the frozen golden dataset."""

import json
import time
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from ci_triage_agent.codeowners import CodeOwners
from ci_triage_agent.evaluation import GoldenQuery, load_golden
from ci_triage_agent.fixtures import TriageFixture, load_fixture, validate_fixture_collection
from ci_triage_agent.log_reduction import extract_error_path, reduce_log
from ci_triage_agent.models import FailureCategory, TriageResult
from ci_triage_agent.triage_model import TriageModel


class JudgeScore(BaseModel):
    """Rubric scores returned by one external judge."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cause: float = Field(ge=0.0, le=1.0)
    grounding: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1)


class TriageJudge(Protocol):
    """Optional quality judge kept separate from the evaluated model."""

    def score(
        self,
        query: GoldenQuery,
        fixture: TriageFixture,
        result: TriageResult,
    ) -> JudgeScore:
        """Score diagnosis quality and grounding."""


class CaseEvaluation(BaseModel):
    """One triage-model evaluation result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_id: str
    fixture_run_id: int = Field(gt=0)
    expected_category: FailureCategory
    actual_category: FailureCategory
    expected_owner: str | None
    actual_owner: str | None
    category_correct: bool
    owner_correct: bool
    deterministic_grounding: float = Field(ge=0.0, le=1.0)
    judge_cause: float | None = Field(default=None, ge=0.0, le=1.0)
    judge_grounding: float | None = Field(default=None, ge=0.0, le=1.0)
    judge_rationale: str | None = None


class ModelEvaluationReport(BaseModel):
    """Aggregate model metrics for the frozen golden dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = 1
    model: str
    model_input_tokens: int = Field(ge=0)
    model_output_tokens: int = Field(ge=0)
    estimated_model_cost_usd: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)
    judge_model: str | None
    judge_input_tokens: int = Field(ge=0)
    judge_output_tokens: int = Field(ge=0)
    estimated_judge_cost_usd: float = Field(ge=0.0)
    case_count: int = Field(gt=0)
    category_accuracy: float = Field(ge=0.0, le=1.0)
    owner_accuracy: float = Field(ge=0.0, le=1.0)
    deterministic_grounding: float = Field(ge=0.0, le=1.0)
    judge_cause: float | None = Field(default=None, ge=0.0, le=1.0)
    judge_grounding: float | None = Field(default=None, ge=0.0, le=1.0)
    cases: tuple[CaseEvaluation, ...]


class JudgeCalibrationCase(BaseModel):
    """One manually scored diagnosis used to calibrate a judge."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1)
    query_id: str = Field(min_length=1)
    diagnosis: TriageResult
    expected_cause: float = Field(ge=0.0, le=1.0)
    expected_grounding: float = Field(ge=0.0, le=1.0)


class JudgeCalibrationResult(BaseModel):
    """Observed and expected judge score for one calibration case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    query_id: str
    expected_cause: float
    actual_cause: float
    expected_grounding: float
    actual_grounding: float


class JudgeCalibrationReport(BaseModel):
    """Aggregate judge calibration error."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    judge_model: str
    case_count: int = Field(gt=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0)
    mean_absolute_cause_error: float = Field(ge=0.0, le=1.0)
    mean_absolute_grounding_error: float = Field(ge=0.0, le=1.0)
    cases: tuple[JudgeCalibrationResult, ...]


def evaluate_triage_model(
    golden_path: Path,
    fixture_dir: Path,
    fixture_manifest_path: Path,
    *,
    model: TriageModel,
    model_name: str,
    judge: TriageJudge | None = None,
    judge_model: str | None = None,
    max_cases: int | None = None,
    max_judge_cost_usd: float | None = None,
    judge_input_cost_per_million_tokens: float = 0.0,
    judge_output_cost_per_million_tokens: float = 0.0,
    model_input_cost_per_million_tokens: float = 0.0,
    model_output_cost_per_million_tokens: float = 0.0,
) -> ModelEvaluationReport:
    """Run every selected golden query through the model-facing triage stages."""
    queries = load_golden(golden_path)
    if max_cases is not None and max_cases < 1:
        raise ValueError("max_cases must be positive")
    if max_cases is not None:
        queries = queries[:max_cases]

    manifest = validate_fixture_collection(fixture_dir, fixture_manifest_path)
    entries = {(entry.repository, entry.run_id): entry.filename for entry in manifest.fixtures}
    cases: list[CaseEvaluation] = []
    judge_cost_usd = 0.0
    judge_input_tokens = 0
    judge_output_tokens = 0
    model_input_tokens = 0
    model_output_tokens = 0
    model_cost_usd = 0.0
    latency_ms = 0.0
    for query in queries:
        filename = entries.get((query.repository, query.fixture_run_id))
        if filename is None:
            raise ValueError(f"golden query {query.query_id} references an unregistered fixture")
        fixture = load_fixture(fixture_dir / filename)
        reduced = reduce_log(fixture.log_excerpt)
        started = time.perf_counter()
        actual_category = model.classify(reduced)
        usage = getattr(model, "last_usage", None)
        if usage is not None:
            model_input_tokens += usage.input_tokens
            model_output_tokens += usage.output_tokens
            model_cost_usd += (
                usage.input_tokens * model_input_cost_per_million_tokens
                + usage.output_tokens * model_output_cost_per_million_tokens
            ) / 1_000_000
        expected_owner = _expected_owner(fixture, reduced.error_signatures)
        result = model.diagnose(
            fixture,
            reduced,
            actual_category,
            expected_owner,
            investigation_context=(
                f"changed files: {', '.join(item.path for item in fixture.changed_files)}",
                f"diff excerpt: {fixture.diff_excerpt}",
            ),
        )
        latency_ms += (time.perf_counter() - started) * 1000
        usage = getattr(model, "last_usage", None)
        if usage is not None:
            model_input_tokens += usage.input_tokens
            model_output_tokens += usage.output_tokens
            model_cost_usd += (
                usage.input_tokens * model_input_cost_per_million_tokens
                + usage.output_tokens * model_output_cost_per_million_tokens
            ) / 1_000_000
        judge_score = judge.score(query, fixture, result) if judge is not None else None
        if judge_score is not None:
            usage = getattr(judge, "last_usage", None)
            if usage is not None:
                judge_input_tokens += usage.input_tokens
                judge_output_tokens += usage.output_tokens
                judge_cost_usd += (
                    usage.input_tokens * judge_input_cost_per_million_tokens
                    + usage.output_tokens * judge_output_cost_per_million_tokens
                ) / 1_000_000
            if max_judge_cost_usd is not None and judge_cost_usd > max_judge_cost_usd:
                raise ValueError(
                    f"judge budget exceeded: ${judge_cost_usd:.6f} > ${max_judge_cost_usd:.6f}"
                )
        cases.append(
            CaseEvaluation(
                query_id=query.query_id,
                fixture_run_id=query.fixture_run_id,
                expected_category=query.expected_category,
                actual_category=result.category,
                expected_owner=expected_owner,
                actual_owner=result.owner,
                category_correct=result.category is query.expected_category,
                owner_correct=result.owner == expected_owner,
                deterministic_grounding=_grounding_score(fixture, result),
                judge_cause=judge_score.cause if judge_score is not None else None,
                judge_grounding=judge_score.grounding if judge_score is not None else None,
                judge_rationale=judge_score.rationale if judge_score is not None else None,
            )
        )

    count = len(cases)
    judge_causes = tuple(case.judge_cause for case in cases if case.judge_cause is not None)
    judge_groundings = tuple(
        case.judge_grounding for case in cases if case.judge_grounding is not None
    )
    return ModelEvaluationReport(
        model=model_name,
        model_input_tokens=model_input_tokens,
        model_output_tokens=model_output_tokens,
        estimated_model_cost_usd=model_cost_usd,
        latency_ms=latency_ms,
        judge_model=judge_model if judge is not None else None,
        judge_input_tokens=judge_input_tokens,
        judge_output_tokens=judge_output_tokens,
        estimated_judge_cost_usd=judge_cost_usd,
        case_count=count,
        category_accuracy=sum(case.category_correct for case in cases) / count,
        owner_accuracy=sum(case.owner_correct for case in cases) / count,
        deterministic_grounding=sum(case.deterministic_grounding for case in cases) / count,
        judge_cause=(sum(judge_causes) / len(judge_causes) if judge_causes else None),
        judge_grounding=(
            sum(judge_groundings) / len(judge_groundings) if judge_groundings else None
        ),
        cases=tuple(cases),
    )


def write_model_evaluation_report(report: ModelEvaluationReport, output_path: Path) -> None:
    """Write one deterministic model evaluation report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def calibrate_judge(
    calibration_path: Path,
    golden_path: Path,
    fixture_dir: Path,
    fixture_manifest_path: Path,
    *,
    judge: TriageJudge,
    judge_model: str,
    max_cost_usd: float | None = None,
    input_cost_per_million_tokens: float = 0.0,
    output_cost_per_million_tokens: float = 0.0,
) -> JudgeCalibrationReport:
    """Calibrate a judge against manually scored diagnoses."""
    calibration = _load_calibration(calibration_path)
    queries = {query.query_id: query for query in load_golden(golden_path)}
    manifest = validate_fixture_collection(fixture_dir, fixture_manifest_path)
    files = {(entry.repository, entry.run_id): entry.filename for entry in manifest.fixtures}
    results: list[JudgeCalibrationResult] = []
    input_tokens = 0
    output_tokens = 0
    cost_usd = 0.0
    for case in calibration:
        query = queries.get(case.query_id)
        if query is None:
            raise ValueError(f"calibration query is not in golden dataset: {case.query_id}")
        filename = files.get((query.repository, query.fixture_run_id))
        if filename is None:
            raise ValueError(f"calibration fixture is not registered: {case.query_id}")
        score = judge.score(query, load_fixture(fixture_dir / filename), case.diagnosis)
        usage = getattr(judge, "last_usage", None)
        if usage is not None:
            input_tokens += usage.input_tokens
            output_tokens += usage.output_tokens
            cost_usd += (
                usage.input_tokens * input_cost_per_million_tokens
                + usage.output_tokens * output_cost_per_million_tokens
            ) / 1_000_000
        if max_cost_usd is not None and cost_usd > max_cost_usd:
            raise ValueError(f"judge budget exceeded: ${cost_usd:.6f} > ${max_cost_usd:.6f}")
        results.append(
            JudgeCalibrationResult(
                case_id=case.case_id,
                query_id=case.query_id,
                expected_cause=case.expected_cause,
                actual_cause=score.cause,
                expected_grounding=case.expected_grounding,
                actual_grounding=score.grounding,
            )
        )
    return JudgeCalibrationReport(
        judge_model=judge_model,
        case_count=len(results),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=cost_usd,
        mean_absolute_cause_error=sum(
            abs(item.actual_cause - item.expected_cause) for item in results
        )
        / len(results),
        mean_absolute_grounding_error=sum(
            abs(item.actual_grounding - item.expected_grounding) for item in results
        )
        / len(results),
        cases=tuple(results),
    )


def write_judge_calibration_report(report: JudgeCalibrationReport, output_path: Path) -> None:
    """Write deterministic judge calibration results."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _expected_owner(fixture: TriageFixture, signatures: tuple[str, ...]) -> str | None:
    owners = CodeOwners.parse(fixture.codeowners)
    return next(
        (
            matches[0]
            for signature in signatures
            if (matches := owners.owners_for(extract_error_path(signature)))
        ),
        None,
    )


def _grounding_score(fixture: TriageFixture, result: TriageResult) -> float:
    log = "\n".join(fixture.log_excerpt)
    context = "\n".join(
        (
            log,
            fixture.diff_excerpt,
            *(item.path for item in fixture.changed_files),
            fixture.source.run_url,
        )
    )
    grounded = sum(
        evidence.detail in context
        and (
            evidence.source == "reduced_log"
            or evidence.source == fixture.source.run_url
            or evidence.source.startswith("https://github.com/")
        )
        for evidence in result.evidence
    )
    return grounded / len(result.evidence)


def _load_calibration(path: Path) -> tuple[JudgeCalibrationCase, ...]:
    if not path.is_file():
        raise ValueError(f"judge calibration dataset not found: {path}")
    cases = tuple(
        JudgeCalibrationCase.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if not cases:
        raise ValueError("judge calibration dataset must contain at least one case")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("judge calibration case IDs must be unique")
    return cases
