"""Feature-flagged experiment comparing a supervised and single-agent path."""

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field

from ci_triage_agent.a2a import A2ATask
from ci_triage_agent.fixtures import TriageFixture
from ci_triage_agent.graph import start_triage
from ci_triage_agent.release_agent import ReleaseCheckerAgent
from ci_triage_agent.release_checker import ReleaseCheckRequest
from ci_triage_agent.review import ReviewSnapshot
from ci_triage_agent.triage_model import TriageModel

_Result = TypeVar("_Result")


class SupervisorMetrics(BaseModel):
    """Observable cost comparison for one supervisor run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    baseline_steps: int = Field(default=1, ge=1)
    supervisor_steps: int = Field(ge=1)
    baseline_elapsed_ms: float = Field(ge=0.0)
    supervisor_elapsed_ms: float = Field(ge=0.0)
    result_equivalent: bool


class SupervisorResult(BaseModel):
    """Artifacts from the feature-flagged multi-agent experiment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    triage: ReviewSnapshot
    release: A2ATask
    baseline: ReviewSnapshot
    metrics: SupervisorMetrics


def run_supervisor_experiment(
    fixture: TriageFixture,
    model: TriageModel,
    release_request: ReleaseCheckRequest,
    *,
    repository: Path,
    baseline_database_path: Path,
    supervisor_database_path: Path,
    ci_passed: bool,
    tests_passed: bool,
    coverage_percent: float,
    enabled: bool,
    max_steps: int = 2,
    timeout_seconds: float = 120.0,
) -> SupervisorResult:
    """Compare a single triage agent with a bounded two-agent path."""
    if not enabled:
        raise RuntimeError("supervisor experiment is disabled")
    if max_steps < 2:
        raise ValueError("supervisor experiment requires at least two steps")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")

    baseline_started = time.perf_counter()
    baseline = _run_bounded(
        lambda: start_triage(
            fixture,
            model,
            database_path=baseline_database_path,
            thread_id="supervisor-baseline",
            recursion_limit=max_steps + 10,
        ),
        timeout_seconds,
    )
    baseline_elapsed_ms = (time.perf_counter() - baseline_started) * 1000

    supervisor_started = time.perf_counter()
    triage = _run_bounded(
        lambda: start_triage(
            fixture,
            model,
            database_path=supervisor_database_path,
            thread_id="supervisor-triage",
            recursion_limit=max_steps + 10,
        ),
        timeout_seconds,
    )
    release = _run_bounded(
        lambda: ReleaseCheckerAgent().check(
            release_request,
            repository=repository,
            ci_passed=ci_passed,
            tests_passed=tests_passed,
            coverage_percent=coverage_percent,
        ),
        timeout_seconds,
    )
    supervisor_elapsed_ms = (time.perf_counter() - supervisor_started) * 1000

    return SupervisorResult(
        triage=triage,
        release=release,
        baseline=baseline,
        metrics=SupervisorMetrics(
            baseline_steps=1,
            supervisor_steps=2,
            baseline_elapsed_ms=baseline_elapsed_ms,
            supervisor_elapsed_ms=supervisor_elapsed_ms,
            result_equivalent=baseline.result == triage.result,
        ),
    )


def _run_bounded(operation: "Callable[[], _Result]", timeout_seconds: float) -> _Result:
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cta-supervisor")
    future = executor.submit(operation)
    try:
        return future.result(timeout=timeout_seconds)
    except FutureTimeoutError as exc:
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise TimeoutError("supervisor step exceeded its timeout") from exc
    finally:
        if not future.done():
            executor.shutdown(wait=False, cancel_futures=True)
        else:
            executor.shutdown(wait=True)
