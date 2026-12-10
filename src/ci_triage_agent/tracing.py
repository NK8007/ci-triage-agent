"""Optional, privacy-preserving MLflow tracing for triage model calls."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from ci_triage_agent.fixtures import TriageFixture
from ci_triage_agent.log_reduction import ReducedLog
from ci_triage_agent.models import FailureCategory, TriageResult
from ci_triage_agent.vector_store import SearchResult

if TYPE_CHECKING:
    from ci_triage_agent.triage_model import TriageModel

_Result = TypeVar("_Result")


class ModelUsage(BaseModel):
    """Token usage returned by a model call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class MlflowTracingModel:
    """Add safe MLflow spans around an existing triage model."""

    def __init__(
        self,
        model: TriageModel,
        *,
        tracking_uri: str | None,
        experiment: str,
        input_cost_per_million_tokens: float,
        output_cost_per_million_tokens: float,
    ) -> None:
        import mlflow

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)
        self._model = model
        self._input_cost = input_cost_per_million_tokens
        self._output_cost = output_cost_per_million_tokens
        self._mlflow = mlflow

    @property
    def last_usage(self) -> ModelUsage | None:
        """Return usage captured by the wrapped provider, if available."""
        usage = getattr(self._model, "last_usage", None)
        return usage if isinstance(usage, ModelUsage) else None

    def classify(self, reduced_log: ReducedLog) -> FailureCategory:
        """Trace only metadata for classification."""
        category = self._trace(
            "classify",
            lambda: self._model.classify(reduced_log),
            attributes={
                "error_signature_count": len(reduced_log.error_signatures),
                "log_line_count": len(reduced_log.lines),
            },
        )
        return category

    def diagnose(
        self,
        fixture: TriageFixture,
        reduced_log: ReducedLog,
        category: FailureCategory,
        owner: str | None,
        review_feedback: str | None = None,
        retrieval_results: tuple[SearchResult, ...] = (),
        investigation_context: tuple[str, ...] = (),
    ) -> TriageResult:
        """Trace diagnosis without recording logs, feedback or retrieved text."""
        return self._trace(
            "diagnose",
            lambda: self._model.diagnose(
                fixture,
                reduced_log,
                category,
                owner,
                review_feedback,
                retrieval_results,
                investigation_context,
            ),
            attributes={
                "category": category.value,
                "has_owner": owner is not None,
                "retrieval_result_count": len(retrieval_results),
                "investigation_context_count": len(investigation_context),
                "has_review_feedback": review_feedback is not None,
            },
        )

    def trace_operation(
        self,
        name: str,
        operation: Callable[[], _Result],
        *,
        attributes: dict[str, Any],
    ) -> _Result:
        """Trace a non-LLM graph step using the same privacy contract."""
        return self._trace(name, operation, attributes=attributes)

    def _trace(
        self,
        name: str,
        operation: Callable[[], _Result],
        *,
        attributes: dict[str, Any],
    ) -> _Result:
        started = time.perf_counter()
        with self._mlflow.start_span(name=name, span_type="LLM") as span:
            span.set_attributes(attributes)
            try:
                result = operation()
            except BaseException as exc:
                span.record_exception(type(exc).__name__)
                raise
            elapsed_ms = (time.perf_counter() - started) * 1000
            usage = self.last_usage
            span.set_attribute("latency_ms", elapsed_ms)
            if usage is not None:
                span.set_attributes(
                    {
                        "model": usage.model,
                        "input_tokens": usage.input_tokens,
                        "output_tokens": usage.output_tokens,
                        "total_tokens": usage.input_tokens + usage.output_tokens,
                        "estimated_cost_usd": (
                            usage.input_tokens * self._input_cost
                            + usage.output_tokens * self._output_cost
                        )
                        / 1_000_000,
                    }
                )
            if isinstance(result, FailureCategory):
                span.set_attribute("category", result.value)
            elif isinstance(result, TriageResult):
                span.set_attributes(
                    {
                        "category": result.category.value,
                        "confidence": result.confidence,
                        "evidence_count": len(result.evidence),
                    }
                )
            return result
