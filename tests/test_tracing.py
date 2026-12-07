import sys
from types import SimpleNamespace
from typing import Any

import pytest

from ci_triage_agent.config import Settings
from ci_triage_agent.log_reduction import ReducedLog
from ci_triage_agent.tracing import MlflowTracingModel, ModelUsage
from ci_triage_agent.triage_model import FakeTriageModel, create_triage_model


class FakeSpan:
    def __init__(self, recorded: list[dict[str, Any]]) -> None:
        self.recorded = recorded

    def __enter__(self) -> "FakeSpan":
        return self

    def __exit__(self, *args: object) -> None:
        del args

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        self.recorded.append(attributes)

    def set_attribute(self, key: str, value: Any) -> None:
        self.recorded.append({key: value})

    def record_exception(self, exc: BaseException) -> None:
        self.recorded.append({"exception": type(exc).__name__})


class UsedModel(FakeTriageModel):
    last_usage = ModelUsage(
        model="test-model",
        input_tokens=100,
        output_tokens=50,
    )


def test_traces_safe_metadata_and_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[dict[str, Any]] = []

    def start_span(**kwargs: Any) -> FakeSpan:
        recorded.append({"span": kwargs})
        return FakeSpan(recorded)

    fake_mlflow = SimpleNamespace(
        set_tracking_uri=lambda uri: recorded.append({"tracking_uri": uri}),
        set_experiment=lambda name: recorded.append({"experiment": name}),
        start_span=start_span,
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    model = MlflowTracingModel(
        UsedModel(),
        tracking_uri="file:test-mlruns",
        experiment="test",
        input_cost_per_million_tokens=2.0,
        output_cost_per_million_tokens=4.0,
    )

    category = model.classify(
        ReducedLog(
            lines=("secret-ish-log",),
            error_signatures=("ruff:E1:file.py",),
            truncated=False,
        )
    )

    assert category.value == "lint"
    flattened = [entry for entry in recorded if "estimated_cost_usd" in entry]
    assert flattened == [
        {
            "model": "test-model",
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "estimated_cost_usd": 0.0004,
        }
    ]
    assert all("secret-ish-log" not in str(entry) for entry in recorded)


def test_tracing_is_disabled_by_default() -> None:
    assert isinstance(create_triage_model(Settings()), FakeTriageModel)


def test_tracing_model_is_selected_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mlflow = SimpleNamespace(
        set_tracking_uri=lambda uri: None,
        set_experiment=lambda name: None,
        start_span=lambda **kwargs: FakeSpan([]),
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

    model = create_triage_model(Settings(tracing_enabled=True))

    assert isinstance(model, MlflowTracingModel)


def test_usage_requires_non_negative_counts() -> None:
    with pytest.raises(ValueError, match="greater than or equal to 0"):
        ModelUsage(model="test", input_tokens=-1, output_tokens=0)
