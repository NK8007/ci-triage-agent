from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ci_triage_agent.config import (
    OpenAICompatibleProfile,
    ProviderProfileName,
    Settings,
)
from ci_triage_agent.fixtures import TriageFixture, load_fixture
from ci_triage_agent.graph import run_triage
from ci_triage_agent.log_reduction import ReducedLog, extract_error_path
from ci_triage_agent.models import FailureCategory
from ci_triage_agent.triage_model import (
    FakeTriageModel,
    OpenAICompatibleTriageModel,
    create_triage_model,
)

FIXTURE_PATH = Path(__file__).parents[1] / "data" / "fixtures" / "home-assistant-47639557296.json"


def test_fake_graph_triages_fixture_offline() -> None:
    result = run_triage(load_fixture(FIXTURE_PATH), FakeTriageModel())

    assert result.category is FailureCategory.LINT
    assert result.owner == "@BookCatKid"
    assert result.confidence == 0.9
    assert {evidence.detail for evidence in result.evidence} == {
        "tests/components/any_list/test_todo.py",
        "homeassistant/components/meteoalarm/config_flow.py",
    }


def test_fake_model_is_default_provider() -> None:
    model = create_triage_model(Settings())

    assert isinstance(model, FakeTriageModel)


@pytest.mark.parametrize(
    "profile",
    [ProviderProfileName.LOCAL, ProviderProfileName.API, ProviderProfileName.SELFHOSTED],
)
def test_openai_compatible_provider_profiles_share_adapter(
    profile: ProviderProfileName,
) -> None:
    remote = OpenAICompatibleProfile(
        base_url="http://localhost:9000/v1",
        model="triage-model",
    )
    if profile is ProviderProfileName.LOCAL:
        settings = Settings(profile=profile, local=remote)
    elif profile is ProviderProfileName.API:
        settings = Settings(profile=profile, api=remote)
    else:
        settings = Settings(profile=profile, selfhosted=remote)

    assert isinstance(create_triage_model(settings), OpenAICompatibleTriageModel)


def test_graph_rejects_non_failure_runs() -> None:
    fixture = load_fixture(FIXTURE_PATH).model_copy(
        update={
            "source": load_fixture(FIXTURE_PATH).source.model_copy(update={"conclusion": "success"})
        }
    )

    with pytest.raises(ValueError, match="failed runs only"):
        run_triage(fixture, FakeTriageModel())


def test_graph_rejects_invalid_recursion_limit() -> None:
    with pytest.raises(ValueError, match="recursion_limit"):
        run_triage(load_fixture(FIXTURE_PATH), FakeTriageModel(), recursion_limit=0)


def test_graph_routes_investigation_categories_through_context() -> None:
    fixture = TriageFixture.model_validate(load_fixture(FIXTURE_PATH).model_dump(mode="python"))

    class TestModel(FakeTriageModel):
        def classify(self, reduced_log: object) -> FailureCategory:
            return FailureCategory.TEST

    result = run_triage(fixture, TestModel())

    assert result.category is FailureCategory.TEST


def test_extracts_owner_path_from_pytest_signature() -> None:
    assert (
        extract_error_path("pytest:failed:tests/components/example/test_api.py::test_call")
        == "tests/components/example/test_api.py"
    )


def test_openai_adapter_validates_structured_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class StubCompletions:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"category":"lint"}'))]
            )

    stub_client = SimpleNamespace(
        chat=SimpleNamespace(completions=StubCompletions()),
    )
    monkeypatch.setattr(
        "ci_triage_agent.triage_model.OpenAI",
        lambda **_: stub_client,
    )
    model = OpenAICompatibleTriageModel(
        OpenAICompatibleProfile(
            base_url="http://localhost:9000/v1",
            model="triage-model",
        )
    )

    category = model.classify(
        ReducedLog(
            lines=("tests/test_api.py:10: error",),
            error_signatures=("ruff:E000:tests/test_api.py",),
            truncated=False,
        )
    )

    assert category is FailureCategory.LINT
    assert calls[0]["model"] == "triage-model"
    assert calls[0]["response_format"] == {"type": "json_object"}
