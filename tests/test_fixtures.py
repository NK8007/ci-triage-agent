from pathlib import Path

import pytest
from pydantic import ValidationError

from ci_triage_agent.fixtures import TriageFixture, load_fixture

FIXTURE_PATH = Path(__file__).parents[1] / "data" / "fixtures" / "home-assistant-47639557296.json"


def test_load_public_home_assistant_fixture() -> None:
    fixture = load_fixture(FIXTURE_PATH)

    assert fixture.source.repository == "home-assistant/core"
    assert fixture.source.run_id == 47639557296
    assert {job.name for job in fixture.jobs} == {"Run prek checks", "Check pylint"}
    assert len(fixture.error_signatures) == 2
    assert all(
        path.path.startswith("homeassistant/components/zonneplan")
        or path.path.startswith("tests/components/zonneplan")
        for path in fixture.changed_files
    )


def test_fixture_rejects_unknown_fields() -> None:
    payload = load_fixture(FIXTURE_PATH).model_dump(mode="json")
    payload["unexpected"] = True

    with pytest.raises(ValidationError):
        TriageFixture.model_validate(payload)
