from pathlib import Path

from ci_triage_agent.fixtures import load_fixture
from ci_triage_agent.graph import run_triage
from ci_triage_agent.models import TriageResult
from ci_triage_agent.reports import render_report, write_report
from ci_triage_agent.triage_model import FakeTriageModel

FIXTURE_PATH = Path(__file__).parents[1] / "data" / "fixtures" / "home-assistant-47639557296.json"


def _result() -> TriageResult:
    return run_triage(load_fixture(FIXTURE_PATH), FakeTriageModel())


def test_render_report_includes_diagnosis_and_provenance() -> None:
    report = render_report(load_fixture(FIXTURE_PATH), _result())

    assert "CI triage report" in report
    assert "home-assistant/core" in report
    assert "Ruff" not in report
    assert "@BookCatKid" in report
    assert "Suggested steps" in report


def test_write_report_uses_repo_and_run_id(tmp_path: Path) -> None:
    path = write_report(
        load_fixture(FIXTURE_PATH),
        _result(),
        reports_dir=tmp_path / "reports",
    )

    assert path.name == "home-assistant-core-47639557296.md"
    assert path.read_text(encoding="utf-8").endswith("\n")
