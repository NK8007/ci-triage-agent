from pathlib import Path

from typer.testing import CliRunner

from ci_triage_agent.cli import app

FIXTURE_DIR = Path(__file__).parents[1] / "data" / "fixtures"
SNAPSHOT_PATH = Path(__file__).parents[0] / "snapshots" / "home-assistant-core-47639557296.md"
RUNNER = CliRunner()


def test_cli_approves_fixture_and_writes_report(tmp_path: Path) -> None:
    result = RUNNER.invoke(
        app,
        [
            "triage",
            "home-assistant/core",
            "47639557296",
            "--fixture-dir",
            str(FIXTURE_DIR),
            "--database",
            str(tmp_path / "triage.sqlite"),
            "--reports-dir",
            str(tmp_path / "reports"),
            "--decision",
            "approve",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Approved report:" in result.output
    report = tmp_path / "reports" / "home-assistant-core-47639557296.md"
    assert report.is_file()
    assert "@BookCatKid" in report.read_text(encoding="utf-8")
    assert report.read_text(encoding="utf-8") == SNAPSHOT_PATH.read_text(encoding="utf-8")


def test_cli_accepts_custom_thread_id(tmp_path: Path) -> None:
    result = RUNNER.invoke(
        app,
        [
            "triage",
            "home-assistant/core",
            "47639557296",
            "--fixture-dir",
            str(FIXTURE_DIR),
            "--database",
            str(tmp_path / "triage.sqlite"),
            "--reports-dir",
            str(tmp_path / "reports"),
            "--thread-id",
            "portfolio-demo",
            "--decision",
            "approve",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "portfolio-demo" in result.output


def test_cli_supports_interactive_rejection_then_approval(tmp_path: Path) -> None:
    result = RUNNER.invoke(
        app,
        [
            "triage",
            "home-assistant/core",
            "47639557296",
            "--fixture-dir",
            str(FIXTURE_DIR),
            "--database",
            str(tmp_path / "triage.sqlite"),
            "--reports-dir",
            str(tmp_path / "reports"),
        ],
        input="reject\nCheck the exact owner.\napprove\n",
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "reports" / "home-assistant-core-47639557296.md").is_file()


def test_cli_accepts_edited_result(tmp_path: Path) -> None:
    edited_result = tmp_path / "edited-result.json"
    edited_result.write_text(
        """{
  "category": "lint",
  "cause": "Ruff reported undefined names.",
  "evidence": [
    {
      "source": "reduced_log",
      "detail": "tests/components/any_list/test_todo.py",
      "line_reference": null
    }
  ],
  "suggested_steps": ["Restore the removed constants."],
  "owner": "@BookCatKid",
  "confidence": 0.95
}""",
        encoding="utf-8",
    )

    result = RUNNER.invoke(
        app,
        [
            "triage",
            "home-assistant/core",
            "47639557296",
            "--fixture-dir",
            str(FIXTURE_DIR),
            "--database",
            str(tmp_path / "triage.sqlite"),
            "--reports-dir",
            str(tmp_path / "reports"),
            "--decision",
            "edit",
            "--edit-result",
            str(edited_result),
        ],
    )

    assert result.exit_code == 0, result.output
    report = tmp_path / "reports" / "home-assistant-core-47639557296.md"
    assert "Restore the removed constants." in report.read_text(encoding="utf-8")


def test_cli_rejects_unknown_fixture(tmp_path: Path) -> None:
    result = RUNNER.invoke(
        app,
        [
            "triage",
            "example/repo",
            "42",
            "--fixture-dir",
            str(FIXTURE_DIR),
            "--database",
            str(tmp_path / "triage.sqlite"),
        ],
    )

    assert result.exit_code == 2
    assert "no fixture found" in result.output
