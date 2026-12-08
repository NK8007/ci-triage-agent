import subprocess
import time
from pathlib import Path

import pytest

from ci_triage_agent.fixtures import load_fixture
from ci_triage_agent.release_checker import ReleaseCheckRequest
from ci_triage_agent.supervisor import run_supervisor_experiment
from ci_triage_agent.triage_model import FakeTriageModel

FIXTURE_PATH = Path(__file__).parents[1] / "data" / "fixtures" / "home-assistant-47639557296.json"


def _init_repo(path: Path) -> tuple[Path, str]:
    repository = path / "repo"
    repository.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repository, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repository,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repository, check=True)
    (repository / "pyproject.toml").write_text(
        '[project]\nname = "ci-triage-agent"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (repository / "uv.lock").write_text(
        '[[package]]\nname = "ci-triage-agent"\n',
        encoding="utf-8",
    )
    (repository / "README.md").write_text("# Repo\n", encoding="utf-8")
    (repository / "CHANGELOG.md").write_text("# Changelog\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repository, check=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repository, check=True)
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        text=True,
    ).strip()
    return repository, commit


def test_supervisor_compares_equivalent_read_only_paths(tmp_path: Path) -> None:
    repository, commit = _init_repo(tmp_path)

    result = run_supervisor_experiment(
        load_fixture(FIXTURE_PATH),
        FakeTriageModel(),
        ReleaseCheckRequest(version="0.1.0", commit=commit),
        repository=repository,
        baseline_database_path=tmp_path / "baseline.sqlite",
        supervisor_database_path=tmp_path / "supervisor.sqlite",
        ci_passed=True,
        tests_passed=True,
        coverage_percent=90,
        enabled=True,
    )

    assert result.metrics.result_equivalent is True
    assert result.metrics.baseline_steps == 1
    assert result.metrics.supervisor_steps == 2
    assert result.triage.awaiting_review is True
    assert result.release.metadata == {"read_only": True, "publishing": "disabled"}


def test_supervisor_is_disabled_by_default(tmp_path: Path) -> None:
    repository, commit = _init_repo(tmp_path)

    with pytest.raises(RuntimeError, match="disabled"):
        run_supervisor_experiment(
            load_fixture(FIXTURE_PATH),
            FakeTriageModel(),
            ReleaseCheckRequest(version="0.1.0", commit=commit),
            repository=repository,
            baseline_database_path=tmp_path / "baseline.sqlite",
            supervisor_database_path=tmp_path / "supervisor.sqlite",
            ci_passed=True,
            tests_passed=True,
            coverage_percent=90,
            enabled=False,
        )


def test_supervisor_enforces_timeout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repository, commit = _init_repo(tmp_path)
    monkeypatch.setattr(
        "ci_triage_agent.supervisor.start_triage",
        lambda *args, **kwargs: time.sleep(0.05),
    )

    with pytest.raises(TimeoutError, match="exceeded"):
        run_supervisor_experiment(
            load_fixture(FIXTURE_PATH),
            FakeTriageModel(),
            ReleaseCheckRequest(version="0.1.0", commit=commit),
            repository=repository,
            baseline_database_path=tmp_path / "baseline.sqlite",
            supervisor_database_path=tmp_path / "supervisor.sqlite",
            ci_passed=True,
            tests_passed=True,
            coverage_percent=90,
            enabled=True,
            timeout_seconds=0.001,
        )
