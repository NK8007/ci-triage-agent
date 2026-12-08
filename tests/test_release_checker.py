import subprocess
from pathlib import Path

from ci_triage_agent.release_agent import ReleaseCheckerAgent
from ci_triage_agent.release_checker import (
    ReleaseCheckRequest,
    ReleaseDecision,
    check_release_readiness,
)


def _init_repo(tmp_path: Path) -> tuple[Path, str]:
    repository = tmp_path / "repo"
    repository.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repository, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repository, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repository, check=True)
    (repository / "pyproject.toml").write_text(
        '[project]\nname = "ci-triage-agent"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (repository / "uv.lock").write_text(
        '[[package]]\nname = "ci-triage-agent"\n',
        encoding="utf-8",
    )
    (repository / "README.md").write_text("# Project\n", encoding="utf-8")
    (repository / "CHANGELOG.md").write_text("# Changelog\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repository, check=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repository, check=True)
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        text=True,
    ).strip()
    return repository, commit


def test_release_checker_reports_ready(tmp_path: Path) -> None:
    repository, commit = _init_repo(tmp_path)

    result = check_release_readiness(
        ReleaseCheckRequest(version="0.1.0", commit=commit),
        repository=repository,
        ci_passed=True,
        tests_passed=True,
        coverage_percent=90,
    )

    assert result.decision is ReleaseDecision.READY
    assert all(item.passed for item in result.evidence)


def test_release_checker_blocks_low_coverage(tmp_path: Path) -> None:
    repository, commit = _init_repo(tmp_path)

    result = check_release_readiness(
        ReleaseCheckRequest(version="0.1.0", commit=commit),
        repository=repository,
        ci_passed=True,
        tests_passed=True,
        coverage_percent=79,
    )

    assert result.decision is ReleaseDecision.BLOCKED
    assert not next(item for item in result.evidence if item.check == "coverage").passed


def test_release_checker_blocks_missing_changelog(tmp_path: Path) -> None:
    repository, commit = _init_repo(tmp_path)
    (repository / "CHANGELOG.md").unlink()

    result = check_release_readiness(
        ReleaseCheckRequest(version="0.1.0", commit=commit),
        repository=repository,
        ci_passed=True,
        tests_passed=True,
        coverage_percent=90,
    )

    assert result.decision is ReleaseDecision.BLOCKED


def test_release_agent_returns_a2a_task_without_write_tools(tmp_path: Path) -> None:
    repository, commit = _init_repo(tmp_path)

    task = ReleaseCheckerAgent().check(
        ReleaseCheckRequest(version="0.1.0", commit=commit),
        repository=repository,
        ci_passed=True,
        tests_passed=True,
        coverage_percent=90,
    )

    assert task.status.state.value == "TASK_STATE_COMPLETED"
    assert task.metadata == {"read_only": True, "publishing": "disabled"}
    assert task.artifacts[0].parts[0].data is not None
