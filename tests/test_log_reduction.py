from pathlib import Path

import pytest

from ci_triage_agent.fixtures import load_fixture
from ci_triage_agent.log_reduction import extract_error_signature, reduce_log

FIXTURE_PATH = Path(__file__).parents[1] / "data" / "fixtures" / "home-assistant-47639557296.json"


def test_reduces_real_fixture_log_to_expected_signatures() -> None:
    fixture = load_fixture(FIXTURE_PATH)

    reduced = reduce_log(fixture.log_excerpt, context_before=0, context_after=0)

    assert reduced.error_signatures == fixture.error_signatures
    assert len(reduced.lines) == 7
    assert reduced.truncated is False


def test_keeps_context_and_deduplicates_repeated_lines() -> None:
    diagnostic = "src/package/module.py:10:5: F401 Unused import"

    reduced = reduce_log(
        [
            "install dependencies",
            "before failure",
            diagnostic,
            diagnostic,
            "after failure",
            "unrelated tail",
        ]
    )

    assert reduced.lines == ("before failure", diagnostic, "after failure")
    assert reduced.error_signatures == ("ruff:F401:src/package/module.py",)


def test_supports_pylint_and_pytest_signatures() -> None:
    assert (
        extract_error_signature(
            "homeassistant/components/meteoalarm/config_flow.py:48:47: W7464: Use typed config"
        )
        == "pylint:W7464:homeassistant/components/meteoalarm/config_flow.py"
    )
    assert (
        extract_error_signature("FAILED tests/test_api.py::test_timeout - AssertionError")
        == "pytest:failed:tests/test_api.py::test_timeout"
    )


def test_strips_ansi_sequences_and_limits_output() -> None:
    reduced = reduce_log(
        [
            "\x1b[31mfirst error\x1b[0m",
            "second error",
            "third error",
        ],
        context_before=0,
        context_after=0,
        max_lines=2,
    )

    assert reduced.lines == ("first error", "second error")
    assert reduced.truncated is True


def test_falls_back_to_log_tail_without_known_error() -> None:
    reduced = reduce_log(["setup", "download", "complete"], max_lines=2)

    assert reduced.lines == ("download", "complete")
    assert reduced.error_signatures == ()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"context_before": -1}, "context windows"),
        ({"context_after": -1}, "context windows"),
        ({"max_lines": 0}, "max_lines"),
    ],
)
def test_rejects_invalid_limits(kwargs: dict[str, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        reduce_log(["error"], **kwargs)
