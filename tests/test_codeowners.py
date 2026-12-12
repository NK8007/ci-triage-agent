from pathlib import Path

import pytest

from ci_triage_agent.codeowners import CodeOwners
from ci_triage_agent.fixtures import load_fixture

FIXTURE_PATH = Path(__file__).parents[1] / "data" / "fixtures" / "home-assistant-47639557296.json"


def test_resolves_owners_from_fixture() -> None:
    fixture = load_fixture(FIXTURE_PATH)
    codeowners = CodeOwners.parse(fixture.codeowners)

    assert codeowners.owners_for("tests/components/any_list/test_todo.py") == ("@BookCatKid",)
    assert codeowners.owners_for("homeassistant/components/meteoalarm/config_flow.py") == (
        "@rolfberkenbosch",
        "@mastermc0",
        "@jjprz",
    )
    assert codeowners.owners_for("homeassistant/components/zonneplan/sensor.py") == ("@erwindouna",)


def test_last_matching_rule_wins() -> None:
    codeowners = CodeOwners.parse(
        [
            "/homeassistant/components/ @core-team",
            "/homeassistant/components/special/ @integration-team",
        ]
    )

    match = codeowners.match("homeassistant/components/special/config.py")

    assert match is not None
    assert match.rule.line_number == 2
    assert match.owners == ("@integration-team",)


def test_matches_non_rooted_pattern_at_any_depth() -> None:
    codeowners = CodeOwners.parse(["*.py @python-team"])

    assert codeowners.owners_for("src/package/module.py") == ("@python-team",)
    assert codeowners.owners_for("docs/README.md") == ()


def test_supports_single_and_recursive_wildcards() -> None:
    codeowners = CodeOwners.parse(
        [
            "/packages/*/README.md @package-docs",
            "/src/**/generated/*.py @generated-code",
        ]
    )

    assert codeowners.owners_for("packages/one/README.md") == ("@package-docs",)
    assert codeowners.owners_for("packages/group/one/README.md") == ()
    assert codeowners.owners_for("src/generated/module.py") == ("@generated-code",)
    assert codeowners.owners_for("src/nested/generated/module.py") == ("@generated-code",)


def test_negated_rule_clears_previous_owner() -> None:
    codeowners = CodeOwners.parse(
        [
            "/docs/ @docs-team",
            "!/docs/private/",
        ]
    )

    match = codeowners.match("docs/private/design.md")

    assert match is not None
    assert match.rule.negated is True
    assert match.owners == ()


def test_ownerless_rule_clears_previous_owners() -> None:
    codeowners = CodeOwners.parse(
        [
            "/homeassistant/components/*/ @core-team",
            "/homeassistant/components/*/translations/",
        ]
    )

    assert codeowners.owners_for("homeassistant/components/demo/translations/en.json") == ()


def test_ignores_blank_and_comment_lines() -> None:
    codeowners = CodeOwners.parse(
        [
            "",
            "  # generated files are covered below",
            "/generated/ @codegen-team  # owners approved",
        ]
    )

    assert len(codeowners.rules) == 1
    assert codeowners.owners_for("generated/client.py") == ("@codegen-team",)


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (["!"], "invalid CODEOWNERS pattern"),
        (["!/docs/ @docs-team"], "cannot have owners"),
    ],
)
def test_rejects_malformed_rules(lines: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CodeOwners.parse(lines)


@pytest.mark.parametrize("path", ["", "/absolute/../outside.py", "../outside.py"])
def test_rejects_non_repository_paths(path: str) -> None:
    codeowners = CodeOwners.parse(["* @team"])

    with pytest.raises(ValueError, match="repository-relative"):
        codeowners.owners_for(path)
