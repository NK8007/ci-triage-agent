from pathlib import Path

import pytest
from pydantic import ValidationError

from ci_triage_agent.fixtures import (
    TriageFixture,
    fixture_category_counts,
    fixture_digest,
    load_fixture,
    load_fixture_manifest,
    validate_fixture_collection,
    write_fixture,
)
from ci_triage_agent.models import FailureCategory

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


def test_initial_collection_manifest_matches_fixture() -> None:
    manifest = validate_fixture_collection(
        FIXTURE_PATH.parent,
        FIXTURE_PATH.parent / "manifest.json",
    )

    assert len(manifest.fixtures) == 40
    initial = next(entry for entry in manifest.fixtures if entry.run_id == 47639557296)
    assert initial.category is FailureCategory.LINT
    assert initial.content_digest == fixture_digest(load_fixture(FIXTURE_PATH))


def test_fixture_category_counts_cover_supported_failure_modes() -> None:
    manifest = load_fixture_manifest(FIXTURE_PATH.parent / "manifest.json")

    counts = fixture_category_counts(manifest)

    for category in (
        FailureCategory.LINT,
        FailureCategory.FORMAT,
        FailureCategory.TEST,
        FailureCategory.TYPES,
        FailureCategory.DEPENDENCIES,
        FailureCategory.FLAKY,
        FailureCategory.INFRA,
    ):
        assert counts[category] >= 1


def test_write_fixture_updates_manifest(tmp_path: Path) -> None:
    fixture = load_fixture(FIXTURE_PATH)
    path, manifest = write_fixture(
        fixture,
        FailureCategory.LINT,
        directory=tmp_path / "fixtures",
        manifest_path=tmp_path / "manifest.json",
    )

    assert path.is_file()
    assert manifest.fixtures[0].run_id == fixture.source.run_id
    assert load_fixture_manifest(tmp_path / "manifest.json").fixtures[
        0
    ].content_digest == fixture_digest(fixture)


def test_write_fixture_rejects_existing_file(tmp_path: Path) -> None:
    fixture = load_fixture(FIXTURE_PATH)
    write_fixture(
        fixture,
        FailureCategory.LINT,
        directory=tmp_path,
        manifest_path=tmp_path / "manifest.json",
    )

    with pytest.raises(FileExistsError):
        write_fixture(
            fixture,
            FailureCategory.LINT,
            directory=tmp_path,
            manifest_path=tmp_path / "manifest.json",
        )


def test_validate_collection_rejects_digest_mismatch(tmp_path: Path) -> None:
    fixture = load_fixture(FIXTURE_PATH)
    write_fixture(
        fixture,
        FailureCategory.LINT,
        directory=tmp_path,
        manifest_path=tmp_path / "manifest.json",
    )
    fixture_path = tmp_path / "home-assistant-47639557296.json"
    fixture_path.write_text(
        fixture.model_copy(update={"log_excerpt": ("tampered",)}).model_dump_json(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="digest"):
        validate_fixture_collection(tmp_path, tmp_path / "manifest.json")


def test_validate_collection_rejects_unregistered_file(tmp_path: Path) -> None:
    fixture = load_fixture(FIXTURE_PATH)
    write_fixture(
        fixture,
        FailureCategory.LINT,
        directory=tmp_path,
        manifest_path=tmp_path / "manifest.json",
    )
    (tmp_path / "unknown.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="unregistered"):
        validate_fixture_collection(tmp_path, tmp_path / "manifest.json")
