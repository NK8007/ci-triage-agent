import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def test_compose_config_is_valid() -> None:
    if shutil.which("docker") is None:
        pytest.skip("docker CLI is not installed")
    subprocess.run(
        ["docker", "compose", "-f", "compose.yml", "config", "--quiet"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_docker_files_use_non_root_and_healthchecks() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    compose = (ROOT / "compose.yml").read_text(encoding="utf-8")

    assert "USER app" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "postgres:" in compose
    assert "qdrant:" in compose
    assert "condition: service_healthy" in compose


def test_optional_tei_compose_requires_immutable_external_image() -> None:
    compose = (ROOT / "compose.tei.yml").read_text(encoding="utf-8")

    assert "TEI_IMAGE:?" in compose
    assert "e9b6763023c676ca8431644204f50c2b100d9aab" in compose
    assert "nomic-ai/nomic-embed-text-v1.5" in compose
    assert "ghcr.io/huggingface/text-embeddings-inference:" not in compose
