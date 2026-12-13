import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from typer.testing import CliRunner

from ci_triage_agent.cli import app
from ci_triage_agent.fixtures import load_fixture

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


def test_cli_ingest_builds_index_without_loading_model(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        json.dumps(
            {
                "document_id": "doc-1",
                "title": "Example",
                "text": "CI failure",
                "source": {
                    "repository": "home-assistant/core",
                    "url": "https://github.com/home-assistant/core/issues/1",
                    "source_type": "issue",
                    "license": "MIT",
                    "attribution": "Home Assistant project",
                    "revision": "abc123",
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: object(),
    )

    def fake_ingest(
        corpus_path: Path,
        output_path: Path,
        **kwargs: object,
    ) -> SimpleNamespace:
        assert corpus_path == corpus
        assert output_path == tmp_path / "index"
        assert "tokenizer" in kwargs
        assert "embeddings" in kwargs
        return SimpleNamespace(
            document_count=1,
            chunk_count=1,
            output_dir=str(output_path),
        )

    monkeypatch.setattr("ci_triage_agent.cli.ingest_corpus", fake_ingest)

    result = RUNNER.invoke(
        app,
        ["ingest", str(corpus), "--output", str(tmp_path / "index")],
    )

    assert result.exit_code == 0, result.output
    assert "Indexed: 1 documents, 1 chunks" in result.output


def test_cli_eval_writes_report(tmp_path: Path, monkeypatch: Any) -> None:
    report = SimpleNamespace(
        recall_at_k=0.75,
        mrr=0.5,
    )
    monkeypatch.setattr(
        "ci_triage_agent.cli.evaluate_retrieval",
        lambda *args, **kwargs: report,
    )
    written: list[Path] = []
    monkeypatch.setattr(
        "ci_triage_agent.cli.write_evaluation_report",
        lambda current, path: written.append(path),
    )
    result = RUNNER.invoke(
        app,
        [
            "eval",
            str(tmp_path / "index"),
            str(tmp_path / "golden.jsonl"),
            "--output",
            str(tmp_path / "report.json"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Recall@5: 0.750" in result.output
    assert written == [tmp_path / "report.json"]


def test_cli_triage_can_load_optional_retrieval_index(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    class EmptyRetriever:
        def search(
            self,
            query: str,
            query_vector: tuple[float, ...],
            **kwargs: object,
        ) -> tuple[Any, ...]:
            del query, query_vector, kwargs
            return ()

    class QueryEmbeddings:
        def embed_queries(self, texts: object) -> tuple[tuple[float, ...], ...]:
            del texts
            return ((1.0, *([0.0] * 767)),)

    monkeypatch.setattr("ci_triage_agent.cli.load_retriever", lambda path: EmptyRetriever())
    monkeypatch.setattr(
        "ci_triage_agent.cli.create_embeddings",
        lambda settings: QueryEmbeddings(),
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
            "--index-dir",
            str(tmp_path / "index"),
            "--decision",
            "approve",
        ],
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "reports" / "home-assistant-core-47639557296.md").is_file()


def test_cli_captures_fixture_and_manifest(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    fixture = load_fixture(FIXTURE_DIR / "home-assistant-47639557296.json")

    class FakeClient:
        def __init__(self, token: object) -> None:
            del token

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: object) -> None:
            del args

        async def fetch_fixture(self, repository: str, run_id: int) -> Any:
            assert repository == fixture.source.repository
            assert run_id == fixture.source.run_id
            return fixture

    monkeypatch.setattr("ci_triage_agent.cli.GitHubActionsClient", FakeClient)
    result = RUNNER.invoke(
        app,
        [
            "capture-fixture",
            "home-assistant/core",
            "47639557296",
            "--category",
            "lint",
            "--fixture-dir",
            str(tmp_path / "fixtures"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "fixtures" / "home-assistant-47639557296.json").is_file()
    assert (tmp_path / "fixtures" / "manifest.json").is_file()
