import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from ci_triage_agent.embeddings import Embedding
from ci_triage_agent.evaluation import (
    GoldenQuery,
    evaluate_retrieval,
    load_golden,
    validate_golden_collection,
    write_evaluation_report,
)
from ci_triage_agent.ingest import ingest_corpus
from ci_triage_agent.models import FailureCategory


class WordTokenizer:
    def __init__(self) -> None:
        self.vocabulary: list[str] = []

    def encode(self, text: str) -> list[int]:
        result: list[int] = []
        for token in text.split():
            if token not in self.vocabulary:
                self.vocabulary.append(token)
            result.append(self.vocabulary.index(token))
        return result

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(self.vocabulary[index] for index in token_ids)


class FakeEmbeddings:
    runtime_version = "test-embeddings"

    def embed_documents(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        return tuple(_vector(index) for index, _ in enumerate(texts))

    def embed_queries(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        return tuple(_vector(0) for _ in texts)


def _vector(index: int) -> Embedding:
    values = [0.0] * 768
    values[index] = 1.0
    return tuple(values)


def _record(document_id: str, text: str) -> dict[str, object]:
    return {
        "document_id": document_id,
        "title": document_id,
        "text": text,
        "source": {
            "repository": "home-assistant/core",
            "url": f"https://github.com/home-assistant/core/issues/{document_id}",
            "source_type": "issue",
            "license": "MIT",
            "attribution": "Test project",
            "revision": "abc123",
        },
    }


def _write_jsonl(path: Path, records: Sequence[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


@pytest.fixture
def index_dir(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus.jsonl"
    output = tmp_path / "index"
    _write_jsonl(
        corpus,
        [
            _record("target", "undefined name in Home Assistant sensor test"),
            _record("other", "network timeout downloading a package"),
        ],
    )
    ingest_corpus(
        corpus,
        output,
        tokenizer=WordTokenizer(),
        embeddings=FakeEmbeddings(),
    )
    return output


def _golden(tmp_path: Path) -> Path:
    path = tmp_path / "golden.jsonl"
    _write_jsonl(
        path,
        [
            {
                "query_id": "q1",
                "query": "undefined Home Assistant sensor",
                "relevant_chunk_ids": ["target:0"],
                "repository": "home-assistant/core",
                "fixture_run_id": 1,
                "expected_category": "lint",
                "split": "validation",
            },
            {
                "query_id": "q2",
                "query": "network timeout",
                "relevant_chunk_ids": ["other:0"],
                "repository": "home-assistant/core",
                "fixture_run_id": 2,
                "expected_category": "infra",
                "split": "test",
            },
        ],
    )
    return path


def test_evaluates_recall_and_mrr(index_dir: Path, tmp_path: Path) -> None:
    report = evaluate_retrieval(
        index_dir,
        _golden(tmp_path),
        embeddings=FakeEmbeddings(),
        k=2,
    )

    assert report.query_count == 2
    assert report.recall_at_k == 1.0
    assert report.mrr == 1.0
    assert report.manifest.corpus_version


def test_evaluation_report_is_deterministic_json(
    index_dir: Path,
    tmp_path: Path,
) -> None:
    report = evaluate_retrieval(
        index_dir,
        _golden(tmp_path),
        embeddings=FakeEmbeddings(),
    )
    output = tmp_path / "report.json"

    write_evaluation_report(report, output)

    assert output.read_text(encoding="utf-8").endswith("\n")
    assert json.loads(output.read_text(encoding="utf-8"))["mrr"] == 1.0


def test_load_golden_rejects_duplicate_query_ids(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    query: dict[str, object] = {
        "query_id": "duplicate",
        "query": "question",
        "relevant_chunk_ids": ["doc:0"],
        "repository": "home-assistant/core",
        "fixture_run_id": 1,
        "expected_category": "lint",
        "split": "validation",
    }
    _write_jsonl(path, [query, query])

    with pytest.raises(ValueError, match="query IDs must be unique"):
        load_golden(path)


def test_golden_query_rejects_duplicate_relevant_chunks() -> None:
    with pytest.raises(ValueError, match="must be unique"):
        GoldenQuery(
            query_id="query",
            query="question",
            relevant_chunk_ids=("doc:0", "doc:0"),
            repository="home-assistant/core",
            fixture_run_id=1,
            expected_category=FailureCategory.LINT,
            split="validation",
        )


def test_evaluation_rejects_invalid_k(index_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        evaluate_retrieval(
            index_dir,
            _golden(tmp_path),
            embeddings=FakeEmbeddings(),
            k=0,
        )


def test_load_golden_reports_bad_line(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text('{"query_id": "broken"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 1"):
        load_golden(path)


def test_checked_in_golden_collection_has_temporal_splits(tmp_path: Path) -> None:
    root = Path(__file__).parents[1]
    checked_index = tmp_path / "checked-index"
    ingest_corpus(
        root / "data" / "corpus" / "example.jsonl",
        checked_index,
        tokenizer=WordTokenizer(),
        embeddings=FakeEmbeddings(),
    )

    queries = validate_golden_collection(
        root / "eval" / "golden.jsonl",
        root / "data" / "fixtures",
        root / "data" / "fixtures" / "manifest.json",
        checked_index,
    )

    assert len(queries) == 30
    assert sum(query.split == "validation" for query in queries) == 15
    assert sum(query.split == "test" for query in queries) == 15
    assert {query.expected_category for query in queries} == {
        "lint",
        "format",
        "test",
        "types",
        "dependencies",
        "flaky",
        "infra",
    }
