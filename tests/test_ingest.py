import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from ci_triage_agent.embeddings import Embedding
from ci_triage_agent.indexing import IndexManifest
from ci_triage_agent.ingest import ingest_corpus, load_corpus, load_retriever


class WordTokenizer:
    def __init__(self) -> None:
        self.vocabulary: list[str] = []

    def encode(self, text: str) -> list[int]:
        token_ids: list[int] = []
        for token in text.split():
            if token not in self.vocabulary:
                self.vocabulary.append(token)
            token_ids.append(self.vocabulary.index(token))
        return token_ids

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(self.vocabulary[index] for index in token_ids)


class FakeEmbeddings:
    runtime_version = "test-embeddings"

    def embed_documents(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        return tuple(_vector(index % 768) for index, _ in enumerate(texts))

    def embed_queries(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        return tuple(_vector(index % 768) for index, _ in enumerate(texts))


def _vector(index: int) -> Embedding:
    values = [0.0] * 768
    values[index] = 1.0
    return tuple(values)


def _corpus_record(
    document_id: str = "doc-1", text: str = "CI failed in lint"
) -> dict[str, object]:
    return {
        "document_id": document_id,
        "title": "CI failure",
        "text": text,
        "source": {
            "repository": "home-assistant/core",
            "url": "https://github.com/home-assistant/core/issues/1",
            "source_type": "issue",
            "license": "MIT",
            "attribution": "Home Assistant project",
            "revision": "abc123",
        },
    }


def _write_corpus(path: Path, records: Sequence[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
        newline="\n",
    )


def test_loads_jsonl_corpus_and_computes_digest(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    _write_corpus(corpus, [_corpus_record()])

    documents = load_corpus(corpus)

    assert len(documents) == 1
    assert len(documents[0].content_digest) == 64


def test_ingests_and_reloads_hybrid_index(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    output = tmp_path / "index"
    _write_corpus(corpus, [_corpus_record(), _corpus_record("doc-2", "network timeout")])

    result = ingest_corpus(
        corpus,
        output,
        tokenizer=WordTokenizer(),
        embeddings=FakeEmbeddings(),
    )
    retriever = load_retriever(output)

    assert result.document_count == 2
    assert result.chunk_count == 2
    assert retriever.dense_store.count() == 2
    assert retriever.search("lint", _vector(0), limit=1)[0].chunk.document_id == "doc-1"
    manifest = IndexManifest.model_validate_json(
        (output / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest.runtime_version == "test-embeddings"


def test_load_retriever_rejects_manifest_corpus_mismatch(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    output = tmp_path / "index"
    _write_corpus(corpus, [_corpus_record()])
    ingest_corpus(
        corpus,
        output,
        tokenizer=WordTokenizer(),
        embeddings=FakeEmbeddings(),
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    manifest["corpus_version"] = "0" * 64
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match"):
        load_retriever(output)


def test_ingest_rejects_missing_corpus(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        ingest_corpus(
            tmp_path / "missing.jsonl",
            tmp_path / "index",
            tokenizer=WordTokenizer(),
            embeddings=FakeEmbeddings(),
        )


def test_load_corpus_reports_invalid_line(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"document_id": "broken"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 1"):
        load_corpus(corpus)


def test_load_corpus_rejects_duplicate_ids_on_manifest_generation(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    _write_corpus(corpus, [_corpus_record(), _corpus_record()])

    with pytest.raises(ValueError, match="unique"):
        ingest_corpus(
            corpus,
            tmp_path / "index",
            tokenizer=WordTokenizer(),
            embeddings=FakeEmbeddings(),
        )
