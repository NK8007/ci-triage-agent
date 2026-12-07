from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from ci_triage_agent.indexing import (
    DocumentSource,
    IndexDocument,
    IndexManifest,
    chunk_document,
    corpus_version,
)


class VocabularyTokenizer:
    """Tokenizer that round-trips a vocabulary of single words."""

    def __init__(self) -> None:
        self.vocabulary: list[str] = []

    def encode(self, text: str) -> list[int]:
        tokens = text.split()
        token_ids: list[int] = []
        for token in tokens:
            if token not in self.vocabulary:
                self.vocabulary.append(token)
            token_ids.append(self.vocabulary.index(token))
        return token_ids

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(self.vocabulary[index] for index in token_ids)


@pytest.fixture
def source() -> DocumentSource:
    return DocumentSource(
        repository="home-assistant/core",
        url="https://github.com/home-assistant/core/blob/dev/README.md",
        source_type="documentation",
        license="CC0-1.0",
        attribution="Home Assistant project",
        revision="593d035f2eb921053caa85904c620f7d01ed53f2",
    )


def make_document(source: DocumentSource, text: str) -> IndexDocument:
    return IndexDocument.create(
        document_id="home-assistant-readme",
        title="Home Assistant",
        text=text,
        source=source,
    )


def test_document_digest_is_computed_from_exact_text(source: DocumentSource) -> None:
    document = make_document(source, "A short source document.")

    assert len(document.content_digest) == 64
    invalid_payload = document.model_dump()
    invalid_payload["content_digest"] = "0" * 64
    with pytest.raises(ValidationError, match="content_digest"):
        IndexDocument.model_validate(invalid_payload)


def test_chunking_respects_limit_overlap_and_source(source: DocumentSource) -> None:
    document = make_document(source, " ".join(f"word{index}" for index in range(20)))
    tokenizer = VocabularyTokenizer()

    chunks = chunk_document(document, tokenizer, chunk_tokens=8, overlap_tokens=2)

    assert [chunk.token_count for chunk in chunks] == [8, 8, 8]
    assert [chunk.text.split()[:2] for chunk in chunks] == [
        ["word0", "word1"],
        ["word6", "word7"],
        ["word12", "word13"],
    ]
    assert [chunk.index for chunk in chunks] == [0, 1, 2]
    assert all(chunk.source == source for chunk in chunks)


def test_chunking_prefers_paragraph_boundary(source: DocumentSource) -> None:
    document = make_document(source, "one two three four five\n\nsix seven eight nine ten eleven")
    tokenizer = VocabularyTokenizer()

    chunks = chunk_document(document, tokenizer, chunk_tokens=8, overlap_tokens=1)

    assert chunks[0].text == "one two three four five"
    assert chunks[1].text.startswith("five\n\nsix") or chunks[1].text.startswith("five six")


def test_manifest_pins_embedding_contract(source: DocumentSource) -> None:
    document = make_document(source, "content")
    manifest = IndexManifest(
        runtime="sentence-transformers",
        runtime_version="test-version",
        corpus_version=corpus_version((document,)),
    )

    assert manifest.dimension == 768
    assert manifest.model_revision == "e9b6763023c676ca8431644204f50c2b100d9aab"
    assert manifest.chunk_tokens == 1536
    assert manifest.chunk_overlap_tokens == 192


def test_manifest_rejects_changed_embedding_contract(source: DocumentSource) -> None:
    document = make_document(source, "content")

    with pytest.raises(ValidationError):
        IndexManifest.model_validate(
            {
                "runtime": "ollama",
                "runtime_version": "test",
                "dimension": 512,
                "corpus_version": corpus_version((document,)),
            }
        )


def test_manifest_rejects_unsupported_runtime(source: DocumentSource) -> None:
    document = make_document(source, "content")

    with pytest.raises(ValidationError):
        IndexManifest(
            runtime="ollama",  # type: ignore[arg-type]
            runtime_version="test",
            corpus_version=corpus_version((document,)),
        )


def test_manifest_pins_tei_runtime_version(source: DocumentSource) -> None:
    document = make_document(source, "content")

    with pytest.raises(ValidationError, match="TEI runtime_version"):
        IndexManifest(
            runtime="tei",
            runtime_version="1.9.0",
            corpus_version=corpus_version((document,)),
        )


def test_corpus_digest_is_order_independent(source: DocumentSource) -> None:
    first = make_document(source, "first")
    second = IndexDocument.create(
        document_id="second",
        title="Second",
        text="second",
        source=source,
    )

    assert corpus_version((first, second)) == corpus_version((second, first))


@pytest.mark.parametrize(
    ("chunk_tokens", "overlap_tokens", "message"),
    [
        (0, 0, "chunk_tokens"),
        (8, -1, "overlap_tokens"),
        (8, 8, "overlap_tokens"),
    ],
)
def test_chunking_rejects_invalid_limits(
    source: DocumentSource,
    chunk_tokens: int,
    overlap_tokens: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        chunk_document(
            make_document(source, "one two"),
            VocabularyTokenizer(),
            chunk_tokens=chunk_tokens,
            overlap_tokens=overlap_tokens,
        )


def test_chunking_rejects_empty_token_stream(source: DocumentSource) -> None:
    with pytest.raises(ValueError, match="at least one token"):
        chunk_document(make_document(source, " "), VocabularyTokenizer())


def test_corpus_version_requires_documents() -> None:
    with pytest.raises(ValueError, match="at least one document"):
        corpus_version(())


def test_corpus_version_rejects_duplicate_document_ids(source: DocumentSource) -> None:
    document = make_document(source, "content")

    with pytest.raises(ValueError, match="document_id values must be unique"):
        corpus_version((document, document))
