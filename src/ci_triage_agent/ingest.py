"""Offline corpus ingestion into a reproducible in-memory index."""

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from ci_triage_agent.embeddings import Embedding, EmbeddingsProvider
from ci_triage_agent.indexing import (
    DocumentSource,
    IndexDocument,
    IndexManifest,
    TextChunk,
    Tokenizer,
    chunk_document,
    corpus_version,
)
from ci_triage_agent.retrieval import HybridRetriever
from ci_triage_agent.vector_store import QdrantVectorStore


class CorpusRecord(BaseModel):
    """User-facing JSONL corpus entry before digest calculation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source: DocumentSource

    def to_document(self) -> IndexDocument:
        """Create a validated indexed document."""
        return IndexDocument.create(
            document_id=self.document_id,
            title=self.title,
            text=self.text,
            source=self.source,
        )


class IngestResult(BaseModel):
    """Summary of a persisted corpus ingest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest: IndexManifest
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    output_dir: str = Field(min_length=1)


class StoredEmbedding(BaseModel):
    """One chunk vector serialized in the index artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(min_length=1)
    vector: tuple[float, ...] = Field(min_length=768, max_length=768)


def load_corpus(path: Path) -> tuple[IndexDocument, ...]:
    """Load and validate non-empty JSONL corpus documents."""
    if not path.is_file():
        raise ValueError(f"corpus file not found: {path}")
    documents: list[IndexDocument] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            documents.append(CorpusRecord.model_validate_json(line).to_document())
        except ValueError as exc:
            raise ValueError(f"invalid corpus record on line {line_number}") from exc
    if not documents:
        raise ValueError("corpus must contain at least one record")
    return tuple(documents)


def ingest_corpus(
    corpus_path: Path,
    output_dir: Path,
    *,
    tokenizer: Tokenizer,
    embeddings: EmbeddingsProvider,
    runtime: Literal["sentence-transformers", "tei"] | None = None,
    runtime_version: str | None = None,
) -> IngestResult:
    """Chunk, embed and persist a corpus plus its validated manifest."""
    documents = load_corpus(corpus_path)
    version = runtime_version or _embedding_runtime_version(embeddings)
    active_runtime = runtime or _embedding_runtime(embeddings)
    manifest = IndexManifest(
        runtime=active_runtime,
        runtime_version=version,
        corpus_version=corpus_version(documents),
    )
    chunks = tuple(chunk for document in documents for chunk in chunk_document(document, tokenizer))
    vectors = embeddings.embed_documents(tuple(chunk.text for chunk in chunks))
    _validate_embeddings(chunks, vectors)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _write_jsonl(output_dir / "documents.jsonl", documents)
    _write_jsonl(output_dir / "chunks.jsonl", chunks)
    _write_jsonl(
        output_dir / "embeddings.jsonl",
        (
            StoredEmbedding(chunk_id=chunk.chunk_id, vector=vector)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ),
    )
    retriever = _build_retriever(manifest, chunks, vectors)
    if retriever.dense_store.count() != len(chunks):
        raise RuntimeError("persisted chunk count did not match the in-memory index")
    return IngestResult(
        manifest=manifest,
        document_count=len(documents),
        chunk_count=len(chunks),
        output_dir=str(output_dir),
    )


def load_retriever(index_dir: Path) -> HybridRetriever:
    """Validate persisted artifacts and rebuild an in-memory hybrid index."""
    manifest_path = index_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"index manifest not found: {manifest_path}")
    manifest = IndexManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    documents = _read_jsonl(index_dir / "documents.jsonl", IndexDocument)
    if corpus_version(documents) != manifest.corpus_version:
        raise ValueError("index corpus does not match manifest corpus_version")
    chunks = _read_jsonl(index_dir / "chunks.jsonl", TextChunk)
    stored = _read_jsonl(index_dir / "embeddings.jsonl", StoredEmbedding)
    vectors_by_id = {item.chunk_id: item.vector for item in stored}
    if len(vectors_by_id) != len(stored):
        raise ValueError("index contains duplicate embedding chunk IDs")
    if {chunk.chunk_id for chunk in chunks} != set(vectors_by_id):
        raise ValueError("chunks and embeddings do not contain matching IDs")
    vectors = tuple(vectors_by_id[chunk.chunk_id] for chunk in chunks)
    return _build_retriever(manifest, chunks, vectors)


def _build_retriever(
    manifest: IndexManifest,
    chunks: Sequence[TextChunk],
    vectors: Sequence[Embedding],
) -> HybridRetriever:
    retriever = HybridRetriever(QdrantVectorStore(manifest))
    retriever.upsert(chunks, vectors)
    return retriever


def _validate_embeddings(
    chunks: Sequence[TextChunk],
    vectors: Sequence[Embedding],
) -> None:
    if len(chunks) != len(vectors):
        raise ValueError("embedding provider returned an unexpected vector count")
    if not chunks:
        raise ValueError("ingest did not produce any chunks")


def _embedding_runtime_version(embeddings: EmbeddingsProvider) -> str:
    runtime_version = getattr(embeddings, "runtime_version", None)
    if not isinstance(runtime_version, str) or not runtime_version:
        raise ValueError("embedding provider must expose runtime_version")
    return runtime_version


def _embedding_runtime(
    embeddings: EmbeddingsProvider,
) -> Literal["sentence-transformers", "tei"]:
    runtime = getattr(embeddings, "runtime", "sentence-transformers")
    if runtime not in {"sentence-transformers", "tei"}:
        raise ValueError("embedding provider must expose a supported runtime")
    return cast("Literal['sentence-transformers', 'tei']", runtime)


def _write_jsonl(path: Path, values: Iterable[BaseModel]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for value in values:
            handle.write(value.model_dump_json() + "\n")


def _read_jsonl[T: BaseModel](path: Path, model: type[T]) -> tuple[T, ...]:
    if not path.is_file():
        raise ValueError(f"index artifact not found: {path}")
    return tuple(
        model.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
