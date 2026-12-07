"""Run the complete v0.2 RAG flow without downloading a model."""

from collections.abc import Sequence
from pathlib import Path

from ci_triage_agent.embeddings import Embedding
from ci_triage_agent.evaluation import evaluate_retrieval, write_evaluation_report
from ci_triage_agent.fixtures import load_fixture
from ci_triage_agent.graph import run_triage
from ci_triage_agent.ingest import ingest_corpus, load_retriever
from ci_triage_agent.reports import write_report
from ci_triage_agent.triage_model import FakeTriageModel

ROOT = Path(__file__).parents[1]


class WordTokenizer:
    """Deterministic tokenizer for the repository demo."""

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


class DemoEmbeddings:
    """Repeatable normalized vectors; BM25 carries the semantic ranking in this demo."""

    runtime_version = "offline-demo"

    def embed_documents(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        return tuple(_vector(index) for index, _ in enumerate(texts))

    def embed_queries(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        return tuple(_vector(0) for _ in texts)


def _vector(index: int) -> Embedding:
    values = [0.0] * 768
    values[index % 768] = 1.0
    return tuple(values)


def main() -> None:
    """Ingest, evaluate and triage the frozen demo data."""
    embeddings = DemoEmbeddings()
    index_dir = ROOT / "data" / "index"
    evaluation_output = ROOT / "eval" / "report.json"

    ingest = ingest_corpus(
        ROOT / "data" / "corpus" / "example.jsonl",
        index_dir,
        tokenizer=WordTokenizer(),
        embeddings=embeddings,
    )
    evaluation = evaluate_retrieval(
        index_dir,
        ROOT / "eval" / "golden.jsonl",
        embeddings=embeddings,
        k=5,
    )
    write_evaluation_report(evaluation, evaluation_output)

    fixture = load_fixture(ROOT / "data" / "fixtures" / "home-assistant-47639557296.json")
    result = run_triage(
        fixture,
        FakeTriageModel(),
        retriever=load_retriever(index_dir),
        embeddings=embeddings,
    )
    report_path = write_report(
        fixture,
        result,
        reports_dir=ROOT / "reports",
    )
    print(f"Ingested {ingest.document_count} documents into {ingest.chunk_count} chunks")
    print(f"Recall@5={evaluation.recall_at_k:.3f} MRR={evaluation.mrr:.3f}")
    print(f"Retrieved evidence: {sum(item.source != 'reduced_log' for item in result.evidence)}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
