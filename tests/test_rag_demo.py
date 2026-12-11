import importlib.util
from pathlib import Path
from typing import Any

from ci_triage_agent.evaluation import evaluate_retrieval
from ci_triage_agent.fixtures import load_fixture
from ci_triage_agent.graph import run_triage
from ci_triage_agent.ingest import ingest_corpus, load_retriever
from ci_triage_agent.reports import render_report
from ci_triage_agent.triage_model import FakeTriageModel

ROOT = Path(__file__).parents[1]
DEMO_SPEC = importlib.util.spec_from_file_location(
    "rag_demo",
    ROOT / "examples" / "rag_demo.py",
)
assert DEMO_SPEC is not None
assert DEMO_SPEC.loader is not None
DEMO_MODULE = importlib.util.module_from_spec(DEMO_SPEC)
DEMO_SPEC.loader.exec_module(DEMO_MODULE)
DEMO: Any = DEMO_MODULE


def test_rag_demo_runs_ingest_eval_and_triage(tmp_path: Path) -> None:
    embeddings = DEMO.DemoEmbeddings()
    index_dir = tmp_path / "index"
    ingest_corpus(
        ROOT / "data" / "corpus" / "example.jsonl",
        index_dir,
        tokenizer=DEMO.WordTokenizer(),
        embeddings=embeddings,
    )

    report = evaluate_retrieval(
        index_dir,
        ROOT / "eval" / "golden.jsonl",
        embeddings=embeddings,
    )
    result = run_triage(
        load_fixture(ROOT / "data" / "fixtures" / "home-assistant-47639557296.json"),
        FakeTriageModel(),
        retriever=load_retriever(index_dir),
        embeddings=embeddings,
    )

    assert report.recall_at_k >= 0.8
    assert report.mrr >= 0.3
    assert {item.source for item in result.evidence} >= {
        "reduced_log",
        "https://github.com/NK8007/ci-triage-agent/blob/v0.6.0/data/corpus/example.jsonl",
    }
    expected = (ROOT / "tests" / "snapshots" / "home-assistant-core-47639557296-rag.md").read_text(
        encoding="utf-8"
    )
    assert (
        render_report(
            load_fixture(ROOT / "data" / "fixtures" / "home-assistant-47639557296.json"),
            result,
        )
        == expected
    )
