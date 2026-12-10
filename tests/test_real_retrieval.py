from pathlib import Path
from typing import cast

import pytest
from transformers import AutoTokenizer

from ci_triage_agent.embeddings import SentenceTransformersEmbeddings
from ci_triage_agent.evaluation import EvaluationReport, evaluate_retrieval, write_evaluation_report
from ci_triage_agent.indexing import MODEL_ID, MODEL_REVISION, Tokenizer
from ci_triage_agent.ingest import ingest_corpus

ROOT = Path(__file__).parents[1]
REAL_BASELINE_PATH = ROOT / "eval" / "real-nomic-baseline.json"


@pytest.mark.integration
def test_real_nomic_retrieval_baseline(tmp_path: Path) -> None:
    embeddings = SentenceTransformersEmbeddings(batch_size=4)
    tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        MODEL_ID, revision=MODEL_REVISION
    )
    ingest_corpus(
        ROOT / "data" / "corpus" / "example.jsonl",
        tmp_path / "index",
        tokenizer=cast("Tokenizer", tokenizer),
        embeddings=embeddings,
    )

    report = evaluate_retrieval(
        tmp_path / "index",
        ROOT / "eval" / "golden.jsonl",
        embeddings=embeddings,
        k=5,
    )
    write_evaluation_report(report, tmp_path / "real-embedding-report.json")

    baseline = EvaluationReport.model_validate_json(REAL_BASELINE_PATH.read_text(encoding="utf-8"))
    assert report == baseline
    assert report.manifest.model_id == MODEL_ID
    assert report.manifest.model_revision == MODEL_REVISION
    assert report.recall_at_k == 1.0
    assert report.mrr == 1.0
