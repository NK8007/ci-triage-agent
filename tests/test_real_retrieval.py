import os
from pathlib import Path
from typing import cast

import pytest
from transformers import AutoTokenizer

from ci_triage_agent.embeddings import (
    SentenceTransformersEmbeddings,
    TeiConfiguration,
    TeiEmbeddings,
)
from ci_triage_agent.evaluation import EvaluationReport, evaluate_retrieval, write_evaluation_report
from ci_triage_agent.indexing import MODEL_ID, MODEL_REVISION, Tokenizer
from ci_triage_agent.ingest import ingest_corpus

ROOT = Path(__file__).parents[1]
REAL_BASELINE_PATH = ROOT / "eval" / "real-nomic-baseline.json"


@pytest.mark.integration
def test_real_nomic_retrieval_baseline(tmp_path: Path) -> None:
    embeddings = SentenceTransformersEmbeddings(batch_size=4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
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
    assert report.recall_at_k >= 0.9
    assert report.mrr >= 0.5


@pytest.mark.integration
def test_real_tei_requires_full_reindex_and_preserves_quality(tmp_path: Path) -> None:
    base_url = os.environ.get("CTA_TEST_TEI_BASE_URL")
    if base_url is None:
        pytest.skip("CTA_TEST_TEI_BASE_URL is not configured")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    sentence = SentenceTransformersEmbeddings(batch_size=4)
    sentence_index = tmp_path / "sentence-index"
    tei_index = tmp_path / "tei-index"

    sentence_result = ingest_corpus(
        ROOT / "data" / "corpus" / "example.jsonl",
        sentence_index,
        tokenizer=cast("Tokenizer", tokenizer),
        embeddings=sentence,
    )
    with TeiEmbeddings(TeiConfiguration(base_url=base_url)) as tei:
        tei_result = ingest_corpus(
            ROOT / "data" / "corpus" / "example.jsonl",
            tei_index,
            tokenizer=cast("Tokenizer", tokenizer),
            embeddings=tei,
        )
        tei_report = evaluate_retrieval(
            tei_index,
            ROOT / "eval" / "golden.jsonl",
            embeddings=tei,
            k=5,
        )

    sentence_report = evaluate_retrieval(
        sentence_index,
        ROOT / "eval" / "golden.jsonl",
        embeddings=sentence,
        k=5,
    )
    assert sentence_result.manifest.corpus_version == tei_result.manifest.corpus_version
    assert sentence_result.manifest.runtime == "sentence-transformers"
    assert tei_result.manifest.runtime == "tei"
    assert tei_report.recall_at_k >= sentence_report.recall_at_k - 0.1
