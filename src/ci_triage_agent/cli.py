"""Command-line interface for offline v0.1 triage."""

import asyncio
from enum import StrEnum
from pathlib import Path
from typing import Annotated, cast

import typer
from rich.console import Console
from rich.panel import Panel

from ci_triage_agent.config import OpenAICompatibleProfile, Settings
from ci_triage_agent.embeddings import SentenceTransformersEmbeddings
from ci_triage_agent.evaluation import (
    evaluate_retrieval,
    validate_golden_collection,
    write_evaluation_report,
)
from ci_triage_agent.fixtures import (
    TriageFixture,
    fixture_category_counts,
    load_fixture,
    validate_fixture_collection,
    write_fixture,
)
from ci_triage_agent.github_client import GitHubActionsClient
from ci_triage_agent.graph import resume_triage, start_triage
from ci_triage_agent.indexing import MODEL_ID, MODEL_REVISION, Tokenizer
from ci_triage_agent.ingest import ingest_corpus, load_retriever
from ci_triage_agent.judge import OpenAICompatibleJudge
from ci_triage_agent.model_evaluation import (
    calibrate_judge,
    evaluate_triage_model,
    write_judge_calibration_report,
    write_model_evaluation_report,
)
from ci_triage_agent.models import FailureCategory, TriageResult
from ci_triage_agent.reports import write_report
from ci_triage_agent.review import ReviewAction, ReviewDecision, ReviewSnapshot
from ci_triage_agent.triage_model import create_triage_model

app = typer.Typer(no_args_is_help=True)
console = Console()


class ReviewInput(StrEnum):
    """CLI review choices."""

    APPROVE = "approve"
    EDIT = "edit"
    REJECT = "reject"


@app.callback()
def main() -> None:
    """Triage failed GitHub Actions runs."""


@app.command("capture-fixture")
def capture_fixture(
    repo: Annotated[str, typer.Argument(help="Repository in owner/name form.")],
    run_id: Annotated[int, typer.Argument(min=1, help="Failed GitHub Actions run ID.")],
    category: Annotated[
        FailureCategory,
        typer.Option(help="Manually verified failure category."),
    ],
    fixture_dir: Annotated[
        Path,
        typer.Option("--fixture-dir", file_okay=False, resolve_path=True),
    ] = Path("data/fixtures"),
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", dir_okay=False, resolve_path=True),
    ] = None,
    overwrite: Annotated[bool, typer.Option("--overwrite")] = False,
) -> None:
    """Fetch, reduce and register one failed run as a frozen fixture."""
    manifest_path = manifest or fixture_dir / "manifest.json"

    async def capture() -> None:
        settings = Settings()
        async with GitHubActionsClient(settings.github_token) as client:
            fixture = await client.fetch_fixture(repo, run_id)
        path, _ = write_fixture(
            fixture,
            category,
            directory=fixture_dir,
            manifest_path=manifest_path,
            overwrite=overwrite,
        )
        validate_fixture_collection(fixture_dir, manifest_path)
        console.print(f"[green]Captured fixture:[/green] {path}")

    asyncio.run(capture())


@app.command("validate-fixtures")
def validate_fixtures(
    fixture_dir: Annotated[
        Path,
        typer.Option("--fixture-dir", file_okay=False, resolve_path=True),
    ] = Path("data/fixtures"),
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", dir_okay=False, resolve_path=True),
    ] = None,
) -> None:
    """Validate fixture files and report category coverage."""
    manifest_path = manifest or fixture_dir / "manifest.json"
    collection = validate_fixture_collection(fixture_dir, manifest_path)
    counts = fixture_category_counts(collection)
    console.print(f"[green]Valid fixtures:[/green] {len(collection.fixtures)}")
    for category, count in counts.items():
        console.print(f"- {category.value}: {count}")


@app.command()
def ingest(
    corpus: Annotated[
        Path,
        typer.Argument(help="JSONL corpus file.", dir_okay=False, resolve_path=True),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", file_okay=False, resolve_path=True),
    ] = Path("data/index"),
) -> None:
    """Build a local RAG index from an offline JSONL corpus."""
    from transformers import AutoTokenizer

    tokenizer = cast(
        "Tokenizer",
        AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION),
    )
    result = ingest_corpus(
        corpus,
        output,
        tokenizer=tokenizer,
        embeddings=SentenceTransformersEmbeddings(),
    )
    console.print(
        f"[green]Indexed:[/green] {result.document_count} documents, "
        f"{result.chunk_count} chunks -> {result.output_dir}"
    )


@app.command("eval")
def evaluate(
    index_dir: Annotated[
        Path,
        typer.Argument(help="Persisted index directory.", file_okay=False, resolve_path=True),
    ],
    golden: Annotated[
        Path,
        typer.Argument(help="JSONL golden dataset.", dir_okay=False, resolve_path=True),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", dir_okay=False, resolve_path=True),
    ] = Path("eval/report.json"),
    k: Annotated[int, typer.Option(min=1)] = 5,
) -> None:
    """Evaluate hybrid retrieval against a frozen golden dataset."""
    report = evaluate_retrieval(
        index_dir,
        golden,
        embeddings=SentenceTransformersEmbeddings(),
        k=k,
    )
    write_evaluation_report(report, output)
    console.print(
        f"[green]Recall@{k}:[/green] {report.recall_at_k:.3f} "
        f"[green]MRR:[/green] {report.mrr:.3f} -> {output}"
    )


@app.command("validate-golden")
def validate_golden(
    golden: Annotated[
        Path,
        typer.Argument(help="JSONL golden dataset.", dir_okay=False, resolve_path=True),
    ] = Path("eval/golden.jsonl"),
    fixture_dir: Annotated[
        Path,
        typer.Option("--fixture-dir", file_okay=False, resolve_path=True),
    ] = Path("data/fixtures"),
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", dir_okay=False, resolve_path=True),
    ] = None,
    index_dir: Annotated[
        Path,
        typer.Option("--index-dir", file_okay=False, resolve_path=True),
    ] = Path("data/index"),
) -> None:
    """Validate golden labels, temporal splits and corpus leakage."""
    queries = validate_golden_collection(
        golden,
        fixture_dir,
        manifest or fixture_dir / "manifest.json",
        index_dir,
    )
    validation = sum(query.split == "validation" for query in queries)
    test = sum(query.split == "test" for query in queries)
    console.print(
        f"[green]Valid golden queries:[/green] {len(queries)} "
        f"(validation={validation}, test={test})"
    )


@app.command("eval-model")
def evaluate_model(
    golden: Annotated[
        Path,
        typer.Argument(help="JSONL golden dataset.", dir_okay=False, resolve_path=True),
    ] = Path("eval/golden.jsonl"),
    fixture_dir: Annotated[
        Path,
        typer.Option("--fixture-dir", file_okay=False, resolve_path=True),
    ] = Path("data/fixtures"),
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", dir_okay=False, resolve_path=True),
    ] = None,
    output: Annotated[
        Path,
        typer.Option("--output", dir_okay=False, resolve_path=True),
    ] = Path("eval/model-report.json"),
    judge: Annotated[
        bool,
        typer.Option("--judge", help="Use the separately configured judge API."),
    ] = False,
    max_cases: Annotated[
        int | None,
        typer.Option("--max-cases", min=1),
    ] = None,
) -> None:
    """Evaluate category, owner and diagnosis quality on frozen fixtures."""
    settings = Settings()
    active_profile = settings.active_profile
    model_name = (
        active_profile.model
        if isinstance(active_profile, OpenAICompatibleProfile)
        else settings.profile.value
    )
    judge_adapter: OpenAICompatibleJudge | None = None
    if judge:
        if settings.judge is None:
            raise typer.BadParameter("judge requires CTA_JUDGE configuration")
        judge_adapter = OpenAICompatibleJudge(
            base_url=settings.judge.base_url,
            model=settings.judge.model,
            api_key=settings.judge.api_key,
            timeout_seconds=settings.judge.timeout_seconds,
            max_output_tokens=settings.judge.max_output_tokens,
        )
    report = evaluate_triage_model(
        golden,
        fixture_dir,
        manifest or fixture_dir / "manifest.json",
        model=create_triage_model(settings),
        model_name=model_name,
        judge=judge_adapter,
        judge_model=judge_adapter.model if judge_adapter is not None else None,
        max_cases=max_cases or settings.model_eval_max_cases,
        max_judge_cost_usd=settings.model_eval_max_judge_cost_usd,
        judge_input_cost_per_million_tokens=(
            settings.model_eval_judge_input_cost_per_million_tokens
        ),
        judge_output_cost_per_million_tokens=(
            settings.model_eval_judge_output_cost_per_million_tokens
        ),
        model_input_cost_per_million_tokens=settings.input_cost_per_million_tokens,
        model_output_cost_per_million_tokens=settings.output_cost_per_million_tokens,
    )
    write_model_evaluation_report(report, output)
    console.print(
        f"[green]Category accuracy:[/green] {report.category_accuracy:.3f} "
        f"[green]Owner accuracy:[/green] {report.owner_accuracy:.3f} "
        f"[green]Grounding:[/green] {report.deterministic_grounding:.3f} -> {output}"
    )


@app.command("calibrate-judge")
def calibrate_judge_command(
    calibration: Annotated[
        Path,
        typer.Argument(help="JSONL judge calibration dataset.", dir_okay=False, resolve_path=True),
    ] = Path("eval/judge-calibration.jsonl"),
    golden: Annotated[
        Path,
        typer.Option("--golden", dir_okay=False, resolve_path=True),
    ] = Path("eval/golden.jsonl"),
    fixture_dir: Annotated[
        Path,
        typer.Option("--fixture-dir", file_okay=False, resolve_path=True),
    ] = Path("data/fixtures"),
    output: Annotated[
        Path,
        typer.Option("--output", dir_okay=False, resolve_path=True),
    ] = Path("eval/judge-calibration-report.json"),
) -> None:
    """Calibrate the separately configured judge on human-scored cases."""
    settings = Settings()
    if settings.judge is None:
        raise typer.BadParameter("judge calibration requires CTA_JUDGE configuration")
    judge = OpenAICompatibleJudge(
        base_url=settings.judge.base_url,
        model=settings.judge.model,
        api_key=settings.judge.api_key,
        timeout_seconds=settings.judge.timeout_seconds,
        max_output_tokens=settings.judge.max_output_tokens,
    )
    report = calibrate_judge(
        calibration,
        golden,
        fixture_dir,
        fixture_dir / "manifest.json",
        judge=judge,
        judge_model=judge.model,
        max_cost_usd=settings.model_eval_max_judge_cost_usd,
        input_cost_per_million_tokens=settings.model_eval_judge_input_cost_per_million_tokens,
        output_cost_per_million_tokens=settings.model_eval_judge_output_cost_per_million_tokens,
    )
    write_judge_calibration_report(report, output)
    console.print(
        f"[green]Judge MAE:[/green] cause={report.mean_absolute_cause_error:.3f}, "
        f"grounding={report.mean_absolute_grounding_error:.3f} -> {output}"
    )


@app.command()
def triage(
    repo: Annotated[str, typer.Argument(help="Repository in owner/name form.")],
    run_id: Annotated[int, typer.Argument(min=1, help="GitHub Actions run ID.")],
    fixture_dir: Annotated[
        Path,
        typer.Option("--fixture-dir", file_okay=False, resolve_path=True),
    ] = Path("data/fixtures"),
    database: Annotated[
        Path,
        typer.Option("--database", dir_okay=False, resolve_path=True),
    ] = Path(".cta/triage.sqlite"),
    reports_dir: Annotated[
        Path,
        typer.Option("--reports-dir", file_okay=False, resolve_path=True),
    ] = Path("reports"),
    thread_id: Annotated[
        str | None,
        typer.Option(help="Checkpoint thread ID; defaults to repository and run ID."),
    ] = None,
    decision: Annotated[
        ReviewInput | None,
        typer.Option(help="Non-interactive review decision."),
    ] = None,
    edit_result: Annotated[
        Path | None,
        typer.Option("--edit-result", dir_okay=False, resolve_path=True),
    ] = None,
    feedback: Annotated[str | None, typer.Option()] = None,
    index_dir: Annotated[
        Path | None,
        typer.Option("--index-dir", file_okay=False, resolve_path=True),
    ] = None,
) -> None:
    """Triage a frozen failed run and stop for human review."""
    fixture = _find_fixture(fixture_dir, repo, run_id)
    settings = Settings()
    model = create_triage_model(settings)
    retriever = load_retriever(index_dir) if index_dir else None
    embeddings = SentenceTransformersEmbeddings() if index_dir else None
    active_thread_id = thread_id or f"{repo.replace('/', '-')}-{run_id}"
    snapshot = start_triage(
        fixture,
        model,
        database_path=database,
        thread_id=active_thread_id,
        retriever=retriever,
        embeddings=embeddings,
    )

    while snapshot.awaiting_review:
        _show_snapshot(snapshot)
        selected = decision or typer.prompt(
            "Decision",
            type=ReviewInput,
        )
        selected_decision = _review_decision(selected, snapshot, edit_result, feedback)
        snapshot = resume_triage(
            model,
            database_path=database,
            thread_id=active_thread_id,
            decision=selected_decision,
            retriever=retriever,
            embeddings=embeddings,
        )
        decision = None
        edit_result = None
        feedback = None

    report_path = write_report(fixture, snapshot.result, reports_dir=reports_dir)
    console.print(f"[green]Approved report:[/green] {report_path}")


def _find_fixture(fixture_dir: Path, repo: str, run_id: int) -> TriageFixture:
    if not fixture_dir.is_dir():
        raise typer.BadParameter(f"fixture directory not found: {fixture_dir}")
    matches = [
        fixture
        for path in fixture_dir.glob("*.json")
        if path.name != "manifest.json"
        if (fixture := load_fixture(path)).source.repository == repo
        and fixture.source.run_id == run_id
    ]
    if not matches:
        raise typer.BadParameter(f"no fixture found for {repo} run {run_id}")
    if len(matches) > 1:
        raise typer.BadParameter(f"multiple fixtures found for {repo} run {run_id}")
    return matches[0]


def _review_decision(
    selected: ReviewInput | str,
    snapshot: ReviewSnapshot,
    edit_result: Path | None,
    feedback: str | None,
) -> ReviewDecision:
    action = ReviewAction(selected)
    if action is ReviewAction.EDIT:
        source = edit_result or typer.prompt(
            "Edited result JSON",
            type=Path,
        )
        if not source.is_file():
            raise typer.BadParameter(f"edited result file not found: {source}")
        result = TriageResult.model_validate_json(source.read_text(encoding="utf-8"))
        return ReviewDecision(action=action, result=result)
    if action is ReviewAction.REJECT:
        reason = feedback or typer.prompt("Feedback")
        return ReviewDecision(action=action, feedback=reason)
    return ReviewDecision(action=action)


def _show_snapshot(snapshot: ReviewSnapshot) -> None:
    console.print(
        Panel(
            snapshot.result.model_dump_json(indent=2),
            title=f"Review {snapshot.thread_id}",
            subtitle="approve / edit / reject",
        )
    )
