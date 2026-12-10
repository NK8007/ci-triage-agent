"""LangGraph workflow for deterministic v0.1 CI triage."""

import asyncio
import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NotRequired, Protocol, TypedDict, cast
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from ci_triage_agent.codeowners import CodeOwners
from ci_triage_agent.embeddings import EmbeddingsProvider
from ci_triage_agent.fixtures import TriageFixture
from ci_triage_agent.github_client import (
    CommitDiff,
    FailedRunSummary,
    FileAtCommit,
)
from ci_triage_agent.log_reduction import ReducedLog, extract_error_path, reduce_log
from ci_triage_agent.models import FailureCategory, TriageResult
from ci_triage_agent.retrieval import HybridRetriever, search_docs, search_similar_issues
from ci_triage_agent.review import ReviewAction, ReviewDecision, ReviewRequest, ReviewSnapshot
from ci_triage_agent.tracing import MlflowTracingModel
from ci_triage_agent.triage_model import TriageModel
from ci_triage_agent.vector_store import SearchResult


class InvestigationClient(Protocol):
    """Read-only async GitHub methods needed during investigation."""

    async def __aenter__(self) -> "InvestigationClient": ...

    async def __aexit__(self, *args: object) -> None: ...

    async def get_commit_diff(
        self,
        repository: str,
        ref: str,
        *,
        max_bytes: int = 500_000,
    ) -> CommitDiff: ...

    async def get_file_at_commit(
        self,
        repository: str,
        path: str,
        ref: str,
        *,
        max_bytes: int = 200_000,
    ) -> FileAtCommit: ...

    async def get_previous_runs(
        self,
        repository: str,
        *,
        before_run_id: int,
        branch: str | None = None,
        limit: int = 5,
    ) -> tuple[FailedRunSummary, ...]: ...


GitHubClientFactory = Callable[[], InvestigationClient]

_CHECKPOINT_TYPES = (
    ("ci_triage_agent.fixtures", "TriageFixture"),
    ("ci_triage_agent.log_reduction", "ReducedLog"),
    ("ci_triage_agent.models", "FailureCategory"),
    ("ci_triage_agent.models", "TriageResult"),
    ("ci_triage_agent.indexing", "DocumentSource"),
    ("ci_triage_agent.indexing", "TextChunk"),
    ("ci_triage_agent.vector_store", "SearchResult"),
    ("ci_triage_agent.review", "ReviewAction"),
    ("ci_triage_agent.review", "ReviewDecision"),
)


class TriageState(TypedDict):
    """State passed between graph nodes."""

    fixture: TriageFixture
    reduced_log: NotRequired[ReducedLog]
    category: NotRequired[FailureCategory]
    investigation_context: NotRequired[tuple[str, ...]]
    retrieval_results: NotRequired[tuple[SearchResult, ...]]
    owner: NotRequired[str | None]
    result: NotRequired[TriageResult]
    review: NotRequired[ReviewDecision]
    review_feedback: NotRequired[str]


def build_triage_graph(
    model: TriageModel,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    retriever: HybridRetriever | None = None,
    embeddings: EmbeddingsProvider | None = None,
    github_client_factory: GitHubClientFactory | None = None,
) -> CompiledStateGraph[TriageState, None, TriageState, TriageState]:
    """Build the bounded v0.1 triage graph."""
    _validate_retrieval(retriever, embeddings)
    builder = StateGraph(TriageState)
    builder.add_node("fetch_run", _fetch_run)
    builder.add_node("extract_errors", _extract_errors)
    builder.add_node("classify", lambda state: _classify(state, model))
    builder.add_node(
        "investigate",
        lambda state: _trace_investigation(state, model, retriever, embeddings),
    )
    if github_client_factory is not None:
        builder.add_node(
            "github_investigate",
            lambda state: _github_investigate(state, github_client_factory),
        )
        builder.add_edge("extract_errors", "github_investigate")
        builder.add_edge("github_investigate", "classify")
    else:
        builder.add_edge("extract_errors", "classify")
    builder.add_node("diagnose", lambda state: _diagnose(state, model))
    builder.add_node("human_review", lambda state: _human_review(state, model))

    builder.add_edge(START, "fetch_run")
    builder.add_edge("fetch_run", "extract_errors")
    builder.add_conditional_edges(
        "classify",
        lambda state: _route_after_classification(state, bool(retriever)),
        {"investigate": "investigate", "diagnose": "diagnose"},
    )
    builder.add_edge("investigate", "diagnose")
    builder.add_edge("diagnose", "human_review")
    builder.add_conditional_edges(
        "human_review",
        _route_after_review,
        {"investigate": "investigate", "end": END},
    )
    return builder.compile(checkpointer=checkpointer)


def run_triage(
    fixture: TriageFixture,
    model: TriageModel,
    *,
    recursion_limit: int = 12,
    retriever: HybridRetriever | None = None,
    embeddings: EmbeddingsProvider | None = None,
    github_client_factory: GitHubClientFactory | None = None,
) -> TriageResult:
    """Run the graph and return its structured diagnosis."""
    if recursion_limit < 1:
        raise ValueError("recursion_limit must be positive")
    with TemporaryDirectory() as directory:
        database_path = Path(directory) / "triage.sqlite"
        snapshot = start_triage(
            fixture,
            model,
            database_path=database_path,
            thread_id="automatic-review",
            recursion_limit=recursion_limit,
            retriever=retriever,
            embeddings=embeddings,
            github_client_factory=github_client_factory,
        )
        approved = resume_triage(
            model,
            database_path=database_path,
            thread_id=snapshot.thread_id,
            decision=ReviewDecision(action=ReviewAction.APPROVE),
            recursion_limit=recursion_limit,
            retriever=retriever,
            embeddings=embeddings,
            github_client_factory=github_client_factory,
        )
    return approved.result


def start_triage(
    fixture: TriageFixture,
    model: TriageModel,
    *,
    database_path: Path,
    thread_id: str | None = None,
    recursion_limit: int = 12,
    retriever: HybridRetriever | None = None,
    embeddings: EmbeddingsProvider | None = None,
    github_client_factory: GitHubClientFactory | None = None,
) -> ReviewSnapshot:
    """Start triage and persist state when human review is reached."""
    if recursion_limit < 1:
        raise ValueError("recursion_limit must be positive")
    active_thread_id = thread_id or f"run-{fixture.source.run_id}-{uuid4().hex}"
    output = _invoke_persisted_graph(
        model,
        database_path,
        active_thread_id,
        {"fixture": fixture},
        recursion_limit,
        retriever,
        embeddings,
        github_client_factory,
    )
    return _review_snapshot(active_thread_id, output)


def resume_triage(
    model: TriageModel,
    *,
    database_path: Path,
    thread_id: str,
    decision: ReviewDecision,
    recursion_limit: int = 12,
    retriever: HybridRetriever | None = None,
    embeddings: EmbeddingsProvider | None = None,
    github_client_factory: GitHubClientFactory | None = None,
) -> ReviewSnapshot:
    """Resume a persisted run with a validated human-review decision."""
    if recursion_limit < 1:
        raise ValueError("recursion_limit must be positive")
    if not thread_id:
        raise ValueError("thread_id must not be empty")
    output = _invoke_persisted_graph(
        model,
        database_path,
        thread_id,
        Command(resume=decision.model_dump(mode="json")),
        recursion_limit,
        retriever,
        embeddings,
        github_client_factory,
    )
    return _review_snapshot(thread_id, output)


def get_triage_status(
    model: TriageModel,
    *,
    database_path: Path,
    thread_id: str,
) -> ReviewSnapshot:
    """Read an interrupted graph snapshot without executing another node."""
    if not thread_id:
        raise ValueError("thread_id must not be empty")
    serializer = JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINT_TYPES)
    with closing(sqlite3.connect(str(database_path), check_same_thread=False)) as connection:
        graph = build_triage_graph(
            model,
            checkpointer=SqliteSaver(connection, serde=serializer),
        )
        state = graph.get_state({"configurable": {"thread_id": thread_id}})
    values = cast("TriageState", state.values)
    if "result" not in values:
        raise LookupError(f"triage thread not found: {thread_id}")
    return ReviewSnapshot(
        thread_id=thread_id,
        awaiting_review=any(task.interrupts for task in state.tasks),
        result=values["result"],
    )


async def start_triage_async(
    fixture: TriageFixture,
    model: TriageModel,
    *,
    database_url: str,
    thread_id: str | None = None,
    recursion_limit: int = 12,
    retriever: HybridRetriever | None = None,
    embeddings: EmbeddingsProvider | None = None,
    github_client_factory: GitHubClientFactory | None = None,
) -> ReviewSnapshot:
    """Start triage with a shared PostgreSQL checkpointer."""
    if recursion_limit < 1:
        raise ValueError("recursion_limit must be positive")
    active_thread_id = thread_id or f"run-{fixture.source.run_id}-{uuid4().hex}"
    output = await _invoke_persisted_graph_async(
        model,
        database_url,
        active_thread_id,
        {"fixture": fixture},
        recursion_limit,
        retriever,
        embeddings,
        github_client_factory,
    )
    return _review_snapshot(active_thread_id, output)


async def resume_triage_async(
    model: TriageModel,
    *,
    database_url: str,
    thread_id: str,
    decision: ReviewDecision,
    recursion_limit: int = 12,
    retriever: HybridRetriever | None = None,
    embeddings: EmbeddingsProvider | None = None,
    github_client_factory: GitHubClientFactory | None = None,
) -> ReviewSnapshot:
    """Resume a PostgreSQL-backed graph after human review."""
    if recursion_limit < 1:
        raise ValueError("recursion_limit must be positive")
    if not thread_id:
        raise ValueError("thread_id must not be empty")
    output = await _invoke_persisted_graph_async(
        model,
        database_url,
        thread_id,
        Command(resume=decision.model_dump(mode="json")),
        recursion_limit,
        retriever,
        embeddings,
        github_client_factory,
    )
    return _review_snapshot(thread_id, output)


def _fetch_run(state: TriageState) -> dict[str, TriageFixture]:
    fixture = state["fixture"]
    if fixture.source.conclusion != "failure":
        raise ValueError("triage graph accepts failed runs only")
    return {"fixture": fixture}


def _extract_errors(state: TriageState) -> dict[str, ReducedLog]:
    return {
        "reduced_log": reduce_log(
            state["fixture"].log_excerpt,
            context_before=1,
            context_after=1,
            max_lines=40,
        )
    }


def _classify(
    state: TriageState,
    model: TriageModel,
) -> dict[str, FailureCategory]:
    return {"category": model.classify(state["reduced_log"])}


def _route_after_classification(state: TriageState, has_retriever: bool) -> str:
    if not has_retriever and state["category"] in {
        FailureCategory.LINT,
        FailureCategory.FORMAT,
    }:
        return "diagnose"
    return "investigate"


def _investigate(
    state: TriageState,
    retriever: HybridRetriever | None,
    embeddings: EmbeddingsProvider | None,
) -> dict[str, tuple[str, ...] | tuple[SearchResult, ...]]:
    fixture = state["fixture"]
    context = [
        f"changed files: {', '.join(item.path for item in fixture.changed_files)}",
        f"diff excerpt: {fixture.diff_excerpt}",
    ]
    if feedback := state.get("review_feedback"):
        context.append(f"review feedback: {feedback}")
    output: dict[str, tuple[str, ...] | tuple[SearchResult, ...]] = {
        "investigation_context": (
            *state.get("investigation_context", ()),
            *tuple(context),
        )
    }
    if retriever is not None and embeddings is not None:
        query = " ".join(
            (
                fixture.source.title,
                *state["reduced_log"].error_signatures,
                *state["reduced_log"].lines,
            )
        )
        output["retrieval_results"] = search_similar_issues(
            retriever,
            embeddings,
            query,
            repository=fixture.source.repository,
        )
        docs = search_docs(
            retriever,
            embeddings,
            query,
            limit=2,
        )
        output["retrieval_results"] = (*output["retrieval_results"], *docs)
    return output


def _github_investigate(
    state: TriageState,
    client_factory: GitHubClientFactory,
) -> dict[str, tuple[str, ...]]:
    fixture = state["fixture"]
    return {"investigation_context": _run_async(_collect_github_context(fixture, client_factory))}


async def _collect_github_context(
    fixture: TriageFixture,
    client_factory: GitHubClientFactory,
) -> tuple[str, ...]:
    context: list[str] = []
    async with client_factory() as client:
        diff = await client.get_commit_diff(
            fixture.source.repository,
            fixture.source.head_sha,
            max_bytes=50_000,
        )
        context.append(f"commit diff {diff.sha}:\n{diff.patch[:50_000]}")
        for changed_file in fixture.changed_files[:3]:
            file_at_commit = await client.get_file_at_commit(
                fixture.source.repository,
                changed_file.path,
                fixture.source.head_sha,
                max_bytes=20_000,
            )
            context.append(
                f"file {file_at_commit.path} at {file_at_commit.ref}:\n"
                f"{file_at_commit.content[:20_000]}"
            )
        previous = await client.get_previous_runs(
            fixture.source.repository,
            before_run_id=fixture.source.run_id,
            branch=fixture.source.branch,
            limit=3,
        )
        context.append(
            "previous failed runs: " + ", ".join(f"{run.run_id} {run.title}" for run in previous)
        )
    return tuple(context)


def _run_async(coroutine: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="cta-investigate") as executor:
        return executor.submit(asyncio.run, coroutine).result()


def _trace_investigation(
    state: TriageState,
    model: TriageModel,
    retriever: HybridRetriever | None,
    embeddings: EmbeddingsProvider | None,
) -> dict[str, tuple[str, ...] | tuple[SearchResult, ...]]:
    def operation() -> dict[str, tuple[str, ...] | tuple[SearchResult, ...]]:
        return _investigate(state, retriever, embeddings)

    if isinstance(model, MlflowTracingModel):
        return model.trace_operation(
            "investigate",
            operation,
            attributes={
                "category": state["category"].value,
                "retrieval_enabled": retriever is not None,
            },
        )
    return operation()


def _diagnose(
    state: TriageState,
    model: TriageModel,
) -> dict[str, str | TriageResult | None]:
    fixture = state["fixture"]
    codeowners = CodeOwners.parse(fixture.codeowners)
    owner = next(
        (
            owners[0]
            for signature in state["reduced_log"].error_signatures
            if (owners := codeowners.owners_for(extract_error_path(signature)))
        ),
        None,
    )
    return {
        "owner": owner,
        "result": model.diagnose(
            fixture,
            state["reduced_log"],
            state["category"],
            owner,
            state.get("review_feedback"),
            state.get("retrieval_results", ()),
            state.get("investigation_context", ()),
        ),
    }


def _human_review(
    state: TriageState,
    model: TriageModel | None = None,
) -> dict[str, str | TriageResult | ReviewDecision]:
    decision = ReviewDecision.model_validate(
        interrupt(ReviewRequest(result=state["result"]).model_dump(mode="json"))
    )
    if isinstance(model, MlflowTracingModel):
        model.trace_operation(
            "human_review",
            lambda: decision.action.value,
            attributes={"action": decision.action.value},
        )
    if decision.action is ReviewAction.APPROVE:
        return {"review": decision}
    if decision.action is ReviewAction.EDIT:
        if decision.result is None:
            raise RuntimeError("validated edit is missing its result")
        return {"review": decision, "result": decision.result}
    return {"review": decision, "review_feedback": cast("str", decision.feedback)}


def _route_after_review(state: TriageState) -> str:
    return "investigate" if state["review"].action is ReviewAction.REJECT else "end"


def _invoke_persisted_graph(
    model: TriageModel,
    database_path: Path,
    thread_id: str,
    input_value: TriageState | Command[Any],
    recursion_limit: int,
    retriever: HybridRetriever | None,
    embeddings: EmbeddingsProvider | None,
    github_client_factory: GitHubClientFactory | None,
) -> TriageState:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    serializer = JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINT_TYPES)
    with closing(sqlite3.connect(str(database_path), check_same_thread=False)) as connection:
        checkpointer = SqliteSaver(connection, serde=serializer)
        graph = build_triage_graph(
            model,
            checkpointer=checkpointer,
            retriever=retriever,
            embeddings=embeddings,
            github_client_factory=github_client_factory,
        )
        return cast(
            "TriageState",
            graph.invoke(
                input_value,
                config={
                    "configurable": {"thread_id": thread_id},
                    "recursion_limit": recursion_limit,
                },
            ),
        )


async def _invoke_persisted_graph_async(
    model: TriageModel,
    database_url: str,
    thread_id: str,
    input_value: TriageState | Command[Any],
    recursion_limit: int,
    retriever: HybridRetriever | None,
    embeddings: EmbeddingsProvider | None,
    github_client_factory: GitHubClientFactory | None,
) -> TriageState:
    serializer = JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINT_TYPES)
    async with AsyncPostgresSaver.from_conn_string(
        database_url,
        serde=serializer,
    ) as checkpointer:
        await checkpointer.setup()
        graph = build_triage_graph(
            model,
            checkpointer=checkpointer,
            retriever=retriever,
            embeddings=embeddings,
            github_client_factory=github_client_factory,
        )
        return cast(
            "TriageState",
            await graph.ainvoke(
                input_value,
                config={
                    "configurable": {"thread_id": thread_id},
                    "recursion_limit": recursion_limit,
                },
            ),
        )


def _review_snapshot(thread_id: str, state: TriageState) -> ReviewSnapshot:
    return ReviewSnapshot(
        thread_id=thread_id,
        awaiting_review=bool(state.get("__interrupt__")),
        result=state["result"],
    )


def _validate_retrieval(
    retriever: HybridRetriever | None,
    embeddings: EmbeddingsProvider | None,
) -> None:
    if (retriever is None) != (embeddings is None):
        raise ValueError("retriever and embeddings must be provided together")
