"""LangGraph workflow for deterministic v0.1 CI triage."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NotRequired, TypedDict, cast
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from ci_triage_agent.codeowners import CodeOwners
from ci_triage_agent.fixtures import TriageFixture
from ci_triage_agent.log_reduction import ReducedLog, extract_error_path, reduce_log
from ci_triage_agent.models import FailureCategory, TriageResult
from ci_triage_agent.review import ReviewAction, ReviewDecision, ReviewRequest, ReviewSnapshot
from ci_triage_agent.triage_model import TriageModel

_CHECKPOINT_TYPES = (
    ("ci_triage_agent.fixtures", "TriageFixture"),
    ("ci_triage_agent.log_reduction", "ReducedLog"),
    ("ci_triage_agent.models", "FailureCategory"),
    ("ci_triage_agent.models", "TriageResult"),
    ("ci_triage_agent.review", "ReviewAction"),
    ("ci_triage_agent.review", "ReviewDecision"),
)


class TriageState(TypedDict):
    """State passed between graph nodes."""

    fixture: TriageFixture
    reduced_log: NotRequired[ReducedLog]
    category: NotRequired[FailureCategory]
    investigation_context: NotRequired[tuple[str, ...]]
    owner: NotRequired[str | None]
    result: NotRequired[TriageResult]
    review: NotRequired[ReviewDecision]
    review_feedback: NotRequired[str]


def build_triage_graph(
    model: TriageModel,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[TriageState, None, TriageState, TriageState]:
    """Build the bounded v0.1 triage graph."""
    builder = StateGraph(TriageState)
    builder.add_node("fetch_run", _fetch_run)
    builder.add_node("extract_errors", _extract_errors)
    builder.add_node("classify", lambda state: _classify(state, model))
    builder.add_node("investigate", _investigate)
    builder.add_node("diagnose", lambda state: _diagnose(state, model))
    builder.add_node("human_review", _human_review)

    builder.add_edge(START, "fetch_run")
    builder.add_edge("fetch_run", "extract_errors")
    builder.add_edge("extract_errors", "classify")
    builder.add_conditional_edges(
        "classify",
        _route_after_classification,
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
        )
        approved = resume_triage(
            model,
            database_path=database_path,
            thread_id=snapshot.thread_id,
            decision=ReviewDecision(action=ReviewAction.APPROVE),
            recursion_limit=recursion_limit,
        )
    return approved.result


def start_triage(
    fixture: TriageFixture,
    model: TriageModel,
    *,
    database_path: Path,
    thread_id: str | None = None,
    recursion_limit: int = 12,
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
    )
    return _review_snapshot(active_thread_id, output)


def resume_triage(
    model: TriageModel,
    *,
    database_path: Path,
    thread_id: str,
    decision: ReviewDecision,
    recursion_limit: int = 12,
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


def _route_after_classification(state: TriageState) -> str:
    if state["category"] in {FailureCategory.LINT, FailureCategory.FORMAT}:
        return "diagnose"
    return "investigate"


def _investigate(state: TriageState) -> dict[str, tuple[str, ...]]:
    fixture = state["fixture"]
    context = [
        f"changed files: {', '.join(item.path for item in fixture.changed_files)}",
        f"diff excerpt: {fixture.diff_excerpt}",
    ]
    if feedback := state.get("review_feedback"):
        context.append(f"review feedback: {feedback}")
    return {"investigation_context": tuple(context)}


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
        ),
    }


def _human_review(
    state: TriageState,
) -> dict[str, str | TriageResult | ReviewDecision]:
    decision = ReviewDecision.model_validate(
        interrupt(ReviewRequest(result=state["result"]).model_dump(mode="json"))
    )
    if decision.action is ReviewAction.APPROVE:
        return {"review": decision}
    if decision.action is ReviewAction.EDIT:
        if decision.result is None:
            raise RuntimeError("validated edit is missing its result")
        return {"review": decision, "result": decision.result}
    return {
        "review": decision,
        "review_feedback": cast("str", decision.feedback),
    }


def _route_after_review(state: TriageState) -> str:
    return "investigate" if state["review"].action is ReviewAction.REJECT else "end"


def _invoke_persisted_graph(
    model: TriageModel,
    database_path: Path,
    thread_id: str,
    input_value: TriageState | Command[Any],
    recursion_limit: int,
) -> TriageState:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    serializer = JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINT_TYPES)
    with closing(sqlite3.connect(str(database_path), check_same_thread=False)) as connection:
        checkpointer = SqliteSaver(connection, serde=serializer)
        graph = build_triage_graph(model, checkpointer=checkpointer)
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


def _review_snapshot(thread_id: str, state: TriageState) -> ReviewSnapshot:
    return ReviewSnapshot(
        thread_id=thread_id,
        awaiting_review=bool(state.get("__interrupt__")),
        result=state["result"],
    )
