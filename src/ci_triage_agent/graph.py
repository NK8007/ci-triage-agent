"""LangGraph workflow for deterministic v0.1 CI triage."""

from typing import NotRequired, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ci_triage_agent.codeowners import CodeOwners
from ci_triage_agent.fixtures import TriageFixture
from ci_triage_agent.log_reduction import ReducedLog, extract_error_path, reduce_log
from ci_triage_agent.models import FailureCategory, TriageResult
from ci_triage_agent.triage_model import TriageModel


class TriageState(TypedDict):
    """State passed between graph nodes."""

    fixture: TriageFixture
    reduced_log: NotRequired[ReducedLog]
    category: NotRequired[FailureCategory]
    investigation_context: NotRequired[tuple[str, ...]]
    owner: NotRequired[str | None]
    result: NotRequired[TriageResult]


def build_triage_graph(
    model: TriageModel,
) -> CompiledStateGraph[TriageState, None, TriageState, TriageState]:
    """Build the bounded v0.1 triage graph."""
    builder = StateGraph(TriageState)
    builder.add_node("fetch_run", _fetch_run)
    builder.add_node("extract_errors", _extract_errors)
    builder.add_node("classify", lambda state: _classify(state, model))
    builder.add_node("investigate", _investigate)
    builder.add_node("diagnose", lambda state: _diagnose(state, model))

    builder.add_edge(START, "fetch_run")
    builder.add_edge("fetch_run", "extract_errors")
    builder.add_edge("extract_errors", "classify")
    builder.add_conditional_edges(
        "classify",
        _route_after_classification,
        {"investigate": "investigate", "diagnose": "diagnose"},
    )
    builder.add_edge("investigate", "diagnose")
    builder.add_edge("diagnose", END)
    return builder.compile()


def run_triage(
    fixture: TriageFixture,
    model: TriageModel,
    *,
    recursion_limit: int = 12,
) -> TriageResult:
    """Run the graph and return its structured diagnosis."""
    if recursion_limit < 1:
        raise ValueError("recursion_limit must be positive")
    state = cast(
        "TriageState",
        build_triage_graph(model).invoke(
            {"fixture": fixture},
            config={"recursion_limit": recursion_limit},
        ),
    )
    return state["result"]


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
    return {
        "investigation_context": (
            f"changed files: {', '.join(item.path for item in fixture.changed_files)}",
            f"diff excerpt: {fixture.diff_excerpt}",
        )
    }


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
        ),
    }
