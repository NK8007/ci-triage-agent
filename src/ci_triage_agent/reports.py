"""Local Markdown reports for approved diagnoses."""

from pathlib import Path

from ci_triage_agent.fixtures import TriageFixture
from ci_triage_agent.models import TriageResult


def render_report(fixture: TriageFixture, result: TriageResult) -> str:
    """Render an approved diagnosis as a local Markdown report."""
    evidence = "\n".join(
        f"- `{item.source}`"
        f"{f' (line {item.line_reference})' if item.line_reference else ''}: "
        f"{item.detail}"
        for item in result.evidence
    )
    suggested_steps = "\n".join(f"1. {step}" for step in result.suggested_steps)
    owner = result.owner or "_No matching owner_"
    return f"""# CI triage report

- **Repository:** `{fixture.source.repository}`
- **Run:** [{fixture.source.run_id}]({fixture.source.run_url})
- **Workflow:** `{fixture.source.workflow}`
- **Commit:** `{fixture.source.head_sha}`
- **Category:** `{result.category.value}`
- **Owner:** {owner}
- **Confidence:** {result.confidence:.2f}

## Cause

{result.cause}

## Evidence

{evidence}

## Suggested steps

{suggested_steps}
"""


def write_report(
    fixture: TriageFixture,
    result: TriageResult,
    *,
    reports_dir: Path,
) -> Path:
    """Write the report and return its path."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"{fixture.source.repository.replace('/', '-')}-{fixture.source.run_id}.md"
    path.write_text(render_report(fixture, result), encoding="utf-8", newline="\n")
    return path
