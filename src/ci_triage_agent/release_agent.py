"""A2A release-checker agent built from the same public task model."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ci_triage_agent.a2a import (
    A2AMessage,
    A2ARole,
    A2ATask,
    Artifact,
    TaskState,
    TaskStatus,
)
from ci_triage_agent.release_checker import (
    ReleaseCheckRequest,
    ReleaseReadiness,
    check_release_readiness,
)


class ReleaseCheckerAgent:
    """Read-only release readiness agent."""

    def check(
        self,
        request: ReleaseCheckRequest,
        *,
        repository: Path,
        ci_passed: bool,
        tests_passed: bool,
        coverage_percent: float,
    ) -> A2ATask:
        """Run release checks and return them as a completed A2A task."""
        readiness = check_release_readiness(
            request,
            repository=repository,
            ci_passed=ci_passed,
            tests_passed=tests_passed,
            coverage_percent=coverage_percent,
        )
        return self._to_task(readiness)

    @staticmethod
    def _to_task(readiness: ReleaseReadiness) -> A2ATask:
        task_id = str(uuid4())
        state = TaskState.COMPLETED if readiness.decision.value == "ready" else TaskState.FAILED
        artifact = Artifact.model_validate(
            {
                "artifactId": f"{task_id}-release-check",
                "name": "Release readiness",
                "description": "Read-only readiness evidence; no release action was taken.",
                "parts": [
                    {
                        "data": readiness.model_dump(mode="json"),
                        "mediaType": "application/json",
                    }
                ],
            }
        )
        status_message = A2AMessage.model_validate(
            {
                "role": A2ARole.AGENT,
                "taskId": task_id,
                "parts": [
                    {
                        "text": (
                            "Release is ready for an explicit human action."
                            if state is TaskState.COMPLETED
                            else "Release is blocked by one or more checks."
                        )
                    }
                ],
            }
        )
        return A2ATask.model_validate(
            {
                "id": task_id,
                "status": TaskStatus(
                    state=state,
                    message=status_message,
                    timestamp=datetime.now(UTC),
                ),
                "artifacts": [artifact],
                "history": [status_message],
                "metadata": {
                    "read_only": True,
                    "publishing": "disabled",
                },
            }
        )
