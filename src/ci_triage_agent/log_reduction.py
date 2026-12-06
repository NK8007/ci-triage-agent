"""Deterministic log reduction and error signatures."""

import re
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

_ANSI_ESCAPE_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_DIAGNOSTIC_PATTERN = re.compile(
    r"(?P<path>[A-Za-z0-9_.-]+(?:[/\\][A-Za-z0-9_.-]+)*\.[A-Za-z0-9]+)"
    r":\d+:\d+:\s*"
    r"(?P<code>[A-Za-z]+\d{3,5})"
    r"(?P<colon>:?)\s+"
)
_PYTEST_PATTERN = re.compile(
    r"(?P<kind>ERROR|FAILED)\s+"
    r"(?P<target>[A-Za-z0-9_.\\/~-]+(?:::[A-Za-z0-9_.\[\]-]+)+)"
)
_GENERIC_ERROR_PATTERN = re.compile(
    r"\b(?:traceback|error|exception|fatal|failed)\b|"
    r"\bProcess completed with exit code [1-9]\d*\b",
    re.IGNORECASE,
)


class ReducedLog(BaseModel):
    """Bounded, deduplicated error context extracted from a CI log."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lines: tuple[str, ...]
    error_signatures: tuple[str, ...]
    truncated: bool


def extract_error_signature(line: str) -> str | None:
    """Extract a stable tool, code and path signature from one log line."""
    cleaned = _strip_ansi(line)
    diagnostic = _DIAGNOSTIC_PATTERN.search(cleaned)
    if diagnostic is not None:
        tool = "pylint" if diagnostic.group("colon") else "ruff"
        path = _normalize_path(diagnostic.group("path"))
        return f"{tool}:{diagnostic.group('code')}:{path}"

    pytest_error = _PYTEST_PATTERN.search(cleaned)
    if pytest_error is not None:
        target = _normalize_path(pytest_error.group("target"))
        return f"pytest:{pytest_error.group('kind').lower()}:{target}"

    return None


def extract_error_path(signature: str) -> str:
    """Extract a repository path from a normalized error signature."""
    parts = signature.split(":", maxsplit=2)
    if len(parts) != 3:
        return signature
    return parts[2].split("::", maxsplit=1)[0]


def reduce_log(
    lines: Iterable[str],
    *,
    context_before: int = 1,
    context_after: int = 1,
    max_lines: int = 40,
) -> ReducedLog:
    """Keep error anchors and nearby context while bounding output size."""
    if context_before < 0 or context_after < 0:
        raise ValueError("context windows must be non-negative")
    if max_lines < 1:
        raise ValueError("max_lines must be positive")

    cleaned_lines = (_strip_ansi(line).strip() for line in lines)
    unique_lines = tuple(dict.fromkeys(line for line in cleaned_lines if line))
    signatures = tuple(
        dict.fromkeys(
            signature
            for line in unique_lines
            if (signature := extract_error_signature(line)) is not None
        )
    )
    anchor_indexes = {
        index
        for index, line in enumerate(unique_lines)
        if extract_error_signature(line) is not None or _GENERIC_ERROR_PATTERN.search(line)
    }

    if anchor_indexes:
        selected_indexes = {
            context_index
            for index in anchor_indexes
            for context_index in range(
                max(0, index - context_before),
                min(len(unique_lines), index + context_after + 1),
            )
        }
        selected_lines = tuple(
            line for index, line in enumerate(unique_lines) if index in selected_indexes
        )
    else:
        selected_lines = unique_lines[-max_lines:]

    return ReducedLog(
        lines=selected_lines[:max_lines],
        error_signatures=signatures,
        truncated=len(selected_lines) > max_lines,
    )


def _strip_ansi(line: str) -> str:
    return _ANSI_ESCAPE_PATTERN.sub("", line)


def _normalize_path(path: str) -> str:
    return path.removeprefix("./").replace("\\", "/")
