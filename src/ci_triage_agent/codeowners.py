"""Parser and matcher for CODEOWNERS files."""

import re
import shlex
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field


class CodeOwnerRule(BaseModel):
    """One parsed CODEOWNERS rule."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern: str = Field(min_length=1)
    owners: tuple[str, ...]
    line_number: int = Field(gt=0)
    negated: bool = False


class CodeOwnerMatch(BaseModel):
    """The effective rule for a repository-relative path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule: CodeOwnerRule
    owners: tuple[str, ...]


class CodeOwners(BaseModel):
    """Parsed CODEOWNERS rules with last-match-wins lookup."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rules: tuple[CodeOwnerRule, ...]

    @classmethod
    def parse(cls, lines: Iterable[str]) -> "CodeOwners":
        """Parse CODEOWNERS text, rejecting malformed non-comment rules."""
        rules: list[CodeOwnerRule] = []
        for line_number, raw_line in enumerate(lines, start=1):
            tokens = shlex.split(raw_line, comments=True, posix=True)
            if not tokens:
                continue

            raw_pattern, *owners = tokens
            negated = raw_pattern.startswith("!")
            pattern = raw_pattern[1:] if negated else raw_pattern
            if not pattern:
                raise ValueError(f"invalid CODEOWNERS pattern on line {line_number}")
            if negated and owners:
                raise ValueError(
                    f"negated CODEOWNERS pattern cannot have owners on line {line_number}"
                )
            if not negated and not owners:
                raise ValueError(
                    f"CODEOWNERS pattern requires at least one owner on line {line_number}"
                )
            rules.append(
                CodeOwnerRule(
                    pattern=pattern,
                    owners=tuple(owners),
                    line_number=line_number,
                    negated=negated,
                )
            )

        return cls(rules=tuple(rules))

    def match(self, path: str) -> CodeOwnerMatch | None:
        """Return the last matching rule for a repository-relative path."""
        normalized = _normalize_path(path)
        matched_rule = next(
            (
                rule
                for rule in reversed(self.rules)
                if _compile_pattern(rule.pattern).fullmatch(normalized)
            ),
            None,
        )
        if matched_rule is None:
            return None
        return CodeOwnerMatch(
            rule=matched_rule,
            owners=() if matched_rule.negated else matched_rule.owners,
        )

    def owners_for(self, path: str) -> tuple[str, ...]:
        """Return effective owners for a repository-relative path."""
        match = self.match(path)
        return () if match is None else match.owners


def _normalize_path(path: str) -> str:
    normalized = path.strip().replace("\\", "/").lstrip("/")
    if not normalized or any(part == ".." for part in normalized.split("/")):
        raise ValueError("path must be repository-relative")
    return normalized.removesuffix("/")


def _compile_pattern(pattern: str) -> re.Pattern[str]:
    normalized = pattern.replace("\\", "/")
    anchored = normalized.startswith("/")
    normalized = normalized.lstrip("/")
    directory_only = normalized.endswith("/")
    normalized = normalized.rstrip("/")
    has_slash = "/" in normalized

    expression = _glob_to_regex(normalized)
    expression = f"^{expression}" if anchored or has_slash else rf"^(?:.*/)?{expression}"

    if directory_only:
        expression += r"(?:/.*)?"
    return re.compile(f"{expression}$")


def _glob_to_regex(pattern: str) -> str:
    result: list[str] = []
    index = 0
    while index < len(pattern):
        character = pattern[index]
        if character == "*" and index + 1 < len(pattern) and pattern[index + 1] == "*":
            if index + 2 < len(pattern) and pattern[index + 2] == "/":
                result.append(r"(?:.*/)?")
                index += 3
                continue
            result.append(".*")
            index += 2
            continue
        if character == "*":
            result.append(r"[^/]*")
        elif character == "?":
            result.append(r"[^/]")
        else:
            result.append(re.escape(character))
        index += 1
    return "".join(result)
