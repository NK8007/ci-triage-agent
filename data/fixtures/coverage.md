# Fixture coverage

Snapshot: 2026-12-10

The collection contains 40 frozen `home-assistant/core` CI runs from branch `dev`. All fixtures
include failed jobs and steps, a bounded log excerpt, error signatures, changed files, a diff
excerpt and `CODEOWNERS` provenance. Agentic `workflow_run` workflows are excluded.

| Category | Fixtures |
|---|---:|
| lint | 6 |
| format | 3 |
| test | 17 |
| types | 3 |
| dependencies | 2 |
| build | 0 |
| flaky | 2 |
| infra | 7 |
| unknown | 0 |

The selection is purposeful rather than volume-only: deterministic code checks, functional
test failures, type checking, dependency validation, intermittent test behavior and runner or
service failures are represented. The collection currently spans public runs from
2026-11-25 through 2026-12-08.

`manifest.json` is the source of truth. Run `uv run cta validate-fixtures` to verify every
fixture digest and print the category counts.
