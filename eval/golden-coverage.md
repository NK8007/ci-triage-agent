# Golden dataset coverage

Snapshot: 2026-12-11

`golden.jsonl` contains 30 manually reviewed retrieval cases linked one-to-one to frozen
`home-assistant/core` fixtures. Every record identifies the source fixture, expected failure
category, relevant corpus chunk and temporal split.

| Split | Queries |
|---|---:|
| validation | 15 |
| test | 15 |

| Expected category | Queries |
|---|---:|
| test | 15 |
| infra | 6 |
| lint | 5 |
| dependencies | 1 |
| flaky | 1 |
| format | 1 |
| types | 1 |

The validation fixtures end before the test fixtures begin. The validator rejects duplicate
query IDs or fixture IDs, missing or relabelled fixtures, missing chunks and direct reuse of a
fixture's run URL or commit revision in a relevant corpus document.

Seven category documents in `data/corpus/example.jsonl` are original summaries attributed to
Home Assistant Core runs and marked `Apache-2.0`. The synthetic and project documentation
records are attributed to `ci-triage-agent` and marked `MIT`. Full source URLs and immutable
revisions are stored per corpus record.

Run `uv run cta validate-golden` before changing or evaluating the dataset.
