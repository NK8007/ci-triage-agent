# ci-triage-agent

[![CI](https://github.com/NK8007/ci-triage-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/NK8007/ci-triage-agent/actions/workflows/ci.yml)
[![CodeQL](https://github.com/NK8007/ci-triage-agent/actions/workflows/codeql.yml/badge.svg)](https://github.com/NK8007/ci-triage-agent/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)

An AI agent that triages failed GitHub Actions runs. It reads the logs, finds similar past failures,
proposes a root cause and an owner, and waits for a human to approve the diagnosis before anything
is published.

> **Status:** v0.6 portfolio prototype. The repository includes the completed v0.1-v0.6 roadmap,
> frozen CI fixtures, richer investigation context, documentation retrieval, real embedding
> validation, offline demos, service and protocol integrations, tests, and supply-chain checks.

## Offline CLI

The v0.1 CLI can triage a frozen fixture and persist the review in SQLite:

```sh
uv run cta triage home-assistant/core 47639557296
```

The command pauses for an `approve`, `edit`, or `reject` decision. Approving or applying an edited
diagnosis writes a local report under `reports/`; it does not publish anything outside the machine.
Rejected diagnoses return to investigation with the supplied feedback.

## Capture fixtures

Freeze one failed public run and register it in `data/fixtures/manifest.json`:

```sh
uv run cta capture-fixture home-assistant/core 47639557296 --category lint
```

The category is explicitly supplied after manual review; the collector does not guess it. Captured
fixtures receive a canonical SHA-256 digest, and duplicate run IDs or unregistered files block
collection validation. Use `--overwrite` only when intentionally replacing an existing fixture.

Validate the full collection and print category coverage:

```sh
uv run cta validate-fixtures
```

The v0.7 fixture snapshot contains 40 reviewed `home-assistant/core` CI failures from the
`dev` branch. Its category report and selection rules are recorded in
[`data/fixtures/coverage.md`](data/fixtures/coverage.md).

## Ingest a corpus

The v0.2 ingest command accepts one JSON document per line:

```json
{"document_id":"example-1","title":"CI timeout","text":"A frozen public failure excerpt.","source":{"repository":"home-assistant/core","url":"https://github.com/home-assistant/core/issues/1","source_type":"issue","license":"MIT","attribution":"Home Assistant project","revision":"abc123"}}
```

Build a local index with:

```sh
uv run cta ingest data/corpus/example.jsonl --output data/index
```

Sentence Transformers remains the default embedding runtime. To use an independently hosted
TEI 1.10.1 server for the exact same pinned Nomic model and revision, configure:

```sh
CTA_EMBEDDING_RUNTIME=tei CTA_TEI__BASE_URL=http://localhost:8080 \
  uv run cta ingest data/corpus/example.jsonl --output data/index-tei
```

The HTTP adapter checks `/info` for TEI `1.10.1`, `nomic-ai/nomic-embed-text-v1.5`, revision
`e9b6763023c676ca8431644204f50c2b100d9aab`, and a 2048-token input limit before accepting
vectors. Every response is also checked for 768 dimensions, finite values and L2 normalization.
A runtime change is not a compatible index copy: it creates a distinct manifest and requires
full reindexing.

An official TEI 1.10.1 CPU container digest is not published in GHCR at implementation time,
so Compose intentionally does not declare an unverified image. `compose.tei.yml` accepts an
audited immutable digest through required `TEI_IMAGE` configuration:

```sh
TEI_IMAGE=ghcr.io/huggingface/text-embeddings-inference@sha256:<digest> \
  docker compose -f compose.tei.yml --profile tei up
```

The override passes the approved model and revision explicitly; do not replace the digest with
a mutable tag.

The command writes `manifest.json`, `documents.jsonl`, `chunks.jsonl`, and `embeddings.jsonl`.
Opening an index rejects stale corpus digests or mismatched chunk/vector IDs.

Evaluate the index against manually labelled retrieval cases:

```sh
uv run cta eval data/index eval/golden.jsonl
```

The JSON report includes the index manifest, `recall@k`, MRR, and per-query retrieved chunk IDs.
The checked-in real-model baseline in `eval/real-nomic-baseline.json` uses the pinned Nomic
revision with Sentence Transformers 5.7.0 and 30 manually labelled queries. Every query links to
a frozen fixture, an expected category and a temporal `validation` or `test` split. The baseline
reports Recall@5=1.000 and MRR=0.708. The baseline and corpus manifest are regenerated together
whenever either side changes; category and split coverage is documented in
[`eval/golden-coverage.md`](eval/golden-coverage.md).

Validate fixture links, relevant chunks, split ordering and direct data leakage before evaluation:

```sh
uv run cta validate-golden
```

Evaluate the configured triage model on the 30 frozen cases:

```sh
uv run cta eval-model
```

This offline-safe default uses the `fake` profile and reports category accuracy, owner accuracy,
and deterministic grounding. The optional `--judge` flag requires a separately configured
`CTA_JUDGE__*` OpenAI-compatible model, explicit per-million-token prices and a maximum judge
budget. The label/manual `Model evaluation` workflow passes secrets through the protected
`model-eval` GitHub environment and never runs in ordinary CI.

Calibrate a configured judge before model scoring:

```sh
uv run cta calibrate-judge
```

The checked-in calibration set contains hand-scored grounded and hallucinated diagnoses. Its
report records mean absolute error for cause quality and grounding.

Run the network-enabled model contract and real retrieval checks explicitly:

```sh
uv run pytest -m integration tests/test_embeddings.py tests/test_real_retrieval.py
```

The default test suite excludes the `integration` marker, so ordinary CI remains offline and
does not download a model.

To augment diagnosis with indexed similar issues, pass an index to triage:

```sh
uv run cta triage home-assistant/core 47639557296 --index-dir data/index
```

Retrieval is optional and read-only. Without `--index-dir`, triage preserves the original v0.1 path.
Retrieved text is treated as untrusted supporting context, while evidence retains its source URL and
attribution.

For a one-command v0.2 demonstration on PowerShell:

```powershell
.\examples\rag-demo.ps1
```

The demo runs `ingest`, evaluates the golden queries, and triages the frozen CI fixture with
hybrid retrieval. It uses deterministic demo embeddings, needs no model download or API key, and
leaves `eval/report.json` plus `reports/home-assistant-core-47639557296.md`. Demo metrics are not
the real-model baseline because deterministic vectors intentionally delegate ranking to BM25.

The earlier triage-only demonstration remains available as `examples/offline-demo.ps1`.

## HTTP API

Run the service locally:

```sh
uv run uvicorn ci_triage_agent.api:app
```

- `POST /triage` starts a run and returns a review snapshot;
- `GET /triage/{thread_id}/events` exposes SSE status/review events;
- `POST /triage/{thread_id}/review` accepts `approve`, `edit`, or `reject`.

Online starts use `CTA_GITHUB_TOKEN`; tests can supply a frozen fixture directly and never access
GitHub. The service does not publish diagnoses.

## A2A discovery

The service publishes an A2A 1.0 Agent Card at:

```text
/.well-known/agent-card.json
```

The card describes CI triage, retrieval and human-review skills, supported HTTP modes, and the
no-auto-publish constraint. It includes `Cache-Control` and `ETag` headers. This first v0.5 step is
the A2A discovery document and advertises the HTTP+JSON interface at `/a2a/v1`.

Send a structured triage message to `POST /a2a/v1/message:send` and retrieve it through
`GET /a2a/v1/tasks/{id}`. A successful triage task enters `TASK_STATE_INPUT_REQUIRED` with a
diagnosis artifact, so human approval remains outside automatic A2A execution.

`POST /a2a/v1/release-check` invokes a separate read-only agent. It evaluates a declared version,
commit, branch, lockfile, docs, CI/test results and coverage, then returns a completed `ready` or
`failed` A2A task with evidence. It cannot merge, push, tag or publish a release.

## Optional supervisor experiment

The multi-agent path is disabled by default. Enable `CTA_SUPERVISOR_ENABLED=true` only for an
experiment; `POST /experiments/supervisor` compares one triage run with a supervised path that
adds the read-only release checker. `CTA_SUPERVISOR_MAX_STEPS` and
`CTA_SUPERVISOR_TIMEOUT_SECONDS` bound the experiment. Both triage paths stop at human review and
the response reports whether their diagnosis results were equivalent.

Checkpoints use SQLite locally by default. For a shared service, set:

```dotenv
CTA_CHECKPOINT_BACKEND=postgres
CTA_DATABASE_URL=postgresql://user:password@host:5432/ci_triage_agent
```

The service initializes the LangGraph PostgreSQL tables on first use and resumes interrupted
reviews through the same `thread_id`.

## Docker Compose

Start the local service stack:

```powershell
.\scripts\start-stack.ps1
```

The stack provides API on port 8000, PostgreSQL for checkpoints, and persistent Qdrant storage.
Override development values through `.env`; the defaults are intentionally local-only. Stop it
with `docker compose down`. Add `--volumes` only when the local databases should be discarded.

## MCP

Run the read-only MCP server over stdio:

```sh
uv run cta-mcp
```

Run the same tools over streamable HTTP:

```sh
uv run cta-mcp-http
```

The MCP endpoint is `http://127.0.0.1:8001/mcp`; the health endpoint is `/health`. Host, port and
session idle timeout are controlled by `CTA_MCP_HTTP_HOST`, `CTA_MCP_HTTP_PORT` and
`CTA_MCP_SESSION_IDLE_TIMEOUT`.

The server exposes:

- `list_failed_runs(repository, branch, limit)`;
- `get_log_excerpt(repository, run_id, max_lines)`;
- `search_similar_issues(query, repository, source_type, limit)`;
- `search_docs(query, repository, path, limit)`;
- `triage_run(repository, run_id)` starts diagnosis and stops at human review.
- `get_triage_run_status(thread_id)` reads a persisted MCP review;
- `review_triage_run(thread_id, action, result, feedback)` resumes it only after an explicit
  `approve`, `edit`, or `reject` decision.

Retrieval uses the validated local index from `CTA_INDEX_DIR` and returns chunks with score, URL,
license and attribution. Log excerpts are deduplicated and capped at 100 lines. None of these tools
approves diagnoses or publishes repository data. `triage_run` persists `.cta/mcp.sqlite`
(configurable with `CTA_MCP_DATABASE_PATH`) and never resumes a review automatically.
`CTA_GITHUB_TOKEN` is optional for public repositories.

## Optional tracing

Enable privacy-preserving MLflow traces with:

```dotenv
CTA_TRACING_ENABLED=true
CTA_MLFLOW_TRACKING_URI=http://localhost:5000
CTA_MLFLOW_EXPERIMENT=ci-triage-agent
```

Traces record operation type, latency, category, token counts, confidence and estimated cost. They
do not record logs, prompts, review feedback or retrieved text. Set input/output token prices per
million tokens with `CTA_INPUT_COST_PER_MILLION_TOKENS` and
`CTA_OUTPUT_COST_PER_MILLION_TOKENS`.

## Why

In large CI environments, many pipelines fail every day and someone has to read each log, find the
cause and hand it to the right person. This project is a public, from-scratch take on an approach I
used in production to triage hundreds of failing pipelines a day. It runs on open data from public
repositories.

## How it works

```mermaid
flowchart TD
    A[fetch_run] --> B[extract_errors<br/>log reduction, error signature]
    B --> C{classify}
    C -- lint / format --> F[diagnose]
    C -- flaky / infra --> D[check_history]
    C -- test / types / deps / build --> E[investigate<br/>ReAct agent, read-only tools]
    D --> F
    E --> F[diagnose<br/>cause, evidence, owner, confidence]
    F --> G[[human_review<br/>approve / edit / reject]]
    G -- approved --> H[publish report]
    G -- rejected with feedback --> E
```

- **Graph:** LangGraph with a human-in-the-loop interrupt before publishing.
- **Retrieval:** hybrid search (BM25 and embeddings) over past issues and developer docs.
- **Ownership:** owners resolved from `CODEOWNERS`.
- **Safety:** the agent has read-only tools. Logs and issues are treated as untrusted input.

## Roadmap

| Version | Scope |
|---|---|
| v0.1 | Log reduction, error signatures, `CODEOWNERS` parser, triage graph with human review in a CLI |
| v0.2 | RAG index, golden dataset and retrieval evaluation |
| v0.3 | Async FastAPI service, Docker Compose, tracing and cost tracking |
| v0.4 | MCP server |
| v0.5 | A2A and a multi-agent supervisor |
| v0.6 | Fixture capture, investigation context and documentation search with real Nomic embeddings |

## Development

Requires [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/). The supported `just`
version is pinned in `.just-version`.

Install the pinned runner on PowerShell:

```powershell
$justVersion = (Get-Content .just-version).Trim()
uv tool install "rust-just==$justVersion"
```

```powershell
just setup       # sync uv.lock and install hooks
just check       # lint, type checking and tests
just format      # apply Ruff formatting
just hooks       # run all pre-commit hooks
just triage home-assistant/core 47639557296
```

Run `just --list` to discover all project commands. The recipes are a thin shell around `uv`;
Python tool versions and configuration remain in `pyproject.toml` and `uv.lock`.

## Quality gates

Every change goes through a pull request. A ruleset on `main` requires all checks below to pass and
allows only squash merges, so each PR title becomes one Conventional Commit on `main`.

| Check | Tool | What it enforces |
|---|---|---|
| `lint` | Ruff | lint rules and formatting |
| `typecheck` | mypy | strict typing |
| `test (3.12)`, `test (3.13)` | pytest, pytest-cov | tests on all supported Python versions, branch coverage of at least 80% |
| `pr-title` | action-semantic-pull-request | Conventional Commits format of the PR title |
| `dependency-review` | dependency-review-action | no known vulnerabilities and only allowed licenses in new dependencies |
| `CodeQL` | CodeQL | static security analysis of the Python code and the workflows |

Supply chain:

- GitHub Actions are pinned to full commit SHAs.
- Dependabot updates dependencies and actions weekly, with a 7-day cooldown for new releases.
- Secret scanning with push protection on GitHub and gitleaks in the pre-commit hooks.

## License

[MIT](LICENSE.md)
