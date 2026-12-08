# Refactoring progress

**Current status** · All six approved implementation phases are complete. Live service and provider coverage remains open.

| Phase | Completed work | Verification |
| --- | --- | --- |
| [1 · Capture the baseline](docs/refactoring-plan.md#phase-1--capture-the-baseline) | Captured the OpenAPI document, SQL DDL, prompt and provider schemas, and hashed cache inputs. Added focused regression tests under `tests/`. | Contract snapshots match the baseline. Local duration and reranker-format baseline defects were reproduced. |
| [2 · Centralize settings, models, clients, and caching](docs/refactoring-plan.md#phase-2--centralize-settings-models-clients-and-caching) | Added typed settings, shared runtime, lazy model registry, provider clients, artifact/vector/Redis storage, and PostgreSQL lifecycle. | Runtime construction and teardown passed with fakes, including pool cleanup after failed startup. |
| [3 · Split ingestion](docs/refactoring-plan.md#phase-3--split-ingestion) | Moved source handling, transcription, chunking, frames/OCR, and indexing into the ingestion package. Fixed local-video duration lookup and file handle cleanup. | Chunk and duration tests passed. A synthetic MP4 passed real FFmpeg audio extraction and WAV splitting, actual Chroma writes and reopening, and text/frame retrieval with fake models. |
| [4 · Consolidate retrieval and chat](docs/refactoring-plan.md#phase-4--consolidate-retrieval-and-chat) | Replaced three retrieval builders and two chat bodies with shared implementations. Retained LangChain ensemble and structured outputs. Moved in-flight coordination to the per-video cache. | Fixed-query chat, stable reranking ties, failed-load retry, eviction, and invalidation during load passed. |
| [5 · Consolidate services, storage, and routes](docs/refactoring-plan.md#phase-5--consolidate-services-storage-and-routes) | Migrated API wiring and auth, video, and memory services. Kept SQL ownership predicates, added atomic message-pair writes, and guarded summary updates against stale writes. | OpenAPI and SQL DDL match. Direct auth and health handler checks and owned transaction tests passed with fakes. |
| [6 · Verify compatibility and clean up dependencies](docs/refactoring-plan.md#phase-6--verify-cli-and-evaluation-compatibility-and-clean-up-dependencies) | Moved CLI and evaluation to runtime components, isolated judge sessions, supported both reranker report formats, separated optional UI requirements, and updated setup docs. | CLI help, imports and cycle checks, mixed-format aggregation, and comparison against all three recomputed historical reports passed. Existing evaluation artifacts have no diffs. |

The foundation modules were built first. API and CLI wiring switched once the new pipelines and services were available, which let the old implementations be removed without keeping compatibility wrappers. The dependency edits are isolated in the two requirements manifests.

## Final verification

- `LANGSMITH_TRACING=false python -m unittest discover -s tests -v` passed 16 tests.
- Parsed 57 Python sources and imported 54 application and evaluation modules. The static dependency traversal found no import cycles.
- `python app.py --help` retained all existing flags. `python -m pip check` found no broken requirements in the available Python 3.12 environment.
- Historical aggregation outputs match the original aggregator when both run on copies of the same fixtures. The checked-in reports and QA sets were left intact.
- `git diff --check` passed.

## Remaining verification and known issues

- A real video-to-answer smoke test requires PostgreSQL and Redis access, cached models, and live provider access. Docker daemon access was denied, the sandbox blocked the Redis socket, and the standard local model caches were absent. Full model inference, live providers, PostgreSQL execution, Redis round trips, and the Docker/Python 3.11 clean build remain unverified.
- Both in-process ASGI request attempts stalled in this sandbox, including the bounded async transport retry. The suite uses direct handler checks and OpenAPI comparison. HTTP middleware, cookies, and background task execution still need verification in a running deployment.
- The preexisting simultaneous-video-submission race and partially persisted artifacts after a failed ingest still require a separate behavior decision. Existing index retry and deletion policies were retained.
