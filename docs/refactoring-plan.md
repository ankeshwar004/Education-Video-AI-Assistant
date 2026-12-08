# Refactoring plan

**Status** · Approved and implemented. See progress.md (progress.md) for verification and remaining coverage gaps.

The first priority is to split ingestion, retrieval, and chat along their existing stages. Then give models, clients, and per-video retrieval state explicit owners. Keep one implementation of the live chat flow and one way to build retrieval for a video. The API, CLI, and evaluation can call those shared paths with their own entry-point responsibilities.

## Repository review at baseline

References describe the pre-refactor tree at Git revision `951d725`. Paths moved during implementation are retained here as historical references.

The review covered all 46 tracked Python files, the SQL schema, the dependency manifest, deployment files, project documentation, and the structure of all 85 tracked evaluation JSON files. It also covered the three ignored local Streamlit source files and sampled the local transcript and chunk artifacts. Python sources were parsed and call sites checked statically. Isolated checks reproduced the local-video duration failure and confirmed the different prompt value types passed by the two chat implementations. Aggregation ran on a temporary copy with the unused tokenizer initialization stubbed. It reproduced the checked-in per-video analysis, produced different retrieval and rerank summary snapshots, and rejected the nested reranker input in both aggregators. Full ingestion, live provider calls, and end-to-end API and evaluation runs are implementation-phase verification.

| Priority | Verified finding |
| --- | --- |
| Very high · ingestion | `preprocess_video` (L151) handles source detection, downloading, transcription, two JSON outputs, frame extraction, OCR, two indexes, and model loading. Its returned dictionary mixes video metadata with intermediates and model/database objects. The API consumes video metadata and the CLI reads metadata plus an unused `text_docs` assignment. The reranker is loaded at the end of ingestion and never used there. `create_frame_docs` (L87) writes JPEGs, runs OCR, assigns chunks, and builds records. `get_video_duration` (L139) references missing `cv2`, which currently blocks local-file ingestion at this call. |
| Very high · chat | `lcel_chat` (L131) builds a runnable graph on every call and passes an evolving dictionary among query rewrite, retrieval, prompt construction, cached generation, and memory. The API, CLI, and judge evaluation all call it. The alternative `chat` (L65) duplicates those stages and passes a list to `build_multimodal_message` (L22), which expects a prompt value with `.messages`. `ask_question` (L10) separately validates the request, checks video status, opens retrieval, and initializes memory. |
| Very high · retrieval | `src/retrieval.py` (L18) combines ranking factories, scoring, Chroma frame queries, and prompt text formatting. Chat assumes Chroma results have `frames['metadatas'][0]` and infers `video_id` from the first document. `build_retrieval_components` (L79), `load_existing_artifacts` (L21), and `evaluation_pipeline` (L30) reconstruct Chroma handles and BM25/ensemble objects independently. Evaluation also obtains its embedder through `text_retriever.vectorstore.embeddings`. |
| High · initialization and caching | `src/loader.py` (L12) reconstructs Whisper and EasyOCR whenever requested. CLIP, text embeddings, and the reranker already have per-name process caches. `src/llm.py` (L11) constructs four clients at import, including an unused OpenRouter evaluation client. `src/cache.py` (L7) constructs Redis at import and `main.lifespan` (L14) closes PostgreSQL only. The retrieval cache (services/retrieval_service.py#L19) is bounded to eight entries by configuration, while its per-video lock map has no cleanup. Invalidation can run during a build and a subsequent cache write can republish the invalidated entry. |
| High · configuration and resources | `config.py` (L6) loads dotenv on import and supplies defaults captured by other modules at import. `speech.py` (L16) changes the process-wide pydub converter at import and uses a working-directory-relative cookie path. `extract_audio` (L46) and `chunk_audio` (L60) ignore the file handles returned by pydub export. OpenCV captures are released on the normal path in frame extraction and calibration (src/frame_extractor.py#L17), while an exception can bypass release. `get_logger` (L5) constructs file handlers each time it is called, commonly during imports. Importing the aggregation script also attempts to fetch tokenizer data through `src.utils` (L38) on a cold cache, even though the script only needs JSON I/O. The README advertises `REDIS_URL` while runtime settings (config.py#L106) read `REDIS_HOST` and `REDIS_PORT`. |
| High · dependency declaration | `requirements.txt` is the only requirements manifest. It includes packages with no verified call sites, relies on transitive installs for directly imported numerical and OpenCV modules, and installs local UI packages with the API. The CPU wheels in the Dockerfile (Dockerfile#L20) are an active deployment choice. The dependency decisions below account for the ignored UI sources. |
| Medium · video and SQL | `queue_video_processing` (L20) and `process_video_in_background` (L46) coordinate status transitions, indexing, and invalidation across several modules. The read-then-write queue flow can race on the unique video ID, and an ingest failure after text indexing leaves partial artifacts. `database/connection.py` (L11) already separates connection code from query definitions, but queries import a shared module-level pool and `create_chat_message` (L5) uses separate connection scopes for ownership verification and insert. `update_memory` (L94) writes the two messages separately and fetches full history on every turn. `clear_session_memory` (L125) already clears messages and summary together in one transaction. |
| Medium · services, routes, and types | `create_session` (L7) and `initialize_memory` (L19) repeat lookup and cross-video checks with different error conventions. Lower layers depend on FastAPI helpers and `api.auth_schema.AuthPrincipal`. Most routes already delegate. The auth route (api/routes/auth_router.py#L11) constructs tokens and reads users directly. `Answer` (L5) and `ChatResponse` (L27) share wire fields but only the provider model carries structured-output field descriptions. Raw transcript and frame metadata and unannotated service boundaries obscure required fields. |
| Medium · evaluation | `evaluate_llm_as_judge` (L37) clears a configured session before every question and depends on an existing session row for chat writes. `app.run_chat_query` (L69) initializes its fixed session without a stable anonymous principal and then chats without passing one. `result_aggregation.py` (L11) reads and writes files at import. Its reranker readers consume the flat shape in the checked-in results, while `reranker_result_summary` (L14) emits nested `retrieval`, `reranker`, `reranker_with_dedup`, and `deduplication` keys. Current retrieval evaluation runs six configurations, while aggregation summarizes the four historical configurations. |

## Proposed layout

Keep the existing `src` package for the RAG pipeline and new shared internals, the top-level `services` and `api` packages for application entry points, and the top-level evaluation package for experiments and reporting.

```text
app.py                         CLI flags and terminal interaction
main.py                        FastAPI application and lifespan
config.py                      Settings and path defaults
src/
  runtime.py                   Shared dependency construction and teardown
  logger.py
  errors.py
  timestamps.py
  ingestion/
    pipeline.py                Source → transcript → frames → indexes
    media.py                   YouTube metadata/download and local duration
    transcription.py
    chunking.py
    frames.py                  Selection, OCR, frame records
  retrieval/
    pipeline.py                Per-video build, text and frame retrieval
    cache.py                   Per-video LRU and in-flight coordination
    ranking.py                 BM25, dense, ensemble, cross-encoder scoring
  generation/
    client.py                  Provider clients and generation operations
    context.py                 Transcript/OCR formatting and image messages
    prompts.py
  models/
    registry.py                Local ML model lifecycle
  storage/
    artifacts.py               Transcript/chunk JSON and saved frame files
    vector_store.py            Chroma reads and writes
    redis_cache.py
    postgres.py                Pool and schema initialization
    queries/                   Video, user, session, message and summary SQL
    schema.sql
  schemas/
    generation.py              Provider output types
    principal.py
    pipeline.py                Internal results and metadata types
services/
  auth_service.py
  chat_service.py
  memory_service.py
  video_service.py
api/
  dependencies.py              Runtime dependency lookup
  auth_dependencies.py
  exceptions.py                HTTP error translation
  auth_schema.py
  schemas.py                   Public request/response models
  routes/
evaluation/
evaluation_results/
requirements.txt
requirements-ui.txt
tests/
docs/refactoring-plan.md
```

API routes call services. Services coordinate pipelines, generation, and PostgreSQL queries. Pipelines call storage, model getters, or stateless helpers. Evaluation calls the same retrieval and answer operations with its own test cases, providers, and session setup. Ingestion and storage never need to import a route or service. The package `__init__.py` files can remain lightweight.

## File and symbol mapping

### Ingestion, retrieval, and generation

| Existing source | Proposed destination |
| --- | --- |
| `src/ingest.py` | `preprocess_video` → `src/ingestion/pipeline.py::IngestionPipeline.run`. `create_text_docs` → `ingestion/chunking.py`. `create_frame_docs` → `ingestion/frames.py` with JPEG writes delegated to `storage/artifacts.py`. `create_text_db` / `create_frame_db` → `storage/vector_store.py::VectorStore.write_text` / `write_frames`. `get_video_duration` → `ingestion/media.py` with an explicit OpenCV import. |
| `src/speech.py`, `services/video_services.py::get_video_metadata` (L10) | `sanitize_video_id`, `download_video`, and `get_video_metadata` → `src/ingestion/media.py`. `extract_audio`, `chunk_audio`, and `transcribe` → `src/ingestion/transcription.py`. Keep the download and metadata probe options distinct, since the current requests use different yt-dlp options. |
| `src/frame_extractor.py`, `src/ocr.py` | `calibrate_threshold`, `extract_changed_frames`, and `ocr_frame` → `src/ingestion/frames.py`. Extract the per-frame similarity decision as a function if it simplifies the selection loop while preserving the threshold, history, and anchor updates. |
| `src/loader.py` | All five public loaders → `src/models/registry.py::ModelRegistry` getters for Whisper, OCR, CLIP, text embeddings, and reranker. Fold the private `_load_*` helpers into the corresponding getters. |
| `src/retrieval.py` | `create_text_retriever` / `create_bm25_retriever` → factories in `src/retrieval/ranking.py`. `create_ensemble_retriever` and `docs_retriever` → `HybridRetriever` construction and `.invoke` in that module. `rerank` → `Reranker.rank` there. `frame_retriever` → `RetrievalPipeline.retrieve_frames` in `src/retrieval/pipeline.py`, with the collection query in `VectorStore.query_frames`. `build_text_context` and `build_ocr_context` → `src/generation/context.py`. |
| `services/retrieval_service.py`, `app.load_existing_artifacts` (L21), `evaluation_pipeline` retrieval setup (L49) | `build_retrieval_components` → `RetrievalPipeline._build_video`. `load_retrieval_components` and the four cache/lock helpers → the pipeline's `for_video` method and its internal LRU and load coordination. `invalidate_retrieval_cache` → `RetrievalPipeline.invalidate`. Load chunk JSON through `storage/artifacts.py` and open the two collections through `VectorStore.open_text` / `open_frames`. CLI and evaluation call the same builder. |
| `src/chat.py`, `services/chat_service.py` | `ask_question` → `services/chat_service.py::ChatService.ask_question` for API validation and readiness. `lcel_chat` → `ChatService.answer` for the shared chat stages with an established session. Inline LCEL stages map to `LLMClient.rewrite_question`, `RetrievalPipeline.retrieve_text` / `retrieve_frames`, context and prompt functions, `LLMClient.needs_images` / `answer`, and `MemoryService.update_memory`. Move `_check_empty_docs` behavior into one guard at the same stage. `query_needs_images` / `main_llm_response` become the two cache-aware client methods above. Retire the duplicate `src.chat.chat` after migrating callers and verifying parity. |
| `src/llm.py`, `src/prompts.py`, `src/base_models.py` | Main, decision, and summary clients and structured wrappers → `src/generation/client.py::LLMClient`. The module-level OpenRouter `eval_llm` is unused. `build_multimodal_message` → `src/generation/context.py` with an explicit message-list argument. Keep all four chat templates in `src/generation/prompts.py`. Move `Answer` and `Decision` to `src/schemas/generation.py`; evaluation keeps its own live types. |
| `src/utils.py`, `src/cache.py`, `src/logger.py` | `format_time` → `src/timestamps.py`. `is_similar` and `token_count` → `src/generation/context.py`. `load_json`, `save_json`, and `load_images` → `src/storage/artifacts.py`. Move `deduplication` → `evaluation/utils.py` as `deduplicate_by_embedding`. Initialize the existing `cl100k_base` tokenizer only when OCR token counting first needs it. Move key and message-hash algorithms as functions to `src/storage/redis_cache.py`, and `get_cache` / `set_cache` → `RedisCache.get` / `.set`. Keep `get_logger` as a side-effect-free lookup. Configure the app log and stream handlers once from `src/runtime.py`. |

### Services, storage, and entry points

| Existing source | Proposed destination |
| --- | --- |
| `src/memory.py`, `services/session_service.py` | Combine into `services/memory_service.py::MemoryService`. `initialize_memory` and `create_session` share one owned-session lookup/create operation with entry-point-specific validation and error translation. Keep `get_session`, `list_sessions`, `list_session_messages`, `reset_session`, and `remove_session` as service methods. `get_messages` → `get_history`, `get_all_messages` → typed message projection, `update_memory` / `update_summary` → service methods, `clear_memory` → the common clear operation used by reset and evaluation. Inline the pass-through `add_message`, `get_summary`, and `set_summary` in those methods. `update_summary` delegates prompt and model invocation to `LLMClient.summarize`. |
| `services/video_services.py` | Rename to `services/video_service.py`. `queue_video_processing` → `VideoService.queue`, `process_video_in_background` → `.process`, `list_videos` → `.list`, `get_video_by_id` → `.get`, and `remove_video` → `.remove`. Move `app.ensure_video_record` to `VideoService.ensure_video_record` for the CLI's insert-if-absent behavior. |
| `services/auth_service.py` | Keep `normalize_username`, `hash_password`, `verify_password`, `new_anonymous_principal`, `register`, `authenticate`, `create_access_token`, and `principal_from_token` here as functions with explicit settings or query dependencies where needed. Add service functions for the existing register/login token response and current-user lookup. Move `AuthPrincipal` out of `api/auth_schema.py` into `src/schemas/principal.py`. |
| `database/connection.py`, `database/schema.sql` | `init_db`, `close_db`, `create_tables`, and `check_pool` → functions in `src/storage/postgres.py` operating on an explicit pool, with construction in runtime wiring. Move the SQL file adjacent to `postgres.py` and keep its contents intact. |
| `videos_query.py`, `user_query.py` | `src/storage/queries/videos.py` keeps `create_video`, `get_video`, `get_videos`, `update_video`, and `delete_video`. `src/storage/queries/users.py` keeps `create_user`, `get_user_by_username`, and `get_user_by_id`. Retire the unused status-only query. |
| `chat_session_query.py`, `chat_message_query.py`, `memory_query.py` | `src/storage/queries/sessions.py` gets the four CRUD queries and summary read/update. `src/storage/queries/messages.py` gets message insert, recent/all reads, and `clear_session_memory` with its single transaction. Put `owner_filter` in `src/storage/queries/ownership.py`, shared by both. Remove unused unscoped message read/delete helpers after caller migration. Use explicit pool arguments for single operations and an explicit connection for SQL within a service transaction. |
| `config.py`, `main.py`, `app.py` | Keep the root files and commands. `config.py::load_settings` constructs a typed `Settings`. `main.lifespan` opens/closes resources through `src/runtime.py` and attaches dependencies to `app.state`. `health_check`, `value_error_handler`, and cookie middleware stay in `main.py` with their current semantics. `app.main`, `run_chat_query`, `interactive_chat`, and `run_eval_pipeline` stay as CLI functions calling the same runtime wiring. Remove `load_existing_artifacts` and the unused CLI `text_docs` local after callers switch. |
| `api/routes/`, `api/auth_dependencies.py`, `api/exceptions.py`, `api/schemas.py`, `api/auth_schema.py` | Keep route modules and handler names. Resolve services in `api/dependencies.py`. Auth handlers call auth functions and serialize the existing responses. Chat/session and video handlers delegate validation and policy to services. Video `process` still schedules the service method through FastAPI `BackgroundTasks`. Keep `optional_principal` and `required_principal` with the same bearer and cookie behavior. Move the four service error factories to `src/errors.py` and translate the resulting application errors in the API, retaining status and `detail`. Keep all public Pydantic request/response definitions stable. |

### Evaluation and other files

| Existing source | Proposed destination |
| --- | --- |
| `evaluation/eval_pipeline.py`, `evaluation/judge_eval.py` | Keep `evaluation_pipeline`, `get_eval_llm`, and `get_judge_llm` in place. Use runtime settings, create the current Groq evaluator and OpenAI-compatible judge once per run, and use shared typed retrieval components. Keep `judge_answer`, `evaluate_llm_as_judge`, and its live `JudgeScore` in place. Supply an evaluation chat adapter and reset operation bound to the same session and principal, while preserving the evaluator's question order, clear-before-question behavior, checkpoint keys, and scoring. |
| `evaluation/retrieval_eval.py`, `evaluation/reranker_eval.py` | Keep `multiquery_retrieve`, `evaluate_retrieval`, `evaluate_retrieval_configs`, `reranker_result_summary`, and `evaluate_reranker`. Update dependencies to the shared BM25, dense, ensemble, embedder, and reranker accessors. Preserve the six configuration names and their algorithms, including which variants use deduplication and which query the dense store with HyDE. |
| `evaluation/generate_qa.py`, `evaluation/base_model.py`, `evaluation/prompts.py`, `evaluation/utils.py` | `generate_qa_pairs`, `sample_and_generate`, all active evaluation QA schemas, and evaluation prompts stay in place. `get_rank`, `compute_mrr`, and `hit_rate_at_k` stay as functions. Remove unused `remove_duplicates` after checking callers and use the relocated semantic deduplication function in the existing variants. |
| `evaluation/result_aggregation.py` | Keep `mean`, `stdev`, and the four macro/micro functions. Move input discovery and loading to functions and output writing to `main()`, retaining `python -m evaluation.result_aggregation`. Handle the flat legacy and nested current reranker formats at the read boundary as detailed below. |
| Package markers, docs, deployment, data, and local UI | Keep `src/__init__.py`, `evaluation/__init__.py`, Docker/Compose entry points, existing data and output locations, and all tracked evaluation artifacts. Update README run/config references and the architecture notes in the later implementation only where they describe changed paths. The ignored `ui/` sources keep their existing HTTP contracts and local startup path. |

## Classes, functions, and types

| Class | What it owns |
| --- | --- |
| `IngestionPipeline` | Settings, registry, and vector store references. It sequences media, transcript, and visual stages and returns video metadata. |
| `RetrievalPipeline` | Configured text/frame retrieval, the bounded per-video cache, and invalidation. It calls the same builder for API, CLI, and evaluation. |
| `HybridRetriever` | The BM25 and dense retrievers and weights for one video. It delegates fusion to the existing LangChain `EnsembleRetriever` to retain tie and deduplication behavior. |
| `Reranker` | The loaded cross-encoder. It scores and orders query/document pairs with caller-supplied k and the same descending stable sort. |
| `ChatService` | Retrieval, generation, and memory dependencies with one answer flow shared by the live callers. |
| `VideoService` | The ingest pipeline, video query operations, and retrieval invalidation. It owns the existing ready/failed transitions and video removal rules. |
| `MemoryService` | Session handling, persisted history, and summary policy using PostgreSQL and the summary client. It sits behind both chat and session endpoints. |
| `ModelRegistry` | Lazy construction and reuse of the five local models. |
| `VectorStore` | Per-video Chroma paths, collection access, and the injected text embedder. It keeps index I/O independent of retrieval orchestration. |
| `LLMClient` | Configured provider clients, structured output wrappers, and the two cached operations. It owns provider invocation while prompt and message transformations stay testable on their own. |
| `RedisCache` | An injected Redis client and JSON read/write operations. Redis construction and shutdown belong to the runtime. |

Keep text chunking, timestamp formatting, frame change detection and deduplication, OCR adaptation, rank fusion as provided by the library, prompt rendering, context formatting, hash generation, and evaluation metrics as functions. File operations, SQL functions, and auth helpers also work as functions with explicit dependencies. Use direct constructors and concrete dependencies. Processing stages can be exercised with small fakes for a model, client, store, or query function.

Use dataclasses for `IngestionResult` and per-video retrieval components, and typed dictionaries for transcript segments, text/frame metadata, and projected history messages. Keep LangChain `Document` and Pydantic at the existing serialization and provider boundaries. The ingestion result for the two live callers needs `video_id`, `video_path`, `title`, and nullable integer `duration`. Retain explicit text/frame path overrides on the ingestion entry point. Give evaluation named access to the embedder and individual retrievers. Convert Chroma's nested metadata payload in one place before building context. Keep `Answer` and `ChatResponse` distinct so provider schema descriptions and the OpenAPI schema do not drift together. Keep `key_takeway` as spelled on the wire.

## Runtime lifecycle and configuration

1. Load `.env` once from the repository root in `load_settings()`. Keep the existing names, defaults, environment-over-dotenv behavior, and `NANAROUTER_*` before `NARAROUTER_*` precedence. Keep the current Redis host/port and PostgreSQL DSN precedence. Pass settings or the relevant typed values to constructors and helpers. Preserve the existing SDK credential discovery and LangSmith environment behavior. Keep library-selected devices and Docker's CPU torch install. The deployment still sets `DEVICE`, which model constructors did not read in the baseline.
2. Construct a runtime once per API worker or CLI invocation. In `main.lifespan`, open one PostgreSQL pool with its existing size and row factory, run the existing health and schema startup operations, and close it during shutdown. Give Redis one client with the existing response decoding and close it when the runtime exits. Keep `/health` probing PostgreSQL and Redis without loading models. Set up logging at startup and bind application dependencies through FastAPI dependency functions. The CLI and evaluation use the same wiring in-process. Ingest-only CLI runs leave PostgreSQL closed and do not use Redis or provider clients.
3. In the registry, create a model on first use and save it only after successful construction. Serialize first construction within a worker so concurrent misses cannot load duplicate weights. Keep per-name caching for CLIP, text embeddings, and the cross-encoder and reuse Whisper and the English OCR reader. Preserve model names, constructor options, encoding flags, and library-selected devices. Keep the registry's configuration stable for the life of the runtime. Verify concurrent inference with the existing backends, adding a lock per shared instance only if the backend requires serialized access.
4. In `LLMClient`, lazily create Gemini for rewrite and structured answering, Groq at temperature zero for the image decision, and OpenRouter for summaries. Reuse each role and its structured wrapper within the runtime. Evaluation uses the configured Groq QA/eval role and the existing OpenAI-compatible judge endpoint. Preserve prompts, message order, image payloads, provider names, model IDs, tracing names at meaningful steps, and provider defaults. Keep the existing cache namespaces, SHA-256 inputs, JSON shape, and 60/120-second TTLs.
5. Keep the per-video cache at eight entries by default. Cache only video-specific retrievers, collection handles, and metadata, with references to shared models where needed. Use one in-flight build per video and retire its coordination entry after loaders and waiters finish. Coordinate invalidation with publishing a build so an invalidated result cannot return to the cache. Keep invalidation on retry, successful ingest, and deletion. Test that a failed build can retry and that LRU eviction leaves shared model instances intact.
6. Configure pydub's FFmpeg converter once on the media path and close export handles and OpenCV captures on exception as well as success. Preserve the current cookie lookup relative to the invocation directory through a setting default, with the same yt-dlp options. Keep the existing transcript, chunk, frame, and Chroma paths and permit the current explicit index path overrides.

## Requirements and safe consolidation

| Proposed action | Evidence and verification |
| --- | --- |
| Remove direct `asyncpg` and `python-multipart` entries | PostgreSQL uses psycopg and psycopg-pool. Inspected endpoints consume JSON and register neither form nor file parameters. Confirm that a clean API install can generate OpenAPI and run health, auth, chat, and video smoke tests. |
| Remove direct `langchain` and `langchain-text-splitters` entries after a clean resolution | Imports use the individual LangChain packages. Chunking is local code. Keep `langchain-classic` for the ensemble and allow the resolver to install text splitters transitively where required. Keep core, community, Chroma, Hugging Face, and provider integrations, plus `rank_bm25` for the BM25 factory and LangSmith for tracing. |
| Declare `numpy`, `scikit-learn`, and `opencv-python-headless` explicitly | These are imported by production code. The inspected environment already supplies the headless OpenCV variant via EasyOCR and the numerical packages via the ML stack. Use one OpenCV wheel variant and confirm the Docker/CPU environment can decode a video before removing any OS packages. Retain Pillow, pydub, FFmpeg tooling, yt-dlp, EasyOCR, faster-whisper, and sentence-transformers. |
| Separate optional UI installation from the API image | Keep `requests` and `streamlit` as direct dependencies for the existing ignored UI in an optional `requirements-ui.txt`. Document the local UI install alongside the single API/CLI/evaluation manifest. Preserve `requests` where the resolver installs it for backend packages. |
| Consolidate active code | Delete the redundant Python chat body, duplicate retrieval builders, and repeated session lookup/create logic after migrating the active callers. Keep LangChain's ensemble implementation, existing storage clients, and SQL statements shared by live callers. Keep the generation provider schema separate from the HTTP schema. |
| Remove code without repository callers | Candidates are the unused app `Summary`, `QAPairs`, `QAPairsList`, and `JudgeScore`; the unused OpenRouter eval client; `src.utils.to_seconds`; `evaluation.utils.remove_duplicates`; `update_video_status`; unscoped `get_chat_messages` and `delete_chat_messages`; and unused imports such as the community Chroma alias in `src/retrieval.py`. Check imports and documented use again after migration. Keep evaluation's live QA and judge schema classes and semantic deduplication. |

Make dependency changes in their own commit. Use `pip check` in an available Python 3.11 environment. Record clean installs or Docker builds as skipped if they require long-running downloads or builds. Existing LangChain dependencies are unpinned, so use the same resolved versions for the initial behavioral baseline and the refactor comparison. Clean-install compatibility remains an implementation-phase check.

## Implementation phases

The foundation modules were introduced first. The entry-point wiring landed after the ingestion, retrieval, and service components were ready, so the API and CLI could switch directly to the shared runtime. Each phase ends with fast local verification. Reuse existing fixtures and test the production entry points with small fakes for external dependencies. Skip slow tests, real API calls, model downloads, and full inference. Record the checks run and skipped in progress.md (progress.md).

### Phase 1 — Capture the baseline

- Record OpenAPI, response and error shapes, Redis keys and TTLs, the SQL schema, and evaluation file formats. Use copied fixtures and fixed scores or provider responses where needed.
- Record existing failures separately so they do not become expected behavior in parity checks.
- **Exit check.** The baseline fixtures and known failures provide a reference for later phases.

### Phase 2 — Centralize settings, models, clients, and caching

- Wire `Settings`, `ModelRegistry`, `LLMClient`, and `RedisCache` at the API and CLI entry points. Move per-video caching and coordinated invalidation into `RetrievalPipeline`.
- **Exit check.** Fake constructors verify lazy reuse and resource teardown. Fast local concurrency checks cover first load, build failure, eviction, and invalidation during a build.

### Phase 3 — Split ingestion

- Separate media, transcription, chunking, frame/OCR processing, and Chroma writes. Wire `IngestionPipeline` into the existing CLI and API background flow.
- Restore local duration lookup and keep the existing paths, metadata, defaults, and index overrides. Use temporary directories for local checks.
- **Exit check.** Fake media and model inputs produce the expected transcript, chunk, and frame records. Both entry points call the shared pipeline.

### Phase 4 — Consolidate retrieval and chat

- Route API, CLI, and evaluation through one retrieval builder. Separate ranking, frame lookup, context construction, prompt rendering, and generation.
- Move the live answer flow to `ChatService` and retire the duplicate chat body once callers have migrated.
- **Exit check.** Fixed retriever, scorer, and provider responses preserve ordering, prompt payloads, image decisions, and the empty-result behavior.

### Phase 5 — Consolidate services, storage, and routes

- Move video lifecycle and memory policy into `VideoService` and `MemoryService`. Pass the PostgreSQL pool or transaction explicitly to query functions. Combine each turn's two message writes in one transaction and keep existing ownership and status behavior.
- Keep the API handlers focused on delegation, response serialization, and background scheduling.
- **Exit check.** Compare OpenAPI and SQL DDL and exercise status, ownership, and transaction boundaries with local fixtures or fakes.

### Phase 6 — Verify CLI and evaluation compatibility and clean up dependencies

- Verify CLI dispatch and session identity. Exercise judge resume/reset with fake providers. Compare aggregation on historical, current, and mixed fixture shapes. Preserve CLI flags, evaluation metrics, and artifact layouts.
- Remove retired code and make dependency changes separately so either change can be reviewed on its own. Update affected setup instructions.
- **Exit check.** Fast import, CLI, contract, and fixture checks pass. The tracker records any skipped Docker builds, service integration tests, and provider or model checks.

## Regression checks by area

| Risk | Verification and acceptance criteria |
| --- | --- |
| Ingest changes chunk/frame identity or breaks old indexes | Compare transcript JSON and `Document.model_dump()` fields, character threshold, timestamp formatting, chunk IDs and frame boundary rule, calibration, CLIP dedup threshold, OCR, JPEG paths, collection names, cosine metadata, and frame IDs. Check local and YouTube paths, no selected frames, and missing transcript data. Use a fixed frame/Whisper fixture for exact comparisons. Check copied index paths and collection access with a lightweight local fixture. Record baseline behavior for empty input before deciding any new behavior. |
| Retrieval or generation order changes | Compare ordered IDs and ranks for dense, BM25, ensemble, and reranked retrieval, including ties. Keep k=20 for BM25/dense, weights `[0.3, 0.7]`, chat rerank k=3, evaluation rerank k=5, frame n=3, and the 300-token OCR cap. Verify frame `chunk_id` filter, OCR ordering and deduplication, image/no-image payloads, unchanged fallback and memory write when reranked docs are empty, and cache hits avoiding provider calls. Use a fake scorer and parser for deterministic checks. |
| Runtime reuse introduces races or stale handles | Verify one construction per model/role on concurrent cold calls, process-local isolation, and resource close on normal shutdown and failed startup. Exercise LRU size, same-video builds, eviction, invalidation during a load, failed-build retry, restart/reopen against existing Chroma data, and independent lookups for different videos. Capture partial write and duplicate-submission outcomes against the baseline before changing any artifact recovery policy. |
| API, ownership, or schema drift | Compare routes, methods, OpenAPI fields and defaults, statuses and error bodies. Cover register/login/me, invalid bearer, anonymous cookie attributes, separate owners, cross-video session checks, processing/failed/ready videos, background 202 lifecycle, delete restrictions, list order, reset, cascades, and 503 health details. Verify three-turn history, chronological order, incremental summary marker, and no half-written chat turn under a write failure. Keep SQL DDL byte-for-byte equivalent after the move. Check the ignored Streamlit client against stubbed HTTP responses. |
| Evaluation drift and old result compatibility | Keep fixed QA fixtures and compare all six retrieval method keys, Hit Rate and MRR calculations, reranker dedup/movement metrics, and judge output/checkpoint shape. Compare aggregation with freshly recomputed baseline outputs from copies of the historical flat fixtures. Then run against fresh nested results and a mixed input set. The proposed reader maps `retrieval` and `reranker` nested metrics to the current before/after summary fields. The nested writer omits `per_question`, so use the same existing valid-movement-count fallback when the list is absent. Maintain the historical four-method aggregate and the current per-video six-method output. Use fixed provider outputs for deterministic parity. |

### Approved baseline fixes

- Restore local-file ingestion by importing OpenCV where duration is read. The existing `NameError` was reproduced in isolation.
- Use one explicit CLI principal throughout a run and consistently pass it through session creation and chat. For later invocations, resolve the configured CLI session's existing owner through a query local to the CLI using the configured session and video IDs. Reuse only the stored anonymous owner hash for that local flow. Keep HTTP ownership checks unchanged. For judge evaluation, create an owned session isolated from existing chat history, pass the same principal to reset and chat, and delete that session after evaluation. Verify repeat CLI use and standalone `--eval` against fresh and existing sessions.
- Make aggregation consume both reranker shapes with the existing output fields. Preserve legacy arithmetic and rounding. Exercise the nested writer and reader together and keep existing fixtures intact.
- Make chat message-pair persistence atomic and prevent an invalidated retrieval build from repopulating the cache. Verify these failure-path corrections independently of successful-response parity.

These fixes address existing execution and resource-lifecycle problems discovered during review. The requested architecture preserves the models, retrieval and generation algorithms, public API, database DDL, and evaluation contracts. Verification results for these changes are recorded in [progress.md](../progress.md).
