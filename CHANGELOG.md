# Changelog

All notable changes to Memoire will be documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versioning follows [Semantic Versioning](https://semver.org/).

> **Release status:** `0.2.1` (alpha) is the latest **published** release (2026-12-18, tag
> `v0.2.1`, commit `f0845fb`; see `docs/RELEASE.md`, Published Releases, for provenance).
> `0.2.2` is prepared **in this source tree and is not yet published** to PyPI, crates.io, or
> the Official MCP Registry. The `[0.2.2]` section covers changes since `v0.2.1` (`f0845fb..8d92a53`,
> including this release-prep pass). The `[0.2.1]` section holds the entries that landed after the
> `v0.2.0` tag, `[0.2.0]` those after the `v0.1.2` tag, `[0.1.2]` those after the `v0.1.1` tag,
> and `[0.1.1]` those after the `v0.1.0` tag (see README Known Limitation 5 for how the published
> `0.1.0` artifacts differ from each other). The pre-publication milestones at the bottom
> (including an older one also numbered `0.2.0`, and a `0.3.0`) were never published and are
> unrelated to the published versions.

---

## [Unreleased]

## [0.2.2] — Unreleased

Prepared in this source tree on top of `main` (`8d92a53`) covering changes since `v0.2.1`
(`f0845fb..8d92a53`, including commits `7d6854f`, `e178f69`, `51a918f`, and this release-prep
pass). **`0.2.2` is not yet published** to PyPI, crates.io, or the Official MCP Registry; `0.2.1`
remains the latest published release.

### Upgrade notes (behaviour changes)
- **`memoire-mcp` requires `memoire-engine>=0.2.2,<0.3.0`** (was `>=0.2.1,<0.3.0`).
- **Minimum supported Rust version is declared:** `rust-version = "1.88"` in `Cargo.toml`.
- **`archived_at` column added in `ensure_quality_columns`** (`src/store.rs`): existing databases
  are upgraded in place with `ALTER TABLE memories ADD COLUMN archived_at INTEGER` (no
  `user_version` bump; stays `4`). Maintenance's 7-day archived-row cleanup now measures
  `COALESCE(archived_at, created_at)` instead of `created_at` alone, so old superseded rows keep a
  7-day grace period after archival.
- **Contradiction resolution** (`src/quality.rs`, `src/store.rs`, `src/py_ffi.rs`):
  - `compute_gravity_radius()` and `should_supersede()` compare unbounded gravity values (removing
    the `[0.0, 1.0]` clamp that caused high-evidence ties) using undecayed `posterior_trust(rc, fc)`.
  - `resolve_contradictions_detailed()` evaluates all conflicting rivals before mutating state
    (preferring authoritative non-heuristic rivals over lexical ones, then higher gravity, newer
    `created_at`, and higher `id`) so a losing target never leaves a weaker row superseded by a
    dead id.
  - Neutral-polarity target memories are now evaluated when an ONNX NLI model is attached
    (`NliChecker::has_model()`); they are skipped only when no ONNX NLI model is available.
  - Targets that are `superseded` or in ineligible states (`quarantined`, `probationary`,
    `rejected`) are skipped with a structured `skipped_reason`.
  - Python `resolve_contradictions()` and MCP `memoire_resolve_conflicts` now return the engine's
    real boolean (`report.memory_exists && report.skipped_reason.is_none()`) instead of a
    constant `True`.
- **Atomic `ImportTrust::PreserveBounded` import** (`src/lib.rs`, `src/store.rs`):
  - Routed through `ingest_with_source(..., skip_corroboration=true, defer_contradictions=true, Some(&imported_meta))`
    and `Store::insert_with_quality_if_new_imported()`, skipping `corroborate_shadow()`.
  - Preserves bounded `failure_count` and `"quarantined"` snapshot state while never accepting
    snapshot claims of `"active"` or `"trial"` to elevate trust or bypass admission gating.
  - `resolve_imported_state()` keeps `"rejected"` and `"quarantined"` rows in place, and
    transitions `QualityGate` `"shadow"` / `"probationary"` rows to `"quarantined"` when counts
    imply quarantine or the snapshot marks the row quarantined.
  - Contradiction checks are deferred until after the entry's chunks are committed, and run only
    for rows ending in `"active"`, `"trial"`, or `"shadow"`.
- **`RecallAttribution` fields** (`src/lib.rs`): `semantic_score` now holds pure cosine similarity
  (`raw_cos`), and `rank_score` holds the actual retrieval ranking score (`memory.score`).
- **`mmr_rerank` relevance score** (`src/store.rs`): uses raw query cosine similarity (from the
  embedding cache) for relevance scoring instead of the composite `memory.score`. Note: in
  `src/store.rs`, `mmr_lambda >= 1.0` currently returns early with `candidates.truncate(top_k)`
  (preserving `recall`'s blended ordering), while `mmr_lambda < 1.0` uses raw query cosine (which
  may differ from `recall`'s blended score).

### Added
- **`export_namespace_full()`** across Rust (`src/store.rs`, `src/lib.rs`), PyO3 (`src/py_ffi.rs`),
  Python SDK (`bindings/python/memoire_engine/client.py`), and MCP
  `memoire_export(include_quarantined=False)` (`mcp-server/memoire_mcp/server.py`). Keeps
  `memoire_export_version: 1` (Option A scope: includes non-archived `quarantined` rows,
  `failure_count`, `store_state`, and `source_kind`; excludes archived/superseded history,
  `feedback_events`, `prototype_checkpoints`, and internal/decay/session/variance fields
  `last_accessed_at`, `trust_variance`, `trust_samples`, `trust_last_session_id`, `last_used_at`,
  `ingestion_driver`). Against an older engine without `export_namespace_full()`, MCP
  `memoire_export(include_quarantined=True)` returns error `unsupported_by_engine` without silent
  fallback.
- **Python SDK wrappers** (`bindings/python/memoire_engine/client.py`): `recall_reranked()` and
  `resolve_contradictions_detailed()`.
- **MCP `memoire_health`** (`mcp-server/memoire_mcp/server.py`): reports `server_version` and
  `engine_version` via `_dist_version()`.
- **Rust API additions:** `store::ConflictResolutionReport`, `NliChecker::has_model()`, and
  `DefaultOracle::verify_weak_with_threshold()`.

### Fixed
- **Pre-embedding exact deduplication** (`src/lib.rs`): `ingest_with_source()` /
  `remember_with_source()` filters intra-call and in-store duplicate BLAKE3 fingerprints before
  calling `embed()`.
- **`Store::search` / `Store::all` / `Store::sample_namespace`** (`src/store.rs`): batched
  candidate hydration with bound parameters (500-id chunks), batched `last_used_at` updates inside
  `BEGIN IMMEDIATE` via `with_write_connection` (unused `with_metadata_write_connection` removed),
  full `Memory` trust/driver hydration, and `log::warn!` when `all()` or `sample_namespace()`
  skips an unreadable row.
- **Verified cache tracking on insert** (`src/store.rs`): `insert_row()` inserts into
  `inner.verified` when `has_evidence` (`s + f > 0`) is true.
- **WASM timestamp safety** (`src/quality.rs`): `quality::now_ts()` returns `0` on `wasm32`
  instead of calling `SystemTime::now()` and panicking.
- **Whole-word evidence & Unicode attribution** (`src/quality.rs`): `extract_features()` matches
  single-word evidence terms as whole words (so `tested` does not match `untested` or
  `contested`), and `distinctive_tokens()` splits on non-Unicode-alphanumeric characters and
  lowercases Unicode tokens.
- **CLI** (`src/bin/cli.rs`): propagates stdin read errors for `remember -` and `import -`,
  includes `-wal`/`-shm` sidecar sizes in `info`, and guards `score_bar()` against `NaN`/`Inf`
  scores.
- **MCP status size** (`mcp-server/memoire_mcp/server.py`): `_db_size_bytes()` includes `-wal`
  and `-shm` sidecar files when present.
- **Dashboard** (`dashboard/`): 2 MiB tail reads on `~/.memoire/logs/mcp-server.jsonl` in both
  `/api/logs` and `/api/databases`, `ns` query parameter support on `GET /api/databases`, and
  `semver` remediation for `GHSA-rfgr-cjwv-66j6` (0 npm vulnerabilities).

### Changed
- Release prep: bumped manifests to `0.2.2` (`Cargo.toml`, `bindings/python/pyproject.toml`,
  `bindings/python/memoire_engine/__init__.py`, `mcp-server/pyproject.toml`,
  `mcp-server/server.json`; `Cargo.lock` updated `memoire-engine` only and `mcp-server/uv.lock` updated `memoire-engine` and `memoire-mcp` only), trimmed macOS `py3.10` from the
  `smoke-wheels` matrix in `.github/workflows/release.yml` (wheel is `cp310-abi3`; macOS still
  smoke-tests `py3.13`, and Ubuntu/Windows test both `3.10` and `3.13`), updated
  `.github/ISSUE_TEMPLATE/bug_report.yml` placeholders to `0.2.2`, and synced documentation
  (`README.md`, `docs/ARCHITECTURE.md`, `docs/RELEASE.md`, `docs/FFI_GUIDE.md`, `SECURITY.md`,
  `CONTRIBUTING.md`, `bindings/python/README.md`, `mcp-server/README.md`, `dashboard/README.md`).
- **Unchanged since `v0.2.1`:** the C ABI (`include/memoire.h`, `src/ffi.rs`), SQLite
  `user_version` (`4`) and `migrations/`, third-party dependencies in `Cargo.lock` (`chacha20`,
  `der`, `pin-project-lite` frozen at `8d92a53`), `eval/`, and retrieval/trust defaults (`P_base`,
  no discounting, `trial_cap=1`, same thresholds). **No accuracy improvement is claimed for `0.2.2`.**

## [0.2.1] — 2026-12-18

Everything below landed on `main` after the `v0.2.0` tag (`eb81e18`) and is in the published
`0.2.1` (tag `v0.2.1`, commit `f0845fb`).

### Upgrade notes (behaviour changes)
- **`memoire-mcp` requires `memoire-engine>=0.2.1,<0.3.0`** (was `>=0.2.0,<0.3.0`).
- **Text with a fenced code block is stored as several memories, and keeps its prose.** The same
  input produces different rows than in `0.2.0`. Rows stored by earlier versions are not
  rewritten.
- **A write that meets a locked database waits longer before it fails**: up to three attempts of
  15 s each (about 45 s plus short pauses), where `0.2.0` made one attempt of 5 s.

### Fixed
- **Mixed prose and fenced code was stored incomplete** (`src/chunker.rs`; README Known
  Limitation 8). In `0.2.0` and earlier, a fence with a language tag sent the whole input to
  syntax-tree chunking, which dropped the surrounding prose and any code that was not a selected
  node kind. `ChunkerMode::Auto` now cuts the input at triple-backtick fences: text outside a
  fence is chunked as prose, each fence body as code, in input order. `ChunkerMode::Code`
  partitions the source by byte range, so every byte of the input lands in some chunk; an
  oversized function is split at nested definitions and then by line instead of truncated. The
  syntax-tree path is native-only; on `wasm32` fence bodies use the regex chunker. Tests: unit
  tests in `src/chunker.rs` (round-trip losslessness among them) and
  `test_remember_recall_keeps_prose_around_a_code_fence` in `tests/integration_test.rs`
  (`remember` and `recall` on a file store, across a reopen).
- **`SQLITE_BUSY` ("database is locked") under write contention** (`src/store.rs`): file-backed
  pool and monitor connections now use `PRAGMA busy_timeout=15000` (was `5000`), and
  `with_write_connection` retries a write that fails with `SQLITE_BUSY` and left no transaction
  open, up to three attempts, pausing 50 ms doubling plus jitter in between. Other errors are
  not retried. Three tests cover the retry, the attempt limit and the no-retry case. Whether
  this clears the `DatabaseBusy` failure seen on a Windows CI runner is confirmed only by a
  passing Windows run of
  `store::tests::external_commits_during_concurrent_use_never_duplicate_results`; none is
  recorded here.
- **Maintenance no longer deletes quarantined memories** (`src/store.rs`):
  `Store::maintenance_pass()` skips `store_state = 'quarantined'` in its 30-day rule (live rows
  with `reinforcement_count = 0` and `importance_base < 0.12`). Quarantine is what a heuristic
  contradiction verdict produces, and `unquarantine` recovers such a row, so pruning could turn a
  recoverable memory into a lost one. The 7-day cleanup of archived rows is unchanged, and rows
  in other states are pruned as before. Maintenance remains opt-in. Test:
  `maintenance_pass_spares_quarantined_rows_and_they_stay_recoverable`.

### Changed
- **Bug report template** (`.github/ISSUE_TEMPLATE/bug_report.yml`): asks for the Memoire
  version, the exact install or launch command, the MCP client, the `HF_HOME` and
  `FASTEMBED_CACHE_DIR` values the client passes to the server, the result of
  `memoire-mcp --warmup`, steps, expected and actual behaviour and redacted logs, and requires a
  confirmation that nothing private is attached.
- `mcp-server/pyproject.toml`: `memoire-engine>=0.2.1,<0.3.0`.

### Release preparation
- Versions: `Cargo.toml`, both `pyproject.toml` files, `memoire_engine.__version__` and both
  version fields of `mcp-server/server.json` are `0.2.1`. In `Cargo.lock` and
  `mcp-server/uv.lock` only this project's own versions changed.
- Not changed since `v0.2.0`: the C ABI (`include/memoire.h`, `src/ffi.rs`), the Python binding
  (`src/py_ffi.rs`), the SQLite `user_version` (4) and `migrations/`, third-party dependencies,
  the release workflows, `eval/`, and retrieval and trust defaults (no discounting,
  `trial_cap=1`, same thresholds). No public Rust item signature changed. No accuracy
  improvement is claimed for `0.2.1`.

## [0.2.0] — 2026-12-14

### Upgrade notes (behaviour changes)
- **Default constructors share one embedding model per process**, and keep it loaded until the
  process exits, even after every handle is closed.
- **The LangChain and LlamaIndex adapters now keep the database open** between calls. Call
  `close()` or use a `with` block before deleting or moving the file (on Windows an open handle
  blocks that).
- **`memoire-mcp` requires `memoire-engine>=0.2.0,<0.3.0`** (was `>=0.1.2,<0.2.0`).
- A chunk that another thread or process stored in the meantime is now skipped as a duplicate
  (no id returned) instead of being inserted twice.

### Added
- **Shared embedder (Rust):** `Memoire::new_with_shared_embedder`,
  `new_ns_with_shared_embedder`, `in_memory_with_shared_embedder` and
  `in_memory_ns_with_shared_embedder` take a caller-owned `Arc<dyn EmbedProvider>`.
  `embedder::default_embedder`, `default_embedder_with_generation`, `default_embedder_loaded`
  and `default_embedder_generation` expose the process-wide default.
- **MCP tool `memoire_unquarantine`** (admin-gated: `MEMOIRE_ENABLE_ADMIN_TOOLS=1`). It restores
  one quarantined memory and clears its recorded failures; it never creates a database.
  Restoring the loser of a contradiction makes **both contradictory memories live**. The server
  now has 17 tools (14 standard, 3 admin-gated).
- `MemoireRetriever` and `MemoireIndex` gain `close()` and context-manager support.

### Changed
- **One embedding session per process** (`src/embedder.rs`, `src/lib.rs`): the default session is
  cached under `(FASTEMBED_CACHE_DIR, HF_HOME)` and reloaded if either changes. Each handle still
  gets its own copy of the scoring prototypes. A failed or panicking load does not poison later
  attempts.
- **Adapters** open one handle on first use and reuse it from any number of threads; a changed
  `db_path` or `namespace` swaps the handle without closing it under a running call.
- MCP tool descriptions that said MCP could not undo a quarantine now name
  `memoire_unquarantine` and the flag it needs.

### Fixed
- **Stale warm caches across processes** (`src/store.rs`): a long-lived file-backed handle now
  sees writes committed by other processes and connections, detected with
  `PRAGMA data_version` on a dedicated monitor connection.
- **Duplicate inserts under concurrency:** the fingerprint check is repeated inside the insert's
  write transaction.
- **Connection pool startup:** `min_idle(0)`, so `r2d2` no longer opens connections
  speculatively in the background while a database is being initialised.
- **Python `Memoire`:** `close()` racing a call on another thread now raises `MemoireError`
  instead of `AttributeError`. The class docstring, which said instances were not thread-safe,
  now describes the actual behaviour (calls on one instance are serialized; the GIL is released).

### Evaluation (no default changed)
- A second pre-registered held-out run (Step 12, tag `prereg-step12-llm`; `gemini-3.5-flash-lite`,
  12 unseen families) returned `gate_passed` for a **simulated** feedback-discounting rule,
  `P_disc_0.8`, against the current rule. Details and limits are in README, "Evidence so far".
- **This release ships no discounting rule and no flag to enable one.** Retrieval and trust
  defaults are unchanged (no discounting, `trial_cap=1`, same thresholds, nothing auto-hidden on a
  model's say-so), and no default accuracy improvement is claimed.

### Tests, CI and release preparation
- New: `tests/multiprocess.rs` (separate OS processes on one database),
  `tests/default_embedder_env.rs`, `mcp-server/tests/test_shared_embedder.py`, and adapter
  threading and lifecycle tests. CI runs the two new Rust targets and compiles the new MCP test.
- Versions: `Cargo.toml`, both `pyproject.toml` files, `memoire_engine.__version__` and both
  version fields of `mcp-server/server.json` are `0.2.0`. In `Cargo.lock` and
  `mcp-server/uv.lock` only this project's own versions changed.
- Not changed: the C ABI (`include/memoire.h`, `src/ffi.rs`), the SQLite `user_version` (4),
  third-party dependencies and `eval/`. The Rust API changes are additive.

## [0.1.2] — 2026-12-04

Everything below landed on `main` after the `v0.1.1` tag (`473437c`).

### Release preparation (`0.1.2`)
- Versions: `Cargo.toml`, `bindings/python/pyproject.toml`, `mcp-server/pyproject.toml`,
  `memoire_engine.__version__` and both version fields of `mcp-server/server.json` are `0.1.2`.
  `dashboard/package.json` (private, experimental) and `bindings/node/package.json`
  (unmaintained) are not release artifacts and keep their own `0.1.0`.
- **`memoire-mcp` now requires `memoire-engine>=0.1.2,<0.2.0`** (was `>=0.1.1,<0.2.0`). The async
  tools below call the engine from worker threads, and only the `0.1.2` engine releases the GIL
  while a native call runs. Against a `0.1.1` engine the tools still return correct results, but
  the event loop stays blocked for the duration of each native call.
- `memoire-mcp` now declares `pydantic>=2,<3` and `anyio>=4,<5`. Both are imported directly by
  `memoire_mcp.server`; neither was declared in the published `0.1.1` metadata (they arrived
  through `mcp`).
- Docs: `README.md`, `bindings/python/README.md`, `mcp-server/README.md`, `docs/RELEASE.md` and
  `SECURITY.md` name `0.1.2` as the current release and keep the `0.1.0` and `0.1.1` provenance
  facts. `docs/RELEASE.md` Published Releases gains a `0.1.2` entry only after `0.1.2` is
  published.
- Not changed: the C ABI (`include/memoire.h`, `src/ffi.rs`), the SQLite `user_version` (4), the
  `MEMOIRE_TRIAL_CAP` default, MCP tool names, parameter names and defaults (compared against
  `v0.1.1`), and the frozen `eval/` files and reports. The `prereg-8d` verdict
  (`gate_not_passed`) stands: no accuracy-improvement claim is made for `0.1.2`.

### Added (MCP tool schemas and annotations)
- Every one of the 16 tools (14 standard, 2 admin-gated) now publishes parameter descriptions
  (`Annotated[..., Field(description=...)]`), a concise docstring and explicit
  `ToolAnnotations`: `openWorldHint=False` on all 16; `readOnlyHint=True` on `memoire_status`,
  `memoire_health`, `memoire_count` and `memoire_export`; `destructiveHint=True` on
  `memoire_remember`, `memoire_penalize`, `memoire_batch_feedback`, `memoire_resolve_conflicts`,
  `memoire_forget`, `memoire_clear` and `memoire_import`; `idempotentHint=True` on
  `memoire_forget` and `memoire_clear` only.
- Tests: `list_tools()` wire tests in `mcp-server` (exact tool set per
  `MEMOIRE_ENABLE_ADMIN_TOOLS`, exact annotations, camelCase wire keys), and
  `TestRepeatCallsAcrossReopen` in `bindings/python` (repeat calls against a persistent SQLite
  file across reopen).

### Changed (MCP server: non-blocking tools, database path resolution)
- **Tools no longer block the event loop.** Fifteen tools are now `async def` and run the
  blocking engine call on a worker thread (`anyio.to_thread.run_sync`); `memoire_health` stays
  synchronous because it never opens a database or loads the model. `@admin_tool` returns an
  async wrapper for async tools (FastMCP decides sync vs async from the callable it is given).
  A request cancelled through an anyio cancel scope waits for its worker thread instead of
  abandoning a half-applied write.
- **Engine: the GIL is released during native calls** (`src/py_ffi.rs`). `PyMemoire.__new__`
  (opening a database, which may load or download the embedding model) and every method that
  goes through `with_inner` run inside `Python::allow_threads`, with the instance mutex taken
  inside the released section (taking it with the GIL held can deadlock two threads). Concurrent
  calls on one instance still run one at a time. Panic-to-`MemoireError` conversion already
  existed in `0.1.1` and is unchanged.
- **`memoire_status` and `memoire_count` no longer create a database.** When the resolved
  database file does not exist they return `exists: false` and `total_memories: 0` (and
  `db_size_bytes: 0` for status) without opening a handle, creating an empty file or loading the
  embedding model. Both responses gain an `exists` field; existing keys are unchanged. A zero
  count can therefore mean a wrong path: check `db_path`.
- **Database path resolution.** `MEMOIRE_DB_PATH` / `MEMOIRE_DB` are trimmed and a blank value
  counts as unset. A file path is returned absolute with symlinks resolved (so two spellings of
  one file share one handle and lock, and the existence check and the open agree); `:memory:` is
  unchanged. Workspace folders sent in `initialize` (`workspaceFolders`, non-standard) are read
  whether they arrive as dicts or objects, the first usable `file://` folder wins, then
  `rootUri`, and an unusable folder is skipped rather than ending the search. `file://` URIs in
  Windows drive (`file://C:/x`), UNC and `localhost` forms are converted correctly. The
  `.memoire_path` containment check is unchanged.

### Fixed (engine, CI, docs)
- **Startup schema safety** (`src/store.rs`, `migrations/v2.sql`): `PRAGMA busy_timeout=5000` is
  now set before `PRAGMA journal_mode=WAL`, so a second opener waits instead of failing
  immediately. Schema creation, column upgrades and the v2 step run in one `BEGIN IMMEDIATE`
  transaction, so concurrent openers are serialized and a failed upgrade rolls back instead of
  leaving a half-upgraded file; v3 and v4 keep their own transactions. Indexes on columns that
  older databases lack are created by `ensure_quality_columns` once the columns exist. The v2
  version marker moved to the end of `migrations/v2.sql`. No schema change: `user_version`
  stays 4.
- **HNSW rebuild split** (`src/store.rs`): `ensure_embedding_cache` is separate from
  `prepare_hnsw`, so `max_similarity`, `corroborate_shadow` and `search_plain` load the
  embedding cache without triggering the HNSW rebuild that every insert forces.
- **Multi-word polarity terms match whole tokens** (`src/quality.rs`): `do not`, `should not`
  and `must not` no longer match inside `do nothing`, `should notify` or `undo not`. This
  changes the heuristic polarity and negation-asymmetry results for such texts; the frozen
  evaluation was not re-run.
- **`scripts/download_model.py`** and the `Makefile` model check now use the model the engine
  reads (`Qdrant/all-MiniLM-L6-v2-onnx`) and the real cache layout (`--cache-dir` > `HF_HOME` >
  `FASTEMBED_CACHE_DIR` > `./.fastembed_cache`, no `hub/` level); `docs/RELEASE.md` is corrected
  to match.
- **CI:** `cargo test --test lifecycle` and `migrations/v4.sql` in the packaged-crate check are
  now part of `ci.yml`; the `fix/p0-stabilization` push trigger is removed.
- **Docs:** drift fixed in `README.md` (lexical-contradiction term matching, the durable
  per-session reinforcement record, the CI test list), `docs/ARCHITECTURE.md` (the maintenance
  scheduler does not rebuild the HNSW index) and `docs/FFI_GUIDE.md` (example signatures now
  match `include/memoire.h`: `char*` results are declared `c_void_p` and freed, and
  `memoire_penalize_if_used` takes an `int64` array and returns JSON). The header itself is
  unchanged.

### Changed (release workflow)
- `.github/workflows/release.yml` gained manually gated PyPI Trusted Publishing (OIDC) jobs. On
  a `v*` tag, `publish-pypi-engine` publishes the `memoire-engine` wheels and waits for PyPI's
  JSON API, then `publish-pypi-mcp` publishes `memoire-mcp`, both in the protected `pypi`
  environment (required reviewer, `v*` tag rule). `workflow_dispatch` runs never publish.
  `crates.io` and the Official MCP Registry remain manual steps.

### Security / dependencies
- `dashboard` (experimental, local-only): `cross-spawn` `7.0.6` -> `7.1.2` in
  `dashboard/package-lock.json`.

## [0.1.1] — 2026-11-29

> The sections below are per-change records. Remarks such as "no version number is bumped"
> describe the change they sit in, not this release.

### Release preparation (`0.1.1`)
- Versions: `Cargo.toml`, `bindings/python/pyproject.toml`, `mcp-server/pyproject.toml`,
  `memoire_engine.__version__` and both version fields of `mcp-server/server.json` are `0.1.1`.
  `dashboard/package.json` (private, experimental) and `bindings/node/package.json`
  (unmaintained) are not release artifacts and keep their own `0.1.0`.
- **`memoire-mcp` now requires `memoire-engine>=0.1.1,<0.2.0`** (was `>=0.1.0,<0.2.0`). The server
  omits `event_id` when the caller gives none, so most calls still work against a `0.1.0` engine,
  but the `0.1.0` engine has no `event_id` parameter (a penalty that carries one cannot work there),
  and the Batch 2 engine behaviour below exists only in `0.1.1`.
- Docs: `README.md`, `bindings/python/README.md`, `mcp-server/README.md`, `docs/RELEASE.md` and
  `SECURITY.md` name `0.1.1` as the current release and keep the `0.1.0` provenance facts;
  README Known Limitation 7 no longer lists the one-vote-per-session gap that Batch 2 fixed;
  the `docs/RELEASE.md` version checklist now names `server.json`, the engine pin and the
  lockfiles.
- Not changed: `src/`, the C ABI, the SQLite schema (`user_version` 4 comes from Batch 2),
  the `MEMOIRE_TRIAL_CAP` default, and the frozen `eval/` files and reports. The `prereg-8d` verdict
  (`gate_not_passed`) stands: no accuracy-improvement claim is made for `0.1.1`.

### Added / Changed (Step 10, Batch 3: cold-start UX in `memoire-mcp`)
`memoire-mcp` only; no version number is bumped. The engine, C ABI, SQLite schema, the
`MEMOIRE_TRIAL_CAP` default (`1`), trust/decay math and the frozen evaluation are untouched.
- **`memoire-mcp --warmup`.** Downloads the embedding model if it is not cached, then runs one real
  `remember` and one real `recall` against a throwaway in-memory store (namespace `__warmup__`)
  and exits `0`, or non-zero with the reason on stderr. It populates the disk cache and verifies
  inference in a separate process; the server still builds its own ONNX session from the cache.
  It prints the cache directory it resolves (`HF_HOME`, else `FASTEMBED_CACHE_DIR`, else
  `./.fastembed_cache`, informational only) and warns when neither variable is set. Nothing goes
  to stdout; there is no background warmup.
- **`memoire-mcp` now parses its arguments.** No arguments still serves MCP over stdio and writes
  only JSON-RPC to stdout. `--help` prints usage. Unknown arguments are now rejected with exit
  code `2`; they used to be ignored. `server.main()` takes an optional `argv`.
- **`memoire_health` reports `native_extension_available` and `model_loaded_in_process`** next to
  the unchanged `status: "ready"`. `model_loaded_in_process` is true once the server process has
  built a handle; it is read without taking the handle lock, so a health call does not wait for a
  model download in progress. On failure `native_extension_available: false` is added under
  `error.details`. It still never opens a database or loads the model.
- **`memoire_recall` adds a `hint` only when it returns no memories.** It points at the database
  path and namespace and at the recall policy, and does not suggest rephrasing the query (the
  default recall has no relevance cutoff) or any way around the policy. Recalls that return
  memories keep exactly the same keys as before.
- **CI:** `package-smoke` restores the model cache and runs `memoire-mcp --warmup` from the
  installed package (real inference, stdout must stay empty); the MCP unit tests cover the CLI,
  the health fields and the hint with mocks.
- **Docs:** `mcp-server/README.md` documents the cache precedence, an absolute user-owned
  `FASTEMBED_CACHE_DIR`, the untrusted-repository caveat for `./.fastembed_cache`, and what
  `--warmup` does and does not do; it replaces the "make one throwaway tool call" advice.

### Fixed / Changed (Step 10, Batch 2: exposure vs decay, feedback idempotency)
Behaviour changes relative to the published `0.1.0` (no version number is bumped here):
- **`exposure` follows decayed trust.** The `follow` label was derived from the raw counts
  (`3s >= 8 + 7f`) while `trust` and ranking used the time-decayed value, so a memory could be
  labelled `follow` next to a `trust` below 0.70 (about 7 days after the last feedback for
  `s = 3, f = 0`; 0.579 at 100 days) and `MemoryPolicy` disagreed with the label. `follow` now
  means `trust + 1e-6 >= 0.70` on the returned trust, the same test `MemoryPolicy` applies.
  Label strings are unchanged. `state` still reads the raw counts, so a decayed memory can be
  `active` with `exposure = "hint"`. With no decay (`decay_rate = 0`, or no elapsed time) the
  label equals the previous rule (checked exhaustively for `0 <= s, f < 60`). The frozen Step 8d evaluation is unaffected
  (`eval/prompt.py` treats `hint` and `follow` identically and words its tag from `trust`).
- **Reinforcement is durably one vote per memory per session id.** The guard compared only
  the memory's *last* reinforcing session, so `s1, s2, s1` counted three votes; it now counts
  two. `session_id = None` (or blank / whitespace-only, which is now treated as absent instead of
  as a literal key) is still never deduplicated.
- **`penalize_if_used`: repeated ids in one call count once** (`[id, id]` used to add two
  failures). NaN and infinite `failure_severity` now record nothing, like `0`; NaN and `+inf`
  used to count a failure.
- **`failure_severity` documentation corrected.** It was documented as scaling how harshly a
  memory is penalized (`0.5` = partial miss); the engine has always treated it as a gate (any
  value `> 0` is exactly one failure). The docs in `src/lib.rs`, `src/ffi.rs`,
  `include/memoire.h`, the Python client and the MCP tool now say so; fractional scaling is not
  supported in `0.1.x`. Doc comments only: the C ABI and the header's declarations are unchanged.
- **New optional `event_id` for penalties** (Rust `penalize_if_used_with_event`, Python
  `penalize_if_used(..., event_id=None)`, MCP `memoire_penalize` / `memoire_batch_feedback`):
  a non-blank `event_id` is counted at most once per memory. Absent or blank means no
  cross-call deduplication, so one MCP session can still reach two failures and quarantine. It
  is deliberately not named `session_id`, and the MCP never passes its per-process session id
  as one. The C FFI and HTTP server are unchanged and have no `event_id`.
- **Schema `user_version` 4** (`migrations/v4.sql`): new `feedback_events` table
  (`UNIQUE (namespace, memory_id, kind, event_key)`, `ON DELETE CASCADE`). A v3 database is
  migrated on open, and each memory's last reinforcing session is back-filled so the old guard
  survives. Older vote history was never stored. A `0.1.0` binary opening a v4 database ignores
  the table (it only checks `user_version < 3`), so it still works but does not record or honour
  events.
- MCP: `memoire_batch_feedback` and `memoire_penalize` drop repeated ids before calling the
  engine, and a failed batch now also reports `requested`; `requested` counts unique ids.
- Known, not changed: MCP reinforcement still uses one session id per server process, so a
  memory can be reinforced at most once per process.
- Not changed: version numbers (`0.1.0`), `pyo3` (`0.21.2`), `Cargo.lock`, MCP tool names, the
  C ABI, and the frozen `eval/` files and reports.

### Changed (Step 10, Batch 1: post-`0.1.0` doc reconciliation and dependency floors)
- Docs: removed claims that nothing is published or that the package names are unregistered from
  `README.md`, `docs/RELEASE.md`, `SECURITY.md`, `mcp-server/README.md`, `bindings/python/README.md`
  (the PyPI long description of `memoire-engine`), the `memoire_engine` package docstring, a comment
  in `bindings/python/pyproject.toml` and this file; added a "Published Releases" section to
  `docs/RELEASE.md` that records the immutable `0.1.0` provenance differences.
- `mcp-server/pyproject.toml`: `mcp[cli]` is `>=1.30.0,<2` (was `==1.27.1`); the `dev` extra
  `pytest` is `>=9.0.3,<10` (was `==8.4.2`).
- `dashboard/package.json`: `next` and `eslint-config-next` are `16.4.5` (were `16.2.7`).
- CI: the clean-venv install in `.github/workflows/ci.yml` and `release.yml` uses
  `mcp[cli]>=1.30.0,<2` (was `==1.27.1`), so the release smoke job's `pip check` accepts the new
  `memoire-mcp` requirement.
- Not changed: `src/`, engine behaviour, the C ABI, MCP tool names, version numbers (`0.1.0`) and
  the frozen Step 8d evaluation files. The only Python source change is a docstring.

### Changed (Step 9b: pre-publication polish, merged after the `v0.1.0` tag)
- `THIRD_PARTY_NOTICES.md` (and its copy inside the wheel) now inventories all 381 registry packages
  in `Cargo.lock` grouped by license, names the non-crate components (ONNX Runtime 1.23.2, SQLite,
  Oniguruma, tree-sitter) and the OpenSSL libraries `auditwheel` copies into Linux wheels. It does
  not reproduce license texts. The inventory is generated by
  `scripts/generate_third_party_notices.py` from `cargo metadata --locked --all-features`;
  `--all-features` is required, because the default feature set omits the PyO3 family
  (`pyo3`, `pyo3-ffi`, `pyo3-macros`, `pyo3-macros-backend`, `pyo3-build-config`, `memoffset`,
  `indoc`, `unindent`, `target-lexicon`, `heck 0.4.1`) that is compiled into the Python wheel.
- `scripts/check_release_metadata.py` fails when the notices inventory differs from `Cargo.lock`;
  `scripts/inspect_wheel.py` fails when a library bundled into a wheel (`<pkg>.libs/`) is not named
  in that wheel's notices (it only warned before).
- `Cargo.toml`: removed the redundant `homepage`; categories are now `database-implementations` and
  `artificial-intelligence` (`science::ml` is not a crates.io category).
- Docs: the first-use model download is about 87 MiB (a 86.2 MiB `model.onnx` plus tokenizer and
  config files), not 23 MB; removed the stale `git checkout fix/p0-stabilization` instruction and
  the "until merged" wording in `SECURITY.md`.

## [0.1.0] — tag `v0.1.0`, commit `e69154d` (alpha)

### Added (Step 9a: release engineering, before the first publication)
- **CI** (`.github/workflows/ci.yml`): runs on `fix/p0-stabilization` pushes as well as `main`; adds
  `bindings/python/tests` (Python 3.10 and 3.13), offline `eval/tests`, the `wasm32` compile check,
  dashboard `tsc` and `npm test`, `cargo package --locked`, and a release-metadata consistency job;
  the model cache now caches `FASTEMBED_CACHE_DIR` (the old `~/.cache/huggingface` path was not the
  directory fastembed uses). Concurrency groups cancel superseded runs.
- **Release workflow** (`.github/workflows/release.yml`): builds `memoire-engine` wheels (Linux
  x86_64 `manylinux_2_28`, macOS arm64, Windows x86_64) and the `memoire-mcp` sdist and wheel,
  inspects them (size, license files, no generic top-level modules, registry marker), installs the
  built wheels in clean virtualenvs without the source tree, and drafts a GitHub Release. It also
  runs on manual dispatch (no release is created). It never uploads to PyPI, crates.io or the MCP
  Registry. Token scope is `contents: read` except in the release job.
- `mcp-server/server.json` (MCP Registry manifest for `io.github.tazwaryayyyy/memoire-mcp`), the
  `mcp-name` ownership marker in `mcp-server/README.md`, and Claude Code and Cursor setup blocks
  with `FASTEMBED_CACHE_DIR` and `MEMOIRE_TRIAL_CAP` notes (no accuracy claim).
- `THIRD_PARTY_NOTICES.md` (draft summary, not a full inventory), license copies inside the Python
  packages, `repository` / `homepage` and the notices file in `Cargo.toml`.
- `scripts/check_release_metadata.py`, `scripts/inspect_wheel.py`, `scripts/smoke_installed.py`.
- Not changed: `src/`, engine behaviour or defaults, bindings code, `eval/` and the frozen Step 8d
  files. At the time of writing, these workflow and packaging changes had not been executed in
  GitHub Actions.

### Added (Steps 8c-8d: real-LLM evaluation harness, pre-registration, first held-out result)
- **`eval/` real-LLM harness** (hermetic, resumable JSONL; arms A no memory, B plain vector, C0 static Memoire,
  C1 Memoire with outcome feedback; `dev` and `test` splits). Step 8c-5 and 8d-1 additions: `--prompt-policy tagged`
  (engine-derived outcome tags on C0/C1 notes, `eval/prompt.py::tag_for`); raw cosine `cos` next to the blended `score` in
  records and `shown=` in `summarize --detail`; `--no-poison` (poison-harm counterfactual; not valid for Arm A; part of the run
  fingerprint only when set); `analyze` subcommand and `eval/analysis.py` (family-paired contrasts, one pre-registered primary
  inference, integrity checks, dev seed-count `--preflight`); `eval/power_sim.py` (planning aid).
- **`ScoringConfig::verified_min_cos`** (default `0.0`, no floor, previous behaviour): a verified row (any feedback) must reach
  this cosine to be offered by `Store::search`; not applied when hidden rows are requested. Python:
  `Memoire(..., trial_min_cos=, verified_min_cos=)`, validated in `[0, 1]` (NaN raises `MemoireError`).
- **Tests**: `Store::search` ranking regression tests (`test_verified_trust_outranks_slightly_closer_penalized_row`,
  `test_equal_cosine_orders_by_trust_success_then_failure`); stale comments in
  `test_ranking_improves_after_penalizing_bad_memory` corrected. Ranking is
  `0.75*cos + 0.20*trust + 0.05*recency`; `effective_weight` is output-only.

### Documentation (Step 8d-2)
- **`eval/PREREGISTRATION_8d.md`** (frozen at tag `prereg-8d`, commit `10e0f8fb55e1066bc2a5ba4e9fe04599a4356006`) and
  **`eval/BENCHMARK_METHODOLOGY.md`**: first held-out result. The pre-registered gate was **not passed** (plain vector 13/32 vs no
  memory 12/32), so the primary endpoint (`C1` at `trial_cap=1` vs plain vector, 11/32 vs 13/32) yields no inference. **No
  accuracy-improvement claim is made.** Secondary findings are exploratory and uncorrected: poison harm on plain vector, a
  first-session bottleneck at `trial_cap=1`, and a larger feedback effect at `trial_cap=3`; none justifies changing a default.
- `README.md`: new "Evidence so far" section; Known Limitation 2 no longer says no real-LLM benchmark has been run.
- Not changed: `src/`, bindings, MCP server (Steps 8d-1 and 8d-2).

### Changed (Step 8b-3: SDK / MCP alignment and 8b-2 cleanups; breaking, pre-publish)
- **`should_supersede(incoming_gravity, existing_gravity, incoming_is_newer)`**: the winner of
  a contradiction is the side with more feedback evidence (`compute_gravity_radius`); ties go
  to the newer memory. The old `importance > 0.50 + 0.40 * gravity` rule made every newcomer
  lose under centroid-only importance, hiding corrections in favour of the lesson they
  correct. `resolve_contradictions_for_id` now reads both sides' feedback counts.
- **`ContradictionMode::Legacy`** quarantines the loser (recoverable with `unquarantine`)
  instead of setting `archived = 1`. Only an installed ONNX NLI verdict archives.
- **Lexicon matching ignores surrounding punctuation** (`"disabled."`, `"(never"`) and folds
  the typographic apostrophe, in `detect_polarity` / `negation_asymmetry` (new
  `lexicon_text`; `normalize_text`, which feeds fingerprints, is unchanged).
- **`ScoringConfig::quality_gate_threshold`** (default `0.50`, `DEFAULT_QUALITY_GATE_THRESHOLD`);
  `decide_store(score, dup, threshold)` and `build_quality_meta(.., quality_gate_threshold)` take
  it. Python: `Memoire(..., quality_gate_threshold=)` (outside [0, 1] or NaN raises `MemoireError`).
- **Policy thresholds live in Rust**: `quality::{FOLLOW,HINT,STRICT_FOLLOW,STRICT_HINT}_THRESHOLD`,
  exported by the native module and read by `MemoryPolicy` and the MCP server via
  `memoire_engine.policy_thresholds(strict=False)`. `MemoryPolicy` compares with `1e-6` slack
  (float32 `0.70` is below `0.70`).
- **`search_within_days` applies the age filter before the trial cap** (`Store::search_filtered`).
  Before, one stale-but-nearest unverified row could take the single trial slot and be filtered
  out afterwards, returning nothing, and filtered-out rows had `last_used_at` bumped.
- **Python SDK**: `recall_mmr`, `recall(.., include_hidden=)`, `recall_explained(.., include_hidden=)`;
  Rust `Memoire::recall_explained_with_options`.
- **MCP server**: removed the Python shadow filter and 3x over-fetch (the engine hides hidden
  rows); `include_shadow` maps to `include_hidden`; results carry `exposure`; `memoire_remember`
  returns `memory_ids`; feedback tools pass a per-process `session_id`; `MEMOIRE_TRIAL_CAP`;
  `memoire_identify_gaps` `min_trust` defaults to the engine HINT threshold (`0.40`, was `0.45`)
  and `memoire_namespace_health` reports `trust_threshold`.

### Known gaps (Step 8b-3)
- `trial_cap = 1` means a no-feedback recall (including `recall_mmr`, `recall_reranked`,
  `search_within_days`, and every script under `examples/`) returns at most one result.
- The one-vote-per-session check compares only with the most recent reinforcing session.
- `DefaultOracle::verify_weak` still hardcodes `0.50`; it is independent of
  `quality_gate_threshold`.

### Changed (Step 8b-2: weights, contradiction verdicts, shadow corroboration; breaking, pre-publish)
- **`ScoringWeights::default()`**: `novelty` and `evidence` weigh `0.0`; the three semantic
  centroid weights are renormalised to `3/7`, `5/14`, `3/14` (original 0.30 : 0.25 : 0.15
  ratio, sum 1). Both features are still computed and stored. `confidence` is now
  `0.50 + 0.20 * actionability` (the `0.30 * evidence` term is gone), so attacker-controlled
  keywords can no longer raise importance or confidence. Scores are on a different scale:
  with `AdmissionMode::QualityGate`, the unchanged `>= 0.50` bar now hides most realistic
  lessons until it is calibrated.
- **Prototype leakage**: the `"Always use Decimal for financial calculations never use
  float"` reusability exemplar in `Memoire::compute_prototypes` is replaced by a
  domain-neutral rule about closing connections and file handles.
- **Lexical contradiction gate** (`NliChecker::lexical_label`): `Contradiction` now needs
  opposing polarity AND `negation_asymmetry >= 1`; opposing polarity alone is `Neutral`.
  `detect_polarity` and `negation_asymmetry` share one lexicon (`NEGATIVE_TERMS`; asymmetry
  also counts `not` / `no`), fixing `"disabled"`, `"removed"`, `"stopped"`, `"reverted"`,
  `"vulnerable"` and `"do not"` counting for polarity but not for asymmetry.
- **Contradiction losers**: a verdict from the lexical fallback now `quarantines` the loser
  (hidden, never deleted, recoverable with `unquarantine`); a verdict from an installed ONNX
  model still archives it. The `Legacy` polarity gate still archives. `count()` therefore no
  longer drops after a lexical contradiction.
- **Shadow corroboration** (`AdmissionMode::QualityGate`): a chunk that restates a hidden
  `shadow` row (cosine >= 0.92, no contradiction, different `remember` call) promotes it to
  `trial` instead of inserting a duplicate; `remember` returns the promoted id. No
  reinforcement is recorded.

### Added
- `NliChecker::check_with_source` and `NliSource`; `Store::corroborate_shadow`,
  `store::NEAR_DUPLICATE_COSINE`.
- Tests: weights/confidence, lexicon alignment, lexical gate (TLS case), verdict source,
  authoritative-archive vs lexical-quarantine, corroboration (similarity, independence,
  state, contradiction), `tests/lifecycle.rs` corroboration scenarios, and oracle tests that
  prove keyword evidence cannot buy a pass.

### Known gaps (not addressed here)
- (Fixed in 8b-3) Whitespace-delimited tokens missed a lexicon term followed by punctuation.
- (Fixed in 8b-3) `should_supersede` compared ingest importance with `0.50 + 0.40 * gravity`, so
  the existing memory almost always won.
- Remaining exemplars still touch payments, hashing, parameterized queries and input
  validation.

### Changed (Step 8b-1: trust, lifecycle, feedback integrity; breaking, pre-publish)
- **Trust is a Beta posterior** `(2 + s) / (4 + s + f)` over `reinforcement_count` /
  `failure_count`, independent of ingest scores; `uncertainty = 4 / (4 + s + f)`. Removed
  `compute_trust`, the `trust_ema` blend and `ScoringConfig::{ema_new_weight, rc_saturation,
  cold_start_weight}`. Decay now regresses toward 0.5 using days since last *feedback*.
- **Ranking** is `0.75 * cosine + 0.20 * trust + 0.05 * recency`.
- **States**: `trial` and `active` are live; `shadow`, `probationary`, `quarantined` are
  hidden. `trial -> active` at `3s >= 8 + 7f`; live `-> quarantined` at `2f > 3s + 2`.
  `Store::search(.., include_hidden)` (renamed from `include_shadow`; default now excludes
  `shadow`) skips hidden rows before the top-k cosine cut, so they cannot crowd out live ones.
- **Bounded trial exposure**: a default recall returns at most `ScoringConfig::trial_cap`
  (default 1) unverified rows; `trial_min_cos` (default 0.0) is an optional relevance floor.
  With no feedback history this limits a default recall to one result.
- **`ScoringConfig`**: `admission: AdmissionMode::{AdmitAll (default), QualityGate}`,
  `contradiction_mode: ContradictionMode::{Off, Legacy, Nli (default)}` replacing
  `use_nli_contradiction`, `containment_threshold` replacing `jaccard_threshold`.
- **Feedback integrity**: `reinforce_if_used` / `penalize_if_used` run in immediate
  transactions; one vote per (memory, session id); `penalize_if_used` no longer decrements
  `reinforcement_count` or rewrites `importance_base` / `confidence`, skips quarantined rows
  and returns database errors instead of skipping the row. `failure_severity` now only gates
  (`> 0` counts one failure).
- **Attribution**: asymmetric containment of the memory's distinctive tokens replaces
  whole-output symmetric Jaccard, so long outputs are not penalised.
- `sample_namespace` samples `trial`/`active` rows; export excludes `quarantined` rows;
  `PreserveBounded` import re-derives state from the imported counts.
- Database `user_version` 2 -> 3 (`migrations/v3.sql`): live states re-derived from counts
  (approximate for databases written by earlier engines).

### Added
- `Memoire::{reinforce_declared, unquarantine, promote_shadow, recall_plain}` and the
  `Store` equivalents; `Memory::exposure`; Python `Memoire(admission=, contradiction=,
  trial_cap=)`, `reinforce_declared`, `unquarantine`, `promote_shadow`, `recall_plain`;
  `memoire-cli unquarantine <ID>`.
- `tests/lifecycle.rs` and in-crate tests for the state machine, trial cap, quarantine,
  migration, concurrency and plain recall (deterministic; no LLM).

### Fixed
- `Cargo.toml` `include` now ships `/migrations/**`; `include_str!("../migrations/v2.sql")`
  failed from a packaged crate.

### Not changed yet (Step 8b-3)
- MCP/SDK thresholds, `exposure` in MCP output, session ids in MCP, `MEMOIRE_TRIAL_CAP`.

### Documentation (earlier in Unreleased)

### Changed (breaking, pre-release)
- Python import package renamed `memoire` -> `memoire_engine` (distribution name `memoire-engine`,
  provisional and unpublished when this was written; since published on PyPI as `0.1.0`); native
  module is `memoire_engine.memoire_engine`. The unrelated PyPI project `memoire` ships an
  overlapping top-level `memoire` package.
- MCP server is now the `memoire_mcp` package (`memoire-mcp` / `python -m memoire_mcp`) instead of a
  generic top-level `server` module. `python mcp-server/server.py` no longer exists.
- Cargo package name is `memoire-engine`; the library target stays `memoire` (`use memoire::...`,
  `libmemoire.so` and the C ABI are unchanged).
- `memoire_export` (MCP) returns `{ok, error, snapshot}`; `memoire_recall_explained` gates shadow
  memories like `memoire_recall` (`include_shadow`).

### Fixed
- Namespace isolation in feedback paths: `Store::reinforce_if_used`, `penalize_if_used`,
  `update_imported_metadata`, the `last_used_at` batch update in `search`, and the follow-up
  reads/writes in `resolve_contradictions_for_id` now carry `AND namespace = ?`. Previously a
  handle could reinforce or penalize another namespace's row (sharing one SQLite file) by passing
  that row's id. Regression tests: `store.rs` (`*_is_namespace_scoped`) and `tests/namespace_feedback.rs`.
- `memoire_engine.adapters.MemoireRetriever` is now a real `langchain_core.retrievers.BaseRetriever`
  (`invoke`/`ainvoke`, LCEL pipes). `langchain-core` stays optional; `memoire_engine` and
  `memoire_engine.adapters` import with neither it nor `llama-index-core` installed. Call
  `retriever.invoke(query)`; the old ad-hoc `__call__` was removed and fields are pydantic fields.
  New extras: `memoire-engine[langchain]`, `memoire-engine[llama-index]`.
- `MemoireIndex.as_query_engine()` / `as_retriever()` passed a LlamaIndex `QueryBundle` to
  `Memoire.recall()`, which raised `TypeError`; the retriever wrapper now unwraps `query_str`.
- C FFI: `memoire_remember` is documented as returning `>= 0` (0 for blank input, duplicates and
  rejected chunks), `cbindgen.toml` lists all 12 exported functions, `memoire_new_ns`'s parameter is
  `namespace_` (`namespace` is a C++ keyword), and every `extern "C"` entry point that runs engine
  code converts a panic into its error return (`-1` / `NULL`) instead of aborting the host process.
  `tests/ffi_header_parity.rs` fails if `src/ffi.rs`, `include/memoire.h` and `cbindgen.toml` drift.
- ONNX Runtime is now linked instead of loaded at runtime: removed `ort`'s `load-dynamic` feature.
  It disabled linking entirely, so the first `Session`/embedder use panicked with "Failed to load
  ONNX Runtime dylib" unless a compatible runtime happened to be findable (on Windows it could
  pick up an unrelated `System32\onnxruntime.dll`). `libloading` is no longer in the dependency graph.
  Added `tests/ort_smoke.rs`, which runs real ONNX inference, so CI now catches this.
  Builds now download pyke's prebuilt ONNX Runtime (or use `ORT_LIB_LOCATION`); see `docs/RELEASE.md`.

### Security
- DB path: `MEMOIRE_DB_PATH` / `MEMOIRE_DB` now override `.memoire_path`, and a `.memoire_path`
  target must resolve inside the workspace root (symlinks followed); otherwise an error is returned.
- Imports are untrusted by default: `Memoire::import_namespace`, the Python `import_namespace`, the
  CLI `import` and the HTTP `/import` re-ingest `content` only and ignore trust metadata. Restoring
  your own backup is opt-in (`ImportTrust::PreserveBounded`, `preserve_trust=True`,
  `--preserve-trust`) and clamps every field (`trust_ema`/`confidence`/`importance_base` to [0, 1],
  `reinforcement_count` to at most `IMPORT_MAX_REINFORCEMENT`, `created_at` to [0, now]).
- MCP `memoire_clear` and `memoire_import` are not exposed unless `MEMOIRE_ENABLE_ADMIN_TOOLS=1`;
  `memoire_import` never preserves trust and accepts at most 1000 memories per call.

### Fixed (stabilization, `fix/p0-stabilization`, steps 1-7a)
- `Store::clone()` now shares one `Arc<RwLock<StoreInner>>`, so clones see the same
  `embedding_cache`, `fingerprints` and HNSW index instead of diverging copies.
- `Memoire::start_background_maintenance` reuses an ambient Tokio runtime or starts a private
  one-worker runtime, and `Drop` aborts all watcher tasks and shuts the owned runtime down.
- Namespace scoping also applied to `forget`, `clear` and `maintenance_pass`; fingerprints are
  released when a row is deleted or pruned, so identical content can be stored again.
- `embedder.dim()` fallback, `r2d2` `min_idle(1)` (no 20 eager connections at startup) and
  `as_chunks::<4>()` for embedding blob decoding.
- `OnnxNliChecker` now parses `id2label` from the model's `config.json`, its label is
  authoritative when a model is set (`Store::set_nli_checker`), and the lexical fallback runs
  only with no ONNX model or on inference error. There is still no automated test with a real
  MNLI model.
- Build: removed `+avx2,+fma` and `jobs=4` from `.cargo/config.toml` (binaries must run on any
  x86_64 CPU); `wasm32` dependencies are gated in `Cargo.toml`; `*.pdb` is gitignored.
- Text handling: char-boundary-safe `truncate_chars` / `preview` (`src/text.rs`).
- PyO3 calls convert panics into `MemoireError` (`src/panic_guard.rs`, `with_inner` +
  `catch_panic`) without poisoning the handle mutex; C FFI uses `guarded`.
- Python: `Memoire.remember_ids()` returns chunk ids (`remember()` returns the chunk count);
  Python 3.10 compatibility in the examples; `examples/agent_demo.py` frees `c_char_p` results
  correctly.
- MCP server: import order, UTC timestamps in logs, shadow gate on recall, `.memoire_path`
  workspace containment.
- CLI (`memoire-cli`) rejects unknown or misplaced flags (for example `--namespace` after the
  subcommand) and bounds `--top` to `1..=1000`.
- `examples/brutal_moment_demo.py` prints honest conditional banners instead of a fixed
  pass message, and `scripts/agent_behavior_benchmark.py` is labelled
  `[SYNTHETIC SMOKE TEST, not an LLM benchmark]`. Neither is evidence of agent improvement.

### Security (steps 6-7a, continued)
- `memoire-server` (experimental, local-only): binds `127.0.0.1` only; `MEMOIRE_API_TOKEN`
  unset means unauthenticated loopback, set-but-blank exits with code `2`, set requires a
  constant-time BLAKE3-checked Bearer token (except `GET /health`); loopback `Host` required
  and loopback `Origin` required when present; `db` must resolve inside `MEMOIRE_ALLOWED_PATHS`
  (default: working directory); `/clear` and `preserve_trust` need `MEMOIRE_ENABLE_ADMIN_TOOLS`;
  2 MiB body limit and at most 16 open (database, namespace) instances.
- Dashboard (experimental, local-only): bound to `127.0.0.1`; API routes use
  `dashboard/src/lib/localGuard.ts` (Host, Origin, `Sec-Fetch-Site`, JSON content type),
  default-deny path roots, forward `MEMOIRE_API_TOKEN`; the `clear` action was removed.

### Added
- `SECURITY.md`: threat model, `memoire-server` / MCP / dashboard controls, import trust, SQLite
  deletion and WAL caveats, supply-chain notes, and a disclosure process.
- CI now also runs `tests/ffi_header_parity.rs` and `tests/namespace_feedback.rs`.

### Documentation
- `README.md` rewritten to match the code: correct package and binary names (nothing is
  published yet), working source-build commands, `MemoryPolicy` thresholds (`0.70`/`0.40`,
  strict `0.80`/`0.50`), `remember()` vs `remember_ids()`, model-cache precedence
  (`$HF_HOME`, `$FASTEMBED_CACHE_DIR`, `./.fastembed_cache`) and the cold-start download, a
  support matrix, an accurate description of what CI runs, and a Known Limitations section
  (cold-start `shadow` deadlock, no real-LLM evaluation).
- `docs/ARCHITECTURE.md`: corrected the contradiction-resolution rule, the NLI path, the
  recall ranking formula, import trust, background tasks, SIMD, WASM, schema and HTTP
  server descriptions.

### Known issues (open at this point)
- Cold-start `shadow` deadlock: addressed in Step 8b-1 above (unmeasured with real agents).
- No real-LLM evaluation of the trust hypothesis exists yet. Step 8.

### Planned
- Metadata tagging (`project`, `session_id`, `language`) on stored memories
- Filtered recall: `recall_where(query, project="my-api")`
- Node.js native addon via `napi-rs` (the `bindings/node` C-FFI wrapper is unmaintained)
- A working `wasm32` runtime (`quality::now_ts()` currently uses `SystemTime::now()`)
- CI coverage for the Python SDK tests, `wasm32` and dashboard checks

*Previously listed here but already present in the code at `fe10f11`:* NLI contradiction
detection (`NliChecker`, enabled by default via `use_nli_contradiction`), cross-encoder
re-ranking (`Memoire::with_reranker` / `recall_reranked`), and namespace snapshot export/import
(CLI, MCP, HTTP, Python, Rust).

---

## [0.3.0] — 2026-06-07 (internal milestone; never published)

### Fixed (P0 — bugs)

- **P0.1 — MCP namespace bypass:** `get_memoire()` in `server.py` now takes
  `(db_path, namespace)` as its cache key. All ten MCP tools (`memoire_remember`,
  `memoire_recall`, `memoire_reinforce`, `memoire_penalize`, `memoire_batch_feedback`,
  `memoire_status`, `memoire_resolve_conflicts`, `memoire_forget`, `memoire_count`,
  `memoire_clear`) accept `namespace: str = "default"` and forward it correctly.
  Multi-agent deployments on the same database file no longer silently share state.

- **P0.2 — C header out of sync:** `include/memoire.h` was missing declarations for
  `memoire_new_ns`, `memoire_reinforce_if_used`, `memoire_penalize_if_used`, and
  `memoire_resolve_contradictions`. All four are now declared with correct signatures.
  C consumers can link against every `pub extern "C"` function in `ffi.rs`.

- **P0.3 — Telemetry field name mismatch:** `server.py`'s `JsonFormatter` emitted
  `"level"` but the dashboard TypeScript read `"levelname"`. The server now emits
  `"levelname"` to match the conventional Python logging name. Severity coloring and
  badges in the dashboard now work correctly.

- **P0.4 — dbPath path injection in dashboard:** `dashboard/app/api/databases/route.ts`
  previously passed `dbPath` from the request body directly to CLI arguments with no
  validation. Added `getAllowedPaths()` and `validateDbPath()` helpers that check against
  the `MEMOIRE_ALLOWED_PATHS` environment variable (comma-separated directory allowlist).
  Requests outside the allowlist return HTTP 403. Empty `MEMOIRE_ALLOWED_PATHS` (default)
  allows all paths for local development. Created `dashboard/.env.local` with the
  configuration key documented.

- **P0.5 — Missing CHECK constraints on trust columns:** The `memories` table had no
  database-level constraints on `confidence`, `novelty`, `trust_ema`, or `archived`.
  The `CREATE TABLE` statement now enforces:
  `CHECK(confidence BETWEEN 0.0 AND 1.0)`, `CHECK(novelty BETWEEN 0.0 AND 1.0)`,
  `CHECK(archived IN (0, 1))`, `CHECK(trust_ema IS NULL OR trust_ema BETWEEN 0.0 AND 1.0)`.
  Application code additionally clamps all values before every INSERT/UPDATE so the
  constraint is never triggered by normal use.

### Changed (P1 — architecture)

- **P1.1 — RwLock + SQLite pool for Store:** The `Store` now keeps in-memory search
  state behind `RwLock<StoreInner>` and uses an `r2d2_sqlite` connection pool for DB
  access. Hot recall paths use shared read locks and independent SQLite connections;
  writes that mutate the embedding/fingerprint/HNSW cache still acquire an exclusive
  cache lock. The `Embedder` remains behind `Arc<Mutex<...>>` — embedding inference
  requires exclusive access.

- **P1.2 — Axum HTTP server replaces dashboard CLI subprocesses:** Added
  `src/bin/memoire_server.rs` — a long-lived Axum 0.7 service that exposes the library
  behind a local HTTP API on port 6779 (`MEMOIRE_SERVER_PORT` to override). The
  dashboard's `route.ts` now calls `http://localhost:6779` via `fetch` instead of
  spawning two `execFileAsync` CLI subprocesses per GET request. If the server is
  unreachable, the dashboard returns HTTP 503 with a startup instruction. Added
  `axum = "0.7"` and `tokio = { version = "1", features = ["full"] }` to `Cargo.toml`.
  Added `[[bin]] name = "memoire-server"` to `Cargo.toml`.

- **P1.3 — Async filesystem calls in Next.js route handlers:** All remaining
  `readFileSync`, `existsSync` calls in `dashboard/app/api/databases/route.ts` replaced
  with `await readFile(...)` and `await access(...)` from `fs/promises`. Synchronous
  filesystem calls in async handlers no longer block the Node.js event loop under
  concurrent dashboard use.

### Added (P2 — core quality)

- **P2.1 — Cold-start trust:** Added `cold_start_weight: f32` (default `0.5`) to
  `ScoringConfig`. New memories receive `trust_ema = quality_score × cold_start_weight`
  on INSERT instead of starting at zero. A freshly stored, high-quality memory is
  immediately visible to recall without needing prior reinforcement. Set
  `cold_start_weight: 0.0` to restore the original behaviour.

- **P2.2 — Trust time decay:** Added `decay_rate: f32` (default `0.01`, half-life ~69 days)
  to `ScoringConfig`. Added `last_used_at INTEGER` column to the `memories` table with an
  idempotent schema migration. On every recall, effective trust is computed as
  `trust_ema × exp(−decay_rate × days_since_last_used)` and `last_used_at` is updated in
  a single batched UPDATE. Stale lessons now fade automatically. `decay_rate: 0.0` is a
  no-op. Added `last_used_at: Option<i64>` to the `Memory` struct.

- **P2.3 — MMR recall:** Added `Store::mmr_rerank()` using the existing
  `cosine_similarity` function (no new duplicate). Added `Memoire::recall_mmr(query,
  top_k, mmr_lambda)` — retrieves `max(top_k × 3, 20)` candidates then greedily selects
  `top_k` by marginal relevance. `mmr_lambda = 1.0` produces output identical to
  `recall`. Exposed as `recall_mmr(query, top_k, mmr_lambda=0.5)` in the PyO3 binding.

- **P2.4 — Code-aware chunker:** Rewrote `src/chunker.rs` to support three modes:
  - `ChunkerMode::Prose` — original sliding-window (byte-for-byte unchanged).
  - `ChunkerMode::Code(CodeLanguage)` — splits at function/class/impl/struct/enum/trait
    boundaries for Python, Rust, JavaScript, TypeScript, and Generic (regex).
  - `ChunkerMode::Auto` (new default) — detects triple-backtick language fences and
    dispatches to the appropriate mode; falls back to Prose if no fences are found.
  Added `mode: ChunkerMode` to `ChunkerConfig` (default `Auto` — backward compatible
  because Auto falls back to Prose on prose text). Added `tree-sitter = "0.22"` to
  `Cargo.toml`.

### Documentation

- `docs/ARCHITECTURE.md` — replaced "full cosine scan" retrieval description with the
  accurate hybrid path (linear scan below `hnsw_threshold=500`, HNSW above it, lazy
  rebuild); added sections for RwLock, trust model, cold-start, time decay, MMR flow,
  code-aware chunker, HTTP API server, and namespace isolation.
- `docs/FFI_GUIDE.md` — added `memoire_new_ns`, `memoire_reinforce_if_used`,
  `memoire_penalize_if_used`, `memoire_resolve_contradictions` to all language examples
  and the ownership table.
- `README.md` — fully updated to reflect all P0–P2 changes.

---

## Pre-publication milestone "0.2.0" — 2026-06-05 (never published; not the `0.2.0` above)

### Added

- **Hard namespace isolation** — `Memoire::new_ns(db, namespace)` and `Memoire::in_memory_ns(ns)`
  scope all SQL reads/writes to a partition column. Data written in one namespace is completely
  hidden from any other namespace sharing the same SQLite file. Verified with isolation tests
  in both Rust and Python.

- **PyO3 native extension** (`src/py_ffi.rs`) — replaced the `ctypes` FFI layer in the Python
  binding with a compiled Rust extension module built via `maturin`. Classes `PyMemoire` and
  `PyMemory` are exposed natively; no dynamic library loading at runtime. The C FFI layer is
  preserved for Node.js and Go consumers.
  - `Memoire(db_path, namespace="default")` — namespace parameter added.
  - `MemoireError` Python exception class exposed from Rust.
  - `pyproject.toml` updated to use the `maturin` build backend.
  - All 26 Python tests now run against the native module (`pytest bindings/python/tests/ -v`).

- **`cache-models` CLI command** — `memoire cache-models` pre-downloads and caches the
  `all-MiniLM-L6-v2` embedding model to the FastEmbed local cache. Allows subsequent runs
  on air-gapped machines without any network access or cold-start latency.

- **Observability dashboard** (`dashboard/`) — Next.js 15 application with TypeScript and
  Tailwind CSS providing local observability for any Memoire SQLite database.
  - `/api/logs` — streams `~/.memoire/logs/mcp-server.jsonl` as parsed JSON.
  - `/api/databases` — scans log history to discover active DB paths, queries memory records,
    and supports `remember`, `recall`, and `forget` actions via `POST`.
  - Dark glassmorphic UI with auto-refresh (5 s), semantic search recall tester, memory
    explorer with trust/state/uncertainty badges, telemetry log timeline.
  - Run locally: `cd dashboard && npm run dev` → `http://localhost:3000`.

### Changed

- **Framework adapters** (`bindings/python/memoire/adapters.py`) — `MemoireRetriever` and
  `MemoireIndex` now accept a `namespace` parameter and forward it to the underlying
  `Memoire(db_path, namespace=...)` constructor.

- **MCP server** (`examples/mcp_server.py`) — trust-aware `save_lesson` and `get_lessons`
  tools, plus low-level passthrough tools (`memoire_remember`, `memoire_recall`,
  `memoire_forget`, `memoire_status`). Requires `pip install mcp`.

- **Framework adapters** (`bindings/python/memoire/adapters.py`)
  - `MemoireRetriever` — LangChain `BaseRetriever`-compatible; policy-filtered, works with
    LCEL pipes and `RetrievalQA`. Requires `pip install langchain langchain-core`.
  - `MemoireIndex` — LlamaIndex-compatible index with `as_retriever()` and `as_query_engine()`.
    Requires `pip install llama-index-core`.
  - Both adapters apply `MemoryPolicy` internally — IGNORE-ranked memories never reach the LLM.

- **`EmbedProvider` trait** (`src/embedder.rs`) — pluggable embedding backend.
- **`recall_within_days`** — time-bounded recall.
- **`ScoringWeights`** struct — scoring constants surfaced for testing.

### Fixed

- `Command::CacheModels` match arm was missing from the CLI `match` block, causing a Rust
  compile error (`E0004: non-exhaustive patterns`). Added `unreachable!()` arm since the
  variant is handled via early `if let` return before `Memoire::new()` is invoked.

---

## Pre-publication milestone "0.1.0" — 2024-01-XX (never published; not the published `0.1.0`)

### Added
- **Core Rust library** (`cdylib` + `rlib`)
  - `Memoire::new(db_path)` — open/create persistent SQLite store
  - `Memoire::in_memory()` — ephemeral store for tests
  - `Memoire::remember(content)` — chunk, embed, store
  - `Memoire::recall(query, top_k)` — semantic similarity search
  - `Memoire::forget(id)` — delete by id
  - `Memoire::count()` — total stored chunks
  - `Memoire::clear()` — erase all memories
  - `Memoire::export_all()` — dump all memories ordered by recency

- **Chunker** (`src/chunker.rs`)
  - Sliding-window word chunker, configurable `chunk_size` and `overlap`
  - Default: 128 words/chunk, 20-word overlap

- **Embedder** (`src/embedder.rs`)
  - `all-MiniLM-L6-v2` via `fastembed` — 384-dim, ONNX Runtime, CPU-only
  - Batch embedding support
  - Model cached at `~/.cache/huggingface/hub/` on first use

- **SQLite store** (`src/store.rs`)
  - WAL mode, bundled SQLite via `rusqlite`
  - Embeddings stored as little-endian f32 BLOB (1536 bytes per chunk)
  - Pure-Rust cosine similarity scan, O(n)
  - `Store::all()` for full export

- **C FFI** (`src/ffi.rs` + `include/memoire.h`)
  - `memoire_new`, `memoire_free`
  - `memoire_remember`, `memoire_recall`
  - `memoire_forget`, `memoire_count`, `memoire_clear`
  - `memoire_free_string` — safe deallocation of JSON results
  - Recall results serialised as JSON for language-agnostic consumption

- **CLI binary** (`src/bin/cli.rs`)
  - `remember`, `recall`, `forget`, `count`, `clear`, `import`, `export`, `info`
  - Score bar visualisation in recall output
  - Stdin support for `remember -`

- **Python binding** (`bindings/python/`)
  - `Memoire` class with context manager support
  - `Memory` dataclass, `MemoireError` exception
  - `remember_lines()`, `recall_one()` convenience helpers
  - Full pytest test suite (17 tests)
  - `conftest.py` for automatic library discovery

- **Node.js binding** (`bindings/node/`)
  - `Memoire` class via `ffi-napi`
  - Full method coverage + demo

- **Go binding** (`bindings/go/`)
  - `cgo`-based binding
  - Full test suite
  - Demo main program

- **Benchmarks** (`benches/core_bench.rs`)
  - Criterion benchmarks for `remember`, `recall`, `recall_top_k`, `chunker`
  - Parameterised over input sizes and store sizes

- **Examples**
  - `basic_usage.rs` — Rust quick-start
  - `agent_demo.py` — Python multi-session simulation
  - `aider_plugin.py` — Aider hook integration
  - `mcp_server.py` — MCP tool server (requires `pip install mcp`)
  - `openai_agent.py` — OpenAI function-calling agent loop

- **Scripts**
  - `scripts/download_model.py` — offline model pre-download
  - `scripts/benchmark_report.py` — Markdown table from Criterion JSON

- **Docs**
  - `docs/ARCHITECTURE.md` — full internal design guide
  - `docs/FFI_GUIDE.md` — Python, Node, Go, Ruby, C, C# integration examples
  - `CONTRIBUTING.md`

- **CI** (`.github/workflows/ci.yml`)
  - Ubuntu, macOS, Windows matrix
  - `cargo fmt`, `clippy`, unit tests, integration tests, doc tests
  - Shared library symbol verification
  - Hugging Face model cache between runs
