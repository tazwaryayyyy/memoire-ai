# Memoire — Architecture Deep Dive

## Overview

Memoire is structured as four clean layers with no circular dependencies:

```
   Callers (CLI / MCP / HTTP API / C FFI / PyO3)
     │
     ▼
 ┌──────────────────────────────────────────────────────────┐
 │  Public API  (src/lib.rs)                                │
 │  struct Memoire { store, embedder, chunker_config,       │
 │                   scoring_config, reranker? }            │
 │  fn new / new_ns / remember / recall / recall_mmr /      │
 │     recall_reranked / forget / count / clear /           │
 │     export_namespace / export_namespace_full /           │
 │     import_namespace / resolve_contradictions_detailed   │
 └────────────┬──────────────────────────┬──────────────────┘
              │                          │
              ▼                          ▼
 ┌────────────────────┐      ┌─────────────────────────────┐
 │  Chunker           │      │  Embedder                   │
 │  (src/chunker.rs)  │      │  (src/embedder.rs)          │
 │                    │      │                             │
 │  Auto-detecting    │      │  EmbedProvider trait        │
 │  prose + code-     │      │  `Embedder` impl (fastembed)│
 │  aware splitter    │      │  all-MiniLM-L6-V2           │
 │  → Vec<String>     │      │  ONNX Runtime (local)       │
 │                    │      │  → Vec<Vec<f32>> (384-dim)  │
 │                    │      │  one default session per    │
 │                    │      │  process                    │
 └────────────────────┘      └─────────────────────────────┘
                                          │
                                          ▼
                             ┌─────────────────────────────┐
                             │  Store                      │
                             │  (src/store.rs)             │
                             │                             │
                             │  rusqlite (bundled SQLite)  │
                             │  r2d2 SQLite pool           │
                             │  data_version monitor       │
                             │  RwLock<StoreInner> cache   │
                             │  Cosine / HNSW search       │
                             │  MMR reranking              │
                             │  Trust decay on recall      │
                             │  → Vec<Memory>              │
                             └─────────────────────────────┘

 FFI layer (src/ffi.rs) sits alongside the public API and wraps it
 with C-compatible extern "C" functions. Excluded from WASM builds.

 HTTP API server (src/bin/memoire_server.rs) is a separate binary
 that wraps the library behind Axum endpoints on port 6779.

 PyO3 bindings (src/py_ffi.rs) back the memoire_engine package; the
 framework adapters and the MCP server are Python built on top of it.
```

---

## Data Flow — `remember(content)`

```
content (String)
    │
    ▼
chunker::chunk_text(content, config)
    │   Mode::Auto: prose outside ``` fences → sliding window, fence bodies → code
    │               chunking, in input order (see "Chunking Strategy")
    │   Mode::Prose: sliding window (128 words, 20-word overlap)
    │   Mode::Code(lang): syntax-tree chunking
    │
    ▼
Filter exact duplicates (intra-call + Store::fingerprint_exists)
    │   Known duplicates are dropped BEFORE invoking ONNX embedding
    ▼
EmbedProvider::embed(pending_chunks)
    │   Default: fastembed / ONNX Runtime on CPU, 384-dimensional,
    │   mean pooling + L2 normalisation (done by fastembed)
    │
    ▼
For each chunk:
    Store::corroborate_shadow          QualityGate only (may promote and return early)
    Store::max_similarity              novelty (stored, weighs 0)
    build_quality_meta, admission, optional IngestionOracle
    Store::insert_with_quality_if_new  BEGIN IMMEDIATE; re-checks the fingerprint in the
    │                                  same transaction, so a concurrent thread or process
    │                                  cannot store the same chunk twice
    │                                  (LE f32 BLOB, trust starts at 0.5, last_used_at = now)
    Store::resolve_contradictions_for_id
    │
    ▼
Vec<i64>  (ids of the rows that now represent the chunks)
```

## Data Flow — `recall(query, top_k)`

```
query (String)
    │   Returns early, without embedding, if the namespace has no non-archived rows
    ▼
EmbedProvider::embed_one(query)
    │   Same ONNX model, same normalisation
    │
    ▼
Vec<f32>  (384-dim query vector)
    │
    ▼
Store::search(query_vec, top_k, include_hidden)
    │   First checks for external writes (see "Thread Safety and Cross-Process Coherence")
    │   Rows with feedback are always scanned exactly. Unverified rows:
    │     cache size < hnsw_threshold (default 500) → linear cosine scan
    │     cache size ≥ hnsw_threshold               → HNSW ANN index (approximate)
    |   Rank by score = 0.75*cosine + 0.20*trust + 0.05*recency_bonus
    |   Rows: store_state IN ('active','trial') and archived = 0;
    |   include_hidden=true additionally admits 'shadow', 'probationary', 'quarantined'
    |   and skips the trial cap. Hidden ids are excluded from the top-k*2 cosine
    |   candidate set so they cannot crowd out live rows.
    |   Trust per hit: (2+s)/(4+s+f), regressed toward 0.5 by days since last feedback
    |   Unverified rows (s+f == 0) are capped at trial_cap per recall
    │   Clamp trust to [0.0, 1.0]
    │   UPDATE last_used_at = now() for all returned IDs (a serialized write)
    │   Truncate to top_k
    │
    ▼
Vec<Memory>  (sorted by score desc)
```

## Data Flow — `recall_mmr(query, top_k, lambda)`

```
query (String), lambda ∈ [0.0, 1.0]
    │
    ▼
recall inner pipeline with candidate_k = max(top_k × 3, 20)
    │   Retrieves a larger candidate set than needed (the trial cap still applies)
    │
    ▼
Store::mmr_rerank(candidates, query_embedding, top_k, lambda)
    │   Greedy MMR loop:
    │     score_i = lambda × sim(query, cand_i)
    │              − (1−lambda) × max_j∈selected sim(cand_i, selected_j)
    │   lambda<1.0 → relevance uses pure query cosine similarity
    │                (may differ from recall, which blends cosine, trust, recency)
    │   lambda>=1.0 → short-circuits to truncated recall order
    │   lambda=0.0 → maximum diversity
    │
    ▼
Vec<Memory>  (deduplicated, top_k results)
```

---

## SQLite Schema

The block below is copied from `const SCHEMA` in `src/store.rs` (older databases are
upgraded in place by `ensure_quality_columns`, which adds any missing column).

```sql
CREATE TABLE IF NOT EXISTS memories (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace   TEXT    NOT NULL DEFAULT 'default',
    content     TEXT    NOT NULL,
    embedding   BLOB    NOT NULL,
    created_at  INTEGER NOT NULL DEFAULT (strftime('%s', 'now')),
    importance_base REAL NOT NULL DEFAULT 0.5,
    confidence REAL NOT NULL DEFAULT 0.5 CHECK(confidence BETWEEN 0.0 AND 1.0),
    novelty REAL NOT NULL DEFAULT 0.5 CHECK(novelty BETWEEN 0.0 AND 1.0),
    actionability REAL NOT NULL DEFAULT 0.5,
    evidence REAL NOT NULL DEFAULT 0.5,
    consequence REAL NOT NULL DEFAULT 0.5,
    reusability REAL NOT NULL DEFAULT 0.5,
    source_kind TEXT NOT NULL DEFAULT 'agent',
    store_state TEXT NOT NULL DEFAULT 'active',
    reinforcement_count INTEGER NOT NULL DEFAULT 0,
    last_accessed_at INTEGER,
    superseded_by INTEGER,
    contradiction_group TEXT,
    archived INTEGER NOT NULL DEFAULT 0 CHECK(archived IN (0, 1)),
    effective_weight REAL NOT NULL DEFAULT 1.0,
    fingerprint TEXT NOT NULL DEFAULT '',
    claim_key TEXT,
    claim_value TEXT,
    failure_count INTEGER NOT NULL DEFAULT 0,
    trust_ema     REAL CHECK(trust_ema IS NULL OR trust_ema BETWEEN 0.0 AND 1.0),
    trust_variance REAL NOT NULL DEFAULT 0.0,
    trust_samples INTEGER NOT NULL DEFAULT 0,
    trust_last_session_id TEXT,
    ingestion_driver TEXT,
    last_used_at  INTEGER,
    archived_at   INTEGER
);
CREATE INDEX IF NOT EXISTS idx_memories_created_at
    ON memories (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_memories_claim_key
    ON memories (claim_key);
CREATE INDEX IF NOT EXISTS idx_memories_store_state
    ON memories (store_state, archived, superseded_by);
CREATE INDEX IF NOT EXISTS idx_memories_namespace
    ON memories (namespace, archived, superseded_by);
```

**CHECK constraints** are enforced at the SQLite level on `confidence`, `novelty`, `archived` and `trust_ema`. Application code additionally clamps values before every INSERT/UPDATE to prevent the constraint from ever being triggered by normal use.

**Storage estimate:** Each memory chunk costs:
- ~100–600 bytes for `content` (128 words average)
- 1,536 bytes for the `embedding` BLOB (384 × 4 bytes)
- ~80 bytes overhead (id, namespace, fingerprint, timestamps, trust columns, index entries)

Total ≈ **2 KB per chunk** on average. A database with 10,000 chunks ≈ **20 MB**.

---

## Trust Model

### Trust is a Beta posterior over attributed feedback

```
trust       = (2 + s) / (4 + s + f)       s = reinforcement_count, f = failure_count
uncertainty = 4 / (4 + s + f)
```

A prior of four pseudo-observations at 0.5. Trust does not depend on any ingest-time
score, so every admitted memory starts at exactly `0.5`. These constants are heuristic
defaults, not validated. The legacy `trust_ema`, `confidence`-weighted and
`cold_start_weight` machinery is gone; the `trust_ema` column is kept only for
snapshot compatibility and is no longer updated.

### Time decay

Displayed trust regresses toward the prior as feedback evidence ages:

```
trust_t = 0.5 + (trust - 0.5) * exp(-decay_rate * days_since_last_feedback)
```

Default `decay_rate: 0.01` (half-life about 69 days); `0.0` disables it. The clock is
`last_accessed_at`, which only feedback (and insert) writes, so merely being recalled
does not keep a memory fresh. Recall still records `last_used_at`.

### States and exposure

`store_state`: `trial` and `active` are live; `shadow`, `probationary` and `quarantined`
are hidden from default recall. Transitions use integer rules on `(s, f)` and are written
in the same immediate transaction as the feedback update:

| Transition | Rule |
|---|---|
| `trial -> active` | `3s >= 8 + 7f` (trust >= 0.70) |
| live `-> quarantined` | `2f > 3s + 2` (trust < 0.40) |
| `shadow -> live` | ingest-time corroboration (`QualityGate` only), via `Store::promote_shadow` |
| `probationary -> live` | `Store::promote_shadow` (no automatic caller) |
| `quarantined -> live` | operator `unquarantine` (Rust, Python, CLI, admin-gated MCP `memoire_unquarantine`), which clears `failure_count` |

Default recall returns at most `ScoringConfig::trial_cap` (default 1) unverified
(`s + f == 0`) rows; with no feedback history that bounds a default recall to one result.
Each result carries `exposure`: `follow`, `hint`, `trial`, `hidden` or `plain`. `follow`
is judged on the same decayed `trust` the result carries (`trust + 1e-6 >= 0.70`, matching
the Python `MemoryPolicy`), whereas `store_state` uses the raw counts. A fresh `s = 3, f = 0`
row is `active` / `follow`; with no new feedback it becomes `active` / `hint` after about
7 days at the default decay.
Migration `user_version` 2 -> 3 (`migrations/v3.sql`) re-derives live states from the
stored counts; legacy penalties decremented `reinforcement_count`, so that backfill is
approximate.

### Feedback idempotency

Migration `user_version` 3 -> 4 (`migrations/v4.sql`) adds `feedback_events`:

```
feedback_events(id, namespace, memory_id -> memories.id ON DELETE CASCADE,
                kind IN ('success', 'failure'), event_key, created_at,
                UNIQUE (namespace, memory_id, kind, event_key))
```

A non-blank `session_id` (reinforcement, `kind = 'success'`) or `event_id` (penalty,
`kind = 'failure'`) is claimed with `INSERT OR IGNORE` inside the same immediate transaction
as the counter update, so a repeat is refused even when other keys arrived in between.
Calls without a key (or with a blank one) are not recorded and never deduplicated across
calls; repeated ids inside one `penalize_if_used` call count once. The v3 guard remembered
only the last reinforcing session, so `s1, s2, s1` counted three votes. The migration
back-fills each memory's `trust_last_session_id` as a `success` event, which keeps that
guarantee; older history was never stored. Events are removed with their memory
(`forget`, `clear`, maintenance pruning) and are not part of `export_namespace`; an import
re-ingests content as new rows, so imported memories start with no events.

---

## Embedding Layer

### Model: `all-MiniLM-L6-v2`

| Property | Value |
|---|---|
| Dimensions | 384 |
| Max tokens | 256 (word-piece) |
| Model size | ~87 MiB (ONNX format) |
| Inference | CPU-only |
| License | Apache 2.0 |

The chunker's default chunk size of 128 words (~180 word-piece tokens on average) keeps typical prose chunks within the 256-token limit. Code chunks are not sized by words.

### Why fastembed?

`fastembed` was chosen over raw `candle` or `ort` because:

1. **Zero configuration** — model download, tokenisation, mean pooling, and L2 normalisation are all handled internally.
2. **Prebuilt ONNX Runtime** — no system ONNX library is required; the `ort` crate downloads and statically links a prebuilt runtime at build time (needs network, or `ORT_LIB_LOCATION`). Do not enable `ort`'s `load-dynamic` or `copy-dylibs` features (see `CHANGELOG.md`). The embedding **model** is downloaded on first use (about 87 MiB); cache directory precedence is `$HF_HOME`, else `$FASTEMBED_CACHE_DIR`, else `./.fastembed_cache` relative to the current working directory.
3. **Batch inference** — `embed(Vec<String>)` runs the full batch in a single ONNX call.
4. **Pinned version** — `fastembed` is pinned to `=5.13.2`; upgrades are deliberate.

### Shared default session

`Memoire::new`, `new_ns`, `in_memory` and `in_memory_ns` use one process-wide ONNX session
(`embedder::default_embedder_with_generation`). The cache key is `(FASTEMBED_CACHE_DIR, HF_HOME)`;
if either changes, the next construction loads a new session, and existing handles keep the one
they hold. The cached session stays loaded until the process exits, even after every handle is
dropped. Concurrent first callers wait for one load, and a failed load is not cached. The
process-wide embedder and prototype cache locks recover from poisoning, so a panicking load does
not block later construction. (`Store` locks do not: a poisoned one returns `LockPoisoned`.)

Scoring prototypes are computed once per session generation and cloned into each handle. A
neutral fallback after an embedder error is not cached.

`new_with_embedder(Box<dyn EmbedProvider>)` and the `*_with_shared_embedder(Arc<dyn EmbedProvider>)`
constructors never touch the default cache; the latter let callers share their own provider.
The optional reranker is not shared by this cache.

---

## Similarity Search

Retrieval uses a hybrid path. Below `hnsw_threshold` (configurable via `ScoringConfig`,
default 500 in `quality.rs`), recall performs a linear scan over all stored embeddings.
Above the threshold, an HNSW approximate nearest neighbor index is used. The HNSW
index is rebuilt lazily when dirty. The linear scan path is exact; the HNSW path is
approximate; no tuning parameters are exposed (`instant_distance::Builder::default()`).

### Path selection

| Condition | Path | Characteristics |
|---|---|---|
| `store_size < hnsw_threshold` (< 500) | Linear scan over in-memory embedding cache | Exact, O(n), zero index overhead |
| `store_size >= hnsw_threshold` (≥ 500) | HNSW ANN index (instant-distance) | Approximate, O(log n), rebuilt lazily on dirty flag |

For the primary use case — a developer's personal coding history — the memory store
commonly stays below the 500-chunk threshold, giving exact results with no index cost.
Above 500 chunks, the HNSW index activates automatically. The index is backed by the
in-memory embedding cache and rebuilt lazily after any insert or archive operation that
sets the `hnsw_dirty` flag, and after an external write drops the cache. Rows with feedback
(`s + f >= 1`) are pooled separately and scanned exactly on both paths.

---

## Cosine Similarity Implementation

```rust
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot:    f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 { return 0.0; }
    dot / (norm_a * norm_b)
}
```

Because fastembed L2-normalises embeddings before returning them, `norm_a ≈ norm_b ≈ 1.0`. The division is essentially free and the dot product **is** the cosine similarity. The normalisation guard is kept for correctness.

The LLVM auto-vectoriser (enabled by `opt-level = 3`) may vectorise the inner loop, but only with the instruction sets the build target guarantees: on a default x86_64 build that is the SSE2 baseline. `.cargo/config.toml` deliberately does not enable `+avx2,+fma`, because release binaries and wheels must run on any x86_64 CPU. AVX2/FMA code is only produced if you build yourself with something like `RUSTFLAGS="-C target-cpu=native"`.

---

## Chunking Strategy

### Prose mode (sliding-window)

The original chunker is unchanged:

```
Input: [w0 w1 w2 ... w127 | w108 w109 ... w235 | w216 ...]
                      ↑ overlap (20 words)
```

Key properties:
- **Word boundaries only** — no mid-word splits, preserving tokeniser quality
- **At least one chunk always returned** for non-empty input
- **Overlap preserves context** — a sentence straddling a boundary appears in both adjacent chunks

### Code mode

`ChunkerMode::Code(lang)` parses the input with tree-sitter (Python, Rust, JavaScript,
TypeScript) and **partitions the source by byte range**. The tree is used only to choose cut
points; the chunks are consecutive slices between them, so every byte of the input lands in a
chunk. No node kind can cause content to be skipped.

- **Units.** A node of one of these kinds starts a new chunk: `function_definition`,
  `class_definition`, `decorated_definition`, `function_item`, `impl_item`, `struct_item`,
  `enum_item`, `trait_item`, `mod_item`, `function_declaration`, `class_declaration`,
  `method_definition`. At the top level so do `export_statement`, `arrow_function`,
  `lexical_declaration`, `variable_declaration`, `variable_declarator` and
  `expression_statement`. A unit takes the comments, attributes and decorators directly above it
  (no blank line between) and a comment trailing on its last line. `export` and decorator
  wrappers are not separated from what they wrap.
- **Everything else** (imports, `use`, `type`, `const`, `interface`, free comments, `ERROR`
  nodes, text between nodes) stays in the slices between units, so it forms its own chunks.
- **Oversized nodes.** A node longer than `chunk_size × 3` bytes (384 by default) is searched
  for nested definitions (for example methods of an `impl` or class), which become units. A slice
  still over the limit is packed by whole lines, then at whitespace, then at a character
  boundary. Nothing is truncated, so the start and end of a large function are both kept.
  Later pieces do not repeat the signature.
- **Tidying.** Only leading blank lines and trailing whitespace are removed; indentation is
  kept. A piece with no letters or digits (a closing brace) is appended to the previous chunk,
  and a one-line block header (`impl Foo {`, `class Foo:`) is prepended to the next.

If the parser cannot be set up, or the language is unsupported, the regex chunker on declaration
prefixes is used instead. It is also the only code chunker on `wasm32`. It splits at line
boundaries and drops nothing.

### Auto mode (default)

`ChunkerMode::Auto` splits the input into ordered spans:

- **Prose span:** text outside any fence goes to the sliding-window chunker.
- **Code span:** the body of a fence goes to the code chunker. A fence opens on a line that
  starts with three or more backticks and has no further backtick (so ```` ```inline``` ```` is
  prose) and closes on a line of at least as many backticks. The language comes from the first
  word of the info string: `python` / `py`, `rust` / `rs`, `javascript` / `js` / `jsx`,
  `typescript` / `ts`, `tsx`. Any other or missing tag uses the regex chunker.
- **Fence lines** are not stored. An info string with more than a bare tag
  (`python title=db.py`, `rust,no_run`) is kept as the first line of the span's first chunk.
- **Edge cases:** an empty fence adds nothing; a fence with a tag that is never closed runs to
  the end of the input; an unclosed fence with no tag is treated as prose, marker line included.
- **No fence in the input:** the result is identical to `ChunkerMode::Prose`.

The invariant is that no non-whitespace content other than fence markers is dropped. It is
covered by unit tests in `src/chunker.rs`, an end-to-end `remember()` / `recall()` test in
`tests/integration_test.rs`. Because each span is chunked on its own, a note that mixes a lesson and an example is stored as
several rows (see README Known Limitation 8).

---

## Thread Safety and Cross-Process Coherence

`Store` holds an `r2d2_sqlite` pool (at most 20 connections, `min_idle(Some(0))`, so they are
opened only on demand), a `RwLock<StoreInner>` for the in-memory caches (embeddings, hidden and
verified ids, fingerprints, HNSW index), and, for file databases, one dedicated **monitor
connection** behind a mutex.

**Reads** of SQLite use pooled connections; cache scans take a shared read lock.

**Writes** on file databases go through the monitor connection while holding its mutex, so one
handle's writes are serialized:

- `with_write_connection` runs the write, then patches the caches under the same lock, in commit
  order. If another connection committed around the write, or the write failed, the caches are
  dropped instead and reloaded lazily. `last_used_at` updates from `Store::search` are batched in
  500-id chunks inside a `BEGIN IMMEDIATE` transaction via `with_write_connection`. (The former
  `with_metadata_write_connection` helper was removed.)
- `resolve_contradictions_detailed` is the exception: it skips `superseded`, `quarantined`,
  `probationary`, and `rejected` target rows, scans and writes on a pooled connection while holding
  the cache write lock (evaluating all rivals before mutating state), patches the cache entries for
  quarantined/superseded losers, and calls `after_unmonitored_write()` to re-baseline the monitor
  and invalidate caches on error or external writes.

**External writes.** `Store` reads `PRAGMA data_version` on the monitor connection before an
operation that relies on cached or stored state, and again around its own writes. SQLite changes
that value when *another* connection commits (another process, another handle in this process, or
raw SQL). On a change, the handle drops all its caches and reloads them on demand. This is what lets a long-lived handle see other processes' writes. It is deliberately
coarse: any commit counts, including one in another namespace or a `last_used_at` update made by
another handle's recall, so handles that share a busy file reload often. No benchmark of that
cost is recorded.

`:memory:` stores have a single pooled connection and no monitor, since no other connection can
see the database.

**Embedding** is serialized by a mutex inside the embedder. Handles that share the default session
therefore also share that lock.

**Python.** `PyMemoire` wraps `Arc<Mutex<Memoire>>`. Calls on one instance run one at a time, with
the GIL released (`Python::allow_threads`) while the engine works.

```rust
// A Memoire can be shared between threads with Arc
let m = Arc::new(Memoire::new("agent.db")?);

let m1 = Arc::clone(&m);
let m2 = Arc::clone(&m);

std::thread::spawn(move || { let _ = m1.recall("query", 5); });
std::thread::spawn(move || { let _ = m2.recall("other", 5); });
```

SQLite's WAL mode allows one writer and multiple readers to proceed concurrently at the database level.

---

## FFI Design

All data crosses the FFI boundary as:

- **Inputs:** null-terminated UTF-8 `*const c_char` (standard C strings)
- **Outputs:** heap-allocated null-terminated JSON `*mut c_char` (for recall results)
- **Scalars:** `c_int`, `c_longlong` for counts and ids

### Why JSON for recall results?

Returning a `*mut RecallResult` struct requires the caller to match exact struct layout, know array length separately, and call a separate free function per element. JSON + a single `memoire_free_string` is simpler to consume from Python, Node, Go, Ruby, etc. The serialisation cost is negligible compared to embedding inference.

### Memory ownership contract

```
memoire_new()                   → caller owns handle, must call memoire_free()
memoire_new_ns()                → caller owns handle, must call memoire_free()
memoire_recall()                → caller owns returned string, must call memoire_free_string()
memoire_remember()              → no heap allocation returned
memoire_forget()                → no heap allocation returned
memoire_reinforce_if_used()     → no heap allocation returned
memoire_penalize_if_used()      → no heap allocation returned
memoire_resolve_contradictions()→ no heap allocation returned
memoire_count()                 → no heap allocation returned
memoire_clear()                 → no heap allocation returned
memoire_free_string()           → transfers string back to Rust for deallocation
```

---

## HTTP API Server

`src/bin/memoire_server.rs` is an **experimental, local-only** Axum binary (`memoire-server`) that exposes the library over HTTP for the dashboard. It binds `127.0.0.1` only. Authentication, `Host`/`Origin` checks, the `MEMOIRE_ALLOWED_PATHS` sandbox and the admin gate are described in [`SECURITY.md`](../SECURITY.md).

```
GET  /health
POST /remember   { "db": "...", "ns": "...", "text": "..." }
POST /recall     { "db": "...", "ns": "...", "query": "...", "k": 5 }
POST /reinforce  { "db": "...", "ns": "...", "id": 1, ... }
POST /penalize   { "db": "...", "ns": "...", "ids": [...], ... }
POST /forget     { "db": "...", "ns": "...", "id": 1 }
POST /clear      { "db": "...", "ns": "..." }                       (admin-gated)
POST /import     { "db": "...", "ns": "...", "snapshot": {...}, "preserve_trust": false }
GET  /info       ?db=...&ns=...
GET  /export     ?db=...&ns=...
```

The server keeps an `Arc<Mutex<HashMap<(PathBuf, String), Arc<Memoire>>>>` cache keyed by (canonical database path, namespace), bounded to 16 open instances, so each pair has one long-lived instance and no per-request model load. The instances share the default embedding session.

Default port: `6779`. Override with `MEMOIRE_SERVER_PORT`.

---

## Namespace Isolation

All SQL reads and writes are scoped to a `namespace` partition column. Data written in one namespace is completely invisible to any query in another namespace on the same file.

Namespace isolation is enforced at every entry point:
- Rust API (`new_ns`)
- C FFI (`memoire_new_ns`)
- PyO3 Python binding (`Memoire(db, namespace=...)`)
- MCP server (all tools accept `namespace: str = "default"`)
- HTTP API server (all endpoints accept `"ns"` field)
- Dashboard (passes namespace through to server)

The MCP server instance cache key is `(db_path, namespace)` — different namespaces on the same database get separate `Memoire` instances with no state leakage.

---

## Python Adapters and MCP Server

**Adapters** (`memoire_engine.adapters`). `MemoireRetriever` (LangChain) and `MemoireIndex`
(LlamaIndex) each open one handle on first use and reuse it from any number of threads. A changed
`db_path` or `namespace` opens the new handle and retires the old one, which is closed by the last
call still using it. `close()` or a `with` block releases the handle without waiting for running
calls; a later call reopens it. Garbage collection also closes it, and a copied adapter gets its
own handle. On Windows, close before deleting or moving the database file.

**MCP server** (`mcp-server/memoire_mcp/server.py`). It caches one `Memoire` per
`(db_path, namespace)` for the life of the process, with a per-key lock; all of them share the
default embedding session. Blocking engine calls run on worker threads. It lists 14 standard
tools, plus `memoire_clear`, `memoire_import` and `memoire_unquarantine` when
`MEMOIRE_ENABLE_ADMIN_TOOLS` is set. `memoire_health` also reports `server_version` and
`engine_version`. `memoire_export(include_quarantined=True)` calls `export_namespace_full()` (or
returns `unsupported_by_engine` without silent fallback on older engines). `memoire_unquarantine`
restores one quarantined memory and clears its failure count; it does not create a missing
database. Restoring the loser of a contradiction leaves both memories live.

---

## NLI Contradiction Detection (P3.3)

`resolve_contradictions_for_id` (`src/store.rs`) is called after every `remember()` for each new chunk. When `ScoringConfig::contradiction_mode` is `Nli` (default), candidates are compared with `NliChecker` (`src/quality.rs`) against existing `trial`/`active`/`shadow`, non-archived rows in the same namespace.

### Step 1 — Cosine gate
Pairs with cosine similarity below `nli_cosine_threshold` (default 0.80) are treated as different topics and skipped.

### Step 2 — Classification
- **ONNX NLI model supplied** (`Memoire::with_nli_model(path)` → `OnnxNliChecker`, labels read from the model's `config.json` `id2label`): its label is **authoritative**.
- **No ONNX model, or ONNX inference returned an error**: lexical fallback (`NliChecker::lexical_label`). `detect_polarity()` classifies each text as `Affirmative`, `Negative` or `Neutral` with a small keyword lexicon; only `Affirmative`/`Negative` pairs can be labelled `Contradiction`, and only when `negation_asymmetry(a, b)` is at least 1, i.e. some negation term appears in exactly one of the texts. Opposing polarity without that asymmetry is `Neutral`. Polarity and asymmetry share one negation lexicon (`NEGATIVE_TERMS`, plus `not` / `no` for asymmetry only). Matching is on whole tokens after lowercasing and trimming punctuation from each token, so `disabled.` matches.

Neutral-polarity target memories are skipped only when no ONNX NLI model is attached
(`NliChecker::has_model()` is false); when an ONNX NLI model is attached, neutral targets are
evaluated by it. Targets that are `superseded` or in `quarantined`, `probationary`, or `rejected`
state are skipped with a structured `skipped_reason`. There is no automated test that runs a real
MNLI model.

### Resolution
`quality::should_supersede(incoming_gravity, existing_gravity, incoming_is_newer)`: the side with the larger unbounded `compute_gravity_radius` (undecayed `posterior_trust`, `reinforcement_count`, age) wins, and a tie goes to the newer memory. All rivals are evaluated before mutating state so a losing target never leaves a weaker row superseded by a dead id. Ingest importance plays no part: it is a weighted centroid cosine that rarely exceeds 0.5, so the earlier rule (`importance_base > 0.50 + 0.40 x gravity`) made every newcomer lose, even against an incumbent with no evidence. The loser is hidden in one of two ways, chosen by `NliChecker::check_with_source`: a verdict from an installed ONNX model (`NliSource::Onnx`) **archives** it (`archived = 1`, `archived_at` recorded, `superseded_by` set to the winner's id, removed from the in-memory embedding cache; maintenance deletes archived rows 7 days after archival); a verdict from the lexical fallback (`NliSource::Lexical`) or from the `Legacy` polarity gate only **quarantines** it (`store_state = 'quarantined'`, cache entry marked hidden, still stored, recoverable with `unquarantine`), so contradiction resolution itself never deletes a memory on a heuristic verdict. (Maintenance pruning does not delete such a row from the `0.2.1` tree on: its 30-day rule skips `store_state = 'quarantined'`, see "Background Maintenance Scheduler" below. In `0.2.0` and earlier that rule did not look at `store_state` and could delete it.)

`ScoringConfig::contradiction_mode` selects `Nli` (default), `Legacy` (cosine + stored polarity only) or `Off` (this step is skipped entirely).

---

## Export / Import (P3.2)

`export_namespace()` serialises non-archived, non-quarantined memories in the current namespace
to a `memoire_export_version: 1` JSON snapshot. `export_namespace_full()` (Option A `v1` scope)
keeps `memoire_export_version: 1` and additionally includes non-archived `quarantined` rows,
`failure_count`, `store_state`, and `source_kind`. Both exclude archived/superseded history,
`feedback_events`, `prototype_checkpoints`, and internal/decay/session/variance fields
(`last_accessed_at`, `trust_variance`, `trust_samples`, `trust_last_session_id`, `last_used_at`,
`ingestion_driver`):

```json
{
  "memoire_export_version": 1,
  "namespace": "billing-agent",
  "exported_at": 1718000000,
  "include_quarantined": false,
  "memories": [
    { "content": "...", "trust_ema": 0.62, "reinforcement_count": 3, "failure_count": 0, ... }
  ]
}
```

Embeddings and raw IDs are **never exported** — they are recomputed on import. `import_namespace()`
calls `remember()` on each content string (which re-embeds, deduplicates, and runs quality
scoring). By default (`ImportTrust::Reset`; Python `preserve_trust=False`; CLI without
`--preserve-trust`) that is all: snapshot metadata is ignored, so a hostile snapshot cannot inject
trust. With explicit opt-in (`ImportTrust::PreserveBounded`), `import_namespace_with()` routes
through `ingest_with_source(..., skip_corroboration=true, defer_contradictions=true, Some(&imported_meta))`
and `Store::insert_with_quality_if_new_imported()`, applying clamped `trust_ema`,
`reinforcement_count`, `failure_count`, `importance_base`, `confidence`, and `created_at`
atomically at insert time. `corroborate_shadow` is skipped, `"active"` / `"trial"` snapshot claims
are rejected, and `resolve_imported_state()` keeps `"rejected"` / `"quarantined"` rows in place
while transitioning `QualityGate` `"shadow"` / `"probationary"` rows to `"quarantined"` when counts
imply quarantine or the snapshot marks them quarantined. Contradiction checks are deferred until
after the entry's chunks commit (running only for `"active"`, `"trial"`, or `"shadow"` rows). The
MCP `memoire_import` tool never preserves trust.

---

## WASM Target (P3.4)

On `wasm32-unknown-unknown`, the following modules are excluded via `#[cfg(not(target_arch = "wasm32"))]`:

- `embedder` (requires ONNX Runtime)
- `store` (requires rusqlite)
- `ffi` (native C ABI)
- `py_ffi` (PyO3)
- The `Memoire` struct and all its methods

The `quality` and `chunker` modules compile for `wasm32`. On wasm32 the `tree-sitter` AST chunking is not built (`cfg(not(target_arch = "wasm32"))`), so `chunk_code_ast` falls back to the regex-based code chunker there. `quality::now_ts()` returns `0` on `wasm32-unknown-unknown` (no longer calls `SystemTime::now()` or panics). This target remains **postponed**; CI only compile-checks it. WASM re-exports available:

```rust
pub use quality::{NliChecker, NliLabel, ScoringConfig, detect_polarity, cosine_similarity};
```

Build:
```bash
cargo build --target wasm32-unknown-unknown --no-default-features --features wasm
```

---

## Background Maintenance Scheduler (Component 6)

Memoire includes an asynchronous background maintenance scheduler that cleans up and handles other routine tasks. It does not rebuild the HNSW index itself: `maintenance_pass` archives superseded rows and deletes aged ones, and removing a row from the embedding cache sets `hnsw_dirty`, so the index is rebuilt lazily by the next HNSW-backed search.
- **Opt-in**: nothing runs unless the caller starts it (Rust or Python `start_background_maintenance`) or calls `maintenance_pass()` from Rust. The MCP server does not.
- **Scheduler Actions**: Runs `Store::maintenance_pass()` automatically.
- **What it deletes**, in this namespace: archived rows more than 7 days after *archival* (`COALESCE(archived_at, created_at)`); and live rows more than 30 days old with `reinforcement_count = 0` and `importance_base < 0.12` that are not `store_state = 'quarantined'` (and are not superseded). Quarantined rows are hidden but recoverable with `unquarantine`, so this rule leaves them alone (since `0.2.1`; `0.2.0` and earlier did not check `store_state` and deleted them). The rule does not check `failure_count`, and rows in other states (`trial`, `shadow`, `probationary`, `active`) are pruned as before. The first rule (archived rows) does not look at `store_state` either.
- **Triggers**: Supports both time-based (e.g. run every `interval_secs` seconds) and count-based triggers (e.g. run when insertion counter reaches `threshold` inserts).
- **Wiring**: `Memoire::start_background_maintenance` starts the watchers in `src/background.rs`: the interval scheduler (`spawn_maintenance_scheduler`), the insert-count watcher (`spawn_count_watcher`) and a reinforcement watcher that triggers `recompute_prototypes` every 100 reinforcements. It uses the ambient Tokio runtime if one exists, otherwise a private one-worker runtime. `Drop for Memoire` aborts every watcher handle and shuts down the owned runtime if there is one.

---

## Prototype Recomputation (Component 7)

- **Purpose**: Over time, as embedding models evolve or are fine-tuned, the original scoring prototype centroids can drift.
- **Action**: `recompute_prototypes()` re-embeds the 15 fixed prototype sentences (covering consequence, actionability, and reusability dimensions) using the current embedder. This updates only this handle's `prototypes` in place (other handles keep their own copy), keeping quality scoring aligned with the handle's embedding space. The exemplar list deliberately avoids benchmark-task rules (the former "Always use Decimal ..." exemplar was replaced); some exemplars still touch payments, hashing, parameterized queries and input validation, so any evaluation task in those domains should report its cosine to the exemplars.

---

## Recall Attribution and Explanation (Component 8)

- **Method**: `recall_explained(query, top_k)` returns a list of `RecallAttribution` structs.
- **Fields**:
  - `memory`: The retrieved memory chunk.
  - `semantic_score`: Pure query cosine similarity (`raw_cos`).
  - `trust`: Decayed Beta-posterior trust.
  - `uncertainty`: The memory's uncertainty rating.
  - `effective_weight`: Weight derived from importance, age and reinforcement count; not part of search ranking.
  - `rank_score`: The actual retrieval ranking score (`memory.score` = `0.75*cosine + 0.20*trust + 0.05*recency_bonus`).
  - `reasons`: Human-readable tags describing why the memory was retrieved/ranked this way (e.g., "high semantic relevance", "hint-level trust", "high uncertainty").

