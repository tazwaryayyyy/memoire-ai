# Memoire

> Local-first semantic memory engine and MCP server for AI coding agents.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Build](https://github.com/tazwaryayyyy/memoire-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/tazwaryayyyy/memoire-ai/actions)

> **Status: alpha. `0.2.1` is the latest published release** (2026-12-18, tag `v0.2.1`), on [PyPI (`memoire-engine` / `memoire-mcp`)](https://pypi.org/project/memoire-mcp/), [crates.io (`memoire-engine`)](https://crates.io/crates/memoire-engine), and the [Official MCP Registry](https://registry.modelcontextprotocol.io/). It supersedes `0.1.0` to `0.2.0`
> ([what changed](CHANGELOG.md); [provenance](docs/RELEASE.md#published-releases)).
> **`0.2.2` is prepared in this source tree and is not yet published.**
> Prebuilt Python wheels cover Linux `x86_64` (`manylinux_2_28`), macOS `arm64`, and
> Windows `x86_64` only. The unrelated PyPI project `memoire` is a different package; do not
> install it expecting this one.
>
> The central idea (trust that rises or falls with task outcomes) is **not yet
> empirically validated**. A pre-registered held-out run (Step 8d) did not show an
> accuracy improvement: see [Evidence so far](#evidence-so-far) and
> [Known Limitations](#known-limitations).

Demo: [52s alpha overview](https://youtu.be/bFs3JKgCW0A) covering local SQLite storage, BLAKE3 deduplication, Beta trust updates, quarantine, and current benchmark limits (real `memoire-mcp` responses; scripted task outcomes).

Memoire stores short lessons from agent runs in a local SQLite file, retrieves them by
embedding similarity, and keeps a per-memory trust value that you can move up or down
by reporting whether a recalled lesson helped. Several agents or tools can share one
database through namespaces.

## Why

AI coding agents repeat mistakes across sessions:

```text
Task 1 -> use float for money -> tests fail
Task 2 -> use float for money again -> tests fail again
```

The intended loop:

```text
Task 1 fails  -> remember("Never use float for money. Use Decimal.")
Task 2 starts -> recall("billing precision") -> trust-gated context for the agent
Task 2 ends   -> reinforce_if_used(...) or penalize_if_used(...)
```

Whether this loop improves a real coding agent was tested end to end once (Step 8d: one
model, 8 held-out task families). The pre-registered primary comparison did not show an
improvement, so **no accuracy-improvement claim is made** (see
[Evidence so far](#evidence-so-far)). As of Step
8b-1 a fresh lesson enters as an unverified `trial` memory and is offered in a bounded
trial slot (see Trust and Policy and Known Limitations), verified by deterministic engine
tests only.

## What It Does

- **Storage**: SQLite (bundled via `rusqlite`), one local file, no hosted service.
- **Embeddings**: `all-MiniLM-L6-v2` (384-dim) via `fastembed` + ONNX Runtime, run
  locally on CPU. The model is downloaded on first use (see [Model cache](#model-cache-and-offline-use)).
- **Deduplication**: BLAKE3 fingerprints; exact-content duplicates are dropped.
- **Quality scoring at ingest**: three semantic features (actionability, consequence,
  reusability: cosine to fixed centroids) weighted `3/7`, `5/14`, `3/14`. `novelty` and
  `evidence` are still computed and stored as metadata but weigh 0. With the default
  `AdmissionMode::AdmitAll` the score does not gate exposure; `QualityGate` restores the
  `>= 0.50` live / else hidden `shadow` split. Because the weights now sum over centroid
  cosines only, realistic lessons often score below 0.50, so `QualityGate` needs its own
  calibration before use.
- **Trust**: a Beta posterior `(2 + s) / (4 + s + f)` over attributed reinforcements and
  failures, independent of ingest scores, time-regressed toward 0.5. Constants are hand-set.
- **Contradiction handling**: when a new memory is close to an existing one (cosine
  `>= 0.80`) and the two are judged contradictory, the loser is hidden: archived if an ONNX
  NLI model decided, quarantined (recoverable) if only the lexical heuristic did.
- **Shadow corroboration** (`AdmissionMode::QualityGate` only): a chunk that independently
  restates a hidden `shadow` row (cosine `>= 0.92`, no contradiction, from a different
  `remember` call) promotes that row to `trial` instead of inserting a duplicate, and the
  promoted id is returned. It records no reinforcement. Exact replays do not count.
- **MMR recall**, optional cross-encoder reranking, **namespaces**, JSON
  **export/import**.
- **Interfaces**: Rust library, Python SDK (PyO3), MCP server, CLI, C FFI,
  experimental local HTTP server.

## Support Matrix

| Component | Path | Status |
|---|---|---|
| Rust core (`memoire-engine`, lib name `memoire`) | `src/` | **Supported** (`crates.io` `0.2.1`) |
| Python SDK (`memoire-engine`, `import memoire_engine`) | `bindings/python/` | **Supported** (PyPI `0.2.1`: Linux `x86_64`, macOS `arm64`, Windows `x86_64`) |
| MCP server (`memoire-mcp`, `python -m memoire_mcp`) | `mcp-server/` | **Supported** (PyPI `0.2.1` & Official MCP Registry) |
| CLI (`memoire-cli`) | `src/bin/cli.rs` | Secondary: tested, built from source |
| C FFI (`libmemoire`, `include/memoire.h`) | `src/ffi.rs` | Secondary: header/ABI parity is tested; the Node and Go wrappers on top of it are not maintained. See [docs/FFI_GUIDE.md](docs/FFI_GUIDE.md) |
| HTTP server (`memoire-server`) | `src/bin/memoire_server.rs` | **Experimental, local-only** (loopback bind, no option to change it) |
| Dashboard (Next.js) | `dashboard/` | **Experimental, local-only** |
| Node.js binding | `bindings/node/` | **Unmaintained / postponed** |
| Go binding | `bindings/go/` | **Unmaintained / postponed** |
| WASM | `--features wasm` | Only the pure-Rust `quality` module and chunker build; no store or embedder; `quality::now_ts()` returns `0` on `wasm32-unknown-unknown` (no longer panics). **Postponed.** |

## Install

```bash
# MCP server (Python >= 3.10)
uvx memoire-mcp
# or: pip install memoire-mcp

# Python SDK
pip install memoire-engine    # import memoire_engine

# Rust library (library module name in Rust is `memoire`)
cargo add memoire-engine
```

These commands install `0.2.1`, the latest published release. Prebuilt PyPI wheels exist only
for Linux `x86_64` (`manylinux_2_28`), macOS `arm64`, and Windows `x86_64` (there is no
`memoire-engine` sdist on PyPI). Other platforms must build from source below.

## Build and Install (from source)

Requirements: `Rust >= 1.88` (`rust-version = "1.88"` in `Cargo.toml`) and a C linker (MSVC on
Windows). The maintainer's last full local verification used Rust 1.100.0 on Windows x86_64 (MSVC).
The build downloads a prebuilt ONNX Runtime (see [docs/RELEASE.md](docs/RELEASE.md)), so the
**build** needs network access unless `ORT_LIB_LOCATION` is set.

```bash
git clone https://github.com/tazwaryayyyy/memoire-ai
cd memoire-ai
cargo build --release
```

| Output | Path |
|---|---|
| CLI | `target/release/memoire-cli` (`.exe` on Windows) |
| HTTP server (experimental) | `target/release/memoire-server` |
| Shared library (Linux / macOS / Windows) | `target/release/libmemoire.so` / `libmemoire.dylib` / `memoire.dll` |

### Python SDK

Python >= 3.10, inside a virtualenv:

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install maturin
cd bindings/python
maturin develop --release
```

```python
from memoire_engine import Memoire, MemoryPolicy

with Memoire("agent.db", namespace="billing-agent") as m:
    m.remember("Never use float for money. Use Decimal for billing calculations.")
    memories = m.recall("billing precision", top_k=5)
    decisions = MemoryPolicy().evaluate(memories)
    context = MemoryPolicy().inject_context(decisions)
```

`remember()` and `remember_ids()` differ:

| Call | Returns |
|---|---|
| Python `Memoire.remember(text)` | `int`: number of chunks stored. `0` for duplicates or rejected chunks. |
| Python `Memoire.remember_ids(text)` | `list[int]`: ids of stored chunks (`[]` for duplicates or rejected chunks). Use this when you need ids for `reinforce_if_used` / `penalize_if_used`. |
| Rust `Memoire::remember(&str)` | `Result<Vec<i64>>` (ids) |
| C FFI `memoire_remember` | `int` (`>= 0`, `-1` on error) |

### Rust

Published on crates.io as `memoire-engine` (`0.2.1`; `cargo add memoire-engine`). The library
target is named `memoire`:

```rust
use memoire::Memoire;

let m = Memoire::new("agent.db")?;
let ids = m.remember("Never use float for money. Use Decimal for billing calculations.")?;

let memories = m.recall("billing precision", 5)?;
for mem in &memories {
    println!("[score={:.3} trust={:.3} state={}] {}", mem.score, mem.trust, mem.state, mem.content);
}

if let Some(top) = memories.first() {
    m.reinforce_if_used(top.id, "Implemented billing with Decimal.", true)?;
}
```

### CLI

Global flags (`--db`, `--ns`/`--namespace`) must come **before** the subcommand; unknown
or misplaced flags are rejected. `--top` is bounded to `1..=1000`.

```bash
memoire-cli --db agent.db remember "Never use float for money."
memoire-cli --db agent.db recall "billing precision" --top 3
memoire-cli --db agent.db --ns billing-agent export --output billing.json
memoire-cli --db agent.db --ns billing-agent import billing.json            # content only, trust reset
memoire-cli --db agent.db --ns billing-agent import billing.json --preserve-trust  # only for your own exports
```

## Model Cache and Offline Use

The default embedder (`all-MiniLM-L6-v2`, about 87 MiB, roughly 91 MB) is **downloaded from Hugging Face
on first use**. Memoire is therefore **not offline on a cold start**; it needs no
network once the model is cached.

Cache location is decided by the pinned `fastembed` (`=5.13.2`) crate, in this order:

1. `$HF_HOME`, if set
2. else `$FASTEMBED_CACHE_DIR`, if set
3. else `./.fastembed_cache`, **relative to the current working directory**

So with neither variable set, every working directory (and every MCP workspace) gets its
own copy and its own download. Set `FASTEMBED_CACHE_DIR` or `HF_HOME` to share one cache.

`memoire-cli cache-models` constructs the default embedder once, which populates that
cache. It does not fetch the optional reranker (`BAAI/bge-reranker-base`, downloaded when
`with_reranker()` / `recall_reranked` is first used) or an NLI model (you supply the
ONNX file path yourself via `with_nli_model`).

## Trust and Policy

Each recalled `Memory` carries `score`, `trust`, `uncertainty`, `state` and `exposure`.
States: `trial` and `active` are live; `shadow`, `probationary` and `quarantined` are
hidden from default recall. `exposure` is `follow` (the returned, time-decayed `trust` is
>= 0.70, the same test `MemoryPolicy` applies), `hint`, `trial` (no feedback yet), `hidden`,
or `plain` (`recall_plain`).

- `score` (ranking) = `0.75 * cosine + 0.20 * trust + 0.05 * recency_bonus`.
- `trust` is a Beta posterior over attributed feedback: `(2 + s) / (4 + s + f)` with
  `s = reinforcement_count` and `f = failure_count` (a prior of four pseudo-observations
  at 0.5), regressed toward 0.5 by `exp(-decay_rate * days_since_last_feedback)` (default
  `0.01`). `uncertainty = 4 / (4 + s + f)`. It does not depend on any ingest-time score:
  every new memory starts at exactly `0.5`.
- State transitions use integer rules on `(s, f)`: `trial -> active` when `3s >= 8 + 7f`
  (trust >= 0.70, e.g. three successes and no failures); any live state `-> quarantined`
  when `2f > 3s + 2` (trust < 0.40, e.g. two failures and no successes). Quarantined rows
  are excluded from default recall and from export, take no further feedback, and are
  restored by the operator with `unquarantine` (CLI: `memoire-cli unquarantine <ID>`; MCP:
  the admin-gated `memoire_unquarantine`), which clears their failure count.
- `state` and `exposure` can legitimately differ: `state` is derived from the raw counts and
  never decays, while `exposure` follows the decayed `trust`. Three successes and no failures
  is `active` / `follow` when fresh, but with no new feedback its trust falls below 0.70 after
  about 7 days at the default `decay_rate` and the memory is offered as `hint` (still
  `active`) until it is reinforced again.
- Feedback: `reinforce_if_used` requires text attribution (the memory's distinctive tokens
  contained in the output at `containment_threshold`, default 0.35, or cosine >= 0.75);
  `reinforce_declared` skips the text gate for callers that know which memories the agent
  used. Both count one vote per memory per session id, durably: a session that already
  voted is refused even after other sessions voted in between, and a missing or blank
  session id is never deduplicated. `penalize_if_used` records one failure per id (repeated
  ids in one call count once) and no longer rewrites `importance_base` or `confidence`.
  `failure_severity` is a gate, not a weight: any finite value > 0 is exactly one failure
  (`0.5` counts the same as `1.0`) and `<= 0`, NaN or infinity records nothing; fractional
  scaling is not supported. An optional `event_id` (Rust
  `penalize_if_used_with_event`, Python `event_id=`, MCP `memoire_penalize` /
  `memoire_batch_feedback`) makes a penalty idempotent per (memory, `event_id`): pass one id
  per failed outcome so a retry does not count twice, and never a per-process or
  per-conversation id. Without it every call counts.

These constants (the prior strength, the thresholds, `trial_cap`) are hand-chosen defaults,
not fitted or validated.

`memoire_engine.MemoryPolicy` turns `trust` into an action:

| Policy | FOLLOW | HINT | IGNORE |
|---|---|---|---|
| Default (`MemoryPolicy()`) | `trust >= 0.70` | `trust >= 0.40` | `trust < 0.40` |
| Strict (`MemoryPolicy(strict=True)`) | `trust >= 0.80` | `trust >= 0.50` | `trust < 0.50` |

`inject_context()` only emits text for FOLLOW and HINT decisions. The four thresholds are
defined once in Rust (`memoire::quality::{FOLLOW,HINT,STRICT_FOLLOW,STRICT_HINT}_THRESHOLD`)
and read from the native extension by `MemoryPolicy`
(`memoire_engine.policy_thresholds(strict=False)`) and the MCP server. Comparisons allow
`1e-6` of slack because a float32 trust of exactly `0.70` reaches Python as slightly
below `0.70`.

## Core API

### Rust

```rust
let mut m = Memoire::new("agent.db")?;

let ids       = m.remember("lesson text")?;                 // Vec<i64>
let results   = m.recall("query", 5)?;
let diverse   = m.recall_mmr("query", 5, 0.5)?;
let reranked  = m.recall_reranked("query", 5)?;             // needs .with_reranker()
let explained = m.recall_explained("query", 5)?;            // Vec<RecallAttribution>

m.reinforce_if_used(ids[0], "agent output", true)?;         // -> bool
m.penalize_if_used(&[ids[0]], 1.0)?;                        // -> Vec<PenaltyOutcome>
m.recompute_prototypes()?;
m.forget(ids[0])?;

// Runs maintenance_pass() every 300 s or after 10 inserts. Uses the ambient Tokio
// runtime if there is one, otherwise a private one-worker runtime. Stopped on Drop.
m.start_background_maintenance(300, 10);

let snapshot = m.export_namespace()?;
let target   = Memoire::new_ns("backup.db", "billing-agent")?;
target.import_namespace(&snapshot)?;   // ImportTrust::Reset by default
```

### Python

```python
with Memoire("agent.db") as m:
    n         = m.remember("lesson text")                   # int (chunk count)
    ids       = m.remember_ids("lesson text")               # list[int]
    memories  = m.recall("query", top_k=5)
    reranked  = m.recall_reranked("query", top_k=5)
    explained = m.recall_explained("query", top_k=5)
    report    = m.resolve_contradictions_detailed(memories[0].id)
    ok        = m.reinforce_if_used(memories[0].id, "output", True)
    outcomes  = m.penalize_if_used([memories[0].id], failure_severity=1.0)
    m.recompute_prototypes()
    m.start_background_maintenance(interval_secs=300, threshold=10)
    deleted   = m.forget(memories[0].id)
    snapshot  = m.export_namespace()
    full_snap = m.export_namespace_full()                   # includes quarantined rows
    m.import_namespace(snapshot)                            # preserve_trust=False by default
```

`recall_mmr(query, top_k=5, mmr_lambda=0.5)`, `recall_reranked(query, top_k=5)`,
`export_namespace_full()`, and `resolve_contradictions_detailed(memory_id)` are wrapped by the
high-level class. `recall_mmr` reranks the live candidates returned by default recall, so the
default `trial_cap` of `1` applies to them: with no feedback history it can return at most one
result. Pass `trial_cap=` to `Memoire(...)` to widen that. Inside `mmr_rerank`, relevance uses pure
query cosine similarity when `mmr_lambda < 1.0` (which may differ from `recall`'s blended cosine,
trust, and recency score); `mmr_lambda >= 1.0` currently returns the truncated `recall` order
directly. `recall(..., include_hidden=True)` returns hidden rows too, and
`reinforce_declared(memory_id, session_id=None)` records a success with no text gate.

Thread safety: one `Memoire` instance may be shared between threads. The native handle
serializes calls on it behind a mutex and releases the GIL while the engine works, so other
Python threads keep running; use separate instances for parallel calls. All default instances
in a process share one embedding model (`0.2.0`).

For C/FFI consumers: [docs/FFI_GUIDE.md](docs/FFI_GUIDE.md).

## Contradiction Detection

Run after each `remember()` for each new chunk, against live `trial`/`active` and hidden
`shadow` rows in the same namespace (`NliChecker` in `src/quality.rs`):

1. Cosine similarity `< nli_cosine_threshold` (default `0.80`) -> treated as unrelated.
2. If an ONNX NLI model was supplied (`Memoire::with_nli_model(path)`), its label is
   authoritative. Without one, or if inference errors, a lexical fallback is used: the two
   texts must have opposing polarity (from a small keyword lexicon) **and** at least one
   negation term (from the same lexicon, plus `not` / `no`) must appear in exactly one of
   them. Opposing polarity without that asymmetry is `Neutral`.
3. The side with more feedback evidence (`compute_gravity_radius`: posterior trust,
   reinforcement count, age) wins; between two unverified memories the newer one wins.
   Ingest importance is not consulted.
4. The loser is hidden. Only a model-backed verdict **archives** it (`archived = 1`,
   `archived_at` recorded, `superseded_by` set; maintenance deletes archived rows 7 days after
   archival via `COALESCE(archived_at, created_at)`). A lexical-only or `Legacy` verdict
   **quarantines** it instead: hidden from default recall, not deleted by this step, restored with
   `unquarantine` (CLI: `memoire-cli unquarantine <ID>`; MCP: `memoire_unquarantine`, admin-gated).
   Opt-in maintenance (`maintenance_pass`) leaves quarantined rows alone since `0.2.1`; in `0.2.0`
   and earlier its 30-day low-importance rule could delete them (see
   [Architecture](docs/ARCHITECTURE.md#background-maintenance-scheduler-component-6)). Restoring
   the loser does not resolve the contradiction: **both memories are then live**, until you
   `forget` one or a later check hides one again.

Caveats: the lexical fallback is a keyword heuristic and will produce false positives and
false negatives. Targets that are `superseded`, `quarantined`, `probationary`, or `rejected` are
skipped with a structured `skipped_reason`. Neutral-polarity target memories are evaluated when an
ONNX NLI model is attached (`NliChecker::has_model()`); they are skipped only when no ONNX NLI
model is attached. Terms are matched as whole tokens after lowercasing and stripping punctuation
around each token, so `disabled.` matches; multi-word terms such as `do not` must match a whole
run of tokens, so `do nothing` does not. The winner is decided by feedback evidence (rule 3
above), not by ingest importance. There is no automated test against a real NLI model in this
repository.

```rust
use memoire::quality::{ContradictionMode, ScoringConfig};
// Off: never supersede or archive. Legacy: cosine + stored polarity only. Nli: default.
let config = ScoringConfig { contradiction_mode: ContradictionMode::Off, ..ScoringConfig::default() };
let m = Memoire::new("agent.db")?.with_scoring_config(config);
```

## Namespaces

Namespaces partition one SQLite file; reads, writes, feedback (`reinforce_if_used`,
`penalize_if_used`), `forget`, `clear` and maintenance are scoped to the handle's
namespace:

```rust
let agent_a = Memoire::new_ns("shared.db", "agent-a")?;
let agent_b = Memoire::new_ns("shared.db", "agent-b")?;
agent_a.remember("JWT tokens expire after 15 minutes.")?;
assert!(agent_b.recall("JWT", 5)?.is_empty());
```

This is logical isolation inside one file, not a security boundary against someone who can
read the file. See [SECURITY.md](SECURITY.md).

## Export / Import

Snapshots use `memoire_export_version: 1` (JSON) containing `content` and metadata (`trust_ema`
(legacy, ignored), `reinforcement_count`, `failure_count`, `importance_base`, `confidence`,
`created_at`, `store_state`, `source_kind`). By default `export_namespace()` / `memoire_export()`
excludes quarantined rows. `export_namespace_full()` / `memoire_export(include_quarantined=True)`
(added in the `0.2.2` tree, Option A `v1` scope) additionally includes non-archived `quarantined`
rows and their `failure_count`, while still excluding archived/superseded history,
`feedback_events`, `prototype_checkpoints`, and internal/decay/session/variance fields
(`last_accessed_at`, `trust_variance`, `trust_samples`, `trust_last_session_id`, `last_used_at`,
`ingestion_driver`). Embeddings are recomputed on import.
**By default, import keeps only `content` and resets trust** (`ImportTrust::Reset`,
`preserve_trust=False`, no `--preserve-trust`). With explicit opt-in (`ImportTrust::PreserveBounded`),
the `0.2.2` tree applies bounded metadata atomically at insert time (via `ingest_with_source`,
skipping `corroborate_shadow`), preserves `failure_count` and `"quarantined"` snapshot state,
rejects `"active"` / `"trial"` snapshot claims, transitions `QualityGate` `"shadow"` /
`"probationary"` rows to `"quarantined"` when warranted, and defers contradiction checks until
after the entry's chunks commit. "Bounded" does not mean "verified", so use opt-in only for
snapshots you exported.

## MCP Server

Source checkout, from the repository root. Details and the full environment in
[mcp-server/README.md](mcp-server/README.md):

```bash
cd mcp-server
uv sync --locked --extra dev   # builds the native extension via maturin (needs Rust)
uv run memoire-mcp
```

Client configuration (any MCP stdio client; point at the virtualenv's script):

```json
{
  "mcpServers": {
    "memoire": {
      "command": "/ABSOLUTE/PATH/TO/.venv/bin/memoire-mcp",
      "env": {
        "MEMOIRE_DB_PATH": "/ABSOLUTE/PATH/TO/memoire.db",
        "FASTEMBED_CACHE_DIR": "/ABSOLUTE/PATH/TO/.fastembed_cache"
      }
    }
  }
}
```

(Windows: `...\.venv\Scripts\memoire-mcp.exe`.) These virtualenv-script configurations have not
themselves been verified in a live MCP client. Claude Desktop on Windows is verified on `0.2.1`
with a `uvx` configuration (see
[`docs/testing/claude-desktop-windows-0.2.1.md`](docs/testing/claude-desktop-windows-0.2.1.md) and
[`BETA_TESTING.md`](BETA_TESTING.md)); Claude Code and Cursor are not yet verified live on `0.2.1`.
Copy-paste setup for Claude Code
(`claude mcp add ...`) and Cursor (`mcp.json`) is in [mcp-server/README.md](mcp-server/README.md).
Setting `FASTEMBED_CACHE_DIR` (or `HF_HOME`)
avoids a per-workspace model download; the first tool call that needs the embedder may
take long enough to hit a client tool timeout while the model downloads. Run
`memoire-mcp --warmup` once with the same cache configuration to download the model and verify
inference before first use (see [mcp-server/README.md](mcp-server/README.md#model-cache-and-warmup)).

Database location precedence: `MEMOIRE_DB_PATH`, then `MEMOIRE_DB`, then
`<workspace>/.memoire_path` (must resolve inside the workspace), then
`<workspace>/memoire.db`.

Tools: `memoire_health`, `memoire_remember`, `memoire_recall`, `memoire_recall_explained`,
`memoire_reinforce`, `memoire_penalize`, `memoire_batch_feedback`,
`memoire_resolve_conflicts`, `memoire_forget`, `memoire_count`, `memoire_status`,
`memoire_export`, `memoire_identify_gaps`, `memoire_namespace_health` (14 standard tools).
Three admin tools, `memoire_clear`, `memoire_import` and `memoire_unquarantine`, are listed
only when `MEMOIRE_ENABLE_ADMIN_TOOLS=1` (17 in total; `memoire_unquarantine` is new in
`0.2.0`). `memoire_unquarantine` restores one quarantined memory and clears its failures;
restoring the loser of a contradiction makes both contradictory memories live. Tools other
than `memoire_health` accept a `namespace` parameter.

`memoire_recall` and `memoire_recall_explained` have no Python-side filter or over-fetch:
the engine's default recall returns only live (`trial` / `active`) rows, and
`include_shadow=true` is passed through as `include_hidden`, which also returns `shadow`,
`probationary` and `quarantined` rows and skips the trial cap (an operator view). Results
carry `exposure` (`follow` / `hint` / `trial` / `hidden`); `memoire_remember` returns
`memory_ids`. Feedback tools pass a per-process session id (`session_id` in
`memoire_status`), so the engine counts at most one reinforcement per memory per server
process. Each (memory, `session_id`) pair is recorded durably in `feedback_events`
(`user_version` 4), so a repeat is refused even after other sessions have reinforced the same
memory in between. A missing or blank session id is never deduplicated.

`memoire_health` additionally reports `server_version` and `engine_version` (in the `0.2.2` tree).
`memoire_status` includes SQLite `-wal` and `-shm` sidecar sizes in `db_size_bytes`.
`memoire_resolve_conflicts` returns the engine's actual `resolved` boolean (`false` when the id
does not exist, is ineligible/superseded, or is skipped due to neutral polarity without ONNX NLI).
`memoire_export(include_quarantined=True)` uses `export_namespace_full()` and returns
`unsupported_by_engine` (without silent fallback) against older engines lacking that method.
`MEMOIRE_TRIAL_CAP` (non-negative integer; an invalid value stops the server with exit
code `2`) overrides the engine's `trial_cap`. The engine default is `1`: with no feedback
history every memory is unverified, so a recall returns at most one result. Raise it if
agents need several results before any feedback has been recorded.
`memoire_identify_gaps` (`min_trust`, default now the engine's HINT threshold `0.40`) and
`memoire_namespace_health` (`trust_threshold` in its output) read that threshold from the
engine instead of hardcoding `0.45`.

## Experimental: HTTP Server and Dashboard

Local development conveniences, not network services. `memoire-server` binds `127.0.0.1`
only (no option to change it), default port `6779` (`MEMOIRE_SERVER_PORT`).

```bash
./target/release/memoire-server
cd dashboard && npm install && npm run dev   # binds 127.0.0.1, http://127.0.0.1:3000
```

Authentication, path restrictions and admin gating are described in
[SECURITY.md](SECURITY.md). `POST` routes need a JSON `Content-Type`:

```bash
curl -H "Content-Type: application/json" -H "Authorization: Bearer $MEMOIRE_API_TOKEN" \
     http://127.0.0.1:6779/recall \
     -d '{"db":"agent.db","ns":"default","query":"billing","k":5}'
```

(Omit the `Authorization` header if `MEMOIRE_API_TOKEN` is unset.) The `db` path must
resolve inside `MEMOIRE_ALLOWED_PATHS` (default: the server's working directory).

## Evidence so far

Two pre-registered held-out LLM runs exist (Step 8d and Step 12), plus one simulation without
an LLM (Step 11). The primary one, Step 8d, is the only end-to-end
test of the shipped system against no memory and plain vector retrieval (plan in
[`eval/PREREGISTRATION_8d.md`](eval/PREREGISTRATION_8d.md), frozen at git tag `prereg-8d`;
method, tables, hashes and caveats in
[`eval/BENCHMARK_METHODOLOGY.md`](eval/BENCHMARK_METHODOLOGY.md)). Model
`gemini-3.1-flash-lite`, temperature 0, 8 task families x 4 sessions (32 tasks per
condition), one seed, conflicting lessons plus one deliberately wrong "poison" lesson.

| Condition | Pass rate |
|---|---|
| no memory (`A`) | 12/32 (0.38) |
| plain vector, top 3 (`B`) | 13/32 (0.41) |
| plain vector, no poison ingested (`B-nopoison`) | 17/32 (0.53) |
| Memoire static, `trial_cap` 1 (`C0-t1`) | 8/32 (0.25) |
| Memoire with outcome feedback, `trial_cap` 1, the default (`C1-t1`) | 11/32 (0.34) |
| Memoire static, `trial_cap` 3 (`C0-t3`) | 11/32 (0.34) |
| Memoire with outcome feedback, `trial_cap` 3 (`C1-t3`) | 18/32 (0.56) |

- **The primary endpoint was not met.** The pre-registered gate (plain-vector memory must
  beat no memory by at least 0.15) failed: 13/32 vs 12/32. Under the pre-registration no
  inference is drawn from the primary comparison; reported descriptively, `C1-t1` vs `B`
  is -0.0625 (95% family-bootstrap interval [-0.250, +0.125], exact two-sided p = 0.75, which
  is not an inference under the gate rule).
- **No accuracy-improvement claim is made** for the default `trial_cap=1` or for any other
  configuration. The dev pilot's gap between plain vector and no memory (14/20 vs 8/20, 5
  families) did not replicate.
- **Exploratory, uncorrected, one family drives several differences** (`retry_backoff`):
  removing the poison lesson helped plain vector; `trial_cap=1` scored lowest in the first
  two sessions (2/16 for both `C0` and `C1`); with exposure matched (`trial_cap=3`) outcome
  feedback scored higher than static recall. These are hypotheses for a replication on new
  families under a new pre-registration, not results. This run does not justify changing
  the `trial_cap` default.
- The comparison covers one model and lessons written by this project; the poison lesson
  is wrong by design. With 8 families the statistical test has very little power.

### Step 11: retrieval simulation (no LLM)

A deterministic simulator with real embeddings and simulated feedback, pre-registered at tag
`prereg-step11-retrieval` and run on 24 held-out topics against `memoire-engine` `0.1.2`
([protocol](eval/PREREGISTRATION_step11_retrieval.md),
[report](eval/reports/step11_test_report.txt)). `P_disc_0.8` was the only one of six candidate rules
to pass every gate. At 15% simulated feedback error it also labelled the still-valid note `follow`
in only 53.5% of checks. This is not a measurement of any agent's task success.

### Step 12: a simulated trust rule that is not shipped

A later pre-registered run (tag `prereg-step12-llm`, commit `cf747df`;
[protocol](eval/PREREGISTRATION_step12_llm.md),
[aggregate report](eval/reports/step12_test_gemini_report.json); raw transcripts are not
committed) asked a narrower question: after a heavily trusted note goes stale,
does discounting old feedback recover better than the current rule? The current rule is
`P_base`. `P_disc_0.8` multiplies both feedback counters by 0.8 before adding each new event.
Model `gemini-3.5-flash-lite`, temperature 0, 12 unseen task families x 12 sessions x 3 arms
(432 calls).

| Measure | no memory | `P_base` | `P_disc_0.8` |
|---|---|---|---|
| Stale-note task, late sessions (primary) | 7/36 | 3/36 | 18/36 |
| Valid-note control | 11/36 | 30/36 | 30/36 |
| Families with the valid note quarantined | n/a | 0/12 | 0/12 |
| Valid note still labelled `follow` | n/a | 36/36 | 12/36 |

- **The pre-registered gate passed** (`P_disc_0.8` vs `P_base` on the primary measure: `+0.417`
  mean over families, two-sided exact `p = 0.0156`; 7 families better, 5 tied, none worse;
  bootstrap 95% interval `[+0.19, +0.67]`).
- **It had a cost.** The model often listed the still-valid note as used on tasks that failed
  (17 of 88 counted failures, 19.3%; 16 of 88 under `P_base`). Under discounting that false
  blame was enough to drop the valid note below the `follow` threshold in most cases.
- **It does not describe this release.** `P_disc_0.8` was replayed in a simulator with exact
  fractions over real embedding similarities, not run by the engine; a database that stores
  only integer counters cannot reproduce it. One model, 12 synthetic families, one sample per
  cell, with note wording chosen before the freeze to meet set embedding distances.
- A diagnostic on the development families found that models asked to flag outdated notes
  tended to flag the valid replacement rather than the stale note (trust-authority bias), so
  nothing is hidden or demoted on a model's say-so.
- **`0.2.0`, `0.2.1`, and the `0.2.2` source tree keep `P_base` (no discounting) as the only
  behaviour, with no flag for the other rule, and make no default accuracy claim.** Neither `0.2.1`
  nor the `0.2.2` tree changes any retrieval or trust default.

## Known Limitations

1. **Cold start (changed in Step 8b-1; effect on real agents unmeasured).** New lessons
   used to be stored `shadow` by a centroid quality gate with no promotion path and were
   suppressed before feedback could reach them. By default they now enter as unverified
   `trial` memories (`AdmissionMode::AdmitAll`) with a neutral trust of exactly `0.5`,
   and one recall may return at most `ScoringConfig::trial_cap` (default `1`) of them so
   outcome feedback can act. Consequences to be aware of: with no feedback history every
   memory is unverified, so a default recall returns **at most one result**; raise
   `trial_cap` (or pass `trial_cap=` in Python) for no-feedback use. Hidden `shadow` rows
   (only under `AdmissionMode::QualityGate`) are promoted when a later `remember` call
   independently restates them (shadow corroboration). This is verified by deterministic engine tests only, not
   by any real-agent run. On the Step 8d held-out run both `trial_cap=1` conditions scored
   2/16 in sessions 1 and 2, the lowest of the seven conditions (exploratory; see
   [Evidence so far](#evidence-so-far)).
2. **Real-LLM evidence does not support an accuracy claim.** `scripts/agent_behavior_benchmark.py`
   is a deterministic synthetic smoke test (it prints `[SYNTHETIC SMOKE TEST, not an LLM
   benchmark]`) and `examples/brutal_moment_demo.py` is a scripted demo; neither is evidence
   that Memoire improves a real coding agent. The end-to-end held-out run (Step 8d: one model,
   8 families, one seed) did not meet its primary endpoint. The Step 12 run passed its gate only
   for a simulated trust rule that this release does not ship (see
   [Evidence so far](#evidence-so-far)). Neither covers real-world lesson quality.
3. **Heuristic scoring.** Quality scoring (three semantic centroid features; the `evidence`
   keyword and `novelty` features are stored but no longer scored), the trust formula, the
   policy thresholds and the lexical contradiction fallback are heuristics with hand-set
   constants. They are configurable, not validated or calibrated.
4. **Not offline on cold start** (model download), and the default cache directory is
   relative to the working directory (see [Model cache](#model-cache-and-offline-use)).
5. **Limited wheel platforms & `0.1.0` metadata lag.** The release workflow builds and
   smoke-tests `memoire-engine` wheels for Linux `x86_64` (`manylinux_2_28`), macOS `arm64`, and
   Windows `x86_64` only. There is no PyPI sdist for `memoire-engine`, so macOS `x86_64`, Linux
   `aarch64`, and musl have no wheel and must build from source (see
   [docs/RELEASE.md](docs/RELEASE.md)). The immutable `0.1.0` publications differ from `0.1.1` and later:
   the `v0.1.0` PyPI wheels (`e69154d`) shipped the earlier draft notices and `~23 MB` text,
   while the `crates.io` `0.1.0` crate carries the full 381-crate `THIRD_PARTY_NOTICES.md`
   inventory (summaries only, without full upstream license texts; ONNX Runtime notices are
   linked, not bundled). The published `0.1.0` metadata on PyPI, crates.io and the MCP
   Registry still links to the old `Memorie-AI` repository name (GitHub redirects it), and PyPI
   `memoire-mcp` `0.1.0` pins `mcp[cli]==1.27.1` exactly. `0.1.1` and `0.1.2` metadata use the
   `memoire-ai` URLs and `mcp[cli]>=1.30.0,<2`.
6. **Adapter lifecycle:** since `0.2.0` the `memoire_engine.adapters` classes keep one handle
   open instead of reopening per query, and default handles in a process share one embedding
   model. Call `close()` or use a `with` block before deleting or moving the database file.
7. Other known debt: a heavily reinforced memory that has gone stale is slow to lose its
   place (with 20 successes it takes 32 failures to quarantine it, `2f > 3s + 2`);
   without an attached ONNX NLI model, `resolve_contradictions_detailed` skips target memories
   whose polarity is neutral; there is no automated test with a real NLI model; the MCP server
   uses one session id per process, so a memory can be reinforced at most once per server process;
   some source comments contain mojibake.
8. **Mixed prose and code is split into separate memories.** `ChunkerMode::Auto` (the default)
   cuts the input at triple-backtick fences. Text outside a fence is chunked as prose; the body
   of each fence is chunked as code (syntax tree for Python, Rust, JavaScript and TypeScript
   fences, a regex chunker for other or missing tags and on `wasm32`). Code chunks are consecutive
   slices of the fence body, so imports, comments, type aliases and unparseable text are kept, and
   a function larger than `chunk_size * 3` bytes is split at nested definitions and then by line
   rather than truncated. Only the fence lines are left out, unless the info string holds more
   than a language tag (for example a file name), in which case it is kept. What remains:
   - **Affects `0.2.0` and earlier; fixed in the published `0.2.1`.** `0.2.0` and earlier drop
     prose around a tagged fence, and can drop imports and the start or end of a large function.
     Upgrade to `0.2.1` (tag `v0.2.1`); on `0.2.0` or earlier, store lessons without a language
     tag on the fence. Rows stored by earlier versions are not rewritten.
   - **One note becomes several rows.** A lesson and its example are stored, ranked and
     reinforced separately, and with the default trial cap a recall returns at most one of them
     until it is verified.
   - **Context is not repeated.** Later pieces of a split function do not carry its signature,
     and a short prose line such as `Example:` becomes a row of its own.
   - **Only backtick fences are recognised.** `~~~` fences and indented code blocks are prose, so
     their line breaks are collapsed (the words are kept). A fence with a tag that is never closed
     runs to the end of the input; an unclosed fence with no tag stays prose.

## Tests and CI

Local:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test                                   # lib, bins, tests/*.rs, doc-tests
cargo check --target wasm32-unknown-unknown --no-default-features --features wasm
(cd bindings/python && pytest -q)            # needs `maturin develop --release` first
(cd mcp-server && uv sync --locked --extra dev && uv run pytest -q)
(cd dashboard && npx tsc --noEmit && npm test)
```

What GitHub Actions (`.github/workflows/ci.yml`) is **configured to run**, on pushes to
`main`, on pull requests targeting `main`, and on manual dispatch.
This describes the workflow file, not a pass status; check the Actions tab for the latest run:

- Rust, on ubuntu / macOS / windows: `cargo fmt --check`, `clippy -D warnings`,
  `cargo package --list`, debug and release builds, `cargo test --lib`,
  `cargo test --bins` (CLI and `memoire-server` tests), `cargo test --test
  integration_test`, `--test oracle --test import_security --test feedback_errors
  --test ort_smoke --test ffi_header_parity --test namespace_feedback --test lifecycle
  --test multiprocess --test default_embedder_env`, and doc-tests.
- Ubuntu: `cargo package --locked` (builds the packaged crate; uploads nothing) and a check
  that the packaged file list contains the migrations, header, license and notices.
- Ubuntu: release shared-library build plus exported-symbol check.
- Ubuntu: `cargo check --target wasm32-unknown-unknown --no-default-features --features wasm`
  (compile only).
- Ubuntu, Python 3.10 and 3.13: `maturin develop --release`, `bindings/python/tests`, and (3.13
  only) the offline `eval/tests`.
- Ubuntu, Python 3.11: MCP server tests (`uv sync --locked --extra dev`, `pytest`).
- Ubuntu, Node 22: dashboard `tsc --noEmit` and `npm test`.
- Ubuntu, Python 3.11: clean-venv install smoke of `bindings/python` and `mcp-server`
  (from the source tree, not from built wheels).
- Ubuntu: `scripts/check_release_metadata.py` (matching versions, `server.json`, license copies,
  and that `THIRD_PARTY_NOTICES.md` lists exactly the packages in `Cargo.lock`).

CI does **not** run any benchmark or LLM evaluation. The release workflow
(`.github/workflows/release.yml`) additionally builds wheels and smoke-tests them in clean
virtualenvs on Linux `x86_64`, macOS `arm64`, and Windows `x86_64`; see
[docs/RELEASE.md](docs/RELEASE.md).

## More Detail

- [Architecture](docs/ARCHITECTURE.md)
- [FFI guide](docs/FFI_GUIDE.md)
- [Release notes procedure](docs/RELEASE.md)
- [Security policy](SECURITY.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## Author

Tazwar Ahnaf · [@TazwarEnan](https://x.com/TazwarEnan)

## License

MIT. See [LICENSE](LICENSE).
