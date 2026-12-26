# memoire-mcp

<!-- mcp-name: io.github.tazwaryayyyy/memoire-mcp -->

MCP stdio server for Memoire. Python package: `memoire_mcp`. Console script:
`memoire-mcp` (also `python -m memoire_mcp`).

## Install from PyPI

```bash
uvx memoire-mcp          # or: pip install memoire-mcp
```

`0.2.1` is the latest release on PyPI (published 2026-12-18; tag `v0.2.1`), which supersedes `0.1.0`
to `0.2.0`. **`0.2.2` is prepared in this source tree and is not yet published**; it adds no tools
(the admin-gated `memoire_unquarantine` arrived in `0.2.0`) and depends on
`memoire-engine>=0.2.2,<0.3.0` (published `0.2.1` depends on `>=0.2.1,<0.3.0`; import name
`memoire_engine`), which has prebuilt wheels only for Linux `x86_64` (`manylinux_2_28`), macOS
`arm64` and Windows `x86_64` and no sdist, so installing `memoire-mcp` fails on other platforms
unless you build from source (below). The unrelated PyPI project `memoire` must never be installed
in its place.

## Run from a source checkout

Requires a Rust toolchain: the Python SDK (`bindings/python`, import name
`memoire_engine`) is a PyO3 extension built with maturin.

```bash
cd mcp-server
uv sync --locked --extra dev   # builds the native extension via maturin
uv run memoire-mcp
```

Manual virtualenv install (package smoke tests):

```bash
python -m pip install ./bindings/python        # builds the PyO3 extension
python -m pip install "mcp[cli]>=1.30.0,<2"
python -m pip install --no-deps ./mcp-server
memoire-mcp
```

`--no-deps` keeps `pip` from fetching `memoire-engine` from PyPI, so the local build from the
first step is the one that gets used. The unrelated PyPI project `memoire` must never be
installed in its place.

`MEMOIRE_LIB` and `cargo build --release` are **not** used by the Python package.
If the server reports `native_library_unavailable`, run `maturin develop --release`
inside `bindings/python` in the same virtualenv that runs the server.

First use downloads the embedding model (about 87 MiB, from Hugging Face) unless it
is already cached. Run `memoire-mcp --warmup` once before you register the server with a client
(see [Model cache and warmup](#model-cache-and-warmup)).

## MCP client configuration

Every command below points at the console script of a virtualenv in which `memoire-mcp` is
installed (from PyPI or from a source checkout, see above). Replace the `/ABSOLUTE/PATH/...`
placeholders; on Windows use `...\.venv\Scripts\memoire-mcp.exe` and a path such as
`C:\Users\you\.memoire\memoire.db`.

Set `FASTEMBED_CACHE_DIR` to **one absolute, user-owned directory** in every client, and run
`memoire-mcp --warmup` once with the same value before first use. If `HF_HOME` is also set it
takes precedence and `FASTEMBED_CACHE_DIR` is ignored, so give the client and `--warmup` the same
pair of values. Without either variable, the embedding model (about 87 MiB) is downloaded into `./.fastembed_cache` relative to
the server's working directory, i.e. once per project, and the first tool call that needs the
embedder can exceed a client's tool timeout. Details and the security caveat are in
[Model cache and warmup](#model-cache-and-warmup).

### Claude Code

Options must come before the server name, and `--` separates them from the command. Keep
`--transport stdio` between `--env` and the name: if the name directly follows `--env`, the CLI
reads it as another `KEY=VALUE` pair.

```bash
claude mcp add --scope user \
  --env MEMOIRE_DB_PATH=/ABSOLUTE/PATH/TO/memoire.db \
  --env FASTEMBED_CACHE_DIR=/ABSOLUTE/PATH/TO/.fastembed_cache \
  --transport stdio memoire \
  -- /ABSOLUTE/PATH/TO/.venv/bin/memoire-mcp
```

`--scope user` makes the server available in every project and keeps its configuration out of
the repository (`--scope project` would write `.mcp.json` into it). Check with
`claude mcp list`.

### Cursor

Put this in `~/.cursor/mcp.json` (all projects) or `<project>/.cursor/mcp.json`:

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

### Any other stdio client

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

The old `python /path/to/mcp-server/server.py` invocation no longer exists. `uvx memoire-mcp`
also works: the maintainer ran `uvx memoire-mcp==0.1.0` end to end by hand (remember, recall and
feedback across sessions). That run was on `0.1.0` and has not been repeated for `0.1.1`, `0.1.2` or
`0.2.0` (for `0.2.0`, only `uvx --refresh memoire-mcp==0.2.0 --warmup` was verified, which checks
package boot and inference but not a client). It is not part of CI. The client configuration blocks
above have not been tested with `uvx`. For `0.2.1`, a `uvx` configuration was run by hand in a live GUI
MCP client (`remember`, `recall`, restart the client, `recall`): Claude Desktop on Windows is verified
(see [`docs/testing/claude-desktop-windows-0.2.1.md`](../docs/testing/claude-desktop-windows-0.2.1.md));
Claude Code and Cursor are not yet verified live on `0.2.1`. No other client or published version
has a recorded live-client run.

### `MEMOIRE_TRIAL_CAP`

Optional (non-negative integer; an invalid value stops the server with exit code `2`). A recall
returns at most this many *unverified* memories (ones with no recorded feedback); the default is
`1`. With a fresh database every memory is unverified, so by default a recall returns one
result. Raising it makes recalls return more results before any feedback exists. It changes how
many results are offered, **not** how good they are: the only pre-registered run that compared
settings (Step 8d) did not show an accuracy benefit for the default or any other one (the `trial_cap=3`
numbers in it are exploratory and not inferential; see "Evidence so far" in the repository
README). Choose a value for how many results you want to see, not for an expected accuracy gain.

## Model cache and warmup

The embedding model (`all-MiniLM-L6-v2`, about 87 MiB) is downloaded from Hugging Face the first
time a tool needs the embedder: `memoire_remember` and `memoire_recall`, and also
the other tools that open a database handle. `memoire_count` and `memoire_status` open one only
when the database file already exists; on a missing file they report `exists: false` and 0
without creating a database or loading the model. On a slow link that one call can outlast a
client's tool timeout. `memoire_health` never loads or downloads the model.

**Where the cache lives.** The pinned `fastembed` crate (`=5.13.2`) decides, in this order:

1. `HF_HOME`, if set. It wins even when `FASTEMBED_CACHE_DIR` is also set, which is then ignored.
2. else `FASTEMBED_CACHE_DIR`, if set.
3. else `./.fastembed_cache`, **relative to the server's working directory**.

A variable that is set but empty still counts as set.

**Recommendation.** Set `FASTEMBED_CACHE_DIR` to an absolute directory that only you can write,
for example `~/.memoire/fastembed_cache` (Windows: `C:\Users\you\.memoire\fastembed_cache`), in
the client's `env` block as in the examples above. Avoid relying on `./.fastembed_cache`: it
sits inside whatever directory the client happens to start the server in, so every project
downloads its own copy, and in a freshly cloned repository you do not trust, a `.fastembed_cache`
that came with the clone would be read as model files. Anything that can write the cache
directory can substitute model files (see "Supply Chain" in `SECURITY.md`).

**Warm it up once**, before registering the server with a client:

```bash
export FASTEMBED_CACHE_DIR=/ABSOLUTE/PATH/TO/fastembed_cache
memoire-mcp --warmup
```

```powershell
$env:FASTEMBED_CACHE_DIR = "C:\Users\you\.memoire\fastembed_cache"
memoire-mcp --warmup
```

`--warmup` downloads the model if it is missing, then runs one real `remember` and one real
`recall` against a throwaway in-memory store (namespace `__warmup__`), so a broken download or a
broken ONNX Runtime fails here and not in the middle of an agent session. It prints which cache
directory it is using, warns when neither `HF_HOME` nor `FASTEMBED_CACHE_DIR` is set, exits `0`
on success and non-zero on failure, writes only to stderr and opens no database file. It never
starts the server and has no background mode.

What it does **not** do: `--warmup` populates the disk cache and verifies inference in a
separate, short-lived process. It does not preload a running server. The server still builds its
own ONNX session from the cached files at its first tool call (no download, but not instant);
`memoire_health` reports `model_loaded_in_process: false` until then. Warmup only helps if it sees
the same cache configuration as the server: the same `HF_HOME` / `FASTEMBED_CACHE_DIR` value and,
when neither is set, the same working directory. A variable you export in your shell is not
necessarily visible to a server your client starts, so also put it in the client's `env` block.

## Database location

Highest precedence first:

1. `MEMOIRE_DB_PATH`, then `MEMOIRE_DB`: explicit operator configuration, trusted as given
   (surrounding whitespace is trimmed and a blank value counts as unset). The path is made
   absolute with symlinks resolved, so two spellings of one file share one handle; `:memory:`
   is left as it is.
2. `<workspace>/.memoire_path`: **must resolve to a location inside the workspace**
   (symlinks are followed). A target outside it is rejected with an error, because the
   file lives in the repository, which may be untrusted. To use a database elsewhere,
   set `MEMOIRE_DB_PATH`.
3. `<workspace>/memoire.db`.

MCP's initialize handshake carries no workspace folder, so `<workspace>` is the
server process's working directory unless the client sends non-standard
`workspaceFolders`/`rootUri` fields (the first usable `file://` folder wins, then `rootUri`;
Windows drive and UNC forms are understood). Set `MEMOIRE_DB_PATH` explicitly if your client
does not start the server in the project directory.

## Admin tools (off by default)

`memoire_clear`, `memoire_import` and `memoire_unquarantine` are **not listed** unless the server
is started with `MEMOIRE_ENABLE_ADMIN_TOOLS=1` (also `true`, `yes`, `on`). That makes 14 standard
tools, or 17 with the three admin tools. An agent, or text that steers it, should not be able to
wipe or bulk-load memory, or undo a quarantine, by default. The flag is read at startup (restart
to change it) and re-checked on every call. It is one switch: turning it on to restore a memory
also exposes `memoire_clear` and `memoire_import`, so turn it off again afterwards. To restore a
memory without the flag, use the Python SDK, which is installed with the server
(`Memoire(db_path, namespace=ns).unquarantine(memory_id)`).

`memoire_unquarantine` returns one quarantined memory to default recall (find its id with
`memoire_recall` and `include_shadow=true`). It clears the memory's recorded failures, keeps its
successes and re-derives its state; the cleared failures cannot be recovered. It never creates a
database. A contradiction only quarantines the losing memory, so **restoring that loser makes both
contradictory memories live**. Review the pair and `memoire_forget` the wrong one; a later conflict
check can otherwise hide one of them again.

`memoire_import` always treats the snapshot as untrusted: only each memory's `content`
is used, and trust metadata (`trust_ema`, `reinforcement_count`, `importance_base`,
`confidence`, `created_at`) is ignored, so an imported memory is no more trusted than a
freshly remembered one. At most 1000 memories per call. `memoire_forget` is not gated.

## Tool notes

- `memoire_health` returns `status: "ready"`, `native_extension_available`,
  `model_loaded_in_process` (whether this server process has built a handle and so loaded the
  model), `server_version`, and `engine_version` (added in the `0.2.2` tree). It never opens a
  database, loads the model or downloads it. When the extension cannot be imported it returns the
  usual `native_library_unavailable` error, with `native_extension_available: false` under
  `error.details`.
- `memoire_status` includes SQLite `-wal` and `-shm` sidecar sizes in `db_size_bytes`.
- `memoire_resolve_conflicts` returns the engine's actual `resolved` boolean (`false` when the id
  does not exist, is ineligible/superseded, or is skipped due to neutral polarity without ONNX NLI).
- A `memoire_recall` that returns no memories also carries a `hint` string (an empty result is
  not proof that nothing relevant exists: the wrong database path or namespace, or the recall
  policy, are the usual causes). A recall that returns memories has no `hint` key.
- `memoire-mcp` with no arguments serves MCP over stdio exactly as before and writes only
  JSON-RPC to stdout. `memoire-mcp --help` prints usage; unknown arguments are rejected
  (exit code `2`).
- `memoire_recall` and `memoire_recall_explained` return live memories only unless
  `include_shadow=true`, which is passed to the engine as `include_hidden` (hidden rows
  included, trial cap skipped). Each memory has an `exposure` label.
- `MEMOIRE_TRIAL_CAP` overrides the engine's `trial_cap` (default `1`: with no feedback a
  recall returns at most one result). Non-integer or negative values stop the server.
- Reinforcement sends one session id per server process (`memoire_status` shows it), so a
  memory can be reinforced at most once per server process.
- Penalties are not tied to that session id. `memoire_penalize` and `memoire_batch_feedback`
  take an optional `event_id` (at most 256 characters): pass one id per failed outcome and a
  retry of that outcome is not counted twice. Without it every call counts, so a single
  session can still quarantine a memory. `failure_severity` is a gate: any value above 0 is
  one failure (fractional scaling is not supported). Repeated ids in one call
  count once.
- `memoire_identify_gaps` `min_trust` defaults to the engine HINT threshold (0.40).
- `memoire_export` returns `{"ok": true, "error": null, "snapshot": {...}}`; pass the
  `snapshot` value to `memoire_import`. Quarantined memories are excluded by default; pass
  `include_quarantined=True` (backed by `export_namespace_full()`) to include non-archived
  quarantined rows and their `failure_count` for backup/diagnostics (returns
  `unsupported_by_engine` without silent fallback on older engines).

See `docs/RELEASE.md` in the repository root for the release workflow.
