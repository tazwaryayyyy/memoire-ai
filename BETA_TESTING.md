# Memoire `0.2.1`: independent testing guide

This guide is pinned to **`0.2.1`**. Commands name the version on purpose; if a newer version has
been published, check [`CHANGELOG.md`](CHANGELOG.md) before assuming this guide still applies.
Statements are marked where they come from a live test (see the
[Claude Desktop on Windows record](docs/testing/claude-desktop-windows-0.2.1.md)) and where they
come only from the repository's documentation or source.

## 1. Project status

Memoire is **alpha**. `0.2.1` is the current published release (PyPI, crates.io, Official MCP
Registry). It is a local-first memory engine and MCP server: one SQLite file on your machine, an
embedding model run locally on CPU, no hosted service.

No improvement in coding-agent accuracy has been established, for the defaults or for any other
setting. The project has not had an external security audit. One maintainer, best-effort support.

## 2. What Memoire does

It stores short text lessons ("memories"), retrieves them by embedding similarity, and keeps a
per-memory trust value that moves when you report whether a recalled memory helped a task. The MCP
server exposes this as tools (`memoire_remember`, `memoire_recall`, `memoire_reinforce`, and so on)
that an MCP client such as Claude Desktop can call. Namespaces separate memories inside one database
file; they are not a security boundary.

## 3. What is being tested

This round is about whether a person other than the maintainer can install and run `0.2.1` and get
the documented behaviour. Specifically:

- Install and `--warmup` on your platform, and whether the model download and cache setup are clear.
- Client setup: does the config work, do the 14 tools appear, does the server start.
- `remember` -> `recall` -> full client restart -> `recall` (persistence).
- Feedback: `reinforce`, and how `trust`, `uncertainty` and `exposure` change.
- Mixed notes (prose plus a code fence) and how they are split into rows.
- Documentation errors, confusing messages, and anything that fails on your setup.

This round is **not** a benchmark of retrieval quality or of agent accuracy, and one person's session
cannot measure either.

## 4. What is not established

- **No accuracy claim.** The pre-registered held-out run (Step 8d, one model, 8 task families x 4
  sessions) did not pass its gate (`gate_not_passed`): plain-vector memory scored 13/32 against 12/32
  with no memory, short of the required +0.15. The shipped default (`C1-t1`) scored 11/32 against
  13/32 for plain vector; the pre-registration draws no inference from that comparison.
- **Step 11** is a simulation with no LLM. **Step 12** (a later pre-registered run, 432 model calls)
  passed its gate only for a trust rule (`P_disc_0.8`) that `0.2.1` does **not** ship. That rule also
  pushed a still-valid note below the `follow` threshold in most cases, because the model often
  blamed it for failures it did not cause (17 of 88). `0.2.1` keeps the original trust rule and
  nothing is hidden or demoted on a model's say-so. Details: "Evidence so far" in
  [`README.md`](README.md#evidence-so-far).
- **Clients.** Only Claude Desktop on Windows has a recorded live test on `0.2.1`. **Claude Code and
  Cursor are not yet verified live on `0.2.1`**, and no client is verified on macOS or Linux.
- **Platforms.** One Windows 10 host was used. Other Windows versions, Python versions and `uv`
  versions are untested by hand.
- **Not exercised in the live run:** `memoire_penalize`, `memoire_batch_feedback`, `memoire_forget`,
  `memoire_export`, the admin tools, and the duplicate-reinforcement refusal.

## 5. Supported environments

Prebuilt `memoire-engine` wheels (`cp310-abi3`) exist for these targets only. There is **no sdist**
for `memoire-engine` on PyPI.

| Platform | Wheel tag | Standard test cohort |
|---|---|---|
| Windows `x86_64` | `win_amd64` | Yes (live-tested with Claude Desktop) |
| Linux `x86_64` | `manylinux_2_28_x86_64` | Yes (not live-tested with a client) |
| macOS Apple silicon (`arm64`) | `macosx_11_0_arm64` | Yes (not live-tested with a client) |

Python `>= 3.10`.

**Outside the standard cohort:** macOS Intel (`x86_64`), Linux `aarch64` (ARM64) and musl-based Linux
(Alpine). There is no wheel for them, so installing `memoire-mcp` fails there unless you build
`memoire-engine` from source with a Rust toolchain. Please do not file install failures from these
platforms as beta bugs; building from source is a separate, unsupported path for this round.

The release workflow builds and smoke-tests the three wheels in clean virtual environments
(`docs/RELEASE.md`). That is a package check, not a client test.

## 6. Requirements

- One of the three platforms above, Python `>= 3.10`, and [`uv`](https://docs.astral.sh/uv/) if you
  use `uvx` (the live test used `uv 0.10.9`).
- Network access to Hugging Face on first use, and about 87 MiB of disk for the embedding model.
  Memoire is not offline on a cold start.
- An MCP client. Claude Desktop on Windows is the only one with a recorded test on `0.2.1`.
- A directory for the model cache that only you can write (section 8) and a **disposable database
  path outside any repository** (section 9).
- Synthetic, non-sensitive test text only (section 16).

## 7. Installation

MCP server (what the client config in section 9 launches):

```bash
uvx --refresh memoire-mcp==0.2.1 --warmup
```

Alternatives:

```bash
pip install memoire-mcp==0.2.1       # MCP server; pulls memoire-engine>=0.2.1,<0.3.0
pip install memoire-engine==0.2.1    # Python SDK only; import name is memoire_engine
cargo add memoire-engine@0.2.1       # Rust library; the library target is named memoire
```

The unrelated PyPI project `memoire` is a different package. Do not install it.

`--warmup` downloads the model if missing, runs one real `remember` and one real `recall` against a
throwaway in-memory store, prints to stderr only, and exits `0` on success. It does not start the
server and does not preload a running one. The live test recorded `40 packages in 1.78s` and
`Warmup OK in 0.7s` for this command.

## 8. Model download and cache configuration

The cache directory is chosen in this order:

1. `HF_HOME`, if set. It wins even if `FASTEMBED_CACHE_DIR` is also set.
2. else `FASTEMBED_CACHE_DIR`, if set.
3. else `./.fastembed_cache`, relative to the working directory of whatever starts the server.

A variable that is set but empty counts as set. Without either variable, every working directory
gets its own download, and the first tool call that needs the model can outlast a client's tool
timeout.

Recommended: set `FASTEMBED_CACHE_DIR` to one absolute, user-owned directory. A GUI client usually
does not inherit variables from your shell, so the variable must be in the client's MCP `env` block
(section 9), and `--warmup` must see the **same** value:

```powershell
$env:FASTEMBED_CACHE_DIR = "C:\Users\<user>\.memoire\fastembed_cache"
uvx --refresh memoire-mcp==0.2.1 --warmup
```

```bash
export FASTEMBED_CACHE_DIR="$HOME/.memoire/fastembed_cache"
uvx --refresh memoire-mcp==0.2.1 --warmup
```

If `HF_HOME` is set on your machine, either give the client and warmup the same `HF_HOME`, or clear
it in the shell you run warmup from (`$env:HF_HOME = $null` in PowerShell) and confirm the client
does not pass one. Anything that can write the cache directory can substitute model files; do not
point it at a directory you do not control. See
[Model cache and warmup](mcp-server/README.md#model-cache-and-warmup).

## 9. MCP client setup

### Claude Desktop on Windows (live-verified on `0.2.1`)

This is the configuration that was tested, redacted. Add it under `"mcpServers"`:

```json
"memoire-v021-test": {
  "command": "C:\\Users\\<user>\\.local\\bin\\uvx.exe",
  "args": ["memoire-mcp==0.2.1"],
  "env": {
    "MEMOIRE_DB_PATH": "<test-dir>\\test.db",
    "FASTEMBED_CACHE_DIR": "C:\\Users\\<user>\\.memoire\\fastembed_cache"
  }
}
```

- `command`: the full path to `uvx.exe` (`(Get-Command uvx).Source` in PowerShell). The tested
  config used a full path. The key name `memoire-v021-test` is a label; only that name was tested.
- `MEMOIRE_DB_PATH`: a new, disposable file outside any repository. Double the backslashes in JSON.
- `FASTEMBED_CACHE_DIR`: the same value you used for `--warmup`.

**Open the config through Settings -> Developer -> Edit Config.** On the tested MSIX install of
Claude Desktop the file that was read is
`C:\Users\<user>\AppData\Local\Claude-Data\<package-dir>\claude_desktop_config.json`; files under
`AppData\Roaming\Claude\` and `LocalCache\Roaming\Claude\` were ignored. If you edit a file elsewhere,
nothing changes and no error is shown. After saving, fully quit and reopen Claude Desktop.

### Claude Code and Cursor (not yet live-verified on `0.2.1`)

Setup text for both is in [`mcp-server/README.md`](mcp-server/README.md#mcp-client-configuration).
Those blocks point at a virtualenv script, have not been tested with `uvx`, and have not been
verified in a live client on `0.2.1`. You are welcome to try them. Say plainly in your report that
the configuration is unverified, and include the client version.

## 10. First-run verification

In a new chat, ask Claude to call these tools and show you the raw result.

1. The tool list should show **14** tools. `memoire_clear`, `memoire_import` and
   `memoire_unquarantine` should be absent (they appear only with `MEMOIRE_ENABLE_ADMIN_TOOLS=1`;
   leave it unset).
2. `memoire_health`. Expected (live run): `"status": "ready"`, `"native_extension_available": true`,
   `"model_loaded_in_process": false`. It never opens a database or loads the model, and it does not
   report package versions.
3. `memoire_status` before anything is stored. Expected: `"exists": false`, `"total_memories": 0`, a
   `session_id` of the form `mcp-<pid>-<hex>`, `"trial_cap": null` (no override), and your
   `db_path`. The docs say a missing database is not created by this call; the live run was
   consistent with that.

Write down the `session_id`; section 12 uses it.

## 11. Remember and recall test

Use a unique, made-up canary so you can tell it from anything else, for example:

```text
Synthetic test canary 2026-12-19-x7q: internal billing ledger port is 47291 and requires Decimal rounding.
```

Change the date and suffix. Ask Claude to call `memoire_remember` with exactly that text, then
`memoire_recall` with a short query such as "internal billing ledger port". Expected (live run):

- `memoire_remember`: `"chunks_stored": 1` and one id in `memory_ids`. This first call loads the
  embedding model and is slower than later calls.
- `memoire_recall`: your canary with `"state": "trial"`, `"exposure": "trial"`, `"trust": 0.5`,
  `"uncertainty": 1.0` and a `status` that says it is unverified.

`score` values are not comparable between machines or queries; do not report them as a bug.

## 12. Persistence after restart

1. Fully quit Claude Desktop from the system tray, then reopen it. (Closing only the window may
   leave the server process running; this was not checked, which is why step 2 exists.)
2. Call `memoire_status`. The `session_id` must differ from the one you wrote down. If it is the same,
   the server was not restarted and the test below proves nothing.
3. `exists` should be `true` and `total_memories` at least `1`.
4. Call `memoire_recall` with the same query. The canary should come back.

In the live run the `session_id` changed from `mcp-14356-3860294e963a` to `mcp-16680-a7fcfc57aa06`,
and the memory and its feedback were present afterwards. How that run's client was restarted was not
recorded.

## 13. Feedback and memory states

`memoire_reinforce` takes `memory_id`, `agent_output` and `task_succeeded` (the flag is
`task_succeeded`, not `task_passed`). `agent_output` must be non-blank and is used to check that the
memory was actually used; text that does not reflect the memory's content may be refused with
`"reinforced": false`.

Expected after one successful reinforcement (live run, one data point):

| Field | Before | After |
|---|---|---|
| `trust` | `0.5` | `0.6` |
| `uncertainty` | `1.0` | `0.8` |
| `exposure` | `trial` | `hint` |
| `state` | `trial` | `trial` |

This matches the documented Beta posterior `(2 + s) / (4 + s + f)`. The memory is still below the
`follow` threshold (`trust >= 0.70`).

Reaching `active` / `follow` needs three reinforcements with no failures, and the server counts at
most **one reinforcement per memory per server process**. In practice that is three separate server
processes: reinforce, quit and reopen the client, reinforce again, and repeat. Promotion was **not**
exercised in the live run. Even after promotion, `exposure` falls back to `hint` after roughly a week
without new feedback, because trust decays toward `0.5` (the `state` stays `active`).

## 14. Known limitations

- **`trial_cap=1`.** With no feedback history every memory is unverified, and a default recall
  returns at most one of them. A recall returning only one of several stored memories is expected.
  `MEMOIRE_TRIAL_CAP` raises it. The default has no demonstrated accuracy benefit either way.
- **Reinforcement is per server process.** One `session_id` per process; a memory can be reinforced
  once per process. Penalties do not use it: `memoire_penalize` and `memoire_batch_feedback` take an
  optional `event_id`, and without one every call counts as a failure.
- **Mixed prose and code becomes several rows.** Text outside a triple-backtick fence is stored as
  prose and each fence body as code, so one note can become two or more memories that are ranked and
  reinforced separately. A short line such as `Example:` can become its own row. Later pieces of a
  split function do not repeat its signature. Rows written by `0.2.0` or earlier are not rewritten.
- **Fence recognition is narrow.** Only backtick fences are recognised. `~~~` fences and indented
  code stay prose, with line breaks collapsed. An untagged backtick fence is still treated as code
  and chunked with the regex chunker; a tagged fence that is never closed runs to the end of the
  input.
- **Writes can wait about 45 seconds.** A write that meets a locked database retries up to three
  times with a 15 s busy timeout each, plus short pauses, before failing (`0.2.0`: one 5 s attempt).
  `docs/RELEASE.md` records that no passing Windows CI run of the related stress test is on file for
  the tagged commit.
- **Maintenance is opt-in and not run by the MCP server.** Nothing in `mcp-server` starts background
  maintenance, so pruning and archive cleanup do not run during a normal session.
- **The first embedder call is slow.** It builds the ONNX session (and downloads the model if the
  cache is empty). It can exceed a client's tool timeout on a slow link; running `--warmup` first
  avoids the download part.
- **Heuristics.** Quality scores, trust constants, thresholds and the lexical contradiction check are
  hand-set and unvalidated.

The full list is under "Known Limitations" in [`README.md`](README.md#known-limitations).

## 15. Reporting a bug

Open a GitHub issue with the
[bug report form](https://github.com/tazwaryayyyy/memoire-ai/issues/new/choose); its fields are
defined in [`.github/ISSUE_TEMPLATE/bug_report.yml`](.github/ISSUE_TEMPLATE/bug_report.yml). It asks
for exact versions, the install or launch command, your OS and client, how `HF_HOME` and
`FASTEMBED_CACHE_DIR` reach the server, the `--warmup` result, reproduction steps, expected and actual
behaviour, and redacted logs.

- **Issues** are for reproducible bugs. A good report starts from a clean install and uses synthetic
  data.
- **[Discussions](https://github.com/tazwaryayyyy/memoire-ai/discussions)** are for questions,
  setup help and general feedback.
- **Security problems:** do not open a public issue with details. Follow [`SECURITY.md`](SECURITY.md).

## 16. Security and privacy

- Use **synthetic, non-sensitive data only**. Do not store credentials, customer data, private code
  or anything you would not paste into a public issue.
- The SQLite database, its `-wal` / `-shm` files and exported JSON are **plaintext, unencrypted at
  rest**. Memory content is also injected into the model's context when recalled, so a poisoned
  memory can carry prompt injection.
- Deleting a memory is not secure erasure. Delete your test database files when you finish (for
  example `Remove-Item "<test-dir>\test.db*"`).
- `~/.memoire/logs/mcp-server.jsonl` records database paths and namespaces; whether any path logs
  memory content has not been audited. Treat it as sensitive.
- **Never attach a `.db` file** to an issue or discussion. Redact your user name and paths (use
  `C:\Users\<user>\...` or `/home/<user>/...`), tokens and logs before posting.

See [`SECURITY.md`](SECURITY.md) for the threat model.

## 17. How to contribute feedback

Post in [GitHub Discussions](https://github.com/tazwaryayyyy/memoire-ai/discussions), and open an
issue (section 15) for anything reproducible. At the time of writing there is no pinned testing
thread, so start a new discussion and put `0.2.1` and your platform and client in the title. There is
**no Discord server** and no other chat channel.

Useful reports state the platform, client and client version, exact commands and config (redacted),
what you expected, what happened, and whether you ran `--warmup` with the same cache settings as the
client. Reports of "it worked" are also useful when they include the same details.
