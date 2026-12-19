# Claude Desktop on Windows: live MCP client test record (`memoire-mcp` 0.2.1)

This is a record of one manual run of the published `memoire-mcp==0.2.1` package in Claude Desktop
on one Windows host, on 2026-12-19. It is not part of CI and was run once, by the maintainer. Paths
and the package directory name are redacted (`<user>`, `<test-dir>`, `<package-dir>`); the JSON
values below are otherwise copied unchanged from the tool responses shown in the chats.

**What this establishes.** With the configuration below, Claude Desktop (MSIX build, Windows 10)
started `memoire-mcp==0.2.1` through `uvx`, listed 14 tools, and completed `remember`, `recall`,
`reinforce`, a client restart (the server `session_id` changed) and `recall` against a file
database. After the restart the stored memory and its feedback were still there.

**What it does not establish.** One host, one client, one short session, one synthetic memory. It
says nothing about Claude Code, Cursor, macOS or Linux, and nothing about retrieval quality. The
code half of the mixed prose-and-code input was stored but its text was not read back (see
[Gaps and findings](#gaps-and-findings)). See [`BETA_TESTING.md`](../../BETA_TESTING.md) for what is
and is not established about the project as a whole.

## Environment

| Item | Value | Source |
|---|---|---|
| OS | Windows 10 Pro 22H2, build `19045.6466`, `AMD64` | maintainer report |
| Python (host) | `3.13.7` (the interpreter `uvx` chose for the tool environment was not recorded) | maintainer report |
| `uv` | `0.10.9 (f675560f3 2026-03-06)` | maintainer report |
| Claude Desktop (MSIX) | `19.39161.1.0` per `Get-AppxPackage`; `19.39161.4` per the note in the evidence file. Which one **Help -> About** shows was not checked. | maintainer report |
| Package under test | `memoire-mcp==0.2.1` (config `args`); depends on `memoire-engine>=0.2.1,<0.3.0` | config, package metadata |
| Warmup | `uvx --refresh memoire-mcp==0.2.1 --warmup`: `40 packages in 1.78s`, `Warmup OK in 0.7s` | maintainer report; the output itself is not in the evidence file |
| `HF_HOME` | Unset (empty in `Process`, `User` and `Machine` scopes) | maintainer report |
| `FASTEMBED_CACHE_DIR` | Empty in `Process`, `User` and `Machine` scopes; set explicitly in the MCP `env` block of the client config | maintainer report, config |
| Database | `<test-dir>\test.db`, outside any repository, did not exist before the first `memoire_remember` | `memoire_status` output |
| Data | Synthetic, non-sensitive text only | |

The evidence file does not say which environment the warmup shell used. Both cache variables were
empty when the host was checked, so the warmup may have used a different cache directory than the
client did. This was not resolved.

## Configuration

Entry added under `"mcpServers"` in the live `claude_desktop_config.json` (redacted):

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

The file that this MSIX build actually read:

```text
C:\Users\<user>\AppData\Local\Claude-Data\<package-dir>\claude_desktop_config.json
```

On this install the files under `AppData\Roaming\Claude\` and `LocalCache\Roaming\Claude\` were
ignored. Use **Settings -> Developer -> Edit Config** in Claude Desktop to open the file the app
reads, rather than guessing a path.

## Results

| # | Check | Result | Notes |
|---|---|---|---|
| 1 | Server starts from the `uvx` config and tools are listed | PASS | 14 tools (4 read-only, 10 write or delete); no `memoire_clear`, `memoire_import` or `memoire_unquarantine`. Tool names were not copied into the evidence file. |
| 2 | `memoire_health` | PASS | `status: "ready"`, `native_extension_available: true`, `model_loaded_in_process: false` before the first embedder use. |
| 3 | `memoire_status` on a missing database | PASS | `exists: false`, `db_size_bytes: 0`, `total_memories: 0`. Consistent with the missing-database no-create behaviour; the file system was not inspected separately. |
| 4 | `memoire_remember` (single synthetic sentence) | PASS | `chunks_stored: 1`, `memory_ids: [1]`. The first call loaded the embedder; its duration was not recorded and it did not hit a client timeout. |
| 5 | `memoire_recall` of that sentence | PASS | `state: "trial"`, `exposure: "trial"`, `trust: 0.5`, `uncertainty: 1.0`. |
| 6 | `memoire_reinforce` with `task_succeeded: true` | PASS | `reinforced: true`. The parameter is `task_succeeded` (not `task_passed`). The `agent_output` text that was passed was not recorded. |
| 7 | `memoire_recall` after reinforcement | PASS | `trust` `0.6`, `uncertainty` `0.8`, `exposure: "hint"`, `state` still `"trial"`. Matches `(2+s)/(4+s+f)` with `s=1`, `f=0`; one data point. |
| 8 | Persistence after client restart | PASS | `session_id` changed from `mcp-14356-3860294e963a` to `mcp-16680-a7fcfc57aa06`; `exists: true`; `total_memories: 1`; recall returned id 1 with `trust` about `0.6`, `exposure: "hint"`. How the client was restarted was not recorded. |
| 9 | Mixed prose and fenced Python in namespace `chunker-check` | PARTIAL | `chunks_stored: 2`, `memory_ids: [2, 3]`. The text of id 2 (the prose) was read back and matches. The text of id 3 (the code, a `verify_sig` function) was **not inspected**. |
| 10 | `memoire_count` in `chunker-check` | PASS | `total_memories: 2`. |
| 11 | `memoire_recall` in `chunker-check` | PASS | Returned only id 2. Consistent with the default `trial_cap=1` (`memoire_status` reported `trial_cap: null`, no override). It is not evidence about id 3 either way. |
| 12 | Package versions confirmed by the server | PARTIAL | `memoire_health` has no version fields. Versions were confirmed indirectly: the `memoire-mcp==0.2.1` pin in `args`, the `--warmup` run, and the `memoire-engine>=0.2.1,<0.3.0` requirement. |
| 13 | Second reinforcement of the same memory in one server process is refused | NOT EXECUTED | The once-per-(memory, `SESSION_ID`) rule was not tested live in this run. |
| 14 | Promotion to `active` / `follow` (three reinforcements across three server processes) | NOT EXECUTED | |
| 15 | `memoire_penalize`, `memoire_batch_feedback`, `memoire_forget`, `memoire_export`, `memoire_recall_explained`, `memoire_identify_gaps`, `memoire_namespace_health`, `memoire_resolve_conflicts` | NOT EXECUTED | Only the calls listed in this file were made. |
| 16 | Admin tools (`MEMOIRE_ENABLE_ADMIN_TOOLS=1`) | NOT EXECUTED | |
| 17 | Claude Code | NOT EXECUTED | |
| 18 | Cursor | NOT EXECUTED | |
| 19 | macOS, Linux | NOT EXECUTED | |

`created_at` `1797670586` (id 1) converts to `2026-12-19T08:56:26Z`, and `1797670720` (id 2) to
`2026-12-19T08:58:40Z`, matching the date in the canary text.

## Raw outputs

### Chat 1

`memoire_health`:

```json
{
  "ok": true,
  "error": null,
  "status": "ready",
  "native_extension_available": true,
  "model_loaded_in_process": false
}
```

`memoire_status`:

```json
{
  "ok": true,
  "error": null,
  "status": "ok",
  "db_path": "<test-dir>\\test.db",
  "exists": false,
  "db_size_bytes": 0,
  "total_memories": 0,
  "session_id": "mcp-14356-3860294e963a",
  "trial_cap": null
}
```

`memoire_remember`:

```json
{
  "ok": true,
  "error": null,
  "chunks_stored": 1,
  "memory_ids": [
    1
  ]
}
```

`memoire_recall`:

```json
{
  "ok": true,
  "error": null,
  "memories": [
    {
      "id": 1,
      "content": "Synthetic test canary 2026-12-19: internal billing ledger port is 47291 and requires Decimal rounding.",
      "score": 0.6352625489234924,
      "trust": 0.5,
      "uncertainty": 1.0,
      "state": "trial",
      "exposure": "trial",
      "created_at": 1797670586,
      "status": "Unverified: no feedback recorded yet. Treat as a hint and verify before acting."
    }
  ]
}
```

### Chat 2

`memoire_recall` for "internal billing ledger port":

```json
{
  "ok": true,
  "error": null,
  "memories": [
    {
      "id": 1,
      "content": "Synthetic test canary 2026-12-19: internal billing ledger port is 47291 and requires Decimal rounding.",
      "score": 0.6352562308311462,
      "trust": 0.5,
      "uncertainty": 1.0,
      "state": "trial",
      "exposure": "trial",
      "created_at": 1797670586,
      "status": "Unverified: no feedback recorded yet. Treat as a hint and verify before acting."
    }
  ]
}
```

`memoire_reinforce` for memory id 1 (`task_succeeded: true`):

```json
{
  "ok": true,
  "error": null,
  "memory_id": 1,
  "reinforced": true
}
```

`memoire_recall` for "internal billing ledger port":

```json
{
  "ok": true,
  "error": null,
  "memories": [
    {
      "id": 1,
      "content": "Synthetic test canary 2026-12-19: internal billing ledger port is 47291 and requires Decimal rounding.",
      "score": 0.655254602432251,
      "trust": 0.6000000238418579,
      "uncertainty": 0.800000011920929,
      "state": "trial",
      "exposure": "hint",
      "created_at": 1797670586,
      "status": "Has some feedback evidence but is below the follow threshold; verify before acting."
    }
  ]
}
```

The Chat 2 calls did not include `memoire_status`, so this record does not show whether Chats 1 and
2 shared one server process.

### Chat 3 (after the client restart)

`memoire_status` (namespace `default`):

```json
{
  "ok": true,
  "error": null,
  "status": "ok",
  "db_path": "<test-dir>\\test.db",
  "exists": true,
  "db_size_bytes": 40960,
  "total_memories": 1,
  "session_id": "mcp-16680-a7fcfc57aa06",
  "trial_cap": null
}
```

`memoire_recall` for "internal billing ledger port":

```json
{
  "ok": true,
  "error": null,
  "memories": [
    {
      "id": 1,
      "content": "Synthetic test canary 2026-12-19: internal billing ledger port is 47291 and requires Decimal rounding.",
      "score": 0.6552518010139465,
      "trust": 0.5999996066093445,
      "uncertainty": 0.800000011920929,
      "state": "trial",
      "exposure": "hint",
      "created_at": 1797670586,
      "status": "Has some feedback evidence but is below the follow threshold; verify before acting."
    }
  ]
}
```

`memoire_remember` in namespace `chunker-check` (prose followed by a fenced Python function):

```json
{
  "ok": true,
  "error": null,
  "chunks_stored": 2,
  "memory_ids": [
    2,
    3
  ]
}
```

`memoire_count` in namespace `chunker-check`:

```json
{
  "ok": true,
  "error": null,
  "exists": true,
  "total_memories": 2
}
```

`memoire_recall` for "webhook HMAC signatures" in namespace `chunker-check`:

```json
{
  "ok": true,
  "error": null,
  "memories": [
    {
      "id": 2,
      "content": "Always verify webhook HMAC signatures before parsing JSON.",
      "score": 0.7707464098930359,
      "trust": 0.5,
      "uncertainty": 1.0,
      "state": "trial",
      "exposure": "trial",
      "created_at": 1797670720,
      "status": "Unverified: no feedback recorded yet. Treat as a hint and verify before acting."
    }
  ]
}
```

The `trust` value after the restart (`0.5999996...`) differs from the value before it
(`0.6000000...`) in the seventh decimal place. Time-based regression toward `0.5` is a plausible
cause (see "Trust and Policy" in the repository README), but this was not checked.

## Gaps and findings

1. **Claude Desktop MSIX configuration path.** The file the app read was under
   `AppData\Local\Claude-Data\<package-dir>\`, not under `AppData\Roaming\Claude\` or
   `LocalCache\Roaming\Claude\`. Testers should open the file through **Settings -> Developer ->
   Edit Config**.
2. **Claude Desktop version.** `Get-AppxPackage` reported `19.39161.1.0`; the note in the evidence
   file says `19.39161.4`. Both are recorded because **Help -> About** was not checked.
3. **`memoire_health` reports no package versions.** It returns `status`, `native_extension_available`
   and `model_loaded_in_process` only. The `memoire-mcp` and `memoire-engine` versions in this run
   rest on the `memoire-mcp==0.2.1` pin, the warmup run and the dependency range, not on anything the
   server printed. Minor gap; no change was made.
4. **The code chunk (id 3) was never read.** `chunks_stored: 2`, `memory_ids: [2, 3]`,
   `memoire_count: 2` and the text of id 2 were verified. The text of id 3 was not inspected before
   the disposable database was deleted (`Remove-Item "test.db*"`), so this run does **not** show that
   the `verify_sig` body, or the fence handling around it, was stored correctly. The chunker change in
   `0.2.1` is covered by unit and integration tests in the repository, which this run did not
   execute. The exact input text, and whether its fence carried a language tag, were not recorded.
5. **Duplicate-reinforcement refusal was not tested.** That `SESSION_ID` allows one reinforcement
   per memory per server process is documented and was not observed here.
6. **`memoire_reinforce` parameter names.** The tool takes `memory_id`, `agent_output` and
   `task_succeeded` (and an optional `namespace`). The success flag is `task_succeeded`, not
   `task_passed`. `agent_output` is required and is used for text attribution. The text used in this
   run was not recorded.
7. **Restart method not recorded.** The `session_id` change shows that a new server process started
   between Chat 2 and Chat 3. It does not show whether the client was fully quit from the system
   tray or restarted another way.
8. **Cache environment for the warmup was not recorded** (see [Environment](#environment)).
9. **Provenance.** The values in the environment table marked "maintainer report" come from the
   maintainer's notes on this run, not from output pasted into the evidence file.
