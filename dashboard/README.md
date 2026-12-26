# Memoire Dashboard (Experimental, Local-Only)

Local Next.js development UI for inspecting Memoire SQLite databases and MCP telemetry logs.
**Production deployment (`next start`, reverse proxies, or non-loopback binding) is unsupported**
(see [`../SECURITY.md`](../SECURITY.md)).

## Prerequisites

Start the local-only `memoire-server` first (`127.0.0.1:6779` by default):

```bash
./target/release/memoire-server
```

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `MEMOIRE_SERVER_URL` | `http://localhost:6779` | Base URL for `memoire-server`. |
| `MEMOIRE_ALLOWED_PATHS` | Repository root (parent of `dashboard/`) | Comma-separated directories the dashboard API routes may access. |
| `MEMOIRE_API_TOKEN` | Unset | Optional Bearer token forwarded to `memoire-server` when set. |

## Development

```bash
npm ci
npx tsc --noEmit
npm test
npm run dev   # runs `next dev -H 127.0.0.1`, open http://127.0.0.1:3000
```

API routes apply loopback `Host`/`Origin`/`Sec-Fetch-Site` and JSON `Content-Type` checks
(`src/lib/localGuard.ts`), read up to a 2 MiB tail of `~/.memoire/logs/mcp-server.jsonl`, and
accept `?ns=<namespace>` on `GET /api/databases`. The destructive `clear` action is disabled.
