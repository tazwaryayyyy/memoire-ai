import argparse
import functools
import importlib.metadata
import inspect
import json
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Annotated, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar,
)
from urllib.parse import unquote, urlparse

import anyio.to_thread
from mcp.server.fastmcp import Context, FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

# Prefer an installed `memoire_engine` (pip / uv / `maturin develop`). Only when
# it is not importable at all do we fall back to the source checkout's
# bindings/python, appended (not inserted) so an installed copy always wins.
# In a packaged install that directory does not exist and nothing is added.
# Layout: <repo>/mcp-server/memoire_mcp/server.py -> parents[2] is the repo root.
_SOURCE_BINDINGS = Path(__file__).resolve().parents[2] / "bindings" / "python"
try:
    import memoire_engine  # noqa: F401
except ModuleNotFoundError as _exc:
    if _exc.name != "memoire_engine":
        raise
    if (_SOURCE_BINDINGS / "memoire_engine").is_dir():
        sys.path.append(str(_SOURCE_BINDINGS))
    # Otherwise the import below raises the normal ModuleNotFoundError.

from memoire_engine import Memoire  # noqa: E402
from memoire_engine.client import _TRUST_EPS, _get_lib, policy_thresholds  # noqa: E402

# Setup structured logging

class JsonFormatter(logging.Formatter):
    def formatTime(self, record: logging.LogRecord, datefmt: Optional[str] = None) -> str:
        # time.strftime has no %f and formatTime uses local time, so build a
        # genuine UTC ISO-8601 timestamp explicitly.
        return (
            datetime.fromtimestamp(record.created, tz=timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": self.formatTime(record),
            "levelname": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        for key, val in record.__dict__.items():
            if key not in {"args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName", "levelname", "levelno", "lineno", "module", "msecs", "msg", "name", "pathname", "process", "processName", "relativeCreated", "stack_info", "thread", "threadName"}:
                log_data[key] = val
        return json.dumps(log_data, default=str)


def _resolve_log_level(raw: Optional[str]) -> int:
    """Map MEMOIRE_LOG_LEVEL to a logging level; unknown values mean INFO."""
    level = logging.getLevelName((raw or "INFO").strip().upper())
    return level if isinstance(level, int) else logging.INFO


logger = logging.getLogger("memoire.mcp")
_raw_log_level = os.environ.get("MEMOIRE_LOG_LEVEL")
logger.setLevel(_resolve_log_level(_raw_log_level))

# Console handler logging raw messages to stderr for immediate agent visibility
console_handler = logging.StreamHandler(sys.stderr)
console_formatter = logging.Formatter(
    "%(asctime)s %(levelname)s %(name)s %(message)s")
console_handler.setFormatter(console_formatter)
logger.addHandler(console_handler)
logger.propagate = False

if _raw_log_level and not isinstance(
        logging.getLevelName(_raw_log_level.strip().upper()), int):
    logger.warning("Unknown MEMOIRE_LOG_LEVEL=%r; using INFO", _raw_log_level)

# File handler logging structured JSON lines under user directory
try:
    log_dir = Path.home() / ".memoire" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "mcp-server.jsonl"

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())
    logger.addHandler(file_handler)
except Exception as _exc:
    logger.warning("Could not initialize file logging: %r", _exc)

# Initialize FastMCP server
mcp = FastMCP("Memoire MCP Server")

# Cache native Memoire handles and serialize access per (database, namespace) pair.
# The Python binding wraps a single FFI handle, so requests for the same
# (db_path, namespace) combination must not call it concurrently.
_memoire_instances: Dict[Tuple[str, str], Memoire] = {}
_memoire_locks: Dict[Tuple[str, str], threading.Lock] = {}
_instance_lock = threading.Lock()
T = TypeVar("T")

# One id per server process. Reinforcement tools pass it to the engine, which refuses a
# second reinforcement of a memory that this session has already reinforced.
# Two concurrent clients (each with its own server process) get different ids.
# It is deliberately NOT used for penalties: an id that spans the whole process would
# cap a memory at one failure per process, so it could never reach quarantine. Penalties
# are deduplicated only when the caller supplies a per-outcome `event_id`.
SESSION_ID = f"mcp-{os.getpid()}-{uuid.uuid4().hex[:12]}"

MAX_EVENT_ID_LENGTH = 256


def clean_event_id(event_id: Optional[str]) -> Optional[str]:
    """Normalise an optional penalty `event_id`.

    ``None`` and blank / whitespace-only strings mean "no idempotency key" (the same
    rule the engine applies). Surrounding whitespace is stripped. Raises ValueError for
    a key longer than ``MAX_EVENT_ID_LENGTH`` characters.
    """
    if event_id is None:
        return None
    cleaned = event_id.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_EVENT_ID_LENGTH:
        raise ValueError(f"event_id must be at most {MAX_EVENT_ID_LENGTH} characters")
    return cleaned


def unique_ids(memory_ids: List[int]) -> List[int]:
    """Drop repeated ids, keeping first-seen order (``[5, 5]`` counts as ``[5]``)."""
    return list(dict.fromkeys(memory_ids))


def penalize_memories(
    memoire: Memoire,
    memory_ids: List[int],
    failure_severity: float,
    event_id: Optional[str],
) -> List[dict]:
    """Call the engine's penalty, passing ``event_id`` only when one was supplied.

    Omitting the keyword when it is absent keeps this working against engine builds
    that predate ``event_id`` (those simply have no cross-call idempotency).
    """
    if event_id is None:
        return memoire.penalize_if_used(memory_ids, failure_severity)
    return memoire.penalize_if_used(memory_ids, failure_severity, event_id=event_id)


def trial_cap_from_env() -> Optional[int]:
    """Operator override for the engine's `trial_cap` (MEMOIRE_TRIAL_CAP).

    `trial_cap` bounds how many unverified memories (no feedback yet) one recall may
    return; the engine default is 1, so until feedback arrives a recall returns at most
    one result. Unset or blank keeps the engine default. A non-integer or negative value
    raises ValueError rather than being silently ignored.
    """
    raw = os.environ.get("MEMOIRE_TRIAL_CAP", "").strip()
    if not raw:
        return None
    try:
        cap = int(raw)
    except ValueError:
        cap = -1
    if cap < 0:
        raise ValueError(
            f"MEMOIRE_TRIAL_CAP must be a non-negative integer, got {raw!r}")
    return cap


def ok_response(**payload: Any) -> Dict[str, Any]:
    """Return a stable success envelope for MCP tool callers."""
    return {"ok": True, "error": None, **payload}


def error_response(code: str, message: str, **details: Any) -> Dict[str, Any]:
    """Return a stable error envelope without leaking Python tracebacks to tools."""
    return {
        "ok": False,
        "error": {
            "code": code,
            "message": message,
            "details": details,
        },
    }



def serialize_memory(memory: Any) -> Dict[str, Any]:
    """Serialize native/PyO3 Memory objects while tolerating older bindings."""
    return {
        "id": memory.id,
        "content": memory.content,
        "score": memory.score,
        "trust": memory.trust,
        "trust_variance": getattr(memory, "trust_variance", 0.0),
        "trust_samples": getattr(memory, "trust_samples", 0),
        "trust_last_session_id": getattr(memory, "trust_last_session_id", None),
        "effective_weight": getattr(memory, "effective_weight", 0.0),
        "reinforcement_count": getattr(memory, "reinforcement_count", 0),
        "ingestion_driver": getattr(memory, "ingestion_driver", "Unknown"),
        "uncertainty": memory.uncertainty,
        "state": memory.state,
        "exposure": getattr(memory, "exposure", None),
        "created_at": memory.created_at,
        "last_used_at": getattr(memory, "last_used_at", None),
    }


def _status_message(memory: Any) -> str:
    """Human-readable offer level, derived from the engine's `exposure` label."""
    exposure = getattr(memory, "exposure", None)
    if exposure == "follow":
        return "Verified by feedback and above the follow threshold."
    if exposure == "hint":
        return "Has some feedback evidence but is below the follow threshold; verify before acting."
    if exposure == "trial":
        return "Unverified: no feedback recorded yet. Treat as a hint and verify before acting."
    if exposure == "hidden":
        return (f"WARNING: hidden memory (state={memory.state}); default recall does not "
                "offer it. Use with caution.")
    return "Judge confidence from trust, uncertainty and exposure."


_TRUTHY = {"1", "true", "yes", "on"}


def admin_tools_enabled() -> bool:
    """Destructive / trust-affecting tools are opt-in, set by the operator."""
    return os.environ.get("MEMOIRE_ENABLE_ADMIN_TOOLS", "").strip().lower() in _TRUTHY


def admin_tool(
    fn: Optional[Callable[..., Any]] = None,
    *,
    annotations: Optional[ToolAnnotations] = None,
) -> Any:
    """Expose a function as an MCP tool only if MEMOIRE_ENABLE_ADMIN_TOOLS is truthy.

    Usable bare (`@admin_tool`) or with MCP annotations
    (`@admin_tool(annotations=ToolAnnotations(...))`).

    An LLM agent (and anything that can steer it, such as injected text in a
    fetched page) must not be able to wipe or bulk-load memory by default.
    The flag is read when the module is imported, which decides whether the
    tool is listed at all, and again on every call as defence in depth.
    """
    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        def refusal() -> Dict[str, Any]:
            logger.warning("event=admin_tool_denied tool=%s", func.__name__)
            return error_response(
                "admin_tools_disabled",
                f"{func.__name__} is disabled by server configuration; the operator "
                "can enable it with MEMOIRE_ENABLE_ADMIN_TOOLS=1.",
            )

        # FastMCP decides sync vs async with `inspect.iscoroutinefunction` on the
        # callable it is given. A sync wrapper around an `async def` tool would hand
        # it an un-awaited coroutine, so the wrapper must be async for async tools.
        if inspect.iscoroutinefunction(func):
            @functools.wraps(func)
            async def guarded(*args: Any, **kwargs: Any) -> Any:
                if not admin_tools_enabled():
                    return refusal()
                return await func(*args, **kwargs)
        else:
            @functools.wraps(func)
            def guarded(*args: Any, **kwargs: Any) -> Any:
                if not admin_tools_enabled():
                    return refusal()
                return func(*args, **kwargs)

        if admin_tools_enabled():
            return mcp.tool(annotations=annotations)(guarded)
        return guarded

    return decorate if fn is None else decorate(fn)


# Upper bound on one memoire_import call: every entry is re-embedded.
_MAX_IMPORT_MEMORIES = 1000


def run_memoire(
    ctx: Context,
    operation: Callable[[Memoire], T],
    namespace: str = "default",
    *,
    db_path: Optional[str] = None,
) -> T:
    """Run one operation against the per-DB Memoire handle under its lock.

    Blocking: it may build the handle (loading the embedding model) and runs the whole
    operation inside the native engine. Tools call it through `run_memoire_async`.
    Pass `db_path` when the caller already resolved it, so that the path it checked and
    the path that gets opened cannot differ.
    """
    if db_path is None:
        db_path = get_db_path(ctx)
    memoire = get_memoire(db_path, namespace)
    with get_memoire_lock(db_path, namespace):
        return operation(memoire)


async def run_memoire_async(
    ctx: Context,
    operation: Callable[[Memoire], T],
    namespace: str = "default",
    *,
    db_path: Optional[str] = None,
) -> T:
    """`run_memoire` on a worker thread, so a slow call never stalls the event loop.

    FastMCP runs a sync tool directly on the event loop, so one multi-second embedding
    call would block every other request (including `memoire_health`) until it
    returned. Offloading is only half of the fix: the worker thread keeps the event
    loop responsive only if the native engine releases the GIL while it works, which
    `memoire-engine` builds after 0.1.1 do. Against 0.1.1 the tools are still correct,
    but the loop stays blocked for the duration of each native call.

    The worker is not abandoned when the request is cancelled through an anyio cancel
    scope, which is how the MCP SDK cancels a request and shuts down: with the default
    `abandon_on_cancel=False` the call waits for the thread, so a cancelled request
    cannot leave a write half-applied in the background. (A bare `asyncio.Task.cancel()`
    would not wait; nothing in the server cancels that way.)
    """
    return await anyio.to_thread.run_sync(
        functools.partial(run_memoire, ctx, operation, namespace, db_path=db_path))


_NATIVE_EXTENSION_HINT = (
    "The native Memoire extension (memoire_engine.memoire_engine, built with PyO3/maturin) "
    "could not be loaded. From a source checkout, activate a virtualenv and run "
    "`maturin develop --release` inside bindings/python (needs a Rust toolchain), "
    "then start this server with that virtualenv's Python. MEMOIRE_LIB and "
    "`cargo build --release` are not used by the Python package."
)


def startup_health_check() -> Dict[str, Any]:
    """Verify that the native Memoire extension (PyO3) is importable.

    This does not open a database or load the embedding model.
    """
    try:
        _get_lib()
    except Exception as exc:
        logger.exception("event=startup_health_failed")
        return error_response(
            "native_library_unavailable",
            _NATIVE_EXTENSION_HINT,
            exception=repr(exc),
        )

    return ok_response(status="ready")


def model_loaded_in_process() -> bool:
    """True once this process has built at least one native Memoire handle.

    Handles are cached only after `Memoire(...)` returned, and constructing one loads the
    embedding model, so a non-empty cache means the model is loaded in this process.
    `memoire-mcp --warmup` runs in a different process and never touches this cache.

    Deliberately lock-free: `get_memoire` holds `_instance_lock` for the whole (possibly
    tens of seconds long) first construction, and a health check must not wait for it.
    Reading the length of a dict is safe without the lock.
    """
    return len(_memoire_instances) > 0


def _dist_version(dist_name: str, module_fallback: Any = None) -> Optional[str]:
    """Read package version from metadata without locks, DB access, or model loading."""
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return getattr(module_fallback, "__version__", None) if module_fallback is not None else None


_DRIVE_HOST_RE = re.compile(r"^[A-Za-z]:$")
_DRIVE_PATH_RE = re.compile(r"^/[A-Za-z]:(?:/|$)")


def _file_uri_to_path(uri: Any, *, windows: Optional[bool] = None) -> Optional[str]:
    r"""Convert a file:// URI to a local path; None for anything else.

    `windows` selects Windows path semantics and defaults to the host OS. It is a
    parameter so that the Windows forms can be tested on any platform.

    Forms handled:
      file:///C:/Users/me/proj      -> C:/Users/me/proj          (Windows)
      file://C:/Users/me/proj       -> C:/Users/me/proj          (Windows; a drive
                                       letter that a sloppy client put in the host)
      file://server/share/dir       -> \\server\share\dir        (Windows UNC)
      file://localhost/C:/x         -> same as file:///C:/x
      file:///home/me/proj          -> /home/me/proj             (POSIX)

    A URI naming a remote host on a POSIX host is not a local path and gives None.
    """
    if windows is None:
        windows = os.name == "nt"
    if not isinstance(uri, str):
        return None
    try:
        parsed = urlparse(uri)
    except ValueError:
        return None
    if parsed.scheme != "file":
        return None
    host = parsed.netloc
    path = unquote(parsed.path)
    if "\x00" in host or "\x00" in path:
        return None

    # `file://C:/x` parses as host "C:" and path "/x": the drive belongs to the path.
    if _DRIVE_HOST_RE.match(host):
        host, path = "", "/" + host + path
    if host.lower() == "localhost":
        host = ""

    if host:
        if not windows or not path.strip("/"):
            return None  # a remote host on POSIX, or a UNC name without a share
        return "\\\\" + host + path.replace("/", "\\")
    if windows and _DRIVE_PATH_RE.match(path):
        path = path[1:]  # "/C:/x" -> "C:/x"
    return path


class DbPathError(ValueError):
    """The database location is not acceptable."""


_MAX_MEMOIRE_PATH_FILE_CHARS = 4096


def _read_memoire_path_override(project_root: str) -> Optional[str]:
    """Return the resolved `.memoire_path` target, or None if not configured.

    `.memoire_path` lives in the workspace, which may be a freshly cloned and
    untrusted repository, so its target must resolve (symlinks included) to a
    location inside the workspace root. Pointing elsewhere is what the explicit
    MEMOIRE_DB_PATH / MEMOIRE_DB environment variables are for. The target is
    deliberately not echoed in errors: the file could be a symlink to some
    unrelated file whose first line would otherwise be disclosed.
    """
    marker = os.path.join(project_root, ".memoire_path")
    if not os.path.isfile(marker):
        return None
    with open(marker, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read(_MAX_MEMOIRE_PATH_FILE_CHARS + 1)
    if len(raw) > _MAX_MEMOIRE_PATH_FILE_CHARS:
        raise DbPathError(".memoire_path is too large")
    first_line = next((line.strip() for line in raw.splitlines() if line.strip()), "")
    if not first_line:
        return None
    if "\x00" in first_line:
        raise DbPathError(".memoire_path contains an invalid path")

    root_real = os.path.realpath(project_root)
    # An absolute first_line replaces root_real in join(); containment decides.
    target = os.path.realpath(os.path.join(root_real, first_line))
    try:
        inside = os.path.commonpath([root_real, target]) == root_real
    except ValueError:  # e.g. different drives on Windows
        inside = False
    if not inside or target == root_real:
        raise DbPathError(
            ".memoire_path must name a file inside the workspace root. To use a "
            "database elsewhere, set MEMOIRE_DB_PATH explicitly."
        )
    return target


_MEMORY_DB = ":memory:"


def _explicit_db_path() -> Optional[str]:
    """MEMOIRE_DB_PATH, then MEMOIRE_DB, trimmed; unset, empty and blank all mean unset."""
    for name in ("MEMOIRE_DB_PATH", "MEMOIRE_DB"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def _workspace_root_from_client(params: Any) -> Optional[str]:
    """First usable `file://` workspace folder, else `rootUri`, from initialize params.

    `workspaceFolders` is a non-standard extra, so pydantic hands it over as the raw
    JSON: a list of dicts from a real client, objects in tests. Both shapes are read.
    A folder that is not a usable `file://` URI is skipped, not treated as the end.
    """
    folders = getattr(params, "workspaceFolders", None)
    if isinstance(folders, (list, tuple)):
        for folder in folders:
            uri = folder.get("uri") if isinstance(folder, Mapping) else getattr(folder, "uri", None)
            candidate = _file_uri_to_path(uri)
            if candidate:
                return candidate
    return _file_uri_to_path(getattr(params, "rootUri", None)) or None


def get_db_path(ctx: Context) -> str:
    """Resolve the database path.

    Precedence, highest first:
      1. MEMOIRE_DB_PATH, then MEMOIRE_DB: explicit operator configuration,
         trusted as given (any location). Surrounding whitespace is trimmed and a
         blank value counts as unset.
      2. `<root>/.memoire_path`: workspace-controlled, so it must resolve
         inside `<root>` (DbPathError otherwise).
      3. `<root>/memoire.db`.

    A file path is returned absolute with symlinks resolved, so two spellings of one
    file share one handle and lock, and a later existence check and the open agree on
    the same path. `:memory:` is returned unchanged.

    Workspace root: the MCP spec's initialize params carry no workspace folder,
    so this normally falls back to the server's cwd. Clients that send
    non-standard `workspaceFolders` / `rootUri` extras in initialize are
    honoured via `session.client_params` (pydantic keeps extras).
    """
    explicit = _explicit_db_path()
    if explicit:
        return explicit if explicit == _MEMORY_DB else os.path.realpath(explicit)

    project_root = os.getcwd()

    try:
        request_context = getattr(ctx, "request_context", None)
        session = getattr(request_context, "session", None)
        params = getattr(session, "client_params", None)
        if params is not None:
            candidate = _workspace_root_from_client(params)
            if candidate:
                project_root = candidate
    except Exception as e:
        # Safe fallback
        logger.warning("event=context_path_fallback error=%r", e)

    override = _read_memoire_path_override(project_root)
    if override:
        return override

    return os.path.realpath(os.path.join(project_root, "memoire.db"))


def get_memoire(db_path: str, namespace: str = "default") -> Memoire:
    """Get or create the Memoire instance for the given db_path and namespace."""
    cache_key = (db_path, namespace)
    with _instance_lock:
        if cache_key not in _memoire_instances:
            logger.info("event=memoire_init db_path=%s namespace=%s",
                        db_path, namespace)
            options: Dict[str, Any] = {}
            trial_cap = trial_cap_from_env()
            if trial_cap is not None:
                options["trial_cap"] = trial_cap
            _memoire_instances[cache_key] = Memoire(db_path, namespace, **options)
            _memoire_locks[cache_key] = threading.Lock()
    return _memoire_instances[cache_key]


def get_memoire_lock(db_path: str, namespace: str = "default") -> threading.Lock:
    """Return the per-(database, namespace) lock, creating the handle if needed."""
    cache_key = (db_path, namespace)
    get_memoire(db_path, namespace)
    return _memoire_locks[cache_key]


def _resolve_db(ctx: Context) -> Tuple[str, bool]:
    """Resolve the database path and say whether there is a database to read.

    True for `:memory:` (a handle always has one) and for a file that exists; False for
    a file path with nothing at it yet, where opening a handle would create an empty
    database and load the embedding model. Blocking (it may read `.memoire_path` and
    stats the path): call it from a worker thread.
    """
    db_path = get_db_path(ctx)
    return db_path, db_path == _MEMORY_DB or os.path.exists(db_path)


def _db_size_bytes(db_path: str) -> int:
    """Size of the database file plus SQLite WAL/SHM sidecars on disk (#130)."""
    if db_path == _MEMORY_DB:
        return 0
    total = 0
    for candidate in (db_path, f"{db_path}-wal", f"{db_path}-shm"):
        if os.path.exists(candidate):
            total += os.path.getsize(candidate)
    return total


_NamespaceParam = Annotated[
    str,
    Field(description=(
        "Memory namespace to operate on. Namespaces share one database file but never "
        "read or change each other's rows. Default: default.")),
]
_RecallQueryParam = Annotated[
    str,
    Field(description="Natural-language text to search for. Must not be blank."),
]
_RecallTopKParam = Annotated[
    int,
    Field(description=(
        "Maximum number of memories to return, 1 to 50 (default 5). Values outside "
        "that range are rejected.")),
]
_IncludeShadowParam = Annotated[
    bool,
    Field(description=(
        "Operator/debugging view: also return hidden memories (shadow, probationary, "
        "quarantined) and skip the trial cap. Leave false for normal use. Default false.")),
]
_MemoryIdsParam = Annotated[
    List[int],
    Field(description=(
        "Ids of the memories to give feedback on (positive integers from memoire_remember "
        "or memoire_recall). Must not be empty; repeated ids count once.")),
]


@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False))
async def memoire_remember(
    content: Annotated[str, Field(description=(
        "Text to store. It is split into chunks that are embedded and saved separately. "
        "Must not be blank."))],
    ctx: Context,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Chunk, embed and store `content` as new memories; returns `chunks_stored` and `memory_ids`.
    A chunk identical to an existing memory is skipped and gets no id. A new chunk that
    contradicts an existing memory can cause one of the two to be hidden from default recall;
    an operator can restore it with memoire_unquarantine (admin tool, needs
    MEMOIRE_ENABLE_ADMIN_TOOLS=1). To read memories use memoire_recall; to give feedback on
    one use memoire_reinforce or memoire_penalize.
    """
    if not content or not content.strip():
        return error_response("invalid_argument", "content must not be empty")

    try:
        ids = await run_memoire_async(ctx, lambda memoire: memoire.remember_ids(
            content), namespace=namespace)
        # memory_ids are what memoire_reinforce / memoire_penalize take. A chunk that
        # exactly duplicates an existing memory is not stored and has no id here.
        return ok_response(chunks_stored=len(ids), memory_ids=list(ids))
    except Exception as e:
        logger.exception("event=memoire_remember_failed")
        return error_response("remember_failed", str(e))


_EMPTY_RECALL_HINT = (
    "No memories were returned for this namespace/database. Check the database path "
    "(memoire_status) and namespace, or store a memory first")


def empty_recall_hint(include_shadow: bool) -> str:
    """Hint attached to a recall that returned nothing (and only to such a recall).

    The default recall has no relevance cutoff, so an empty result is never a sign that the
    query was too vague. The clause about omitted rows is dropped for the operator view
    (`include_shadow=True`), where hidden rows are not omitted.
    """
    if include_shadow:
        return _EMPTY_RECALL_HINT + "."
    return (_EMPTY_RECALL_HINT +
            "; hidden or policy-filtered memories are omitted by the recall policy.")


@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
async def memoire_recall(
    query: _RecallQueryParam,
    ctx: Context,
    top_k: _RecallTopKParam = 5,
    include_shadow: _IncludeShadowParam = False,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Return up to `top_k` memories most similar to `query`, each with trust, uncertainty,
    state, a `status` message and an `exposure` label: "follow" (verified, trust >= 0.70),
    "hint" (some feedback, lower trust), "trial" (no feedback yet) or "hidden".
    Default recall returns only live memories and at most `trial_cap` unverified ones
    (engine default 1, MEMOIRE_TRIAL_CAP), so before any feedback it can return a single
    result; an empty result carries a `hint`. It updates `last_used_at` on the memories it
    returns; use memoire_recall_explained when you also need the ranking reasons.
    """
    if not query or not query.strip():
        return error_response("invalid_argument", "query must not be empty")
    if top_k < 1 or top_k > 50:
        return error_response("invalid_argument", "top_k must be between 1 and 50", top_k=top_k)

    try:
        results = await run_memoire_async(ctx, lambda memoire: memoire.recall(
            query, top_k=top_k, include_hidden=include_shadow), namespace=namespace)
        memories = [
            {
                "id": r.id,
                "content": r.content,
                "score": r.score,
                "trust": r.trust,
                "uncertainty": r.uncertainty,
                "state": r.state,
                "exposure": getattr(r, "exposure", None),
                "created_at": r.created_at,
                "status": _status_message(r),
            }
            for r in results
        ]
        if not memories:
            return ok_response(
                memories=memories, hint=empty_recall_hint(include_shadow))
        return ok_response(memories=memories)
    except Exception as e:
        logger.exception("event=memoire_recall_failed")
        return error_response("recall_failed", str(e))


@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
async def memoire_reinforce(
    memory_id: Annotated[int, Field(description=(
        "Id of the memory to reinforce: a positive integer from memoire_remember or "
        "memoire_recall."))],
    agent_output: Annotated[str, Field(description=(
        "Output the agent produced while doing the task; used to decide whether the memory "
        "was actually used. Must not be blank."))],
    task_succeeded: Annotated[bool, Field(description=(
        "True only if the task is known to have succeeded. Do not guess."))],
    ctx: Context,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Reinforce one memory based on actual use; returns `reinforced`, which reports whether
    feedback was recorded. Deduplicated per session id (one reinforcement per memory per
    session). For several memories with one verdict use memoire_batch_feedback; to record a
    failure use memoire_penalize.
    """
    if memory_id < 1:
        return error_response("invalid_argument", "memory_id must be positive", memory_id=memory_id)
    if not agent_output or not agent_output.strip():
        return error_response("invalid_argument", "agent_output must not be empty")

    try:
        reinforced = await run_memoire_async(
            ctx,
            lambda memoire: memoire.reinforce_if_used(
                memory_id, agent_output, task_succeeded, session_id=SESSION_ID),
            namespace=namespace,
        )
        return ok_response(memory_id=memory_id, reinforced=reinforced)
    except Exception as e:
        logger.exception(
            "event=memoire_reinforce_failed memory_id=%s", memory_id)
        return error_response("reinforce_failed", str(e), memory_id=memory_id)


@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False))
async def memoire_penalize(
    memory_ids: _MemoryIdsParam,
    failure_severity: Annotated[float, Field(description=(
        "Gate in [0.0, 1.0], not a weight: any value above 0 records exactly one failure "
        "per memory (0.5 counts the same as 1.0) and 0 records nothing. Must be finite."))],
    ctx: Context,
    namespace: _NamespaceParam = "default",
    event_id: Annotated[Optional[str], Field(description=(
        "Optional idempotency key, at most 256 characters after trimming. Use one id per "
        "failed outcome so a retry of that outcome is not counted twice, and never reuse "
        "an id for a different failure. Blank means no key; without one every call "
        "counts."))] = None,
) -> dict:
    """
    Record one failure for each memory that contributed to a failed task; returns per-memory
    `outcomes` with trust before and after. Enough failures quarantine a memory (hidden from
    default recall); only an operator can restore it, with memoire_unquarantine (admin tool,
    needs MEMOIRE_ENABLE_ADMIN_TOOLS=1), which also clears its failures. Pass `event_id` so
    a retry is not counted twice; to give one verdict for a set use memoire_batch_feedback.
    """
    if not memory_ids:
        return error_response("invalid_argument", "memory_ids must not be empty")
    if any(memory_id < 1 for memory_id in memory_ids):
        return error_response("invalid_argument", "all memory_ids must be positive", memory_ids=memory_ids)
    if not math.isfinite(failure_severity) or not 0.0 <= failure_severity <= 1.0:
        return error_response(
            "invalid_argument",
            "failure_severity must be between 0.0 and 1.0",
            failure_severity=failure_severity,
        )
    try:
        key = clean_event_id(event_id)
    except ValueError as e:
        return error_response("invalid_argument", str(e))

    try:
        ids = unique_ids(memory_ids)
        results = await run_memoire_async(
            ctx,
            lambda memoire: penalize_memories(memoire, ids, failure_severity, key),
            namespace=namespace,
        )
        return ok_response(outcomes=results)
    except Exception as e:
        logger.exception("event=memoire_penalize_failed")
        return error_response("penalize_failed", str(e))


@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False))
async def memoire_batch_feedback(
    memory_ids: _MemoryIdsParam,
    task_succeeded: Annotated[bool, Field(description=(
        "Explicit verdict for the task: true reinforces every memory, false records one "
        "failure each. Never guess it from task_output."))],
    task_output: Annotated[str, Field(description=(
        "Output of the task. Must not be blank when task_succeeded is true; ignored when "
        "it is false."))],
    ctx: Context,
    namespace: _NamespaceParam = "default",
    event_id: Annotated[Optional[str], Field(description=(
        "Optional idempotency key for the failure path, at most 256 characters after "
        "trimming. Use one id per failed outcome so a retry is not counted twice. Ignored "
        "when task_succeeded is true."))] = None,
) -> dict:
    """
    Apply one verdict to a set of memories used in a task: reinforce each if `task_succeeded`
    is true, otherwise record one failure each (the same as memoire_penalize with severity 1.0).
    Returns `requested` (after dropping repeated ids) and `reinforced` or `penalized`.
    A failure verdict can quarantine a memory (hidden from default recall); only an operator
    can restore it, with memoire_unquarantine (admin tool, needs
    MEMOIRE_ENABLE_ADMIN_TOOLS=1).
    """
    if not memory_ids:
        return error_response("invalid_argument", "memory_ids must not be empty")
    if any(memory_id < 1 for memory_id in memory_ids):
        return error_response("invalid_argument", "all memory_ids must be positive", memory_ids=memory_ids)
    if task_succeeded and (not task_output or not task_output.strip()):
        return error_response("invalid_argument", "task_output must not be empty for successful feedback")
    try:
        key = clean_event_id(event_id)
    except ValueError as e:
        return error_response("invalid_argument", str(e))
    ids = unique_ids(memory_ids)

    try:
        def apply_feedback(memoire: Memoire) -> Dict[str, Any]:
            if not task_succeeded:
                results = penalize_memories(memoire, ids, 1.0, key)
                return ok_response(
                    task_succeeded=False,
                    penalized=len(results),
                    requested=len(ids),
                    outcomes=results,
                )

            reinforced_count = 0
            for mid in ids:
                if memoire.reinforce_if_used(
                        mid, task_output, task_succeeded=True, session_id=SESSION_ID):
                    reinforced_count += 1
            return ok_response(
                task_succeeded=True,
                reinforced=reinforced_count,
                requested=len(ids),
            )

        return await run_memoire_async(ctx, apply_feedback, namespace=namespace)
    except Exception as e:
        logger.exception("event=memoire_batch_feedback_failed")
        return error_response("batch_feedback_failed", str(e))



@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
async def memoire_recall_explained(
    query: _RecallQueryParam,
    ctx: Context,
    top_k: _RecallTopKParam = 5,
    include_shadow: _IncludeShadowParam = False,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Like memoire_recall, but each result also carries `semantic_score`, `rank_score`,
    `effective_weight` and human-readable `reasons` for its ranking.
    It applies the same default filtering and trial cap, updates `last_used_at` on the
    memories it returns, and adds no `hint` when the result is empty.
    """
    if not query or not query.strip():
        return error_response("invalid_argument", "query must not be empty")
    if top_k < 1 or top_k > 50:
        return error_response("invalid_argument", "top_k must be between 1 and 50", top_k=top_k)

    try:
        def op(memoire: Memoire) -> List[Dict[str, Any]]:
            return [
                {
                    "memory": serialize_memory(item.memory),
                    "semantic_score": item.semantic_score,
                    "trust": item.trust,
                    "uncertainty": item.uncertainty,
                    "effective_weight": item.effective_weight,
                    "rank_score": item.rank_score,
                    "reasons": list(item.reasons),
                }
                for item in memoire.recall_explained(
                    query, top_k=top_k, include_hidden=include_shadow)
            ]

        return ok_response(attributions=await run_memoire_async(ctx, op, namespace=namespace))
    except Exception as e:
        logger.exception("event=memoire_recall_explained_failed")
        return error_response("recall_explained_failed", str(e))


@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
async def memoire_identify_gaps(
    queries: Annotated[List[str], Field(description=(
        "Queries to check. Must not be empty; blank entries are skipped."))],
    ctx: Context,
    top_k: Annotated[int, Field(description=(
        "Memories fetched per query, 1 to 20 (default 3). Values outside that range are "
        "rejected."))] = 3,
    min_trust: Annotated[Optional[float], Field(description=(
        "Trust threshold in [0.0, 1.0]. Omit it to use the engine's hint threshold "
        "(currently 0.40)."))] = None,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Report the queries that recall no memory (`no_recall`) or whose best trust is below
    `min_trust` (`low_trust`); returns `gaps` and the `min_trust` used.
    It runs a normal recall per query, so it updates `last_used_at` on the memories it
    returns. Use it to find what to store next; use memoire_recall to read memories.
    """
    if not queries:
        return error_response("invalid_argument", "queries must not be empty")
    if top_k < 1 or top_k > 20:
        return error_response("invalid_argument", "top_k must be between 1 and 20", top_k=top_k)
    if min_trust is not None and (not math.isfinite(min_trust) or not 0.0 <= min_trust <= 1.0):
        return error_response(
            "invalid_argument", "min_trust must be between 0.0 and 1.0", min_trust=min_trust)

    try:
        threshold = policy_thresholds()[1] if min_trust is None else min_trust

        def op(memoire: Memoire) -> List[Dict[str, Any]]:
            gaps = []
            for query in queries:
                if not isinstance(query, str) or not query.strip():
                    continue
                memories = memoire.recall(query, top_k=top_k)
                best_trust = max((m.trust for m in memories), default=0.0)
                best_score = max((m.score for m in memories), default=0.0)
                if not memories or best_trust + _TRUST_EPS < threshold:
                    gaps.append({
                        "query": query,
                        "reason": "no_recall" if not memories else "low_trust",
                        "best_trust": best_trust,
                        "best_score": best_score,
                        "candidate_count": len(memories),
                    })
            return gaps

        return ok_response(
            gaps=await run_memoire_async(ctx, op, namespace=namespace), min_trust=threshold)
    except Exception as e:
        logger.exception("event=memoire_identify_gaps_failed")
        return error_response("identify_gaps_failed", str(e))


@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
async def memoire_namespace_health(
    ctx: Context,
    probes: Annotated[List[str] | None, Field(description=(
        "Optional probe queries used to test recall coverage. Blank entries are skipped. "
        "Omit them to get the memory count without coverage."))] = None,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Report the namespace's `total_memories` and, when `probes` are given, per-probe hits and
    best score/trust plus `coverage`: the share of probes whose best trust reaches the engine's
    hint threshold (null without probes). Probes run normal recalls, so they update
    `last_used_at`. For just the count use memoire_count; for the database path use memoire_status.
    """
    try:
        hint_threshold = policy_thresholds()[1]

        def op(memoire: Memoire) -> Dict[str, Any]:
            total = memoire.count()
            probe_rows = []
            if probes:
                for probe in probes:
                    if not isinstance(probe, str) or not probe.strip():
                        continue
                    memories = memoire.recall(probe, top_k=3)
                    probe_rows.append({
                        "query": probe,
                        "hits": len(memories),
                        "best_score": max((m.score for m in memories), default=0.0),
                        "best_trust": max((m.trust for m in memories), default=0.0),
                    })
            covered = sum(
                1 for row in probe_rows
                if row["hits"] > 0 and row["best_trust"] + _TRUST_EPS >= hint_threshold)
            coverage = covered / len(probe_rows) if probe_rows else None
            return {
                "namespace": namespace,
                "total_memories": total,
                "probe_count": len(probe_rows),
                "coverage": coverage,
                "trust_threshold": hint_threshold,
                "probes": probe_rows,
            }

        return ok_response(health=await run_memoire_async(ctx, op, namespace=namespace))
    except Exception as e:
        logger.exception("event=memoire_namespace_health_failed")
        return error_response("namespace_health_failed", str(e))

@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=True, openWorldHint=False))
async def memoire_status(
    ctx: Context,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Report the resolved database path, whether it exists, its size on disk, `total_memories`
    for the namespace, this server's `session_id` and the MEMOIRE_TRIAL_CAP override
    (`trial_cap`, null when unset). If the resolved path does not exist yet, no database is
    created: `exists` is false and `total_memories` and `db_size_bytes` are 0, so a zero
    count can mean a wrong path: check `db_path`.
    To check the native extension without opening a database use memoire_health.
    """
    db_path = None
    try:
        db_path, exists = await anyio.to_thread.run_sync(_resolve_db, ctx)
        if exists:
            total_memories = await run_memoire_async(
                ctx, lambda memoire: memoire.count(), namespace=namespace, db_path=db_path)
            db_size = await anyio.to_thread.run_sync(_db_size_bytes, db_path)
        else:
            # Opening a handle here would create an empty database at a path that may
            # be wrong, and load the embedding model, just to report 0.
            total_memories, db_size = 0, 0
        return ok_response(
            status="ok",
            db_path=db_path,
            exists=exists,
            db_size_bytes=db_size,
            total_memories=total_memories,
            session_id=SESSION_ID,
            trial_cap=trial_cap_from_env(),
        )
    except Exception as e:
        logger.exception("event=memoire_status_failed")
        return error_response("status_failed", str(e), db_path=db_path)


@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=True, openWorldHint=False))
def memoire_health() -> dict:
    """
    Check that the MCP server can import the native Memoire extension, and report
    `model_loaded_in_process`: whether this server process has built a memory handle and so
    loaded the embedding model, along with `server_version` and `engine_version`. It never
    opens a database, loads the model or downloads it. For the database path and memory
    counts use memoire_status.
    """
    response = startup_health_check()
    if response["ok"]:
        response["native_extension_available"] = True
        response["model_loaded_in_process"] = model_loaded_in_process()
        response["server_version"] = _dist_version("memoire-mcp")
        response["engine_version"] = _dist_version("memoire-engine", memoire_engine)
    else:
        response["error"]["details"]["native_extension_available"] = False
    return response


@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False))
async def memoire_resolve_conflicts(
    memory_id: Annotated[int, Field(description=(
        "Id of the memory to check against the other live memories in the namespace: a "
        "positive integer from memoire_remember or memoire_recall."))],
    ctx: Context,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Run contradiction resolution for one memory; a detected conflict can hide one of the two
    memories from default recall (an operator can restore it with memoire_unquarantine, which
    needs MEMOIRE_ENABLE_ADMIN_TOOLS=1). Returns the engine's actual `resolved` result
    (false when the id does not exist or neutral polarity skips the check, #121).
    """
    if memory_id < 1:
        return error_response("invalid_argument", "memory_id must be positive", memory_id=memory_id)

    try:
        resolved = await run_memoire_async(
            ctx,
            lambda memoire: bool(memoire.resolve_contradictions(memory_id)),
            namespace=namespace,
        )
        return ok_response(memory_id=memory_id, resolved=resolved)
    except Exception as e:
        logger.exception(
            "event=memoire_resolve_conflicts_failed memory_id=%s", memory_id)
        return error_response("resolve_conflicts_failed", str(e), memory_id=memory_id)


@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False))
async def memoire_forget(
    memory_id: Annotated[int, Field(description=(
        "Id of the memory to delete: a positive integer from memoire_remember or "
        "memoire_recall. An id from another namespace is reported as not found."))],
    ctx: Context,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Permanently delete one memory by id; returns `deleted`, which is false (and nothing
    changes) if no such id exists in the namespace. Safe to repeat, and there is no undo.
    To delete every memory in a namespace use memoire_clear (admin tool).
    """
    if memory_id < 1:
        return error_response("invalid_argument", "memory_id must be positive", memory_id=memory_id)

    try:
        success = await run_memoire_async(ctx, lambda memoire: memoire.forget(
            memory_id), namespace=namespace)
        return ok_response(memory_id=memory_id, deleted=success)
    except Exception as e:
        logger.exception("event=memoire_forget_failed memory_id=%s", memory_id)
        return error_response("forget_failed", str(e), memory_id=memory_id)


@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=True, openWorldHint=False))
async def memoire_count(
    ctx: Context,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Return `total_memories`: the number of stored memory chunks in the namespace, including
    hidden ones such as quarantined memories (archived rows are not counted). If the
    database file does not exist yet, `exists` is false and the count is 0; none is created.
    For the database path and size use memoire_status.
    """
    try:
        db_path, exists = await anyio.to_thread.run_sync(_resolve_db, ctx)
        if not exists:
            return ok_response(exists=False, total_memories=0)
        count = await run_memoire_async(
            ctx, lambda memoire: memoire.count(), namespace=namespace, db_path=db_path)
        return ok_response(exists=True, total_memories=count)
    except Exception as e:
        logger.exception("event=memoire_count_failed")
        return error_response("count_failed", str(e))


@admin_tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False))
async def memoire_clear(
    ctx: Context,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Permanently delete ALL memories in the namespace; returns `cleared=true`. Safe to repeat,
    and there is no undo. Admin tool: only available when the server runs with
    MEMOIRE_ENABLE_ADMIN_TOOLS=1. To delete a single memory use memoire_forget.
    """
    try:
        await run_memoire_async(ctx, lambda memoire: memoire.clear(), namespace=namespace)
        return ok_response(cleared=True)
    except Exception as e:
        logger.exception("event=memoire_clear_failed")
        return error_response("clear_failed", str(e))


_NOT_RESTORED_HINT = (
    "Not restored: the id is not a quarantined memory in this namespace (it may be live, "
    "unknown, archived, hidden for another reason, or in another namespace).")
_UNQUARANTINE_NO_DB_HINT = (
    "Not restored: no database exists at the resolved path (check memoire_status); "
    "none was created.")


@admin_tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False))
async def memoire_unquarantine(
    memory_id: Annotated[int, Field(description=(
        "Id of the quarantined memory to restore: a positive integer taken from a "
        "memoire_recall result whose state is quarantined (the operator view lists hidden "
        "memories). An id from another namespace is reported as not restored."))],
    ctx: Context,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Operator action: return one quarantined memory to default recall; returns `restored`.
    It clears the memory's recorded failures, keeps its successes and re-derives its state.
    Restoring the loser of a contradiction makes both contradictory memories live: review
    both and memoire_forget the wrong one, or a later conflict check can hide one again.
    `restored` is false, and nothing changes, if the id is not a quarantined memory in this
    namespace (live, archived, unknown or another namespace's). If the database file does not
    exist yet, `exists` is false and none is created. Safe to repeat, but the cleared failure
    history cannot be recovered. Admin tool: needs MEMOIRE_ENABLE_ADMIN_TOOLS=1.
    """
    if memory_id < 1:
        return error_response("invalid_argument", "memory_id must be positive", memory_id=memory_id)

    try:
        db_path, exists = await anyio.to_thread.run_sync(_resolve_db, ctx)
        if not exists:
            # Opening a handle here would create an empty database at a path that may be
            # wrong, and load the embedding model, just to report that nothing was restored.
            return ok_response(
                memory_id=memory_id, restored=False, exists=False,
                hint=_UNQUARANTINE_NO_DB_HINT)
        restored = bool(await run_memoire_async(
            ctx, lambda memoire: memoire.unquarantine(memory_id),
            namespace=namespace, db_path=db_path))
        if restored:
            return ok_response(memory_id=memory_id, restored=True, exists=True)
        return ok_response(
            memory_id=memory_id, restored=False, exists=True, hint=_NOT_RESTORED_HINT)
    except Exception as e:
        logger.exception("event=memoire_unquarantine_failed memory_id=%s", memory_id)
        return error_response("unquarantine_failed", str(e), memory_id=memory_id)


_UNSUPPORTED_EXPORT_FULL = object()


@mcp.tool(annotations=ToolAnnotations(
    readOnlyHint=True, openWorldHint=False))
async def memoire_export(
    ctx: Context,
    namespace: _NamespaceParam = "default",
    include_quarantined: Annotated[bool, Field(description=(
        "Include quarantined non-archived memories and their failure_count for backup or "
        "diagnostics (not normal agent context). Default false excludes quarantined rows."))] = False,
) -> dict:
    """
    Export the namespace's non-archived memories as a JSON `snapshot`; it never changes data.
    Quarantined memories are excluded by default. Pass `include_quarantined=True` to include
    quarantined non-archived rows and their `failure_count` for backup or diagnostics (not
    normal agent context); archived/superseded history and `feedback_events` remain excluded.
    Restoring a snapshot with memoire_import requires the server to run with
    MEMOIRE_ENABLE_ADMIN_TOOLS=1, and import ignores the snapshot's trust metadata.
    """
    try:
        def op(memoire: Memoire) -> Any:
            if include_quarantined:
                if not hasattr(memoire, "export_namespace_full"):
                    return _UNSUPPORTED_EXPORT_FULL
                return memoire.export_namespace_full()
            return memoire.export_namespace()

        snapshot = await run_memoire_async(ctx, op, namespace=namespace)
        if snapshot is _UNSUPPORTED_EXPORT_FULL:
            return error_response(
                "unsupported_by_engine",
                "include_quarantined=True requires a memoire-engine build exposing "
                "export_namespace_full().",
            )
        return ok_response(snapshot=snapshot)
    except Exception as e:
        logger.exception("event=memoire_export_failed")
        return error_response("export_failed", str(e))


@admin_tool(annotations=ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False))
async def memoire_import(
    snapshot: Annotated[dict, Field(description=(
        "The `snapshot` value returned by memoire_export: a dict with a `memories` list of "
        "at most 1000 entries, each with a `content` string (entries without one are "
        "skipped)."))],
    ctx: Context,
    namespace: _NamespaceParam = "default",
) -> dict:
    """
    Re-store each memory's content from a memoire_export `snapshot` as a new, untrusted
    memory; returns `imported`, the number of entries that stored at least one new chunk
    (content already stored is skipped). Every entry is embedded and checked for
    contradictions, so a conflict can hide one of the two memories from default recall
    (memoire_unquarantine can restore it). Admin tool: only available when the server runs
    with MEMOIRE_ENABLE_ADMIN_TOOLS=1.
    """
    if not isinstance(snapshot, dict):
        return error_response("invalid_argument", "snapshot must be a dict")
    if not isinstance(snapshot.get("memories"), list):
        return error_response(
            "invalid_argument",
            "snapshot must contain a 'memories' list, as returned by memoire_export",
        )
    if len(snapshot["memories"]) > _MAX_IMPORT_MEMORIES:
        return error_response(
            "invalid_argument",
            f"snapshot has more than {_MAX_IMPORT_MEMORIES} memories; import it in smaller batches",
        )
    try:
        count = await run_memoire_async(
            ctx,
            lambda memoire: memoire.import_namespace(snapshot, preserve_trust=False),
            namespace=namespace,
        )
        return ok_response(imported=count)
    except Exception as e:
        logger.exception("event=memoire_import_failed")
        return error_response("import_failed", str(e))


_WARMUP_NAMESPACE = "__warmup__"
_WARMUP_TEXT = "Memoire warmup inference probe."
_WARMUP_QUERY = "warmup inference probe"


def describe_model_cache(env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Where the embedding model cache will be, for the `--warmup` notice only.

    Mirrors the rule of the pinned fastembed 5.13.2 (`common.rs`: `get_cache_dir` and
    `pull_from_hf`): `HF_HOME` wins, then `FASTEMBED_CACHE_DIR`, then `./.fastembed_cache`
    relative to the process working directory. A variable that is set but empty still counts
    as set, exactly as in the Rust `env::var` check. This is informational: it never changes
    where fastembed looks, and it must be re-checked whenever the engine's fastembed pin moves.
    """
    env = os.environ if env is None else env
    if "HF_HOME" in env:
        return {"source": "HF_HOME", "path": os.path.abspath(env["HF_HOME"])}
    if "FASTEMBED_CACHE_DIR" in env:
        return {"source": "FASTEMBED_CACHE_DIR",
                "path": os.path.abspath(env["FASTEMBED_CACHE_DIR"])}
    return {"source": "default", "path": os.path.abspath(".fastembed_cache")}


def _warmup_notice(say: Callable[[str], None]) -> None:
    cache = describe_model_cache()
    say(f"memoire-mcp --warmup: model cache is {cache['path']} (from {cache['source']}).")
    if cache["source"] == "default":
        say("WARNING: neither HF_HOME nor FASTEMBED_CACHE_DIR is set, so the cache is "
            "./.fastembed_cache relative to the current directory. A server that an MCP "
            "client starts in another directory will not find it. Set an absolute, "
            "user-owned FASTEMBED_CACHE_DIR here and in the client's server config.")
    elif cache["source"] == "HF_HOME" and "FASTEMBED_CACHE_DIR" in os.environ:
        say("Note: HF_HOME takes precedence over FASTEMBED_CACHE_DIR.")


def run_warmup() -> int:
    """Download the model if needed and prove inference works. Returns a process exit code.

    Runs in its own process with a throwaway in-memory store: it opens no database file and
    does not touch the server's handle cache. Everything it prints goes to stderr.
    """
    def say(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    health = startup_health_check()
    if not health["ok"]:
        say("memoire-mcp --warmup failed: " + health["error"]["message"])
        return 1

    _warmup_notice(say)
    say("Loading the embedding model; the first run downloads about 87 MiB.")
    started = time.monotonic()
    try:
        with Memoire(":memory:", _WARMUP_NAMESPACE) as probe:
            # Constructing the handle already loads the model, but it swallows a failure of
            # its own prototype embedding. A real remember + recall cannot.
            stored = probe.remember(_WARMUP_TEXT)
            if stored < 1:
                raise RuntimeError("the inference probe stored no chunk")
            probe.recall(_WARMUP_QUERY, top_k=1)
    except Exception as exc:
        logger.exception("event=warmup_failed")
        say(f"memoire-mcp --warmup failed: {exc}")
        return 1

    say(f"Warmup OK in {time.monotonic() - started:.1f}s: model cached and inference "
        "verified in this process. The MCP server still loads its own ONNX session from "
        "the cache at its first tool call.")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memoire-mcp",
        description="Memoire MCP server. With no arguments it serves MCP over stdio.",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="download the embedding model if it is not cached, verify that inference "
             "works, then exit (0 on success). Does not start the server.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.warmup:
        raise SystemExit(run_warmup())
    try:
        trial_cap_from_env()
    except ValueError as exc:
        logger.error("event=startup_aborted error=%s", exc)
        raise SystemExit(2)
    health = startup_health_check()
    if not health["ok"]:
        logger.error("event=startup_aborted error=%s", health["error"])
        raise SystemExit(1)
    logger.info("event=startup_health_ok")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

