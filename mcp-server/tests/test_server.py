import asyncio
from dataclasses import dataclass
import functools
import inspect
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import re
import sys
import threading
from types import SimpleNamespace
from uuid import uuid4

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from memoire_mcp import server

MCP_SERVER_DIR = Path(__file__).resolve().parents[1]
SOURCE_BINDINGS = MCP_SERVER_DIR.parent / "bindings" / "python"


class _SyncTools:
    """Call the server's tool functions from sync tests.

    Blocking tools are `async def` (FastMCP awaits them on its event loop), so a direct
    call returns a coroutine. This drives each one with `asyncio.run`, which is what the
    server's loop does with a tool call, and passes sync tools (`memoire_health`) through.
    Introspection tests keep using `server.<tool>` itself.
    """

    def __getattr__(self, name):
        fn = getattr(server, name)
        if not inspect.iscoroutinefunction(fn):
            return fn

        @functools.wraps(fn)
        def call(*args, **kwargs):
            return asyncio.run(fn(*args, **kwargs))

        return call


tools = _SyncTools()


@dataclass
class FakeMemory:
    id: int
    content: str
    score: float = 0.9
    trust: float = 0.8
    uncertainty: float = 0.1
    state: str = "active"
    exposure: str = "trial"
    created_at: int = 1_700_000_000


class FakeMemoire:
    instances = []

    def __init__(self, db_path: str, namespace: str = "default", **options) -> None:
        self.db_path = db_path
        self.namespace = namespace
        self.options = options
        self.recall_calls = []
        self.remembered = []
        self.reinforced = []
        self.penalized = []
        self.penalize_kwargs = []
        self.forgotten = []
        self.resolved = []
        self.cleared = False
        self.imported = []
        self.memories = [
            FakeMemory(1, "Always validate external inputs"),
            FakeMemory(2, "Low-confidence draft note",
                       state="shadow", trust=0.2, exposure="hidden"),
        ]
        FakeMemoire.instances.append(self)

    def _visible(self, include_hidden: bool):
        # Mirrors the engine: hidden rows only come back when asked for.
        return [m for m in self.memories
                if include_hidden or m.exposure != "hidden"]

    def remember_ids(self, content: str):
        self.remembered.append(content)
        return [101]

    def recall(self, query: str, top_k: int = 5, include_hidden: bool = False):
        self.recall_calls.append((top_k, include_hidden))
        return self._visible(include_hidden)[:top_k]

    def reinforce_if_used(self, memory_id: int, agent_output: str, task_succeeded: bool,
                          session_id=None) -> bool:
        self.reinforced.append((memory_id, agent_output, task_succeeded, session_id))
        return task_succeeded

    def penalize_if_used(self, memory_ids, failure_severity: float = 1.0, **kwargs):
        # The engine accepts exactly one optional keyword: `event_id`.
        if set(kwargs) - {"event_id"}:
            raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
        self.penalized.append((list(memory_ids), failure_severity))
        self.penalize_kwargs.append(dict(kwargs))
        return [{"id": memory_id, "trust_before": 0.5, "trust_after": 0.3} for memory_id in memory_ids]

    def resolve_contradictions(self, memory_id: int) -> bool:
        self.resolved.append(memory_id)
        return True

    def forget(self, memory_id: int) -> bool:
        self.forgotten.append(memory_id)
        return memory_id == 1

    def count(self) -> int:
        return len(self.memories)

    def clear(self) -> None:
        self.cleared = True

    def export_namespace(self) -> dict:
        return {"memoire_export_version": 1, "namespace": self.namespace,
                "exported_at": 0, "include_quarantined": False,
                "memories": [{"content": m.content, "store_state": m.state}
                             for m in self.memories if m.state != "quarantined"]}

    def export_namespace_full(self) -> dict:
        return {"memoire_export_version": 1, "namespace": self.namespace,
                "exported_at": 0, "include_quarantined": True,
                "memories": [{"content": m.content, "store_state": m.state,
                              "failure_count": 3 if m.state == "quarantined" else 0}
                             for m in self.memories]}

    def import_namespace(self, snapshot: dict, preserve_trust: bool = False) -> int:
        self.imported.append((snapshot, preserve_trust))
        return len(snapshot["memories"])

    def recall_explained(self, query: str, top_k: int = 5, include_hidden: bool = False):
        self.recall_calls.append((top_k, include_hidden))
        return [
            SimpleNamespace(memory=m, semantic_score=m.score, trust=m.trust,
                            uncertainty=m.uncertainty, effective_weight=0.5,
                            rank_score=m.score, reasons=["fake"])
            for m in self._visible(include_hidden)[:top_k]
        ]


def _create_db_file(name: str = "memoire.db") -> Path:
    """An existing (empty) database file in the cwd. `FakeMemoire` never reads it; the
    status/count tools only look at whether the path exists before opening a handle."""
    path = Path(name)
    path.touch()
    return path


@pytest.fixture
def workspace_tmp():
    path = Path.cwd() / "target" / "mcp-server-tests" / uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def isolated_server(monkeypatch, workspace_tmp):
    monkeypatch.setattr(server, "Memoire", FakeMemoire)
    # The engine owns the thresholds; tests must not need the native extension.
    monkeypatch.setattr(
        server, "policy_thresholds",
        lambda strict=False: (0.80, 0.50) if strict else (0.70, 0.40))
    monkeypatch.delenv("MEMOIRE_TRIAL_CAP", raising=False)
    monkeypatch.chdir(workspace_tmp)
    monkeypatch.delenv("MEMOIRE_DB_PATH", raising=False)
    monkeypatch.delenv("MEMOIRE_DB", raising=False)
    monkeypatch.delenv("MEMOIRE_ENABLE_ADMIN_TOOLS", raising=False)
    server._memoire_instances.clear()
    server._memoire_locks.clear()
    FakeMemoire.instances.clear()
    yield
    server._memoire_instances.clear()
    server._memoire_locks.clear()


def test_db_path_prefers_env(monkeypatch):
    monkeypatch.setenv("MEMOIRE_DB_PATH", "/tmp/custom.db")

    assert server.get_db_path(
        SimpleNamespace()) == os.path.realpath("/tmp/custom.db")


def test_db_path_reads_workspace_override(workspace_tmp):
    workspace = workspace_tmp / "workspace"
    workspace.mkdir()
    (workspace / ".memoire_path").write_text("state/memoire.db", encoding="utf-8")
    init_params = SimpleNamespace(
        workspaceFolders=[SimpleNamespace(uri=workspace.as_uri())])
    session = SimpleNamespace(client_params=init_params)
    ctx = SimpleNamespace(request_context=SimpleNamespace(session=session))

    assert server.get_db_path(ctx) == str(workspace / "state" / "memoire.db")


def test_health_check_success(monkeypatch):
    monkeypatch.setattr(server, "_get_lib", lambda: object())

    response = server.startup_health_check()

    assert response["ok"] is True
    assert response["status"] == "ready"


def test_health_check_failure(monkeypatch):
    def fail():
        raise RuntimeError("missing library")

    monkeypatch.setattr(server, "_get_lib", fail)

    response = server.startup_health_check()

    assert response["ok"] is False
    assert response["error"]["code"] == "native_library_unavailable"
    message = response["error"]["message"]
    assert "maturin develop" in message
    assert "set MEMOIRE_LIB" not in message
    assert "missing library" in response["error"]["details"]["exception"]


def test_remember_returns_structured_success():
    response = tools.memoire_remember(
        "Fixed pagination bug", SimpleNamespace())

    assert response == {"ok": True, "error": None,
                        "chunks_stored": 1, "memory_ids": [101]}
    assert FakeMemoire.instances[0].remembered == ["Fixed pagination bug"]


def test_recall_hides_hidden_rows_by_default_via_the_engine():
    response = tools.memoire_recall(
        "input validation", SimpleNamespace(), top_k=5)

    assert response["ok"] is True
    assert [item["id"] for item in response["memories"]] == [1]
    assert FakeMemoire.instances[0].recall_calls == [(5, False)]


def test_recall_can_include_shadow():
    # include_shadow maps onto the engine's include_hidden switch.
    response = tools.memoire_recall(
        "input validation",
        SimpleNamespace(),
        top_k=5,
        include_shadow=True,
    )

    assert response["ok"] is True
    assert [item["id"] for item in response["memories"]] == [1, 2]
    assert FakeMemoire.instances[0].recall_calls == [(5, True)]


def test_recall_surfaces_exposure_and_a_status_derived_from_it():
    response = tools.memoire_recall(
        "q", SimpleNamespace(), top_k=5, include_shadow=True)

    by_id = {item["id"]: item for item in response["memories"]}
    assert by_id[1]["exposure"] == "trial"
    assert "Unverified" in by_id[1]["status"]
    assert by_id[2]["exposure"] == "hidden"
    assert by_id[2]["status"].startswith("WARNING")


def test_invalid_inputs_do_not_initialize_native_handle():
    response = tools.memoire_recall("", SimpleNamespace(), top_k=5)

    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_argument"
    assert FakeMemoire.instances == []


def test_batch_feedback_success_reinforces_each_memory():
    response = tools.memoire_batch_feedback(
        [1, 2],
        task_succeeded=True,
        task_output="validated inputs",
        ctx=SimpleNamespace(),
    )

    assert response["ok"] is True
    assert response["reinforced"] == 2
    assert FakeMemoire.instances[0].reinforced == [
        (1, "validated inputs", True, server.SESSION_ID),
        (2, "validated inputs", True, server.SESSION_ID),
    ]


def test_status_uses_memoire_api_not_sqlite():
    _create_db_file()  # a database that exists: the count comes from the engine handle

    response = tools.memoire_status(SimpleNamespace())

    assert response["ok"] is True
    assert response["exists"] is True
    assert response["total_memories"] == 2
    assert response["db_path"].endswith("memoire.db")


def _ctx_with_params(params):
    return SimpleNamespace(request_context=SimpleNamespace(
        session=SimpleNamespace(client_params=params)))


def test_db_path_falls_back_to_cwd_for_spec_only_client(workspace_tmp):
    # Spec-conformant initialize params carry no workspace folder.
    params = SimpleNamespace(protocolVersion="2025-06-18", capabilities=None)

    assert server.get_db_path(_ctx_with_params(params)) == os.path.realpath(
        os.path.join(os.getcwd(), "memoire.db"))


def test_db_path_uses_root_uri_when_workspace_folders_not_file_uri(workspace_tmp):
    root = workspace_tmp / "root"
    root.mkdir()
    params = SimpleNamespace(
        workspaceFolders=[SimpleNamespace(uri="https://example.invalid/x")],
        rootUri=root.as_uri(),
    )

    assert server.get_db_path(_ctx_with_params(params)) == os.path.realpath(
        str(root / "memoire.db"))


def test_recall_passes_top_k_through_without_overfetching(monkeypatch):
    response = tools.memoire_recall("q", SimpleNamespace(), top_k=1)

    assert [m["id"] for m in response["memories"]] == [1]
    assert FakeMemoire.instances[0].recall_calls == [(1, False)]


def test_recall_returns_at_most_top_k_after_filtering():
    response = tools.memoire_recall(
        "q", SimpleNamespace(), top_k=1, include_shadow=True)

    assert len(response["memories"]) == 1


def test_recall_status_does_not_claim_trust_for_active_memories():
    response = tools.memoire_recall("q", SimpleNamespace())

    assert "Trusted" not in response["memories"][0]["status"]


def test_recall_explained_hides_hidden_rows_by_default_via_the_engine():
    hidden = tools.memoire_recall_explained("q", SimpleNamespace())
    shown = tools.memoire_recall_explained(
        "q", SimpleNamespace(), include_shadow=True)

    assert [a["memory"]["id"] for a in hidden["attributions"]] == [1]
    assert [a["memory"]["id"] for a in shown["attributions"]] == [1, 2]
    assert shown["attributions"][1]["memory"]["exposure"] == "hidden"
    assert FakeMemoire.instances[0].recall_calls == [(5, False), (5, True)]


@pytest.mark.parametrize("severity", [float("nan"), float("inf"), -0.1, 1.1])
def test_penalize_rejects_non_finite_or_out_of_range_severity(severity):
    response = tools.memoire_penalize([1], severity, SimpleNamespace())

    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_argument"
    assert FakeMemoire.instances == []


def test_penalize_passes_event_id_only_when_one_is_given():
    tools.memoire_penalize([1], 1.0, SimpleNamespace())
    tools.memoire_penalize([1], 1.0, SimpleNamespace(), event_id="run-7:attempt-1")

    assert FakeMemoire.instances[0].penalize_kwargs == [
        {}, {"event_id": "run-7:attempt-1"}]
    # The per-process reinforcement session id must never leak into penalties.
    assert server.SESSION_ID not in str(FakeMemoire.instances[0].penalize_kwargs)


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_penalize_treats_blank_event_id_as_absent(blank):
    response = tools.memoire_penalize([1], 1.0, SimpleNamespace(), event_id=blank)

    assert response["ok"] is True
    assert FakeMemoire.instances[0].penalize_kwargs == [{}]


def test_penalize_strips_event_id_and_rejects_an_overlong_one():
    tools.memoire_penalize([1], 1.0, SimpleNamespace(), event_id="  run-7  ")
    assert FakeMemoire.instances[0].penalize_kwargs == [{"event_id": "run-7"}]

    FakeMemoire.instances.clear()
    response = tools.memoire_penalize(
        [1], 1.0, SimpleNamespace(), event_id="x" * (server.MAX_EVENT_ID_LENGTH + 1))
    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_argument"
    assert FakeMemoire.instances == []


def test_clean_event_id_normalises_absent_blank_and_padded_keys():
    assert server.clean_event_id(None) is None
    assert server.clean_event_id("  ") is None
    assert server.clean_event_id(" a-b ") == "a-b"
    assert server.clean_event_id("x" * server.MAX_EVENT_ID_LENGTH) == "x" * server.MAX_EVENT_ID_LENGTH
    with pytest.raises(ValueError):
        server.clean_event_id("x" * (server.MAX_EVENT_ID_LENGTH + 1))


def test_penalize_collapses_repeated_ids_before_calling_the_engine():
    response = tools.memoire_penalize([1, 1, 2, 1], 1.0, SimpleNamespace())

    assert response["ok"] is True
    assert FakeMemoire.instances[0].penalized == [([1, 2], 1.0)]
    assert [o["id"] for o in response["outcomes"]] == [1, 2]


def test_batch_feedback_failure_dedupes_ids_and_forwards_event_id():
    response = tools.memoire_batch_feedback(
        [1, 1, 2], task_succeeded=False, task_output="",
        ctx=SimpleNamespace(), event_id="task-42")

    assert response["ok"] is True
    assert response["penalized"] == 2
    assert response["requested"] == 2
    assert FakeMemoire.instances[0].penalized == [([1, 2], 1.0)]
    assert FakeMemoire.instances[0].penalize_kwargs == [{"event_id": "task-42"}]


def test_batch_feedback_failure_without_event_id_sends_no_keyword():
    tools.memoire_batch_feedback(
        [1], task_succeeded=False, task_output="", ctx=SimpleNamespace())

    assert FakeMemoire.instances[0].penalize_kwargs == [{}]


def test_batch_feedback_success_dedupes_ids_and_ignores_event_id():
    response = tools.memoire_batch_feedback(
        [1, 2, 1], task_succeeded=True, task_output="validated inputs",
        ctx=SimpleNamespace(), event_id="task-42")

    assert response["ok"] is True
    assert response["reinforced"] == 2
    assert response["requested"] == 2
    assert FakeMemoire.instances[0].reinforced == [
        (1, "validated inputs", True, server.SESSION_ID),
        (2, "validated inputs", True, server.SESSION_ID),
    ]
    assert FakeMemoire.instances[0].penalized == []


def test_batch_feedback_rejects_an_overlong_event_id():
    response = tools.memoire_batch_feedback(
        [1], task_succeeded=False, task_output="", ctx=SimpleNamespace(),
        event_id="x" * (server.MAX_EVENT_ID_LENGTH + 1))

    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_argument"
    assert FakeMemoire.instances == []


def test_penalize_still_works_against_an_engine_without_event_id(monkeypatch):
    # An engine build that predates `event_id` has no such keyword: omitting it must
    # keep working, and asking for it must fail loudly rather than be dropped silently.
    def legacy(self, memory_ids, failure_severity=1.0):
        self.penalized.append((list(memory_ids), failure_severity))
        return [{"id": i, "trust_before": 0.5, "trust_after": 0.3} for i in memory_ids]

    monkeypatch.setattr(FakeMemoire, "penalize_if_used", legacy)

    ok = tools.memoire_penalize([1], 1.0, SimpleNamespace())
    assert ok["ok"] is True

    refused = tools.memoire_penalize([1], 1.0, SimpleNamespace(), event_id="e1")
    assert refused["ok"] is False
    assert refused["error"]["code"] == "penalize_failed"


def test_export_uses_standard_envelope_and_round_trips_into_import(monkeypatch):
    monkeypatch.setenv("MEMOIRE_ENABLE_ADMIN_TOOLS", "1")
    exported = tools.memoire_export(SimpleNamespace())

    assert exported["ok"] is True and exported["error"] is None
    assert exported["snapshot"]["memoire_export_version"] == 1
    assert exported["snapshot"]["include_quarantined"] is False

    imported = tools.memoire_import(exported["snapshot"], SimpleNamespace())

    assert imported == {"ok": True, "error": None, "imported": 2}


def test_export_include_quarantined_uses_full_export_without_changing_default():
    default_resp = tools.memoire_export(SimpleNamespace())
    instance = FakeMemoire.instances[-1]
    instance.memories.append(
        FakeMemory(3, "Quarantined broken lesson",
                   state="quarantined", trust=0.1, exposure="hidden")
    )

    normal = tools.memoire_export(SimpleNamespace(), include_quarantined=False)
    assert default_resp["snapshot"]["include_quarantined"] is False
    assert normal["ok"] is True
    assert normal["snapshot"]["include_quarantined"] is False
    assert len(normal["snapshot"]["memories"]) == 2

    full = tools.memoire_export(SimpleNamespace(), include_quarantined=True)
    assert full["ok"] is True
    assert full["snapshot"]["include_quarantined"] is True
    assert len(full["snapshot"]["memories"]) == 3
    q_row = next(r for r in full["snapshot"]["memories"] if r["store_state"] == "quarantined")
    assert q_row["failure_count"] == 3


def test_export_include_quarantined_refuses_older_engine_without_fallback(monkeypatch):
    class _LegacyMemoire:
        def __init__(self, db_path: str, namespace: str = "default", **options) -> None:
            self.export_calls = 0

        def export_namespace(self) -> dict:
            self.export_calls += 1
            return {"memoire_export_version": 1, "memories": []}

    legacy_instances = []

    def _make_legacy(db_path: str, namespace: str = "default", **options):
        inst = _LegacyMemoire(db_path, namespace, **options)
        legacy_instances.append(inst)
        return inst

    monkeypatch.setattr(server, "Memoire", _make_legacy)
    resp = tools.memoire_export(SimpleNamespace(), include_quarantined=True)
    assert resp["ok"] is False
    assert resp["error"]["code"] == "unsupported_by_engine"
    assert legacy_instances and legacy_instances[-1].export_calls == 0


def test_import_rejects_snapshot_without_memories_list(monkeypatch):
    monkeypatch.setenv("MEMOIRE_ENABLE_ADMIN_TOOLS", "1")
    response = tools.memoire_import({"memories": "nope"}, SimpleNamespace())

    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_argument"
    assert FakeMemoire.instances == []


def test_json_formatter_emits_utc_millisecond_timestamp():
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hi", (), None)
    record.created = 1_700_000_000.123

    data = json.loads(server.JsonFormatter().format(record))

    assert data["timestamp"] == "2023-11-14T22:13:20.123Z"


@pytest.mark.parametrize("raw,expected", [
    (None, logging.INFO), ("debug", logging.DEBUG), (" Warning ", logging.WARNING),
    ("bogus", logging.INFO),
])
def test_log_level_is_case_insensitive_and_never_raises(raw, expected):
    assert server._resolve_log_level(raw) == expected


@pytest.mark.skipif(not (SOURCE_BINDINGS / "memoire_engine").is_dir(),
                    reason="needs a source checkout")
def test_server_imports_from_source_checkout_without_installed_memoire(workspace_tmp):
    # Hide any installed/editable `memoire_engine` so only the source fallback works.
    code = (
        "import os, sys\n"
        "sys.path[:] = [p for p in sys.path if not os.path.isdir(os.path.join(p or '.', 'memoire_engine'))]\n"
        f"sys.path.insert(0, {str(MCP_SERVER_DIR)!r})\n"
        "import memoire_mcp.server as server\n"
        "print(server.Memoire.__module__)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=workspace_tmp,
                            capture_output=True, text=True, timeout=60)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "memoire_engine.client"


# ─── DB path hardening ───────────────────────────────────────────────────────

def _write_marker(workspace: Path, text: str) -> None:
    (workspace / ".memoire_path").write_text(text, encoding="utf-8")


def test_explicit_env_overrides_memoire_path_file(monkeypatch, workspace_tmp):
    _write_marker(workspace_tmp, "from-file.db")
    monkeypatch.setenv("MEMOIRE_DB_PATH", "/tmp/explicit.db")

    assert server.get_db_path(SimpleNamespace()) == os.path.realpath("/tmp/explicit.db")


def test_legacy_env_name_also_overrides_memoire_path_file(monkeypatch, workspace_tmp):
    _write_marker(workspace_tmp, "from-file.db")
    monkeypatch.setenv("MEMOIRE_DB", "/tmp/legacy.db")

    assert server.get_db_path(SimpleNamespace()) == os.path.realpath("/tmp/legacy.db")


def test_empty_env_var_is_treated_as_unset(monkeypatch, workspace_tmp):
    monkeypatch.setenv("MEMOIRE_DB_PATH", "")

    assert server.get_db_path(SimpleNamespace()) == os.path.realpath(
        os.path.join(os.getcwd(), "memoire.db"))


def test_memoire_path_inside_workspace_is_accepted(workspace_tmp):
    _write_marker(workspace_tmp, "state/memoire.db")

    assert server.get_db_path(SimpleNamespace()) == os.path.realpath(
        workspace_tmp / "state" / "memoire.db")


def test_memoire_path_absolute_inside_workspace_is_accepted(workspace_tmp):
    inside = workspace_tmp / "abs.db"
    _write_marker(workspace_tmp, str(inside))

    assert server.get_db_path(SimpleNamespace()) == os.path.realpath(inside)


@pytest.mark.parametrize("target", ["../outside-secret.db", "state/../../outside-secret.db"])
def test_memoire_path_relative_escape_is_rejected(workspace_tmp, target):
    _write_marker(workspace_tmp, target)

    with pytest.raises(server.DbPathError) as excinfo:
        server.get_db_path(SimpleNamespace())

    assert "outside-secret" not in str(excinfo.value)
    assert "MEMOIRE_DB_PATH" in str(excinfo.value)


def test_memoire_path_absolute_outside_workspace_is_rejected(workspace_tmp):
    outside = workspace_tmp.parent / "outside-secret.db"
    _write_marker(workspace_tmp, str(outside))

    with pytest.raises(server.DbPathError):
        server.get_db_path(SimpleNamespace())


def test_memoire_path_symlink_escape_is_rejected(workspace_tmp):
    outside_dir = workspace_tmp.parent / f"outside-{workspace_tmp.name}"
    outside_dir.mkdir()
    try:
        link = workspace_tmp / "link"
        try:
            os.symlink(outside_dir, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks not permitted on this platform")
        _write_marker(workspace_tmp, "link/memoire.db")

        with pytest.raises(server.DbPathError):
            server.get_db_path(SimpleNamespace())
    finally:
        shutil.rmtree(outside_dir, ignore_errors=True)


def test_memoire_path_pointing_at_workspace_root_is_rejected(workspace_tmp):
    _write_marker(workspace_tmp, ".")

    with pytest.raises(server.DbPathError):
        server.get_db_path(SimpleNamespace())


def test_blank_memoire_path_file_falls_back_to_default(workspace_tmp):
    _write_marker(workspace_tmp, "  \n\n")

    assert server.get_db_path(SimpleNamespace()) == os.path.realpath(
        os.path.join(os.getcwd(), "memoire.db"))


def test_tool_reports_rejected_memoire_path_without_opening_a_database(workspace_tmp):
    _write_marker(workspace_tmp, "../outside-secret.db")

    response = tools.memoire_status(SimpleNamespace())

    assert response["ok"] is False
    assert response["error"]["code"] == "status_failed"
    assert "inside the workspace root" in response["error"]["message"]
    assert "outside-secret" not in json.dumps(response)
    assert FakeMemoire.instances == []


# ─── admin tools are opt-in ──────────────────────────────────────────────────

def test_clear_is_refused_by_default():
    response = tools.memoire_clear(SimpleNamespace())

    assert response["ok"] is False
    assert response["error"]["code"] == "admin_tools_disabled"
    assert FakeMemoire.instances == []


def test_import_is_refused_by_default():
    response = tools.memoire_import({"memories": []}, SimpleNamespace())

    assert response["ok"] is False
    assert response["error"]["code"] == "admin_tools_disabled"
    assert FakeMemoire.instances == []


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes ", "on"])
def test_clear_works_when_admin_tools_enabled(monkeypatch, value):
    monkeypatch.setenv("MEMOIRE_ENABLE_ADMIN_TOOLS", value)

    response = tools.memoire_clear(SimpleNamespace())

    assert response["ok"] is True
    assert FakeMemoire.instances[0].cleared is True


@pytest.mark.parametrize("value", ["", "0", "false", "no", "enabled?"])
def test_clear_stays_refused_for_non_truthy_values(monkeypatch, value):
    monkeypatch.setenv("MEMOIRE_ENABLE_ADMIN_TOOLS", value)

    assert tools.memoire_clear(SimpleNamespace())["error"]["code"] == "admin_tools_disabled"


def test_import_never_asks_core_to_preserve_trust(monkeypatch):
    monkeypatch.setenv("MEMOIRE_ENABLE_ADMIN_TOOLS", "1")
    snapshot = {"memories": [{"content": "x", "trust_ema": 1.0, "reinforcement_count": 999}]}

    response = tools.memoire_import(snapshot, SimpleNamespace())

    assert response["ok"] is True
    assert FakeMemoire.instances[0].imported == [(snapshot, False)]


def test_import_rejects_oversized_snapshot(monkeypatch):
    monkeypatch.setenv("MEMOIRE_ENABLE_ADMIN_TOOLS", "1")
    snapshot = {"memories": [{"content": "x"}] * (server._MAX_IMPORT_MEMORIES + 1)}

    response = tools.memoire_import(snapshot, SimpleNamespace())

    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_argument"
    assert FakeMemoire.instances == []


def _listed_tools(admin_flag):
    env = {k: v for k, v in os.environ.items() if k != "MEMOIRE_ENABLE_ADMIN_TOOLS"}
    if admin_flag is not None:
        env["MEMOIRE_ENABLE_ADMIN_TOOLS"] = admin_flag
    code = (
        "import asyncio, json, sys\n"
        f"sys.path.insert(0, {str(MCP_SERVER_DIR)!r})\n"
        f"sys.path.append({str(SOURCE_BINDINGS)!r})\n"
        "import memoire_mcp.server as s\n"
        "print(json.dumps(sorted(t.name for t in asyncio.run(s.mcp.list_tools()))))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_admin_tools_are_not_listed_unless_enabled():
    default = _listed_tools(None)
    enabled = _listed_tools("1")

    admin = {"memoire_clear", "memoire_import", "memoire_unquarantine"}
    assert not admin & set(default)
    assert admin <= set(enabled)
    assert set(enabled) - set(default) == admin
    assert "memoire_export" in default and "memoire_forget" in default


# ---- Step 8b-3: session id, trial cap, engine-owned thresholds ----

def test_reinforce_passes_the_per_process_session_id():
    response = tools.memoire_reinforce(
        1, "validated inputs", True, SimpleNamespace())

    assert response["ok"] is True
    assert FakeMemoire.instances[0].reinforced == [
        (1, "validated inputs", True, server.SESSION_ID)]


def test_session_id_is_stable_within_a_process_and_namespaced():
    assert server.SESSION_ID.startswith(f"mcp-{os.getpid()}-")
    assert len(server.SESSION_ID) > len(f"mcp-{os.getpid()}-")
    first = server.SESSION_ID
    tools.memoire_reinforce(1, "out", True, SimpleNamespace())
    assert server.SESSION_ID == first


@pytest.mark.parametrize("raw,expected", [
    (None, None), ("", None), ("   ", None), ("0", 0), ("1", 1), (" 4 ", 4)])
def test_trial_cap_from_env_accepts_valid_values(monkeypatch, raw, expected):
    if raw is not None:
        monkeypatch.setenv("MEMOIRE_TRIAL_CAP", raw)

    assert server.trial_cap_from_env() == expected


@pytest.mark.parametrize("raw", ["-1", "abc", "1.5", "two"])
def test_trial_cap_from_env_rejects_invalid_values(monkeypatch, raw):
    monkeypatch.setenv("MEMOIRE_TRIAL_CAP", raw)

    with pytest.raises(ValueError, match="MEMOIRE_TRIAL_CAP"):
        server.trial_cap_from_env()


def test_trial_cap_env_reaches_the_engine_handle(monkeypatch):
    monkeypatch.setenv("MEMOIRE_TRIAL_CAP", "3")

    tools.memoire_recall("q", SimpleNamespace())

    assert FakeMemoire.instances[0].options == {"trial_cap": 3}


def test_engine_default_trial_cap_is_not_overridden_when_unset():
    tools.memoire_recall("q", SimpleNamespace())

    assert FakeMemoire.instances[0].options == {}


def test_invalid_trial_cap_is_a_tool_error_not_a_crash(monkeypatch):
    monkeypatch.setenv("MEMOIRE_TRIAL_CAP", "oops")

    response = tools.memoire_recall("q", SimpleNamespace())

    assert response["ok"] is False
    assert "MEMOIRE_TRIAL_CAP" in response["error"]["message"]


def test_main_refuses_to_start_with_an_invalid_trial_cap(monkeypatch):
    monkeypatch.setenv("MEMOIRE_TRIAL_CAP", "-5")
    monkeypatch.setattr(server.mcp, "run", lambda **kw: pytest.fail("must not run"))

    # An explicit empty argv: with `main()` argparse would read pytest's own sys.argv, and its
    # own usage-error exit code is also 2, which could make this test pass for the wrong reason.
    with pytest.raises(SystemExit) as exc:
        server.main([])

    assert exc.value.code == 2


def test_status_reports_session_id_and_trial_cap(monkeypatch):
    monkeypatch.setenv("MEMOIRE_TRIAL_CAP", "2")

    response = tools.memoire_status(SimpleNamespace())

    assert response["ok"] is True
    assert response["session_id"] == server.SESSION_ID
    assert response["trial_cap"] == 2


def test_identify_gaps_defaults_to_the_engine_hint_threshold(monkeypatch):
    # 0.35 is below the old hardcoded 0.45 but above the engine threshold (0.33 here),
    # so only a threshold that really comes from policy_thresholds() lets it pass.
    monkeypatch.setattr(server, "policy_thresholds", lambda strict=False: (0.9, 0.33))

    class Trusts(FakeMemoire):
        def recall(self, query, top_k=5, include_hidden=False):
            trust = 0.30 if "unknown" in query else 0.35
            return [FakeMemory(1, "m", trust=trust)]

    monkeypatch.setattr(server, "Memoire", Trusts)

    response = tools.memoire_identify_gaps(
        ["known topic", "unknown topic"], SimpleNamespace())

    assert response["min_trust"] == 0.33
    assert [g["query"] for g in response["gaps"]] == ["unknown topic"]
    assert response["gaps"][0]["reason"] == "low_trust"


def test_identify_gaps_explicit_min_trust_overrides_the_engine_default():
    response = tools.memoire_identify_gaps(
        ["q"], SimpleNamespace(), min_trust=0.95)

    assert response["min_trust"] == 0.95
    assert [g["query"] for g in response["gaps"]] == ["q"]


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan")])
def test_identify_gaps_rejects_out_of_range_min_trust(bad):
    response = tools.memoire_identify_gaps(["q"], SimpleNamespace(), min_trust=bad)

    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_argument"
    assert FakeMemoire.instances == []


def test_namespace_health_uses_the_engine_hint_threshold(monkeypatch):
    monkeypatch.setattr(server, "policy_thresholds", lambda strict=False: (0.9, 0.33))

    class Trusts(FakeMemoire):
        def recall(self, query, top_k=5, include_hidden=False):
            return [FakeMemory(1, "m", trust=0.35)]

    monkeypatch.setattr(server, "Memoire", Trusts)

    response = tools.memoire_namespace_health(SimpleNamespace(), probes=["a", "b"])

    health = response["health"]
    assert health["trust_threshold"] == 0.33
    assert health["coverage"] == 1.0


def test_thresholds_error_surfaces_as_a_tool_error(monkeypatch):
    def boom(strict=False):
        raise RuntimeError("native missing")

    monkeypatch.setattr(server, "policy_thresholds", boom)

    response = tools.memoire_namespace_health(SimpleNamespace(), probes=["a"])

    assert response["ok"] is False


# ─── memoire_health: native availability and in-process model state ─────────

def test_health_tool_reports_extension_and_model_state_without_building_a_handle(monkeypatch):
    monkeypatch.setattr(server, "_get_lib", lambda: object())

    response = server.memoire_health()

    assert response["ok"] is True
    assert response["status"] == "ready"
    assert response["native_extension_available"] is True
    assert response["model_loaded_in_process"] is False
    assert response["server_version"] is None or isinstance(response["server_version"], str)
    assert response["engine_version"] is None or isinstance(response["engine_version"], str)
    assert FakeMemoire.instances == []

    # A cached handle means a constructed Memoire, which means the model is loaded.
    server._memoire_instances[("some.db", "default")] = object()
    assert server.memoire_health()["model_loaded_in_process"] is True
    assert FakeMemoire.instances == []


def test_health_tool_after_a_real_tool_call_reports_the_model_loaded(monkeypatch):
    monkeypatch.setattr(server, "_get_lib", lambda: object())
    assert server.memoire_health()["model_loaded_in_process"] is False
    _create_db_file()  # on a missing database memoire_count opens nothing (see P1-2)

    tools.memoire_count(SimpleNamespace())

    assert server.memoire_health()["model_loaded_in_process"] is True


def test_health_tool_failure_reports_native_unavailable_in_error_details(monkeypatch):
    def fail():
        raise RuntimeError("missing library")

    monkeypatch.setattr(server, "_get_lib", fail)

    response = server.memoire_health()

    assert response["ok"] is False
    assert response["error"]["code"] == "native_library_unavailable"
    assert response["error"]["details"]["native_extension_available"] is False
    assert "missing library" in response["error"]["details"]["exception"]
    assert "model_loaded_in_process" not in response


def test_health_tool_does_not_wait_for_the_instance_lock(monkeypatch):
    # get_memoire holds _instance_lock while it builds a handle (model download included).
    monkeypatch.setattr(server, "_get_lib", lambda: object())
    results = []
    with server._instance_lock:
        worker = threading.Thread(target=lambda: results.append(server.memoire_health()))
        worker.start()
        worker.join(timeout=5)
        finished = not worker.is_alive()
    worker.join()

    assert finished, "memoire_health blocked on _instance_lock"
    assert results[0]["model_loaded_in_process"] is False


def test_startup_health_check_shape_is_unchanged(monkeypatch):
    monkeypatch.setattr(server, "_get_lib", lambda: object())

    assert server.startup_health_check() == {"ok": True, "error": None, "status": "ready"}


# ─── memoire_recall: hint only when nothing was returned ────────────────────

class EmptyMemoire(FakeMemoire):
    def __init__(self, db_path, namespace="default", **options):
        super().__init__(db_path, namespace, **options)
        self.memories = []


def test_empty_recall_carries_a_hint_that_does_not_blame_the_query(monkeypatch):
    monkeypatch.setattr(server, "Memoire", EmptyMemoire)

    response = tools.memoire_recall("anything", SimpleNamespace(), top_k=5)

    assert response["ok"] is True
    assert response["memories"] == []
    assert response["hint"] == (
        "No memories were returned for this namespace/database. Check the database path "
        "(memoire_status) and namespace, or store a memory first; hidden or policy-filtered "
        "memories are omitted by the recall policy.")
    assert "specific" not in response["hint"]
    # Tool output must not teach a client to bypass the recall policy.
    assert "include_shadow" not in response["hint"]


def test_empty_operator_view_recall_does_not_claim_hidden_rows_are_omitted(monkeypatch):
    monkeypatch.setattr(server, "Memoire", EmptyMemoire)

    response = tools.memoire_recall(
        "anything", SimpleNamespace(), top_k=5, include_shadow=True)

    assert response["memories"] == []
    assert response["hint"].endswith("or store a memory first.")
    assert "omitted" not in response["hint"]
    assert "include_shadow" not in response["hint"]


def test_populated_recall_has_no_hint_key():
    response = tools.memoire_recall("q", SimpleNamespace(), top_k=5)

    assert [item["id"] for item in response["memories"]] == [1]
    assert "hint" not in response
    assert set(response) == {"ok", "error", "memories"}


def test_recall_error_envelope_has_no_hint(monkeypatch):
    class Boom(FakeMemoire):
        def recall(self, *args, **kwargs):
            raise RuntimeError("engine down")

    monkeypatch.setattr(server, "Memoire", Boom)

    response = tools.memoire_recall("q", SimpleNamespace())

    assert response["ok"] is False
    assert "hint" not in response


# ─── CLI: argparse and --warmup ─────────────────────────────────────────────

class ProbeMemoire:
    """Stands in for the native handle that `--warmup` opens."""

    instances = []
    fail_at = None
    stored = 1

    def __init__(self, db_path, namespace="default", **options):
        if ProbeMemoire.fail_at == "init":
            raise RuntimeError("model download failed")
        self.db_path, self.namespace, self.options = db_path, namespace, options
        self.calls = []
        self.closed = False
        ProbeMemoire.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def remember(self, content):
        if ProbeMemoire.fail_at == "remember":
            raise RuntimeError("onnx inference failed")
        self.calls.append(("remember", content))
        return ProbeMemoire.stored

    def recall(self, query, top_k=5, include_hidden=False):
        if ProbeMemoire.fail_at == "recall":
            raise RuntimeError("query embedding failed")
        self.calls.append(("recall", query, top_k))
        return []


@pytest.fixture
def warmup_env(monkeypatch):
    ProbeMemoire.instances = []
    ProbeMemoire.fail_at = None
    ProbeMemoire.stored = 1
    monkeypatch.setattr(server, "Memoire", ProbeMemoire)
    monkeypatch.setattr(server, "_get_lib", lambda: object())
    monkeypatch.setattr(server.mcp, "run", lambda **kw: pytest.fail("must not serve"))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("FASTEMBED_CACHE_DIR", raising=False)
    yield
    ProbeMemoire.instances = []
    ProbeMemoire.fail_at = None
    ProbeMemoire.stored = 1


def test_main_without_arguments_serves_stdio_and_writes_nothing_to_stdout(monkeypatch, capsys):
    monkeypatch.setattr(server, "_get_lib", lambda: object())
    runs = []
    monkeypatch.setattr(server.mcp, "run", lambda **kw: runs.append(kw))

    server.main([])

    assert runs == [{"transport": "stdio"}]
    assert capsys.readouterr().out == ""


def test_main_help_exits_zero_without_serving(monkeypatch, capsys):
    monkeypatch.setattr(server.mcp, "run", lambda **kw: pytest.fail("must not serve"))

    with pytest.raises(SystemExit) as exc:
        server.main(["--help"])

    assert exc.value.code == 0
    assert "--warmup" in capsys.readouterr().out


def test_main_rejects_unknown_arguments_without_serving(monkeypatch, capsys):
    monkeypatch.setattr(server.mcp, "run", lambda **kw: pytest.fail("must not serve"))

    with pytest.raises(SystemExit) as exc:
        server.main(["--warmup-and-run"])

    assert exc.value.code == 2
    assert capsys.readouterr().out == ""


def test_warmup_runs_remember_and_recall_probe_then_exits_zero(warmup_env, capsys):
    with pytest.raises(SystemExit) as exc:
        server.main(["--warmup"])

    assert exc.value.code == 0
    (probe,) = ProbeMemoire.instances
    assert (probe.db_path, probe.namespace) == (":memory:", "__warmup__")
    assert probe.options == {}  # engine defaults, including trial_cap, are untouched
    assert probe.calls == [
        ("remember", "Memoire warmup inference probe."),
        ("recall", "warmup inference probe", 1),
    ]
    assert probe.closed is True
    out, err = capsys.readouterr()
    assert out == ""
    assert "Warmup OK" in err
    assert "own ONNX session" in err


def test_warmup_never_uses_or_fills_the_server_handle_cache(warmup_env, monkeypatch):
    monkeypatch.setenv("MEMOIRE_TRIAL_CAP", "oops")  # irrelevant to warmup, must not matter

    with pytest.raises(SystemExit) as exc:
        server.main(["--warmup"])

    assert exc.value.code == 0
    assert server._memoire_instances == {}
    assert server.model_loaded_in_process() is False


@pytest.mark.parametrize("stage", ["init", "remember", "recall"])
def test_warmup_failure_goes_to_stderr_with_nonzero_exit(warmup_env, capsys, stage):
    ProbeMemoire.fail_at = stage

    with pytest.raises(SystemExit) as exc:
        server.main(["--warmup"])

    assert exc.value.code == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "memoire-mcp --warmup failed" in err
    assert "Warmup OK" not in err


def test_warmup_fails_when_the_probe_stores_nothing(warmup_env, capsys):
    ProbeMemoire.stored = 0

    with pytest.raises(SystemExit) as exc:
        server.main(["--warmup"])

    assert exc.value.code == 1
    assert "stored no chunk" in capsys.readouterr().err


def test_warmup_reports_a_missing_native_extension_and_does_not_open_a_handle(
        warmup_env, monkeypatch, capsys):
    def fail():
        raise RuntimeError("missing library")

    monkeypatch.setattr(server, "_get_lib", fail)

    with pytest.raises(SystemExit) as exc:
        server.main(["--warmup"])

    assert exc.value.code == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "maturin develop" in err
    assert ProbeMemoire.instances == []


def test_warmup_warns_when_no_cache_variable_is_set(warmup_env, capsys):
    with pytest.raises(SystemExit):
        server.main(["--warmup"])

    err = capsys.readouterr().err
    assert os.path.abspath(".fastembed_cache") in err
    assert "WARNING" in err
    assert "FASTEMBED_CACHE_DIR" in err


def test_warmup_names_the_cache_without_warning_when_fastembed_dir_is_set(
        warmup_env, monkeypatch, capsys, workspace_tmp):
    monkeypatch.setenv("FASTEMBED_CACHE_DIR", str(workspace_tmp / "cache"))

    with pytest.raises(SystemExit):
        server.main(["--warmup"])

    err = capsys.readouterr().err
    assert str(workspace_tmp / "cache") in err
    assert "FASTEMBED_CACHE_DIR" in err
    assert "WARNING" not in err


def test_warmup_notes_that_hf_home_overrides_fastembed_dir(
        warmup_env, monkeypatch, capsys, workspace_tmp):
    monkeypatch.setenv("HF_HOME", str(workspace_tmp / "hf"))
    monkeypatch.setenv("FASTEMBED_CACHE_DIR", str(workspace_tmp / "fe"))

    with pytest.raises(SystemExit):
        server.main(["--warmup"])

    err = capsys.readouterr().err
    assert str(workspace_tmp / "hf") in err
    assert "HF_HOME takes precedence" in err


def test_describe_model_cache_mirrors_the_fastembed_precedence(workspace_tmp):
    default = os.path.abspath(".fastembed_cache")
    assert server.describe_model_cache({}) == {"source": "default", "path": default}
    assert server.describe_model_cache({"FASTEMBED_CACHE_DIR": "/c/fe"}) == {
        "source": "FASTEMBED_CACHE_DIR", "path": os.path.abspath("/c/fe")}
    both = {"HF_HOME": "/c/hf", "FASTEMBED_CACHE_DIR": "/c/fe"}
    assert server.describe_model_cache(both) == {
        "source": "HF_HOME", "path": os.path.abspath("/c/hf")}
    # Rust's env::var treats a set-but-empty variable as set; so must the mirror.
    assert server.describe_model_cache({"HF_HOME": ""})["source"] == "HF_HOME"
    assert server.describe_model_cache({"FASTEMBED_CACHE_DIR": ""})["source"] == (
        "FASTEMBED_CACHE_DIR")


def _server_subprocess(workspace: Path, *args: str, stdin=subprocess.DEVNULL):
    env = dict(os.environ)
    env.update({"PYTHONPATH": str(MCP_SERVER_DIR), "HOME": str(workspace),
                "USERPROFILE": str(workspace), "PYTHONIOENCODING": "utf-8"})
    return subprocess.run([sys.executable, "-m", "memoire_mcp", *args], cwd=workspace,
                          env=env, stdin=stdin, capture_output=True, timeout=120)


def test_python_m_memoire_mcp_help_exits_zero_in_a_real_process(workspace_tmp):
    result = _server_subprocess(workspace_tmp, "--help")

    assert result.returncode == 0, result.stderr
    assert b"--warmup" in result.stdout


def test_server_start_with_closed_stdin_writes_zero_bytes_to_stdout(workspace_tmp):
    # The real stdio loop sees EOF at once. Whether or not the native extension is available
    # in this environment, nothing but JSON-RPC may ever reach stdout.
    result = _server_subprocess(workspace_tmp)

    assert result.stdout == b"", result.stdout


# ─── tool schemas, descriptions and MCP annotations (Batch 4) ───────────────

def _hints(destructive, idempotent):
    return {"readOnlyHint": False, "destructiveHint": destructive,
            "idempotentHint": idempotent, "openWorldHint": False}


# readOnlyHint=True tools leave destructive/idempotent unset: the spec says they only
# matter for tools that are not read-only.
_READ_ONLY = {"readOnlyHint": True, "openWorldHint": False}

EXPECTED_ANNOTATIONS = {
    "memoire_remember": _hints(destructive=True, idempotent=False),
    "memoire_recall": _hints(destructive=False, idempotent=False),
    "memoire_reinforce": _hints(destructive=False, idempotent=False),
    "memoire_penalize": _hints(destructive=True, idempotent=False),
    "memoire_batch_feedback": _hints(destructive=True, idempotent=False),
    "memoire_recall_explained": _hints(destructive=False, idempotent=False),
    "memoire_identify_gaps": _hints(destructive=False, idempotent=False),
    "memoire_namespace_health": _hints(destructive=False, idempotent=False),
    "memoire_status": _READ_ONLY,
    "memoire_health": _READ_ONLY,
    "memoire_resolve_conflicts": _hints(destructive=True, idempotent=False),
    "memoire_forget": _hints(destructive=True, idempotent=True),
    "memoire_count": _READ_ONLY,
    "memoire_export": _READ_ONLY,
    "memoire_clear": _hints(destructive=True, idempotent=True),
    "memoire_import": _hints(destructive=True, idempotent=False),
    # Clears `failure_count` (history that cannot be re-derived) -> destructive. A repeat
    # changes nothing (the second call reports restored=false) -> idempotent, like forget.
    "memoire_unquarantine": _hints(destructive=True, idempotent=True),
}
ADMIN_ONLY_TOOLS = {"memoire_clear", "memoire_import", "memoire_unquarantine"}
STANDARD_TOOLS = set(EXPECTED_ANNOTATIONS) - ADMIN_ONLY_TOOLS

_E = inspect.Parameter.empty
# (name, default) in declaration order, ctx included: positional call conventions matter.
_RECALL_SIG = [("query", _E), ("ctx", _E), ("top_k", 5), ("include_shadow", False),
               ("namespace", "default")]
_ID_SIG = [("memory_id", _E), ("ctx", _E), ("namespace", "default")]
_NS_SIG = [("ctx", _E), ("namespace", "default")]
EXPECTED_SIGNATURES = {
    "memoire_remember": [("content", _E), ("ctx", _E), ("namespace", "default")],
    "memoire_recall": _RECALL_SIG,
    "memoire_reinforce": [("memory_id", _E), ("agent_output", _E), ("task_succeeded", _E),
                          ("ctx", _E), ("namespace", "default")],
    "memoire_penalize": [("memory_ids", _E), ("failure_severity", _E), ("ctx", _E),
                         ("namespace", "default"), ("event_id", None)],
    "memoire_batch_feedback": [("memory_ids", _E), ("task_succeeded", _E), ("task_output", _E),
                               ("ctx", _E), ("namespace", "default"), ("event_id", None)],
    "memoire_recall_explained": _RECALL_SIG,
    "memoire_identify_gaps": [("queries", _E), ("ctx", _E), ("top_k", 3), ("min_trust", None),
                              ("namespace", "default")],
    "memoire_namespace_health": [("ctx", _E), ("probes", None), ("namespace", "default")],
    "memoire_status": _NS_SIG,
    "memoire_health": [],
    "memoire_resolve_conflicts": _ID_SIG,
    "memoire_forget": _ID_SIG,
    "memoire_count": _NS_SIG,
    "memoire_clear": _NS_SIG,
    "memoire_export": [("ctx", _E), ("namespace", "default"), ("include_quarantined", False)],
    "memoire_import": [("snapshot", _E), ("ctx", _E), ("namespace", "default")],
    "memoire_unquarantine": _ID_SIG,
}
# Required (no default) parameters as they appear in the published JSON schema; ctx is
# injected by FastMCP and must never show up there.
EXPECTED_REQUIRED = {
    name: sorted(p for p, d in params if d is _E and p != "ctx")
    for name, params in EXPECTED_SIGNATURES.items()
}


@functools.lru_cache(maxsize=None)
def _listed_tool_specs(admin_flag):
    """`list_tools()` as a real server process publishes it (schema, annotations, docs)."""
    env = {k: v for k, v in os.environ.items() if k != "MEMOIRE_ENABLE_ADMIN_TOOLS"}
    if admin_flag is not None:
        env["MEMOIRE_ENABLE_ADMIN_TOOLS"] = admin_flag
    code = (
        "import asyncio, json, sys\n"
        f"sys.path.insert(0, {str(MCP_SERVER_DIR)!r})\n"
        f"sys.path.append({str(SOURCE_BINDINGS)!r})\n"
        "import memoire_mcp.server as s\n"
        "out = {}\n"
        "for t in asyncio.run(s.mcp.list_tools()):\n"
        "    wire = t.model_dump(by_alias=True, exclude_none=True)\n"
        "    out[t.name] = {\n"
        "        'description': t.description or '',\n"
        "        'properties': t.inputSchema.get('properties', {}),\n"
        "        'required': t.inputSchema.get('required', []),\n"
        "        'wire_annotations': wire.get('annotations'),\n"
        "        'full_annotations': None if t.annotations is None else\n"
        "            t.annotations.model_dump(by_alias=True),\n"
        "    }\n"
        "print(json.dumps(out))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


_MODES = [pytest.param(None, STANDARD_TOOLS, id="default-14"),
          pytest.param("1", set(EXPECTED_ANNOTATIONS), id="admin-17")]


def test_expected_tool_counts():
    assert len(STANDARD_TOOLS) == 14
    assert len(ADMIN_ONLY_TOOLS) == 3
    assert len(EXPECTED_ANNOTATIONS) == 17


@pytest.mark.parametrize("flag,expected_names", _MODES)
def test_list_tools_publishes_exactly_the_expected_tools(flag, expected_names):
    assert set(_listed_tool_specs(flag)) == expected_names


@pytest.mark.parametrize("flag,expected_names", _MODES)
def test_every_listed_tool_carries_the_exact_annotations(flag, expected_names):
    specs = _listed_tool_specs(flag)

    for name in expected_names:
        wire = specs[name]["wire_annotations"]
        assert wire is not None, name
        assert wire == EXPECTED_ANNOTATIONS[name], name


@pytest.mark.parametrize("flag,expected_names", _MODES)
def test_annotations_use_camel_case_wire_keys(flag, expected_names):
    specs = _listed_tool_specs(flag)
    camel = {"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"}

    for name in expected_names:
        wire = specs[name]["wire_annotations"]
        assert set(wire) <= camel, (name, sorted(wire))
        # by_alias dump (without exclude_none) lists every field, still camelCase.
        assert set(specs[name]["full_annotations"]) == camel | {"title"}, name
        # The server never claims a title and never leaves open-world at its default.
        assert specs[name]["full_annotations"]["title"] is None, name
        assert wire["openWorldHint"] is False, name


def test_read_only_tools_do_not_claim_destructive_or_idempotent_hints():
    specs = _listed_tool_specs("1")
    read_only = {n for n, h in EXPECTED_ANNOTATIONS.items() if h["readOnlyHint"]}

    assert read_only == {"memoire_status", "memoire_health", "memoire_count", "memoire_export"}
    for name in read_only:
        assert set(specs[name]["wire_annotations"]) == {"readOnlyHint", "openWorldHint"}


def test_only_forget_clear_and_unquarantine_are_idempotent():
    idempotent = {n for n, h in EXPECTED_ANNOTATIONS.items() if h.get("idempotentHint")}

    assert idempotent == {"memoire_forget", "memoire_clear", "memoire_unquarantine"}


def test_exactly_the_eight_destructive_tools_are_flagged():
    destructive = {n for n, h in EXPECTED_ANNOTATIONS.items() if h.get("destructiveHint")}

    assert destructive == {
        "memoire_remember", "memoire_penalize", "memoire_batch_feedback",
        "memoire_resolve_conflicts", "memoire_forget", "memoire_clear", "memoire_import",
        "memoire_unquarantine"}


@pytest.mark.parametrize("flag,expected_names", _MODES)
def test_every_non_ctx_parameter_has_a_description(flag, expected_names):
    specs = _listed_tool_specs(flag)

    for name in expected_names:
        properties = specs[name]["properties"]
        assert "ctx" not in properties, name
        assert list(properties) == [p for p, _ in EXPECTED_SIGNATURES[name] if p != "ctx"], name
        for prop, schema in properties.items():
            assert str(schema.get("description", "")).strip(), (name, prop)


@pytest.mark.parametrize("flag,expected_names", _MODES)
def test_published_required_parameters_and_defaults_are_unchanged(flag, expected_names):
    specs = _listed_tool_specs(flag)

    for name in expected_names:
        assert sorted(specs[name]["required"]) == EXPECTED_REQUIRED[name], name
        for param, default in EXPECTED_SIGNATURES[name]:
            if param != "ctx" and default is not _E:
                assert specs[name]["properties"][param].get("default") == default, (name, param)


@pytest.mark.parametrize("flag,expected_names", _MODES)
def test_tool_descriptions_are_present_and_concise(flag, expected_names):
    specs = _listed_tool_specs(flag)

    for name in expected_names:
        description = specs[name]["description"].strip()
        assert description, name
        assert len(description) <= 900, (name, len(description))


def test_no_description_recommends_include_shadow():
    specs = _listed_tool_specs("1")
    texts = []
    for name, spec in specs.items():
        texts.append(spec["description"])
        texts.extend(str(p.get("description", "")) for p in spec["properties"].values())
    texts.extend([server.empty_recall_hint(False), server.empty_recall_hint(True)])

    for text in texts:
        assert not re.search(r"include_shadow\s*=\s*true", text, re.IGNORECASE), text
    param = specs["memoire_recall"]["properties"]["include_shadow"]["description"]
    assert "Leave false" in param


def test_documented_caveats_stay_in_the_descriptions():
    specs = _listed_tool_specs("1")

    # A missing database is reported, not created: a zero count may mean a wrong path.
    assert "no database is" in specs["memoire_status"]["description"]
    assert "created" in specs["memoire_status"]["description"]
    assert "wrong path" in specs["memoire_status"]["description"]
    assert "exists" in specs["memoire_count"]["description"]
    # resolved reflects the engine's actual boolean return value.
    assert "false when the id does not exist" in specs["memoire_resolve_conflicts"]["description"]
    # Export must not be a dead end when the admin tools are off.
    assert "MEMOIRE_ENABLE_ADMIN_TOOLS=1" in specs["memoire_export"]["description"]
    assert "MEMOIRE_ENABLE_ADMIN_TOOLS=1" in specs["memoire_import"]["description"]
    assert "MEMOIRE_ENABLE_ADMIN_TOOLS=1" in specs["memoire_clear"]["description"]
    assert "MEMOIRE_ENABLE_ADMIN_TOOLS=1" in specs["memoire_unquarantine"]["description"]
    # Restoring is not free: the cleared failure history cannot be recovered, and a
    # not-restored result must be readable as "nothing changed".
    unquarantine = specs["memoire_unquarantine"]["description"]
    assert "cannot be recovered" in unquarantine and "nothing changes" in unquarantine
    # Both feedback tools can quarantine.
    for name in ("memoire_penalize", "memoire_batch_feedback"):
        assert "quarantine" in specs[name]["description"], name
    # Restoring a contradiction loser does not resolve the contradiction.
    assert "both contradictory memories live" in " ".join(unquarantine.split())
    # failure_severity is a gate, never a weight.
    gate = specs["memoire_penalize"]["properties"]["failure_severity"]["description"]
    assert "not a weight" in gate and "exactly one failure" in gate
    event_id = specs["memoire_penalize"]["properties"]["event_id"]["description"]
    assert "256" in event_id


@pytest.mark.parametrize("flag", [None, "1"])
def test_tools_that_can_hide_a_memory_name_the_gated_way_back(flag):
    specs = _listed_tool_specs(flag)
    names = ["memoire_remember", "memoire_penalize", "memoire_batch_feedback",
             "memoire_resolve_conflicts"]
    if flag:
        names.append("memoire_import")

    for name in names:
        description = " ".join(specs[name]["description"].split())
        assert "memoire_unquarantine" in description, name
        # The way back is opt-in: with the flag off the tool is not even listed.
        assert "MEMOIRE_ENABLE_ADMIN_TOOLS=1" in description, name
        assert "no tool" not in description, name


@pytest.mark.parametrize("name", sorted(EXPECTED_SIGNATURES))
def test_tool_signatures_keep_names_order_and_defaults(name):
    fn = getattr(server, name)

    actual = [(p.name, p.default) for p in inspect.signature(fn).parameters.values()]

    assert actual == EXPECTED_SIGNATURES[name]


@pytest.mark.parametrize("name", sorted(set(EXPECTED_SIGNATURES) - {"memoire_health"}))
def test_ctx_stays_a_bare_context_annotation(name):
    parameters = inspect.signature(getattr(server, name)).parameters

    assert parameters["ctx"].annotation is server.Context


def test_direct_positional_and_keyword_calls_still_work():
    ctx = SimpleNamespace()

    assert tools.memoire_recall("q", ctx, 1, False, "ns")["ok"] is True
    assert tools.memoire_recall(query="q", ctx=ctx, top_k=1)["ok"] is True
    assert tools.memoire_penalize([1], 1.0, ctx, "ns", "evt-1")["ok"] is True
    assert tools.memoire_batch_feedback(
        [1], True, "out", ctx, "ns", None)["ok"] is True
    assert tools.memoire_identify_gaps(["q"], ctx, 2, 0.5, "ns")["ok"] is True
    assert tools.memoire_namespace_health(ctx, ["p"], "ns")["ok"] is True


def test_admin_tool_forwards_annotations_when_enabled(monkeypatch):
    monkeypatch.setenv("MEMOIRE_ENABLE_ADMIN_TOOLS", "1")
    fresh = FastMCP("admin-annotations-probe")
    monkeypatch.setattr(server, "mcp", fresh)
    annotations = ToolAnnotations(
        readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False)

    @server.admin_tool(annotations=annotations)
    def dummy_admin(ctx: server.Context, namespace: str = "default") -> dict:
        """Dummy admin tool."""
        return {"ok": True}

    tools = asyncio.run(fresh.list_tools())
    assert [t.name for t in tools] == ["dummy_admin"]
    assert tools[0].annotations == annotations
    assert dummy_admin.__name__ == "dummy_admin"
    # Defence in depth survives the new decorator form: the flag is re-read on every call.
    monkeypatch.delenv("MEMOIRE_ENABLE_ADMIN_TOOLS")
    assert dummy_admin(SimpleNamespace())["error"]["code"] == "admin_tools_disabled"


def test_admin_tool_is_unlisted_and_refuses_in_both_decorator_forms_when_disabled(monkeypatch):
    fresh = FastMCP("admin-disabled-probe")
    monkeypatch.setattr(server, "mcp", fresh)

    @server.admin_tool
    def bare_admin(ctx: server.Context) -> dict:
        """Bare form."""
        return {"ok": True}

    @server.admin_tool(annotations=ToolAnnotations(readOnlyHint=False))
    def annotated_admin(ctx: server.Context) -> dict:
        """Annotated form."""
        return {"ok": True}

    assert asyncio.run(fresh.list_tools()) == []
    for fn in (bare_admin, annotated_admin):
        assert fn(SimpleNamespace())["error"]["code"] == "admin_tools_disabled"


def test_admin_tool_runs_the_wrapped_function_when_enabled_in_both_forms(monkeypatch):
    monkeypatch.setenv("MEMOIRE_ENABLE_ADMIN_TOOLS", "1")
    monkeypatch.setattr(server, "mcp", FastMCP("admin-enabled-probe"))

    @server.admin_tool
    def bare_admin(ctx: server.Context, namespace: str = "default") -> dict:
        """Bare form."""
        return {"ok": True, "namespace": namespace}

    @server.admin_tool(annotations=None)
    def plain_admin(ctx: server.Context, namespace: str = "default") -> dict:
        """No annotations."""
        return {"ok": True, "namespace": namespace}

    assert bare_admin(SimpleNamespace(), "x") == {"ok": True, "namespace": "x"}
    assert plain_admin(SimpleNamespace()) == {"ok": True, "namespace": "default"}


# ─── P0-1: blocking tools are async and run off the event loop ──────────────

_BLOCKING_TOOLS = sorted(set(EXPECTED_SIGNATURES) - {"memoire_health"})


@pytest.mark.parametrize("name", _BLOCKING_TOOLS)
def test_every_blocking_tool_is_a_coroutine_function(name):
    # FastMCP calls a sync tool straight on its event loop, so a blocking tool that is
    # not `async def` would stall every other request. Includes the guarded admin tools.
    assert inspect.iscoroutinefunction(getattr(server, name)), name


def test_memoire_health_stays_a_fast_sync_tool():
    assert not inspect.iscoroutinefunction(server.memoire_health)


class _AsyncTools:
    """`server.<tool>` as awaitable coroutines, for tests that run their own event loop."""

    def __getattr__(self, name):
        return getattr(server, name)


tools_async = _AsyncTools()


def _slow_run_memoire(entered, release, record_threads=None, finished=None):
    """A stand-in for `run_memoire` that blocks until `release` is set."""
    def slow(ctx, operation, namespace="default", *, db_path=None):
        if record_threads is not None:
            record_threads.append(threading.current_thread())
        entered.set()
        assert release.wait(timeout=5), "the test never released the slow call"
        if finished is not None:
            finished.set()
        return [101]
    return slow


def test_health_completes_while_a_slow_tool_call_is_blocked_in_a_worker_thread(monkeypatch):
    monkeypatch.setattr(server, "_get_lib", lambda: object())
    entered, release = threading.Event(), threading.Event()
    worker_threads = []
    monkeypatch.setattr(
        server, "run_memoire", _slow_run_memoire(entered, release, worker_threads))

    async def scenario():
        loop_thread = threading.current_thread()
        slow = asyncio.create_task(tools_async.memoire_remember("x", SimpleNamespace()))
        # Wait, without blocking the loop, until the call is parked in its worker thread.
        for _ in range(500):
            if entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered.is_set(), "the slow call never started"

        # Had the call run on the loop, this line would not be reached until the 5 s
        # timeout in `slow` expired, and `slow` would already be done (with an error).
        health = server.memoire_health()
        slow_finished_early = slow.done()

        release.set()
        return loop_thread, health, slow_finished_early, await slow

    loop_thread, health, slow_finished_early, remembered = asyncio.run(scenario())

    assert health["ok"] is True
    assert slow_finished_early is False
    assert worker_threads and worker_threads[0] is not loop_thread
    assert remembered["ok"] is True and remembered["memory_ids"] == [101]


def test_a_second_tool_call_is_served_while_the_first_is_blocked(monkeypatch, workspace_tmp):
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(server, "run_memoire", _slow_run_memoire(entered, release))

    async def scenario():
        slow = asyncio.create_task(tools_async.memoire_remember("x", SimpleNamespace()))
        while not entered.is_set():
            await asyncio.sleep(0.01)
        # A different tool, on the same loop, with no database yet: answered at once.
        count = await asyncio.wait_for(tools_async.memoire_count(SimpleNamespace()), 3)
        release.set()
        await slow
        return count

    assert asyncio.run(scenario()) == {
        "ok": True, "error": None, "exists": False, "total_memories": 0}


def test_cancelling_through_an_anyio_scope_waits_for_the_worker(monkeypatch):
    # How the MCP SDK cancels a request: the worker finishes its call first, so a
    # cancelled write is never left half-applied in a thread nobody is waiting for.
    import anyio

    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(
        server, "run_memoire", _slow_run_memoire(entered, release, finished=finished))

    async def scenario():
        async with anyio.create_task_group() as tg:
            async def call():
                await tools_async.memoire_remember("x", SimpleNamespace())

            tg.start_soon(call)
            while not entered.is_set():
                await anyio.sleep(0.01)
            threading.Timer(0.2, release.set).start()
            tg.cancel_scope.cancel()
        # Leaving the group means the shielded worker call has returned.
        return finished.is_set()

    assert anyio.run(scenario) is True


def test_run_memoire_async_forwards_arguments_to_run_memoire(monkeypatch):
    seen = {}

    def fake(ctx, operation, namespace="default", *, db_path=None):
        seen.update(ctx=ctx, namespace=namespace, db_path=db_path,
                    result=operation("handle"))
        return "returned"

    monkeypatch.setattr(server, "run_memoire", fake)
    ctx = SimpleNamespace()

    result = asyncio.run(server.run_memoire_async(
        ctx, lambda handle: handle.upper(), namespace="ns", db_path="/some/x.db"))

    assert result == "returned"
    assert seen == {"ctx": ctx, "namespace": "ns", "db_path": "/some/x.db", "result": "HANDLE"}


# FastMCP.call_tool is what a client request ends up in: it must await the tool.

def _call_tool_json(mcp_server, name, arguments):
    blocks = asyncio.run(mcp_server.call_tool(name, arguments))
    assert len(blocks) == 1
    return json.loads(blocks[0].text)


def test_call_tool_awaits_a_real_async_tool_end_to_end():
    response = _call_tool_json(server.mcp, "memoire_remember", {"content": "via call_tool"})

    assert response == {"ok": True, "error": None, "chunks_stored": 1, "memory_ids": [101]}
    assert FakeMemoire.instances[0].remembered == ["via call_tool"]


def test_call_tool_serves_recall_and_the_sync_health_tool(monkeypatch):
    monkeypatch.setattr(server, "_get_lib", lambda: object())

    recall = _call_tool_json(server.mcp, "memoire_recall", {"query": "q", "top_k": 1})
    health = _call_tool_json(server.mcp, "memoire_health", {})

    assert recall["ok"] is True and [m["id"] for m in recall["memories"]] == [1]
    assert health["ok"] is True and health["native_extension_available"] is True


def test_async_admin_tool_is_awaited_by_call_tool_and_still_guarded(monkeypatch):
    monkeypatch.setenv("MEMOIRE_ENABLE_ADMIN_TOOLS", "1")
    fresh = FastMCP("async-admin-probe")
    monkeypatch.setattr(server, "mcp", fresh)

    @server.admin_tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True))
    async def dummy_admin(ctx: server.Context, namespace: str = "default") -> dict:
        """Dummy async admin tool."""
        await asyncio.sleep(0)
        return {"ok": True, "namespace": namespace}

    # The wrapper must itself be a coroutine function, or FastMCP would hand back an
    # un-awaited coroutine instead of a result.
    assert inspect.iscoroutinefunction(dummy_admin)
    assert [t.name for t in asyncio.run(fresh.list_tools())] == ["dummy_admin"]
    assert _call_tool_json(fresh, "dummy_admin", {"namespace": "x"}) == {
        "ok": True, "namespace": "x"}

    # Defence in depth: the flag is re-read on every call, not only at import time.
    monkeypatch.delenv("MEMOIRE_ENABLE_ADMIN_TOOLS")
    refused = _call_tool_json(fresh, "dummy_admin", {})
    assert refused["ok"] is False
    assert refused["error"]["code"] == "admin_tools_disabled"


def test_async_admin_tool_refuses_when_disabled_in_both_decorator_forms(monkeypatch):
    fresh = FastMCP("async-admin-disabled-probe")
    monkeypatch.setattr(server, "mcp", fresh)

    @server.admin_tool
    async def bare_admin(ctx: server.Context) -> dict:
        """Bare form."""
        return {"ok": True}

    @server.admin_tool(annotations=ToolAnnotations(readOnlyHint=False))
    async def annotated_admin(ctx: server.Context) -> dict:
        """Annotated form."""
        return {"ok": True}

    assert asyncio.run(fresh.list_tools()) == []
    for fn in (bare_admin, annotated_admin):
        assert inspect.iscoroutinefunction(fn)
        assert asyncio.run(fn(SimpleNamespace()))["error"]["code"] == "admin_tools_disabled"


def test_real_admin_tool_runs_through_call_tool_in_a_server_process(workspace_tmp):
    """`memoire_clear` as registered by the real module with the flag set, end to end."""
    code = (
        "import asyncio, json, os, sys\n"
        f"sys.path.insert(0, {str(MCP_SERVER_DIR)!r})\n"
        f"sys.path.append({str(SOURCE_BINDINGS)!r})\n"
        "import memoire_mcp.server as s\n"
        "cleared = []\n"
        "class Fake:\n"
        "    def __init__(self, db_path, namespace='default', **options):\n"
        "        self.namespace = namespace\n"
        "    def clear(self):\n"
        "        cleared.append(self.namespace)\n"
        "def call():\n"
        "    blocks = asyncio.run(s.mcp.call_tool('memoire_clear', {'namespace': 'ns'}))\n"
        "    return json.loads(blocks[0].text)\n"
        "s.Memoire = Fake\n"
        "first = call()\n"
        "del os.environ['MEMOIRE_ENABLE_ADMIN_TOOLS']\n"
        "second = call()\n"
        "print(json.dumps({'first': first, 'second': second, 'cleared': cleared}))\n"
    )
    env = {**os.environ, "MEMOIRE_ENABLE_ADMIN_TOOLS": "1"}
    env.pop("MEMOIRE_DB_PATH", None)
    env.pop("MEMOIRE_DB", None)
    result = subprocess.run([sys.executable, "-c", code], env=env, cwd=workspace_tmp,
                            capture_output=True, text=True, timeout=60)

    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["first"] == {"ok": True, "error": None, "cleared": True}
    assert out["second"]["error"]["code"] == "admin_tools_disabled"
    assert out["cleared"] == ["ns"]  # the refused second call never reached the engine


# ─── P1-2: status and count never create a database ─────────────────────────

_STATUS_KEYS = {"ok", "error", "status", "db_path", "exists", "db_size_bytes",
                "total_memories", "session_id", "trial_cap"}


def test_status_on_a_missing_database_opens_nothing_and_creates_nothing(workspace_tmp):
    response = tools.memoire_status(SimpleNamespace())

    assert response["ok"] is True
    assert response["exists"] is False
    assert response["total_memories"] == 0
    assert response["db_size_bytes"] == 0
    assert response["db_path"] == os.path.realpath(workspace_tmp / "memoire.db")
    assert FakeMemoire.instances == []   # no handle was built, so no model was loaded
    assert server._memoire_instances == {}
    assert not (workspace_tmp / "memoire.db").exists()


def test_status_keeps_every_existing_key_and_only_adds_exists():
    missing = tools.memoire_status(SimpleNamespace())
    _create_db_file()
    present = tools.memoire_status(SimpleNamespace())

    assert set(missing) == set(present) == _STATUS_KEYS
    assert missing["status"] == present["status"] == "ok"
    assert missing["session_id"] == present["session_id"] == server.SESSION_ID


def test_status_reports_the_size_of_an_existing_database():
    _create_db_file().write_bytes(b"x" * 123)

    response = tools.memoire_status(SimpleNamespace())

    assert response["exists"] is True
    assert response["db_size_bytes"] == 123
    assert response["total_memories"] == 2


def test_db_size_bytes_includes_wal_and_shm_sidecars(workspace_tmp):
    db_path = _create_db_file()
    db_path.write_bytes(b"a" * 100)
    (workspace_tmp / "memoire.db-wal").write_bytes(b"b" * 40)
    (workspace_tmp / "memoire.db-shm").write_bytes(b"c" * 16)

    assert server._db_size_bytes(str(db_path)) == 156


def test_resolve_conflicts_returns_false_when_engine_reports_false():
    called = []

    class _FalseResolveMemoire(FakeMemoire):
        def resolve_contradictions(self, memory_id):
            called.append(memory_id)
            return False

    server._memoire_instances.clear()
    original = server.Memoire
    server.Memoire = _FalseResolveMemoire
    try:
        response = tools.memoire_resolve_conflicts(999, SimpleNamespace())
    finally:
        server.Memoire = original
        server._memoire_instances.clear()

    assert called == [999]
    assert response["ok"] is True
    assert response["memory_id"] == 999
    assert response["resolved"] is False


def test_status_opens_exactly_the_path_it_checked(monkeypatch, workspace_tmp):
    (workspace_tmp / "sub").mkdir()
    _create_db_file("db.sqlite")
    monkeypatch.setenv("MEMOIRE_DB_PATH", "sub/../db.sqlite")  # relative, not normalised

    response = tools.memoire_status(SimpleNamespace())

    assert response["exists"] is True
    assert os.path.isabs(response["db_path"])
    assert FakeMemoire.instances[0].db_path == response["db_path"]


def test_status_and_count_treat_an_in_memory_database_as_existing(monkeypatch):
    monkeypatch.setenv("MEMOIRE_DB_PATH", ":memory:")

    status = tools.memoire_status(SimpleNamespace())
    count = tools.memoire_count(SimpleNamespace())

    assert status["exists"] is True
    assert status["db_path"] == ":memory:"
    assert status["db_size_bytes"] == 0
    assert status["total_memories"] == 2
    assert count == {"ok": True, "error": None, "exists": True, "total_memories": 2}
    assert [i.db_path for i in FakeMemoire.instances] == [":memory:"]


def test_count_on_a_missing_database_opens_nothing_and_creates_nothing(workspace_tmp):
    response = tools.memoire_count(SimpleNamespace(), namespace="other")

    assert response == {"ok": True, "error": None, "exists": False, "total_memories": 0}
    assert FakeMemoire.instances == []
    assert server._memoire_instances == {}
    assert not (workspace_tmp / "memoire.db").exists()


def test_count_on_an_existing_database_reads_through_the_engine():
    _create_db_file()

    response = tools.memoire_count(SimpleNamespace(), namespace="other")

    assert response == {"ok": True, "error": None, "exists": True, "total_memories": 2}
    assert FakeMemoire.instances[0].namespace == "other"


def test_count_reports_a_rejected_memoire_path_without_opening_a_database(workspace_tmp):
    _write_marker(workspace_tmp, "../outside-secret.db")

    response = tools.memoire_count(SimpleNamespace())

    assert response["ok"] is False
    assert response["error"]["code"] == "count_failed"
    assert "outside-secret" not in json.dumps(response)
    assert FakeMemoire.instances == []


def test_tools_that_write_still_create_the_database_handle(workspace_tmp):
    # Only the read-only status/count tools skip a missing file; remember must open it.
    assert tools.memoire_remember("first", SimpleNamespace())["ok"] is True
    assert len(FakeMemoire.instances) == 1


# ─── P1-3: workspace URIs and database path normalisation ───────────────────

@pytest.mark.parametrize("uri,windows,expected", [
    ("file:///C:/Users/me/proj", True, "C:/Users/me/proj"),
    ("file://C:/Users/me/proj", True, "C:/Users/me/proj"),          # drive in the host slot
    ("file://c:/Users/me/proj", True, "c:/Users/me/proj"),
    ("file:///C:/My%20Docs/proj", True, "C:/My Docs/proj"),
    ("file://localhost/C:/Users/me", True, "C:/Users/me"),
    ("file://server/share/dir", True, "\\\\server\\share\\dir"),     # UNC
    ("file://SERVER/Share/My%20Dir", True, "\\\\SERVER\\Share\\My Dir"),
    ("file:///Users/me/proj", True, "/Users/me/proj"),               # no drive: stays rooted
    ("file:///home/me/proj", False, "/home/me/proj"),
    ("file:///home/me/p%20q", False, "/home/me/p q"),
    ("file://localhost/home/me", False, "/home/me"),
])
def test_file_uri_to_path_forms(uri, windows, expected):
    assert server._file_uri_to_path(uri, windows=windows) == expected


@pytest.mark.parametrize("uri,windows", [
    ("https://example.invalid/x", False),
    ("https://example.invalid/x", True),
    ("/plain/path", False),
    ("", False),
    (None, False),
    (42, True),
    ("file://server/share/dir", False),   # a remote host is not a local path on POSIX
    ("file://server", True),              # a UNC name without a share
    ("file:///a%00b", False),             # NUL byte
])
def test_file_uri_to_path_rejects_what_is_not_a_local_path(uri, windows):
    assert server._file_uri_to_path(uri, windows=windows) is None


def test_file_uri_to_path_defaults_to_the_host_os_for_a_real_uri(workspace_tmp):
    path = server._file_uri_to_path(workspace_tmp.as_uri())

    assert os.path.realpath(path) == os.path.realpath(workspace_tmp)


def _db_for(params):
    return server.get_db_path(_ctx_with_params(params))


def test_first_usable_workspace_folder_wins_over_unusable_earlier_ones(workspace_tmp):
    first, second = workspace_tmp / "first", workspace_tmp / "second"
    first.mkdir()
    second.mkdir()
    params = SimpleNamespace(workspaceFolders=[
        SimpleNamespace(uri="https://example.invalid/x"),
        SimpleNamespace(uri=None),
        SimpleNamespace(name="no uri attribute at all"),
        SimpleNamespace(uri=second.as_uri()),
        SimpleNamespace(uri=first.as_uri()),
    ])

    assert _db_for(params) == os.path.realpath(second / "memoire.db")


def test_workspace_folders_given_as_plain_dicts_are_read(workspace_tmp):
    # pydantic keeps the extra `workspaceFolders` as raw JSON, so a real client's
    # entries are dicts, not objects with a `uri` attribute.
    root = workspace_tmp / "proj"
    root.mkdir()
    params = SimpleNamespace(workspaceFolders=[
        {"name": "no uri"}, {"uri": root.as_uri(), "name": "proj"}])

    assert _db_for(params) == os.path.realpath(root / "memoire.db")


def test_real_initialize_params_workspace_folders_are_honoured(workspace_tmp):
    from mcp.types import ClientCapabilities, Implementation, InitializeRequestParams

    root = workspace_tmp / "proj"
    root.mkdir()
    params = InitializeRequestParams(
        protocolVersion="2025-06-18",
        capabilities=ClientCapabilities(),
        clientInfo=Implementation(name="probe", version="1"),
        workspaceFolders=[{"uri": root.as_uri(), "name": "proj"}],
    )

    assert _db_for(params) == os.path.realpath(root / "memoire.db")


def test_unusable_workspace_folders_fall_back_to_root_uri(workspace_tmp):
    root = workspace_tmp / "root"
    root.mkdir()
    params = SimpleNamespace(
        workspaceFolders=[SimpleNamespace(uri="https://example.invalid/x"), {"uri": 5}],
        rootUri=root.as_uri(),
    )

    assert _db_for(params) == os.path.realpath(root / "memoire.db")


@pytest.mark.parametrize("folders", [
    [], None, "file:///not/a/list", [SimpleNamespace(uri="https://example.invalid/x")]])
def test_no_usable_workspace_folder_and_no_root_uri_falls_back_to_cwd(folders):
    params = SimpleNamespace(workspaceFolders=folders)

    assert _db_for(params) == os.path.realpath(os.path.join(os.getcwd(), "memoire.db"))


@pytest.mark.parametrize("blank", ["", " ", "   ", "\t\n"])
def test_blank_env_vars_are_treated_as_unset(monkeypatch, blank):
    monkeypatch.setenv("MEMOIRE_DB_PATH", blank)
    monkeypatch.setenv("MEMOIRE_DB", blank)

    assert server.get_db_path(SimpleNamespace()) == os.path.realpath(
        os.path.join(os.getcwd(), "memoire.db"))


def test_blank_primary_env_var_falls_through_to_the_legacy_one(monkeypatch):
    monkeypatch.setenv("MEMOIRE_DB_PATH", "   ")
    monkeypatch.setenv("MEMOIRE_DB", "/tmp/legacy.db")

    assert server.get_db_path(SimpleNamespace()) == os.path.realpath("/tmp/legacy.db")


def test_env_db_path_is_stripped(monkeypatch):
    monkeypatch.setenv("MEMOIRE_DB_PATH", "  /tmp/padded.db \n")

    assert server.get_db_path(SimpleNamespace()) == os.path.realpath("/tmp/padded.db")


@pytest.mark.parametrize("raw", [":memory:", "  :memory:  "])
def test_in_memory_database_name_is_left_untouched(monkeypatch, raw):
    monkeypatch.setenv("MEMOIRE_DB_PATH", raw)

    assert server.get_db_path(SimpleNamespace()) == ":memory:"


def test_relative_env_path_becomes_absolute_and_normalised(monkeypatch, workspace_tmp):
    monkeypatch.setenv("MEMOIRE_DB_PATH", "sub/../x.db")

    path = server.get_db_path(SimpleNamespace())

    assert os.path.isabs(path)
    assert path == os.path.realpath(workspace_tmp / "x.db")


def test_two_spellings_of_one_database_resolve_to_one_path(monkeypatch, workspace_tmp):
    real = workspace_tmp / "real.db"
    real.touch()
    link = workspace_tmp / "link.db"
    try:
        os.symlink(real, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted on this platform")

    monkeypatch.setenv("MEMOIRE_DB_PATH", str(link))
    via_link = server.get_db_path(SimpleNamespace())
    monkeypatch.setenv("MEMOIRE_DB_PATH", str(real))
    via_real = server.get_db_path(SimpleNamespace())

    # One path means one cached handle and one lock for the file, not two.
    assert via_link == via_real == os.path.realpath(real)


# ─── memoire_unquarantine: admin tool (D4) ──────────────────────────────────

try:
    import memoire_engine.memoire_engine as _native
except ImportError:  # no built extension: the source tree alone
    _native = None

needs_native_probe = pytest.mark.skipif(
    not hasattr(_native, "_default_embedder_generation"),
    reason="needs a native memoire_engine build that exports _default_embedder_generation")
needs_native_unquarantine = pytest.mark.skipif(
    not hasattr(getattr(_native, "Memoire", None), "unquarantine"),
    reason="needs a native memoire_engine build with Memoire.unquarantine")
needs_real_model = pytest.mark.skipif(
    os.environ.get("MEMOIRE_REAL_MODEL_TESTS") != "1",
    reason="set MEMOIRE_REAL_MODEL_TESTS=1 to load the real embedding model")


@dataclass
class _Row:
    id: int
    namespace: str
    state: str = "trial"
    failures: int = 0
    successes: int = 0
    archived: bool = False
    content: str = "row"


def _engine_over(rows):
    """A stand-in engine whose handles all read one shared `rows` list (one database
    file) and apply the engine's namespace scoping: `unquarantine` only ever acts on a
    non-archived, quarantined row of the handle's own namespace (Store::unquarantine),
    and default recall offers only live (`trial` / `active`) rows."""
    opened = []

    class Engine:
        def __init__(self, db_path, namespace="default", **options):
            self.namespace = namespace
            opened.append((db_path, namespace))

        def unquarantine(self, memory_id):
            for row in rows:
                if (row.id == memory_id and row.namespace == self.namespace
                        and not row.archived and row.state == "quarantined"):
                    row.failures = 0
                    row.state = "trial"
                    return True
            return False

        def recall(self, query, top_k=5, include_hidden=False):
            live = ("trial", "active")
            return [
                FakeMemory(row.id, row.content, state=row.state,
                           exposure="trial" if row.state in live else "hidden")
                for row in rows
                if row.namespace == self.namespace and (include_hidden or row.state in live)
            ][:top_k]

    return Engine, opened


@pytest.fixture
def admin_enabled(monkeypatch):
    # The flag is re-read on every call, so setting it here is enough for direct calls.
    monkeypatch.setenv("MEMOIRE_ENABLE_ADMIN_TOOLS", "1")


def _rows_snapshot(rows):
    return [dict(vars(row)) for row in rows]


def _quarantine_fixture_rows():
    return [
        _Row(7, "default", state="quarantined", failures=2, content="quarantined note"),
        _Row(8, "default", state="trial", content="live note"),
        _Row(9, "default", state="shadow", content="shadow note"),
        _Row(10, "default", state="quarantined", failures=2, archived=True,
             content="archived note"),
        _Row(11, "other", state="quarantined", failures=2, content="foreign note"),
    ]


# (a) / (b): the flag decides whether the tool exists at all.

_PROBE = r"""
import asyncio, json, os, sys, types
sys.path.insert(0, @MCP@)
sys.path.append(@SRC@)
import memoire_mcp.server as s

opened, engine_calls = [], []

class Fake:
    def __init__(self, db_path, namespace='default', **options):
        self.namespace = namespace
        opened.append([db_path, namespace])
    def unquarantine(self, memory_id):
        engine_calls.append([self.namespace, memory_id])
        return True

s.Memoire = Fake
open('memoire.db', 'wb').close()

def via_mcp(arguments):
    try:
        blocks = asyncio.run(s.mcp.call_tool('memoire_unquarantine', arguments))
        return {'served': json.loads(blocks[0].text)}
    except Exception as exc:
        return {'raised': type(exc).__name__, 'message': str(exc)}

out = {'listed': sorted(t.name for t in asyncio.run(s.mcp.list_tools()))}
out['first'] = via_mcp({'memory_id': 7, 'namespace': 'ns'})
out['direct'] = asyncio.run(s.memoire_unquarantine(7, types.SimpleNamespace(), 'ns'))
os.environ['MEMOIRE_ENABLE_ADMIN_TOOLS'] = '0'  # re-read on every call
out['after_disable'] = via_mcp({'memory_id': 7, 'namespace': 'ns'})
out['opened'] = opened
out['engine_calls'] = engine_calls
print(json.dumps(out))
""".replace("@MCP@", repr(str(MCP_SERVER_DIR))).replace("@SRC@", repr(str(SOURCE_BINDINGS)))


def _probe_server_process(workspace: Path, admin_flag):
    env = {k: v for k, v in os.environ.items()
           if k not in ("MEMOIRE_ENABLE_ADMIN_TOOLS", "MEMOIRE_DB_PATH", "MEMOIRE_DB")}
    if admin_flag is not None:
        env["MEMOIRE_ENABLE_ADMIN_TOOLS"] = admin_flag
    result = subprocess.run([sys.executable, "-c", _PROBE], env=env, cwd=workspace,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("flag", [None, "", "0", "false", "enabled?"])
def test_unquarantine_is_not_listed_and_not_callable_without_the_flag(workspace_tmp, flag):
    out = _probe_server_process(workspace_tmp, flag)

    assert "memoire_unquarantine" not in out["listed"]
    assert len(out["listed"]) == 14
    # Not registered: a client request for it fails as an unknown tool ...
    assert out["first"]["raised"] == "ToolError", out["first"]
    assert "Unknown tool" in out["first"]["message"]
    # ... and the module-level function that stays importable only refuses.
    assert out["direct"]["ok"] is False
    assert out["direct"]["error"]["code"] == "admin_tools_disabled"
    assert out["opened"] == [] and out["engine_calls"] == []


@pytest.mark.parametrize("flag", ["1", "true", " YES ", "on"])
def test_unquarantine_is_listed_and_served_with_the_flag_and_is_guarded_per_call(
        workspace_tmp, flag):
    out = _probe_server_process(workspace_tmp, flag)
    db = os.path.realpath(workspace_tmp / "memoire.db")

    assert "memoire_unquarantine" in out["listed"]
    assert len(out["listed"]) == 17
    served = {"ok": True, "error": None, "memory_id": 7, "restored": True, "exists": True}
    assert out["first"] == {"served": served}
    assert out["direct"] == served
    # Defence in depth: clearing the flag after start-up refuses the next call and the
    # refused call never reaches the engine.
    assert out["after_disable"]["served"]["error"]["code"] == "admin_tools_disabled"
    assert out["engine_calls"] == [["ns", 7], ["ns", 7]]
    assert out["opened"] == [[db, "ns"]]


def test_unquarantine_is_refused_by_default_when_called_directly():
    response = tools.memoire_unquarantine(7, SimpleNamespace())

    assert response["ok"] is False
    assert response["error"]["code"] == "admin_tools_disabled"
    assert FakeMemoire.instances == []


def test_unquarantine_published_schema_has_no_caller_controlled_path():
    specs = _listed_tool_specs("1")
    spec = specs["memoire_unquarantine"]

    # The database is never a parameter: it comes from MEMOIRE_DB_PATH / .memoire_path /
    # the workspace root, which is what keeps a caller inside the confined location.
    assert list(spec["properties"]) == ["memory_id", "namespace"]
    assert spec["properties"]["memory_id"]["type"] == "integer"
    assert spec["required"] == ["memory_id"]
    assert spec["properties"]["namespace"]["default"] == "default"
    assert spec["wire_annotations"] == {
        "readOnlyHint": False, "destructiveHint": True,
        "idempotentHint": True, "openWorldHint": False}
    assert "Admin tool" in spec["description"]


def test_unquarantine_keeps_async_execution_and_signature_through_admin_tool():
    fn = server.memoire_unquarantine

    assert inspect.iscoroutinefunction(fn)
    assert fn.__name__ == "memoire_unquarantine"
    assert hasattr(fn, "__wrapped__")  # functools.wraps: FastMCP sees the real signature
    assert [(p.name, p.default) for p in inspect.signature(fn).parameters.values()] == [
        ("memory_id", _E), ("ctx", _E), ("namespace", "default")]


# (c): workspace confinement is the existing `.memoire_path` rule, surfaced as a tool error.

@pytest.mark.parametrize("target", ["../outside-secret.db", "state/../../outside-secret.db"])
def test_unquarantine_rejects_a_memoire_path_that_escapes_the_workspace(
        admin_enabled, workspace_tmp, target):
    _write_marker(workspace_tmp, target)

    response = tools.memoire_unquarantine(7, SimpleNamespace())

    assert response["ok"] is False
    assert response["error"]["code"] == "unquarantine_failed"
    assert "inside the workspace root" in response["error"]["message"]
    assert "outside-secret" not in json.dumps(response)
    assert FakeMemoire.instances == []
    assert not (workspace_tmp.parent / "outside-secret.db").exists()


def test_unquarantine_rejects_an_absolute_memoire_path_outside_the_workspace(
        admin_enabled, workspace_tmp):
    outside = workspace_tmp.parent / "outside-secret.db"
    _write_marker(workspace_tmp, str(outside))

    response = tools.memoire_unquarantine(7, SimpleNamespace())

    assert response["ok"] is False
    assert response["error"]["code"] == "unquarantine_failed"
    assert "outside-secret" not in json.dumps(response)
    assert FakeMemoire.instances == [] and not outside.exists()


def test_unquarantine_rejects_a_symlinked_memoire_path_that_escapes_the_workspace(
        admin_enabled, workspace_tmp):
    outside_dir = workspace_tmp.parent / f"outside-{workspace_tmp.name}"
    outside_dir.mkdir()
    try:
        try:
            os.symlink(outside_dir, workspace_tmp / "link", target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks not permitted on this platform")
        _write_marker(workspace_tmp, "link/memoire.db")

        response = tools.memoire_unquarantine(7, SimpleNamespace())

        assert response["ok"] is False
        assert response["error"]["code"] == "unquarantine_failed"
        assert FakeMemoire.instances == []
        assert list(outside_dir.iterdir()) == []
    finally:
        shutil.rmtree(outside_dir, ignore_errors=True)


# (d): a missing file database is reported, never created, and never loads the model.

def test_unquarantine_on_a_missing_database_opens_nothing_and_creates_nothing(
        admin_enabled, monkeypatch, workspace_tmp):
    engine, opened = _engine_over([])
    monkeypatch.setattr(server, "Memoire", engine)

    response = tools.memoire_unquarantine(7, SimpleNamespace(), namespace="other")

    assert response == {
        "ok": True, "error": None, "memory_id": 7, "restored": False, "exists": False,
        "hint": server._UNQUARANTINE_NO_DB_HINT}
    assert opened == []
    assert server._memoire_instances == {} and server._memoire_locks == {}
    assert server.model_loaded_in_process() is False
    assert list(workspace_tmp.iterdir()) == []  # no memoire.db, nothing else either


def test_unquarantine_on_a_missing_database_stays_unopened_after_the_model_is_loaded(
        admin_enabled, monkeypatch, workspace_tmp):
    engine, opened = _engine_over([])
    monkeypatch.setattr(server, "Memoire", engine)
    present = workspace_tmp / "present"
    present.mkdir()
    (present / "memoire.db").write_bytes(b"")
    monkeypatch.setenv("MEMOIRE_DB_PATH", str(present / "memoire.db"))
    assert tools.memoire_unquarantine(7, SimpleNamespace())["exists"] is True
    assert server.model_loaded_in_process() is True

    monkeypatch.setenv("MEMOIRE_DB_PATH", str(workspace_tmp / "absent.db"))
    response = tools.memoire_unquarantine(7, SimpleNamespace())

    assert (response["restored"], response["exists"]) == (False, False)
    assert [path for path, _ in opened] == [os.path.realpath(present / "memoire.db")]
    assert not (workspace_tmp / "absent.db").exists()


def test_unquarantine_normalises_the_path_before_the_existence_check(
        admin_enabled, monkeypatch, workspace_tmp):
    engine, opened = _engine_over([])
    monkeypatch.setattr(server, "Memoire", engine)
    # Padded, relative and not normalised: stripped and realpath'd before the check.
    monkeypatch.setenv("MEMOIRE_DB_PATH", "  sub/../absent.db  ")

    missing = tools.memoire_unquarantine(7, SimpleNamespace())

    assert (missing["restored"], missing["exists"]) == (False, False)
    assert opened == []
    assert not (workspace_tmp / "absent.db").exists()
    assert not (workspace_tmp / "sub").exists()

    # Once the file exists, the same spelling reaches the engine on the resolved path.
    (workspace_tmp / "sub").mkdir()
    (workspace_tmp / "absent.db").write_bytes(b"")
    present = tools.memoire_unquarantine(7, SimpleNamespace())

    assert present["exists"] is True
    assert opened == [(os.path.realpath(workspace_tmp / "absent.db"), "default")]


def test_unquarantine_treats_an_in_memory_database_as_existing(
        admin_enabled, monkeypatch):
    engine, opened = _engine_over([])
    monkeypatch.setattr(server, "Memoire", engine)
    monkeypatch.setenv("MEMOIRE_DB_PATH", ":memory:")

    response = tools.memoire_unquarantine(7, SimpleNamespace())

    assert (response["restored"], response["exists"]) == (False, True)
    assert opened == [(":memory:", "default")]


def test_unquarantine_opens_exactly_the_path_it_checked(
        admin_enabled, monkeypatch, workspace_tmp):
    engine, opened = _engine_over([])
    monkeypatch.setattr(server, "Memoire", engine)
    resolved = []
    real_get_db_path = server.get_db_path

    def counting_get_db_path(ctx):
        path = real_get_db_path(ctx)
        resolved.append(path)
        return path

    monkeypatch.setattr(server, "get_db_path", counting_get_db_path)
    _create_db_file()

    tools.memoire_unquarantine(7, SimpleNamespace())

    assert len(resolved) == 1  # resolved once; the checked path is the opened path
    assert opened == [(resolved[0], "default")]


# (e): restoring puts a quarantined memory back into default recall.

def test_unquarantine_restores_a_quarantined_memory_so_recall_returns_it_again(
        admin_enabled, monkeypatch):
    rows = _quarantine_fixture_rows()
    engine, _ = _engine_over(rows)
    monkeypatch.setattr(server, "Memoire", engine)
    _create_db_file()
    ctx = SimpleNamespace()

    before = tools.memoire_recall("q", ctx)
    hidden_view = tools.memoire_recall("q", ctx, include_shadow=True)
    assert [m["id"] for m in before["memories"]] == [8]
    assert {m["id"]: m["state"] for m in hidden_view["memories"]}[7] == "quarantined"

    response = tools.memoire_unquarantine(7, ctx)

    assert response == {"ok": True, "error": None, "memory_id": 7, "restored": True,
                        "exists": True}
    after = tools.memoire_recall("q", ctx)
    assert sorted(m["id"] for m in after["memories"]) == [7, 8]
    restored = next(m for m in after["memories"] if m["id"] == 7)
    assert restored["state"] == "trial"
    assert rows[0].failures == 0 and rows[0].state == "trial"


def test_unquarantine_is_safe_to_repeat_and_the_repeat_changes_nothing(
        admin_enabled, monkeypatch):
    rows = _quarantine_fixture_rows()
    engine, _ = _engine_over(rows)
    monkeypatch.setattr(server, "Memoire", engine)
    _create_db_file()
    assert tools.memoire_unquarantine(7, SimpleNamespace())["restored"] is True
    snapshot = _rows_snapshot(rows)

    again = tools.memoire_unquarantine(7, SimpleNamespace())

    assert again["ok"] is True and again["restored"] is False
    assert again["hint"] == server._NOT_RESTORED_HINT
    assert _rows_snapshot(rows) == snapshot


# (f): anything that is not a quarantined row of this namespace is a clean "no".

@pytest.mark.parametrize("memory_id,namespace", [
    pytest.param(8, "default", id="live-memory"),
    pytest.param(999, "default", id="unknown-id"),
    pytest.param(9, "default", id="shadow-not-quarantined"),
    pytest.param(10, "default", id="archived-quarantined"),
    pytest.param(7, "other", id="wrong-namespace"),
    pytest.param(11, "default", id="foreign-namespace-row"),
])
def test_unquarantine_reports_not_restored_without_mutating_any_row(
        admin_enabled, monkeypatch, memory_id, namespace):
    rows = _quarantine_fixture_rows()
    engine, _ = _engine_over(rows)
    monkeypatch.setattr(server, "Memoire", engine)
    _create_db_file()
    snapshot = _rows_snapshot(rows)

    response = tools.memoire_unquarantine(memory_id, SimpleNamespace(), namespace=namespace)

    assert response == {"ok": True, "error": None, "memory_id": memory_id,
                        "restored": False, "exists": True, "hint": server._NOT_RESTORED_HINT}
    assert _rows_snapshot(rows) == snapshot


def test_unquarantine_in_the_right_namespace_leaves_the_foreign_row_alone(
        admin_enabled, monkeypatch):
    rows = _quarantine_fixture_rows()
    engine, _ = _engine_over(rows)
    monkeypatch.setattr(server, "Memoire", engine)
    _create_db_file()
    foreign_before = _rows_snapshot([r for r in rows if r.namespace == "other"])

    assert tools.memoire_unquarantine(7, SimpleNamespace(), namespace="default")["restored"]

    assert _rows_snapshot([r for r in rows if r.namespace == "other"]) == foreign_before
    assert tools.memoire_unquarantine(11, SimpleNamespace(), namespace="other")["restored"]


@pytest.mark.parametrize("bad_id", [0, -1, -5])
def test_unquarantine_rejects_a_non_positive_id_before_opening_anything(
        admin_enabled, bad_id):
    _create_db_file()

    response = tools.memoire_unquarantine(bad_id, SimpleNamespace())

    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_argument"
    assert response["error"]["details"] == {"memory_id": bad_id}
    assert FakeMemoire.instances == []


def test_unquarantine_reports_an_engine_failure_as_a_structured_error(
        admin_enabled, monkeypatch):
    class Failing:
        def __init__(self, db_path, namespace="default", **options):
            pass

        def unquarantine(self, memory_id):
            raise RuntimeError("database is locked")

    monkeypatch.setattr(server, "Memoire", Failing)
    _create_db_file()

    response = tools.memoire_unquarantine(7, SimpleNamespace())

    assert response["ok"] is False
    assert response["error"]["code"] == "unquarantine_failed"
    assert "database is locked" in response["error"]["message"]
    assert response["error"]["details"] == {"memory_id": 7}
    assert "Traceback" not in json.dumps(response)


def test_unquarantine_runs_the_engine_call_off_the_event_loop_thread(
        admin_enabled, monkeypatch):
    threads = []

    class Recording:
        def __init__(self, db_path, namespace="default", **options):
            pass

        def unquarantine(self, memory_id):
            threads.append(threading.current_thread())
            return False

    monkeypatch.setattr(server, "Memoire", Recording)
    _create_db_file()

    asyncio.run(server.memoire_unquarantine(7, SimpleNamespace()))

    assert len(threads) == 1 and threads[0] is not threading.main_thread()


# Native engine, each in a child process (a fresh process starts with no model loaded).

_NATIVE_CHILD = r"""
import asyncio, json, os, sys, types
sys.path.insert(0, @MCP@)
import memoire_engine.memoire_engine as native
import memoire_mcp.server as s

db = os.environ['MEMOIRE_DB_PATH']

def call(name, arguments):
    blocks = asyncio.run(s.mcp.call_tool(name, arguments))
    return json.loads(blocks[0].text)

def generation():
    probe = getattr(native, '_default_embedder_generation', None)
    return probe() if probe else None

out = {}
out['listed'] = 'memoire_unquarantine' in [t.name for t in asyncio.run(s.mcp.list_tools())]
out['missing'] = call('memoire_unquarantine', {'memory_id': 1})
out['file_after_missing'] = os.path.exists(db)
out['generation_after_missing'] = generation()
out['loaded_after_missing'] = s.model_loaded_in_process()
if os.environ.get('CHILD_FULL') == '1':
    stored = call('memoire_remember', {'content': 'Always pin the dependency version.'})
    mid = stored['memory_ids'][0]
    out['stored'] = stored
    for _ in range(2):  # two failures quarantine a memory that never had a success
        call('memoire_penalize', {'memory_ids': [mid], 'failure_severity': 1.0})
    out['recall_quarantined'] = call('memoire_recall', {'query': 'dependency version'})
    out['hidden_quarantined'] = call(
        'memoire_recall', {'query': 'dependency version', 'include_shadow': True})
    out['wrong_namespace'] = call('memoire_unquarantine', {'memory_id': mid, 'namespace': 'other'})
    out['hidden_after_wrong_ns'] = call(
        'memoire_recall', {'query': 'dependency version', 'include_shadow': True})
    out['restore'] = call('memoire_unquarantine', {'memory_id': mid})
    out['recall_restored'] = call('memoire_recall', {'query': 'dependency version'})
    out['repeat'] = call('memoire_unquarantine', {'memory_id': mid})
    out['unknown'] = call('memoire_unquarantine', {'memory_id': 9999})
    # The failures were cleared: one more failure must not re-quarantine it at once.
    call('memoire_penalize', {'memory_ids': [mid], 'failure_severity': 1.0})
    out['recall_after_one_more_failure'] = call('memoire_recall', {'query': 'dependency version'})
    out['generation_end'] = generation()
print(json.dumps(out))
""".replace("@MCP@", repr(str(MCP_SERVER_DIR)))


def _run_native_child(workspace: Path, extra_env: dict, full: bool) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("MEMOIRE_DB", "MEMOIRE_TRIAL_CAP")}
    env.update(extra_env)
    env.update({"MEMOIRE_ENABLE_ADMIN_TOOLS": "1", "PYTHONIOENCODING": "utf-8",
                "MEMOIRE_DB_PATH": str(workspace / "real.db"),
                "CHILD_FULL": "1" if full else "0"})
    result = subprocess.run([sys.executable, "-c", _NATIVE_CHILD], cwd=workspace, env=env,
                            capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


@needs_native_probe
@needs_native_unquarantine
def test_native_unquarantine_on_a_missing_database_never_loads_the_model(workspace_tmp):
    # An empty model cache and a dead endpoint: any attempt to open a handle would fail
    # loudly. The missing-database path must not even try (offline, no model needed).
    empty = workspace_tmp / "empty-model-cache"
    empty.mkdir()
    out = _run_native_child(
        workspace_tmp,
        {"FASTEMBED_CACHE_DIR": str(empty), "HF_HOME": str(empty),
         "HF_ENDPOINT": "http://127.0.0.1:9"},
        full=False)

    assert out["listed"] is True
    assert out["missing"] == {
        "ok": True, "error": None, "memory_id": 1, "restored": False, "exists": False,
        "hint": server._UNQUARANTINE_NO_DB_HINT}
    assert out["file_after_missing"] is False
    assert out["generation_after_missing"] == 0
    assert out["loaded_after_missing"] is False


@needs_native_probe
@needs_native_unquarantine
@needs_real_model
def test_native_unquarantine_restores_a_quarantined_memory_end_to_end(workspace_tmp):
    out = _run_native_child(workspace_tmp, {}, full=True)
    mid = out["stored"]["memory_ids"][0]

    assert out["missing"]["exists"] is False and out["file_after_missing"] is False
    assert out["generation_after_missing"] == 0
    # Quarantined by two failures: gone from default recall, visible in the operator view.
    assert out["recall_quarantined"]["memories"] == []
    hidden = out["hidden_quarantined"]["memories"]
    assert [(m["id"], m["state"], m["exposure"]) for m in hidden] == [
        (mid, "quarantined", "hidden")]
    # Another namespace cannot restore it, and nothing about it changes.
    assert out["wrong_namespace"]["restored"] is False
    assert [m["state"] for m in out["hidden_after_wrong_ns"]["memories"]] == ["quarantined"]
    # The owner namespace can, and default recall returns it again.
    assert out["restore"] == {"ok": True, "error": None, "memory_id": mid,
                              "restored": True, "exists": True}
    restored = out["recall_restored"]["memories"]
    assert [(m["id"], m["state"]) for m in restored] == [(mid, "trial")]
    # Repeat and unknown ids are clean "no"s.
    assert out["repeat"]["restored"] is False and out["repeat"]["ok"] is True
    assert out["unknown"]["restored"] is False and out["unknown"]["ok"] is True
    # Failure evidence was cleared: one more failure does not quarantine it again.
    assert [m["id"] for m in out["recall_after_one_more_failure"]["memories"]] == [mid]
    assert out["generation_end"] == 1
