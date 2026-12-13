"""One embedding model per server process, however many handles the server opens.

The server opens a handle per (database, namespace). A stdio session routes to one
workspace (the first usable folder), so several handles in one process come from
namespaces and path overrides, and several workspaces from separate sessions or
`MEMOIRE_DB_PATH` changes. Every `Memoire(...)` uses the engine's process-wide default
embedder, so they all share one ONNX session.

The fake-engine tests below always run. The native-engine tests run in a child process
(a fresh process starts with no model loaded and leaves this one untouched):

* the failure path needs only the native extension: an empty model cache and a dead
  download endpoint make every model load fail fast, offline;
* the success path needs the real model and runs only with MEMOIRE_REAL_MODEL_TESTS=1
  (it may download the model into the given cache on first use).
"""

import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from memoire_mcp import server

MCP_SERVER_DIR = Path(__file__).resolve().parents[1]

try:
    import memoire_engine.memoire_engine as _native
except ImportError:  # no built extension: the source tree alone
    _native = None

HAS_GENERATION_PROBE = hasattr(_native, "_default_embedder_generation")
needs_native = pytest.mark.skipif(
    not HAS_GENERATION_PROBE,
    reason="needs a native memoire_engine build that exports _default_embedder_generation")
needs_model = pytest.mark.skipif(
    os.environ.get("MEMOIRE_REAL_MODEL_TESTS") != "1",
    reason="set MEMOIRE_REAL_MODEL_TESTS=1 to load the real embedding model")


class CountingMemoire:
    """Stands in for the native class; slow to build, like a first model load."""

    built = []
    build_delay = 0.0
    _guard = threading.Lock()

    def __init__(self, db_path: str, namespace: str = "default", **options) -> None:
        time.sleep(self.build_delay)
        with self._guard:
            self.built.append((db_path, namespace))
        self.namespace = namespace

    def count(self) -> int:
        return 0


@pytest.fixture
def root():
    path = Path.cwd() / "target" / "mcp-shared-embedder-tests" / uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, root):
    monkeypatch.setattr(server, "Memoire", CountingMemoire)
    monkeypatch.chdir(root)
    for name in ("MEMOIRE_DB_PATH", "MEMOIRE_DB", "MEMOIRE_ENABLE_ADMIN_TOOLS"):
        monkeypatch.delenv(name, raising=False)
    CountingMemoire.built = []
    CountingMemoire.build_delay = 0.0
    server._memoire_instances.clear()
    server._memoire_locks.clear()
    yield
    server._memoire_instances.clear()
    server._memoire_locks.clear()


def _workspace(root: Path, name: str, with_db: bool) -> Path:
    path = root / name
    path.mkdir()
    if with_db:
        (path / "memoire.db").write_bytes(b"")
    return path


def _ctx(workspace: Path):
    params = SimpleNamespace(workspaceFolders=[SimpleNamespace(uri=workspace.as_uri())])
    return SimpleNamespace(request_context=SimpleNamespace(
        session=SimpleNamespace(client_params=params)))


def _db(workspace: Path) -> str:
    return os.path.realpath(workspace / "memoire.db")


def test_each_workspace_and_namespace_gets_one_handle_built_once(root):
    a = _workspace(root, "a", with_db=True)
    b = _workspace(root, "b", with_db=True)

    for ctx, ns in [(_ctx(a), "default"), (_ctx(a), "other"), (_ctx(b), "default"),
                    (_ctx(a), "default"), (_ctx(b), "default")]:
        assert asyncio.run(server.memoire_count(ctx, namespace=ns))["ok"] is True

    assert CountingMemoire.built == [
        (_db(a), "default"), (_db(a), "other"), (_db(b), "default")]
    assert set(server._memoire_instances) == set(CountingMemoire.built)
    assert server.memoire_health()["model_loaded_in_process"] is True


def test_concurrent_first_calls_build_each_handle_once(root):
    a = _workspace(root, "a", with_db=True)
    b = _workspace(root, "b", with_db=True)
    CountingMemoire.build_delay = 0.05

    async def burst():
        calls = [server.memoire_count(_ctx(ws), namespace=ns)
                 for ws in (a, b) for ns in ("default", "other") for _ in range(3)]
        return await asyncio.gather(*calls)

    assert all(r["ok"] for r in asyncio.run(burst()))
    assert sorted(CountingMemoire.built) == sorted(
        (_db(ws), ns) for ws in (a, b) for ns in ("default", "other"))


def test_a_missing_database_stays_unopened_after_the_model_is_loaded(root):
    present = _workspace(root, "present", with_db=True)
    missing = _workspace(root, "missing", with_db=False)
    asyncio.run(server.memoire_count(_ctx(present)))
    assert server.memoire_health()["model_loaded_in_process"] is True

    status = asyncio.run(server.memoire_status(_ctx(missing), namespace="other"))
    count = asyncio.run(server.memoire_count(_ctx(missing), namespace="other"))

    assert (status["ok"], status["exists"], status["total_memories"]) == (True, False, 0)
    assert status["db_path"] == _db(missing)
    assert count == {"ok": True, "error": None, "exists": False, "total_memories": 0}
    assert CountingMemoire.built == [(_db(present), "default")]
    assert not (missing / "memoire.db").exists()
    assert server.memoire_health()["model_loaded_in_process"] is True


def test_health_stays_false_while_only_missing_databases_are_queried(root):
    missing = [_workspace(root, f"m{i}", with_db=False) for i in range(2)]
    for ws in missing:
        asyncio.run(server.memoire_status(_ctx(ws)))
        asyncio.run(server.memoire_count(_ctx(ws)))

    assert server.memoire_health()["model_loaded_in_process"] is False
    assert CountingMemoire.built == []


# ─── native engine, in a child process ──────────────────────────────────────

_CHILD = r"""
import asyncio, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import memoire_engine.memoire_engine as native
import memoire_mcp.server as s

def ctx(ws):
    p = SimpleNamespace(workspaceFolders=[SimpleNamespace(uri=Path(ws).as_uri())])
    return SimpleNamespace(request_context=SimpleNamespace(
        session=SimpleNamespace(client_params=p)))

def snap():
    return {"generation": native._default_embedder_generation(),
            "loaded": s.memoire_health()["model_loaded_in_process"],
            "handles": len(s._memoire_instances)}

ws = json.loads(sys.argv[1])
out = {"before": snap(), "calls": []}
for name, ns in ws["calls"]:
    out["calls"].append(asyncio.run(s.memoire_count(ctx(ws["dirs"][name]), namespace=ns)))
out["missing_status"] = asyncio.run(s.memoire_status(ctx(ws["dirs"]["missing"])))
out["after"] = snap()
print(json.dumps(out))
"""


def _run_child(root: Path, env_overrides: dict) -> dict:
    dirs = {name: str(_workspace(root, name, with_db=(name != "missing")))
            for name in ("a", "b", "missing")}
    spec = {"dirs": dirs,
            "calls": [["a", "default"], ["a", "other"], ["b", "default"], ["a", "default"]]}
    env = {**os.environ, **env_overrides, "PYTHONIOENCODING": "utf-8"}
    for name in ("MEMOIRE_DB_PATH", "MEMOIRE_DB"):
        env.pop(name, None)
    result = subprocess.run([sys.executable, "-c", _CHILD, json.dumps(spec)], cwd=root,
                            env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert not Path(dirs["missing"], "memoire.db").exists()
    assert (out["missing_status"]["exists"], out["missing_status"]["total_memories"]) == (
        False, 0)
    return out


def _offline_env(root: Path) -> dict:
    empty = root / "empty-model-cache"
    empty.mkdir()
    return {"FASTEMBED_CACHE_DIR": str(empty), "HF_HOME": str(empty),
            "HF_ENDPOINT": "http://127.0.0.1:9"}


@needs_native
def test_native_failed_model_loads_leave_health_false_and_retries_unpoisoned(root):
    out = _run_child(root, _offline_env(root))

    assert out["before"] == {"generation": 0, "loaded": False, "handles": 0}
    assert out["after"] == {"generation": 0, "loaded": False, "handles": 0}
    assert len(out["calls"]) == 4
    for call in out["calls"]:
        assert call["ok"] is False
        message = json.dumps(call["error"]).lower()
        assert "model.onnx" in message, call
        assert "poison" not in message, call


@needs_native
@needs_model
def test_native_handles_across_workspaces_and_namespaces_share_one_model(root):
    out = _run_child(root, {})

    assert out["before"] == {"generation": 0, "loaded": False, "handles": 0}
    assert all(call["ok"] for call in out["calls"]), out["calls"]
    # Three handles (a/default, a/other, b/default), one ONNX session.
    assert out["after"] == {"generation": 1, "loaded": True, "handles": 3}


def _warmup(root: Path, env_overrides: dict) -> subprocess.CompletedProcess:
    env = {**os.environ, **env_overrides, "PYTHONPATH": str(MCP_SERVER_DIR),
           "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, "-m", "memoire_mcp", "--warmup"], cwd=root,
                          env=env, stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=600)


@needs_native
def test_native_warmup_failure_writes_nothing_to_stdout(root):
    result = _warmup(root, _offline_env(root))

    assert result.returncode != 0
    assert result.stdout == b"", result.stdout
    assert b"--warmup failed" in result.stderr, result.stderr
    assert list(root.glob("*.db")) == []


@needs_native
@needs_model
def test_native_warmup_success_writes_nothing_to_stdout(root):
    result = _warmup(root, {})

    assert result.returncode == 0, result.stderr
    assert result.stdout == b"", result.stdout
    assert b"Warmup OK" in result.stderr, result.stderr
    assert list(root.glob("*.db")) == []
