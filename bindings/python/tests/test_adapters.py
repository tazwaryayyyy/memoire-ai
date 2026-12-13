"""
Tests for memoire_engine.adapters.

Most tests never open a real database or load the embedding model: the adapters'
``Memoire`` dependency is replaced with a small fake that also detects a handle used
after it was closed. Framework-specific tests are skipped when that framework is not
installed; the handle-lifecycle tests at the top need neither framework. The
optional-import tests run in a subprocess so they can hide the frameworks without
disturbing this process.

``TestRealEngine`` opens real SQLite files with the real engine (and a child Python
process for cross-process writes). It needs the embedding model; without it the class
is skipped, or fails when ``MEMOIRE_REQUIRE_ENGINE=1`` is set.
"""
from __future__ import annotations

import asyncio
import copy
import gc
import json
import os
import pickle
import queue
import random
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import List, Optional

import pytest

from memoire_engine import adapters


def _memory(id_: int, content: str, trust: float, score: float = 0.9, state: str = "active"):
    return SimpleNamespace(
        id=id_, content=content, trust=trust, score=score, uncertainty=0.2, state=state
    )


class _FakeMemoire:
    """Stands in for memoire_engine.client.Memoire inside the adapters module.

    Every instance is recorded. ``violations`` collects any recall that starts on a
    closed handle or whose handle is closed while the recall is still running.
    """

    memories: List[SimpleNamespace] = []
    instances: List["_FakeMemoire"] = []
    violations: List[str] = []
    recall_hook = None  # optional callable(fake, query), run inside recall
    _lock = threading.Lock()

    def __init__(self, db_path: str, namespace: str = "default") -> None:
        self.db_path = db_path
        self.namespace = namespace
        self.recalls: list = []
        self.close_calls = 0
        with type(self)._lock:
            type(self).instances.append(self)

    @property
    def closed(self) -> bool:
        return self.close_calls > 0

    def close(self) -> None:
        with type(self)._lock:
            self.close_calls += 1

    def recall(self, query: str, top_k: int = 5):
        cls = type(self)
        if self.closed:
            cls.violations.append(f"recall on closed handle {self.db_path}")
        if cls.recall_hook is not None:
            cls.recall_hook(self, query)
        if self.closed:
            cls.violations.append(f"handle {self.db_path} closed during recall")
        self.recalls.append((query, top_k))
        return list(cls.memories)


def _opened(fake) -> List[dict]:
    return [
        {"db_path": i.db_path, "namespace": i.namespace, "recalls": i.recalls}
        for i in fake.instances
    ]


@pytest.fixture
def fake_memoire(monkeypatch):
    _FakeMemoire.memories = [
        _memory(1, "high trust memory", trust=0.95),
        _memory(2, "hint memory", trust=0.55, score=0.6),
        _memory(3, "ignored memory", trust=0.10, score=0.5),
    ]
    _FakeMemoire.instances = []
    _FakeMemoire.violations = []
    _FakeMemoire.recall_hook = None
    monkeypatch.setattr(adapters, "Memoire", _FakeMemoire)
    yield _FakeMemoire
    _FakeMemoire.recall_hook = None


def _assert_all_closed_once(fake) -> None:
    assert fake.violations == []
    assert [i.close_calls for i in fake.instances] == [1] * len(fake.instances)


# ─── Handle lifecycle (no framework needed) ───────────────────────────────────

class _Owner:
    """A plain weak-referenceable object standing in for an adapter."""


class TestHandleLifecycle:
    def test_store_key_resolves_relative_paths_and_passes_specials_through(self, tmp_path,
                                                                           monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert adapters._store_key("a.db", "ns") == (str(tmp_path / "a.db"), "ns")
        assert adapters._store_key(tmp_path / "b.db", "ns") == (str(tmp_path / "b.db"), "ns")
        for special in (":memory:", "", "file:x.db?mode=memory"):
            assert adapters._store_key(special, "ns") == (special, "ns")

    def test_one_memoire_is_reused_for_the_same_key(self, fake_memoire):
        owner = _Owner()
        handle = adapters._handle_of(owner)
        for _ in range(5):
            with adapters._handle_of(owner).lease(("/x.db", "ns")) as m:
                m.recall("q")
        assert adapters._handle_of(owner) is handle
        assert len(fake_memoire.instances) == 1
        assert len(fake_memoire.instances[0].recalls) == 5
        assert not fake_memoire.instances[0].closed

    def test_close_is_idempotent_and_the_next_call_reopens(self, fake_memoire):
        handle = adapters._handle_of(_owner := _Owner())
        with handle.lease(("/x.db", "ns")):
            pass
        handle.close()
        handle.close()
        assert not handle.is_open
        assert fake_memoire.instances[0].close_calls == 1
        with handle.lease(("/x.db", "ns")) as m:
            m.recall("q")
        assert len(fake_memoire.instances) == 2
        handle.close()
        _assert_all_closed_once(fake_memoire)
        del _owner

    def test_a_key_change_closes_the_old_handle_and_opens_the_new_one(self, fake_memoire):
        handle = adapters._handle_of(owner := _Owner())
        with handle.lease(("/a.db", "ns")):
            pass
        with handle.lease(("/b.db", "ns")):
            pass
        with handle.lease(("/b.db", "other")):
            pass
        a, b, other = fake_memoire.instances
        assert (a.closed, b.closed, other.closed) == (True, True, False)
        assert (other.db_path, other.namespace) == ("/b.db", "other")
        handle.close()
        _assert_all_closed_once(fake_memoire)
        del owner

    def test_a_failed_open_keeps_the_previous_handle(self, fake_memoire, monkeypatch):
        handle = adapters._handle_of(owner := _Owner())
        with handle.lease(("/a.db", "ns")):
            pass

        class _Broken(_FakeMemoire):
            def __init__(self, db_path, namespace="default"):
                raise RuntimeError("cannot open")

        monkeypatch.setattr(adapters, "Memoire", _Broken)
        with pytest.raises(RuntimeError, match="cannot open"):
            with handle.lease(("/b.db", "ns")):
                pass
        monkeypatch.setattr(adapters, "Memoire", _FakeMemoire)
        with handle.lease(("/a.db", "ns")) as m:
            m.recall("still works")
        assert len(fake_memoire.instances) == 1
        assert not fake_memoire.instances[0].closed
        handle.close()
        del owner

    def _hold_one_call(self, handle, key):
        """Start a call on another thread and keep it inside the engine until released."""
        inside, release = threading.Event(), threading.Event()

        def hook(_fake, query):
            if query == "hold":
                inside.set()
                assert release.wait(10)

        _FakeMemoire.recall_hook = hook

        def run():
            with handle.lease(key) as m:
                m.recall("hold")

        thread = threading.Thread(target=run)
        thread.start()
        assert inside.wait(10)
        return thread, release

    def test_close_during_a_running_call_waits_for_that_call(self, fake_memoire):
        handle = adapters._handle_of(owner := _Owner())
        thread, release = self._hold_one_call(handle, ("/a.db", "ns"))
        handle.close()  # returns at once; must not close under the running call
        assert not handle.is_open
        assert not fake_memoire.instances[0].closed
        release.set()
        thread.join(10)
        assert fake_memoire.instances[0].close_calls == 1
        assert fake_memoire.violations == []
        del owner

    def test_a_key_change_during_a_running_call_closes_the_old_handle_afterwards(
            self, fake_memoire):
        handle = adapters._handle_of(owner := _Owner())
        thread, release = self._hold_one_call(handle, ("/a.db", "ns"))
        with handle.lease(("/b.db", "ns")) as m:
            m.recall("new store")
        old, new = fake_memoire.instances
        assert not old.closed, "closed under a running call"
        release.set()
        thread.join(10)
        assert old.close_calls == 1 and not new.closed
        handle.close()
        _assert_all_closed_once(fake_memoire)
        del owner

    def test_calls_overlap_no_python_lock_is_held_across_the_engine_call(self, fake_memoire):
        # A coarse Python lock around recall would serialize the threads and break the
        # barrier; the engine's own lock is what serializes real calls.
        handle = adapters._handle_of(owner := _Owner())
        barrier = threading.Barrier(4, timeout=10)
        _FakeMemoire.recall_hook = lambda _fake, _query: barrier.wait()

        def call(_):
            with handle.lease(("/a.db", "ns")) as m:
                return m.recall("q")

        with ThreadPoolExecutor(4) as pool:
            assert len(list(pool.map(call, range(4)))) == 4
        assert len(fake_memoire.instances) == 1
        handle.close()
        del owner

    def test_copies_and_pickles_are_fresh_unbound_handles(self, fake_memoire):
        owner = _Owner()
        handle = adapters._handle_of(owner)
        with handle.lease(("/a.db", "ns")):
            pass
        for clone in (copy.copy(handle), copy.deepcopy(handle),
                      pickle.loads(pickle.dumps(handle))):
            assert isinstance(clone, adapters._MemoireHandle)
            assert clone is not handle and not clone.is_open
            assert not clone.owned_by(owner)
        assert handle.is_open and len(fake_memoire.instances) == 1
        handle.close()

    def test_a_shallow_copy_of_the_owner_gets_its_own_handle(self, fake_memoire):
        owner = _Owner()
        with adapters._handle_of(owner).lease(("/a.db", "ns")):
            pass
        twin = copy.copy(owner)  # shares the _memoire_handle attribute
        assert twin._memoire_handle is owner._memoire_handle
        adapters._close_adapter(twin)  # not twin's handle: must not close owner's
        assert not fake_memoire.instances[0].closed
        assert adapters._handle_of(twin) is not adapters._handle_of(owner)
        with adapters._handle_of(twin).lease(("/b.db", "ns")):
            pass
        first, second = fake_memoire.instances
        assert not first.closed and not second.closed
        adapters._close_adapter(owner)
        adapters._close_adapter(twin)
        _assert_all_closed_once(fake_memoire)

    def test_the_handle_is_closed_when_its_owner_is_collected(self, fake_memoire):
        owner = _Owner()
        with adapters._handle_of(owner).lease(("/a.db", "ns")):
            pass
        del owner
        gc.collect()
        _assert_all_closed_once(fake_memoire)

    def test_thread_pool_stress_with_concurrent_close_and_key_changes(self, fake_memoire):
        handle = adapters._handle_of(owner := _Owner())
        keys = [("/a.db", "ns"), ("/b.db", "ns"), ("/a.db", "other")]
        _FakeMemoire.recall_hook = lambda _fake, _query: time.sleep(random.random() / 2000)
        errors = []

        def task(i):
            try:
                if i % 23 == 0:
                    handle.close()
                with handle.lease(keys[(i // 17) % len(keys)]) as m:
                    m.recall(f"q{i}")
            except BaseException as exc:  # noqa: BLE001 - collect everything
                errors.append(exc)

        with ThreadPoolExecutor(16) as pool:
            list(pool.map(task, range(600)))
        handle.close()
        assert errors == []
        assert sum(len(i.recalls) for i in fake_memoire.instances) == 600
        _assert_all_closed_once(fake_memoire)
        del owner

    def test_works_without_either_framework(self):
        proc = _run(
            ("langchain", "langchain_core", "llama_index", "pydantic"),
            """
            from memoire_engine import adapters

            class Fake:
                def __init__(self, db_path, namespace="default"):
                    self.closed = False
                def close(self):
                    self.closed = True

            adapters.Memoire = Fake

            class Owner:
                pass

            owner = Owner()
            handle = adapters._handle_of(owner)
            with handle.lease(adapters._store_key("x.db", "ns")) as first:
                pass
            with handle.lease(adapters._store_key("x.db", "ns")) as again:
                assert again is first
            adapters._close_adapter(owner)
            assert first.closed
            print("ok")
            """,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "ok"


# ─── Windows-style file-lock check with a real SQLite file ────────────────────

class _SqliteFake(_FakeMemoire):
    """A fake that really holds the database file open, like the engine does."""

    def __init__(self, db_path: str, namespace: str = "default") -> None:
        super().__init__(db_path, namespace)
        self._con: Optional[sqlite3.Connection] = sqlite3.connect(db_path,
                                                                  check_same_thread=False)
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute("CREATE TABLE IF NOT EXISTS t (x)")

    def close(self) -> None:
        super().close()
        if self._con is not None:
            self._con.close()
            self._con = None


def _open_files_under(directory: str) -> Optional[List[str]]:
    """Files under ``directory`` this process holds open, or None where unknowable."""
    fd_dir = "/proc/self/fd"
    if not os.path.isdir(fd_dir):
        return None  # not Linux; TemporaryDirectory cleanup is the check instead
    root = os.path.realpath(directory) + os.sep
    found = []
    for fd in os.listdir(fd_dir):
        try:
            target = os.readlink(os.path.join(fd_dir, fd))
        except OSError:
            continue
        if target.startswith(root):
            found.append(target)
    return found


def _assert_released(directory: str) -> None:
    held = _open_files_under(directory)
    assert held in (None, []), f"still open: {held}"


def _check_file_released(make_adapter, use, monkeypatch) -> None:
    """Open via the adapter, then release by close(), by ``with`` and by dropping it.

    Each round ends with ``TemporaryDirectory`` cleanup, which raises PermissionError
    on Windows if any file in it is still open.
    """
    monkeypatch.setattr(adapters, "Memoire", _SqliteFake)
    _FakeMemoire.instances = []
    _FakeMemoire.memories = []

    with tempfile.TemporaryDirectory() as d:
        adapter = make_adapter(os.path.join(d, "a.db"))
        use(adapter)
        use(adapter)
        assert len(_FakeMemoire.instances) == 1
        held = _open_files_under(d)
        assert held is None or held, "precondition: the open handle really holds the file"
        adapter.close()
        adapter.close()
        _assert_released(d)

    with tempfile.TemporaryDirectory() as d:
        with make_adapter(os.path.join(d, "b.db")) as adapter:
            use(adapter)
        _assert_released(d)

    with tempfile.TemporaryDirectory() as d:
        adapter = make_adapter(os.path.join(d, "c.db"))
        use(adapter)
        del adapter
        gc.collect()
        _assert_released(d)

    assert [i.close_calls for i in _FakeMemoire.instances] == [1, 1, 1]


# ─── LangChain ────────────────────────────────────────────────────────────────

class TestMemoireRetriever:
    @pytest.fixture(autouse=True)
    def _need_langchain_core(self):
        pytest.importorskip("langchain_core")

    def test_is_a_langchain_base_retriever(self):
        from langchain_core.retrievers import BaseRetriever

        assert issubclass(adapters.MemoireRetriever, BaseRetriever)
        assert isinstance(adapters.MemoireRetriever(db_path="x.db"), BaseRetriever)

    def test_invoke_applies_policy_and_maps_metadata(self, fake_memoire):
        from langchain_core.documents import Document

        docs = adapters.MemoireRetriever(db_path="x.db").invoke("billing")

        assert all(isinstance(d, Document) for d in docs)
        assert [d.page_content for d in docs] == ["high trust memory", "hint memory"]
        assert [d.metadata["action"] for d in docs] == ["follow", "hint"]
        assert docs[0].metadata == {
            "memory_id": 1,
            "score": 0.9,
            "trust": 0.95,
            "uncertainty": 0.2,
            "action": "follow",
            "state": "active",
        }

    def test_constructor_arguments_reach_memoire(self, fake_memoire):
        retriever = adapters.MemoireRetriever(
            "agent.db", namespace="tenant_a", top_k=3  # db_path stays positional
        )
        retriever.invoke("billing")

        assert _opened(fake_memoire) == [
            {"db_path": os.path.abspath("agent.db"), "namespace": "tenant_a",
             "recalls": [("billing", 3)]}
        ]
        assert not fake_memoire.instances[0].closed, "the handle stays open between calls"
        retriever.close()
        assert fake_memoire.instances[0].closed

    def test_min_score_filters_before_policy(self, fake_memoire):
        docs = adapters.MemoireRetriever(db_path="x.db", min_score=0.8).invoke("q")
        assert [d.page_content for d in docs] == ["high trust memory"]

    def test_strict_policy_changes_the_decision(self, fake_memoire):
        fake_memoire.memories = [_memory(1, "borderline", trust=0.75)]
        default = adapters.MemoireRetriever(db_path="x.db").invoke("q")
        strict = adapters.MemoireRetriever(db_path="x.db", strict_policy=True).invoke("q")
        assert default[0].metadata["action"] == "follow"  # 0.75 >= 0.70
        assert strict[0].metadata["action"] == "hint"  # 0.75 < 0.80

    def test_ainvoke(self, fake_memoire):
        docs = asyncio.run(adapters.MemoireRetriever(db_path="x.db").ainvoke("q"))
        assert [d.page_content for d in docs] == ["high trust memory", "hint memory"]

    def test_composes_in_an_lcel_pipe(self, fake_memoire):
        from langchain_core.runnables import RunnableLambda

        chain = adapters.MemoireRetriever(db_path="x.db") | RunnableLambda(
            lambda docs: [d.page_content for d in docs]
        )
        assert chain.invoke("q") == ["high trust memory", "hint memory"]

    # Handle lifecycle ------------------------------------------------------

    def test_one_handle_serves_repeated_calls(self, fake_memoire):
        retriever = adapters.MemoireRetriever(db_path="x.db", top_k=2)
        for i in range(5):
            retriever.invoke(f"q{i}")
        asyncio.run(retriever.ainvoke("async"))
        assert len(fake_memoire.instances) == 1, "constructor must run once, not per query"
        assert len(fake_memoire.instances[0].recalls) == 6
        retriever.close()

    def test_close_double_close_and_context_manager(self, fake_memoire):
        retriever = adapters.MemoireRetriever(db_path="x.db")
        retriever.close()  # never opened: nothing to do
        retriever.invoke("q")
        retriever.close()
        retriever.close()
        with adapters.MemoireRetriever(db_path="y.db") as scoped:
            assert scoped.invoke("q")
        _assert_all_closed_once(fake_memoire)

    def test_a_call_after_close_reopens(self, fake_memoire):
        retriever = adapters.MemoireRetriever(db_path="x.db")
        retriever.invoke("q")
        retriever.close()
        assert retriever.invoke("q")
        assert [i.closed for i in fake_memoire.instances] == [True, False]
        retriever.close()

    def test_changing_db_path_or_namespace_reopens(self, fake_memoire):
        retriever = adapters.MemoireRetriever(db_path="x.db", namespace="a")
        retriever.invoke("q")
        retriever.db_path = "y.db"
        retriever.invoke("q")
        retriever.namespace = "b"
        retriever.invoke("q")
        retriever.invoke("q")
        assert [(i.db_path, i.namespace, i.closed) for i in fake_memoire.instances] == [
            (os.path.abspath("x.db"), "a", True),
            (os.path.abspath("y.db"), "a", True),
            (os.path.abspath("y.db"), "b", False),
        ]
        retriever.close()
        _assert_all_closed_once(fake_memoire)

    def test_a_relative_path_follows_the_current_directory(self, fake_memoire, tmp_path,
                                                           monkeypatch):
        (tmp_path / "one").mkdir()
        (tmp_path / "two").mkdir()
        retriever = adapters.MemoireRetriever(db_path="agent.db")
        monkeypatch.chdir(tmp_path / "one")
        retriever.invoke("q")
        monkeypatch.chdir(tmp_path / "two")
        retriever.invoke("q")
        assert [i.db_path for i in fake_memoire.instances] == [
            str(tmp_path / "one" / "agent.db"), str(tmp_path / "two" / "agent.db")
        ]
        retriever.close()
        _assert_all_closed_once(fake_memoire)

    def test_model_copy_gets_its_own_handle_and_leaves_the_original_alone(self,
                                                                          fake_memoire):
        original = adapters.MemoireRetriever(db_path="x.db")
        original.invoke("q")
        moved = original.model_copy(update={"db_path": "y.db"})
        same = original.model_copy()
        moved.invoke("q")
        same.invoke("q")
        same.close()
        moved.close()
        original.invoke("q")
        x, y, x_again = fake_memoire.instances
        assert (x.db_path, y.db_path, x_again.db_path) == (
            os.path.abspath("x.db"), os.path.abspath("y.db"), os.path.abspath("x.db"))
        assert not x.closed and len(x.recalls) == 2, "the copies disturbed the original"
        original.close()
        _assert_all_closed_once(fake_memoire)

    def test_deepcopy_and_pickle_round_trip(self, fake_memoire):
        retriever = adapters.MemoireRetriever(db_path="x.db", namespace="n", top_k=2)
        retriever.invoke("q")
        for clone in (copy.deepcopy(retriever), pickle.loads(pickle.dumps(retriever))):
            assert (clone.db_path, clone.namespace, clone.top_k) == ("x.db", "n", 2)
            clone.invoke("q")
            clone.close()
        assert len(fake_memoire.instances) == 3
        assert not fake_memoire.instances[0].closed
        retriever.close()
        _assert_all_closed_once(fake_memoire)

    def test_a_collected_retriever_releases_its_handle(self, fake_memoire):
        retriever = adapters.MemoireRetriever(db_path="x.db")
        retriever.invoke("q")
        del retriever
        gc.collect()
        _assert_all_closed_once(fake_memoire)

    def test_parallel_invoke_and_ainvoke_share_one_handle_without_a_python_lock(
            self, fake_memoire):
        retriever = adapters.MemoireRetriever(db_path="x.db")
        barrier = threading.Barrier(4, timeout=10)
        _FakeMemoire.recall_hook = lambda _fake, _query: barrier.wait()
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(retriever.invoke, ["a", "b", "c", "d"]))
        assert all(len(r) == 2 for r in results)

        async def gather():
            return await asyncio.gather(*(retriever.ainvoke(q) for q in "efgh"))

        assert all(len(r) == 2 for r in asyncio.run(gather()))
        assert len(fake_memoire.instances) == 1
        retriever.close()

    def test_thread_pool_stress_with_close_and_reconfiguration(self, fake_memoire):
        retriever = adapters.MemoireRetriever(db_path="x.db", namespace="a")
        _FakeMemoire.recall_hook = lambda _fake, _query: time.sleep(random.random() / 2000)
        errors = []

        def task(i):
            try:
                if i % 25 == 0:
                    retriever.close()
                if i % 40 == 0:
                    retriever.namespace = "b" if retriever.namespace == "a" else "a"
                if i % 2:
                    docs = asyncio.run(retriever.ainvoke(f"q{i}"))
                else:
                    docs = retriever.invoke(f"q{i}")
                assert [d.page_content for d in docs] == ["high trust memory", "hint memory"]
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        with ThreadPoolExecutor(16) as pool:
            list(pool.map(task, range(400)))
        retriever.close()
        assert errors == []
        assert sum(len(i.recalls) for i in fake_memoire.instances) == 400
        _assert_all_closed_once(fake_memoire)

    def test_the_database_file_is_released(self, monkeypatch):
        _check_file_released(
            lambda path: adapters.MemoireRetriever(db_path=path),
            lambda adapter: adapter.invoke("q"),
            monkeypatch,
        )


# ─── LlamaIndex ───────────────────────────────────────────────────────────────

class TestMemoireIndex:
    @pytest.fixture(autouse=True)
    def _need_llama_index(self):
        pytest.importorskip("llama_index.core")

    def test_retrieve_nodes_applies_policy(self, fake_memoire):
        index = adapters.MemoireIndex(db_path="x.db", namespace="tenant_a", top_k=4)
        nodes = index.retrieve_nodes("billing")

        assert [n.node.get_content() for n in nodes] == ["high trust memory", "hint memory"]
        assert [n.node.metadata["action"] for n in nodes] == ["follow", "hint"]
        assert fake_memoire.instances[0].namespace == "tenant_a"
        assert fake_memoire.instances[0].recalls == [("billing", 4)]

    def test_as_retriever_returns_nodes(self, fake_memoire):
        nodes = adapters.MemoireIndex(db_path="x.db").as_retriever(top_k=2).retrieve("q")
        assert len(nodes) == 2

    def test_retriever_accepts_a_query_bundle(self, fake_memoire):
        from llama_index.core.schema import QueryBundle

        retriever = adapters.MemoireIndex(db_path="x.db").as_retriever()
        assert len(retriever.retrieve(QueryBundle("billing"))) == 2
        assert fake_memoire.instances[0].recalls[0][0] == "billing"

    def test_as_query_engine_passes_a_plain_string_to_recall(self, fake_memoire):
        # Regression: query engines call retrieve() with a QueryBundle and the
        # real Memoire.recall() raises TypeError for anything but str.
        from llama_index.core.llms import MockLLM

        class _StrictMemoire(_FakeMemoire):
            def recall(self, query, top_k=5):
                if not isinstance(query, str):
                    raise TypeError(f"query must be str, got {type(query).__name__}")
                return super().recall(query, top_k)

        adapters.Memoire = _StrictMemoire  # fake_memoire's monkeypatch restores it
        engine = adapters.MemoireIndex(db_path="x.db").as_query_engine(llm=MockLLM())
        response = engine.query("billing precision?")
        assert "high trust memory" in str(response)

    # Handle lifecycle ------------------------------------------------------

    def test_one_handle_serves_the_index_and_everything_made_from_it(self, fake_memoire):
        from llama_index.core.llms import MockLLM

        index = adapters.MemoireIndex(db_path="x.db", top_k=2)
        index.retrieve_nodes("a")
        index.as_retriever().retrieve("b")
        asyncio.run(index.as_retriever().aretrieve("c"))
        index.as_query_engine(llm=MockLLM()).query("d")
        assert len(fake_memoire.instances) == 1
        assert [q for q, _ in fake_memoire.instances[0].recalls] == ["a", "b", "c", "d"]
        index.close()
        _assert_all_closed_once(fake_memoire)

    def test_close_double_close_context_manager_and_reopen(self, fake_memoire):
        index = adapters.MemoireIndex(db_path="x.db")
        index.close()
        index.retrieve_nodes("q")
        index.close()
        index.close()
        index.retrieve_nodes("q")  # reopens
        index.close()
        with adapters.MemoireIndex(db_path="y.db") as scoped:
            scoped.as_retriever().retrieve("q")
        assert len(fake_memoire.instances) == 3
        _assert_all_closed_once(fake_memoire)

    def test_a_config_change_reopens(self, fake_memoire):
        index = adapters.MemoireIndex(db_path="x.db", namespace="a")
        index.retrieve_nodes("q")
        index._namespace = "b"
        index.retrieve_nodes("q")
        a, b = fake_memoire.instances
        assert (a.namespace, a.closed, b.namespace, b.closed) == ("a", True, "b", False)
        index.close()

    def test_a_shallow_copy_gets_its_own_handle(self, fake_memoire):
        index = adapters.MemoireIndex(db_path="x.db")
        index.retrieve_nodes("q")
        twin = copy.copy(index)
        twin.retrieve_nodes("q")
        twin.close()
        assert len(fake_memoire.instances) == 2
        assert not fake_memoire.instances[0].closed
        clone = pickle.loads(pickle.dumps(index))
        clone.retrieve_nodes("q")
        clone.close()
        index.close()
        _assert_all_closed_once(fake_memoire)

    def test_a_collected_index_releases_its_handle(self, fake_memoire):
        index = adapters.MemoireIndex(db_path="x.db")
        retriever = index.as_retriever()
        retriever.retrieve("q")
        del index
        gc.collect()
        assert not fake_memoire.instances[0].closed, "a live retriever still uses the index"
        del retriever
        gc.collect()
        _assert_all_closed_once(fake_memoire)

    def test_parallel_retrieval_without_a_python_lock(self, fake_memoire):
        index = adapters.MemoireIndex(db_path="x.db")
        retriever = index.as_retriever()
        barrier = threading.Barrier(4, timeout=10)
        _FakeMemoire.recall_hook = lambda _fake, _query: barrier.wait()
        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(index.retrieve_nodes, "a"),
                       pool.submit(index.retrieve_nodes, "b"),
                       pool.submit(retriever.retrieve, "c"),
                       pool.submit(retriever.retrieve, "d")]
            assert all(len(f.result(timeout=20)) == 2 for f in futures)
        assert len(fake_memoire.instances) == 1
        index.close()

    def test_thread_pool_stress_with_close(self, fake_memoire):
        index = adapters.MemoireIndex(db_path="x.db")
        retriever = index.as_retriever()
        _FakeMemoire.recall_hook = lambda _fake, _query: time.sleep(random.random() / 2000)
        errors = []

        def task(i):
            try:
                if i % 30 == 0:
                    index.close()
                nodes = (retriever.retrieve if i % 2 else index.retrieve_nodes)(f"q{i}")
                assert len(nodes) == 2
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        with ThreadPoolExecutor(16) as pool:
            list(pool.map(task, range(300)))
        index.close()
        assert errors == []
        _assert_all_closed_once(fake_memoire)

    def test_the_database_file_is_released(self, monkeypatch):
        _check_file_released(
            lambda path: adapters.MemoireIndex(db_path=path),
            lambda adapter: adapter.retrieve_nodes("q"),
            monkeypatch,
        )


# ─── Real engine: real SQLite files, threads and a second OS process ─────────

_NOTES = {
    "retry": "Retry transient HTTP 503 responses with exponential backoff and jitter.",
    "logs": "Rotate the application log files every night with logrotate.",
    "sql": "Use parameterized queries to prevent SQL injection in the user search.",
    "pool": "Close database connections in a finally block so the pool never leaks.",
}

_CHILD = textwrap.dedent(
    """
    import json, sys
    from memoire_engine import Memoire

    m = Memoire(sys.argv[1])
    print("@@" + json.dumps({"ok": True, "result": "ready"}), flush=True)
    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd["op"] == "quit":
            break
        try:
            out = {"ok": True, "result": getattr(m, cmd["op"])(*cmd["args"])}
        except Exception as exc:
            out = {"ok": False, "result": repr(exc)}
        print("@@" + json.dumps(out), flush=True)
    m.close()
    """
)


class _ChildWriter:
    """A separate Python process holding its own Memoire on the same database file."""

    def __init__(self, db_path: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _CHILD, db_path],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        self._lines: "queue.Queue[str]" = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        assert self._reply() == "ready"

    def _pump(self) -> None:
        for line in self.proc.stdout:
            if line.startswith("@@"):
                self._lines.put(line[2:])

    def _reply(self):
        try:
            out = json.loads(self._lines.get(timeout=180))
        except queue.Empty:
            self.proc.kill()
            raise AssertionError("child did not answer: " + self.proc.stderr.read())
        assert out["ok"], out["result"]
        return out["result"]

    def __call__(self, op: str, *args):
        self.proc.stdin.write(json.dumps({"op": op, "args": list(args)}) + "\n")
        self.proc.stdin.flush()
        return self._reply()

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)


@pytest.fixture(scope="module")
def real_engine():
    from memoire_engine import client

    try:
        client.Memoire(":memory:").close()
    except client.MemoireError as exc:
        if os.environ.get("MEMOIRE_REQUIRE_ENGINE") == "1":
            pytest.fail(f"MEMOIRE_REQUIRE_ENGINE=1 but the engine cannot open a store: {exc}")
        pytest.skip(f"real engine unavailable (embedding model not loadable?): {exc}")
    return client.Memoire


@pytest.fixture
def counted(real_engine, monkeypatch):
    """Use the real Memoire in the adapters and count how often it is constructed."""
    opens = []

    class _Counted(real_engine):
        def __init__(self, *args, **kwargs):
            opens.append(args)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(adapters, "Memoire", _Counted)
    return opens


class TestRealEngine:
    @pytest.fixture(autouse=True)
    def _need_both_frameworks(self):
        pytest.importorskip("langchain_core")
        pytest.importorskip("llama_index.core")

    def test_one_handle_and_the_file_is_released(self, real_engine, counted):
        with tempfile.TemporaryDirectory() as d:  # PermissionError on Windows if leaked
            db = os.path.join(d, "agent.db")
            with real_engine(db) as writer:
                writer.remember(_NOTES["retry"])

            retriever = adapters.MemoireRetriever(db_path=db)
            index = adapters.MemoireIndex(db_path=db)
            for _ in range(3):
                assert [x.page_content for x in retriever.invoke("retry http 503")] == [
                    _NOTES["retry"]]
                assert [n.node.get_content() for n in index.retrieve_nodes("retry 503")] == [
                    _NOTES["retry"]]
            assert len(counted) == 2, "one open per adapter, not one per call"

            retriever.close()
            retriever.close()
            del index  # released by the finalizer, without close()
            gc.collect()
            _assert_released(d)

    def test_thread_pool_reads_and_writes_on_shared_adapters(self, real_engine, counted):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "agent.db")
            writer = real_engine(db)
            for note in _NOTES.values():
                writer.remember(note)
            retriever = adapters.MemoireRetriever(db_path=db, top_k=3)
            index = adapters.MemoireIndex(db_path=db, top_k=3)
            queries = ["retry http 503", "log rotation", "sql injection", "connection leaks"]

            def task(i):
                kind = i % 3
                if kind == 0:
                    return retriever.invoke(queries[i % 4])
                if kind == 1:
                    return index.retrieve_nodes(queries[i % 4])
                return writer.remember(f"Stress note {i}: rebuild the cache shard {i} at night.")

            with ThreadPoolExecutor(8) as pool:
                futures = [pool.submit(task, i) for i in range(48)]
                results = [f.result(timeout=300) for f in futures]
            assert all(r for r in results[0::3]) and all(r for r in results[1::3])
            assert writer.count() == len(_NOTES) + 16
            assert len(counted) == 2
            retriever.close()
            index.close()
            writer.close()
            _assert_released(d)

    def test_another_process_writes_and_the_open_handles_see_it(self, real_engine, counted):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "agent.db")
            retriever = adapters.MemoireRetriever(db_path=db)
            index = adapters.MemoireIndex(db_path=db)
            query = "retry http 503 with backoff"

            def seen():
                docs = retriever.invoke(query)
                nodes = index.retrieve_nodes(query)
                assert [(x.page_content, x.metadata["memory_id"], x.metadata["action"])
                        for x in docs] == [(n.node.get_content(), n.node.metadata["memory_id"],
                                            n.node.metadata["action"]) for n in nodes]
                return [(x.metadata["memory_id"], x.metadata["action"]) for x in docs]

            assert seen() == []  # both handles are open before the child writes
            child = _ChildWriter(db)
            try:
                (mid,) = child("remember_ids", _NOTES["retry"])
                assert seen() == [(mid, "hint")], "insert not visible"

                child("penalize_if_used", [mid], 1.0)
                child("penalize_if_used", [mid], 1.0)  # 2 failures, no successes
                assert seen() == [], "quarantine not visible"

                assert child("unquarantine", mid) is True
                assert seen() == [(mid, "hint")], "unquarantine not visible"

                for session in ("s1", "s2", "s3"):
                    assert child("reinforce_declared", mid, session) is True
                assert seen() == [(mid, "follow")], "trust update not visible"

                assert child("forget", mid) is True
                assert seen() == [], "forget not visible"
            finally:
                child.stop()
            assert len(counted) == 2, "the handles were reopened instead of kept"
            retriever.close()
            index.close()
            _assert_released(d)


# ─── Optional imports (subprocess so frameworks can be hidden) ────────────────

_BLOCKER = textwrap.dedent(
    """
    import sys

    BLOCKED = {blocked!r}

    class _Block:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ImportError("blocked for test: " + name)

    sys.meta_path.insert(0, _Block())
    """
)


def _run(blocked, body: str) -> subprocess.CompletedProcess:
    code = _BLOCKER.format(blocked=tuple(blocked)) + textwrap.dedent(body)
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )


def test_package_import_pulls_in_no_framework():
    proc = _run(
        (),
        """
        import sys
        import memoire_engine
        leaked = [m for m in sys.modules if m.split(".")[0] in ("langchain", "langchain_core", "llama_index")]
        assert not leaked, leaked
        print("ok")
        """,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_imports_and_fails_clearly_with_neither_framework():
    proc = _run(
        ("langchain", "langchain_core", "llama_index"),
        """
        import memoire_engine
        from memoire_engine import adapters

        assert adapters._HAS_LANGCHAIN_CORE is False
        for factory, needle in ((adapters.MemoireRetriever, "langchain-core"),
                                (adapters.MemoireIndex, "llama-index-core")):
            try:
                factory(db_path="x.db")
            except ImportError as exc:
                assert needle in str(exc), str(exc)
            else:
                raise SystemExit(factory.__name__ + " did not raise ImportError")
        print("ok")
        """,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_memoire_index_works_with_only_llama_index_core():
    pytest.importorskip("llama_index.core")
    proc = _run(
        ("langchain", "langchain_core"),
        """
        from memoire_engine import adapters

        assert adapters._HAS_LANGCHAIN_CORE is False
        index = adapters.MemoireIndex(db_path="x.db")  # opens nothing until retrieval
        assert index.as_retriever(top_k=2) is not None
        index.close()  # nothing open: a no-op
        print("ok")
        """,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_memoire_retriever_works_with_only_langchain_core():
    pytest.importorskip("langchain_core")
    proc = _run(
        ("langchain", "llama_index"),
        """
        from langchain_core.retrievers import BaseRetriever
        from memoire_engine import adapters

        assert adapters._HAS_LANGCHAIN_CORE is True
        assert isinstance(adapters.MemoireRetriever(db_path="x.db"), BaseRetriever)
        print("ok")
        """,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"
