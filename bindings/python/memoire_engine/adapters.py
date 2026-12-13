"""
Zero-config adapters for popular agent frameworks.

LangChain
---------
    from memoire_engine.adapters import MemoireRetriever
    retriever = MemoireRetriever(db_path="agent.db")
    docs = retriever.invoke("billing precision bug")

LlamaIndex
----------
    from memoire_engine.adapters import MemoireIndex
    index = MemoireIndex(db_path="agent.db")
    engine = index.as_query_engine()
    response = engine.query("what did we learn about billing?")

Both adapters apply MemoryPolicy internally — only FOLLOW/HINT memories
are surfaced to the framework. IGNORE-ranked memories are filtered out
before the framework sees them, so low-trust noise never reaches the LLM.

Lifecycle: each adapter opens its database on first use and keeps that one handle
for later calls; ``close()`` (or leaving a ``with`` block) releases it. See
``MemoireRetriever`` for the details, which apply to ``MemoireIndex`` too.

Requirements (install only what you use; neither is needed to import this module):
    pip install langchain-core     # for MemoireRetriever
    pip install llama-index-core   # for MemoireIndex
"""
from __future__ import annotations

import os
import threading
import weakref
from contextlib import contextmanager
from typing import Any, Iterator, List, Optional, Tuple

from .client import Memoire, Memory, MemoryPolicy

# ─── Shared handle lifecycle ──────────────────────────────────────────────────
#
# One open ``Memoire`` per adapter instance, reused by every call. The native handle
# is safe to share between threads (an internal mutex serializes engine calls and the
# GIL is released while they run), so calls do not take any Python lock while they use
# it. The lock below guards only opening, swapping and closing. A call holds a lease on
# the handle it started with; a handle that is replaced (config change) or closed
# meanwhile is closed by the last call that still uses it, never under a running call.

_StoreKey = Tuple[str, str]


def _store_key(db_path: Any, namespace: str) -> _StoreKey:
    """The identity of the store a call should use: ``(path, namespace)``.

    A plain relative path is resolved against the current directory *now*, as the old
    open-per-call adapters did, and the absolute path is what gets opened. The engine
    opens its pooled SQLite connections lazily from the path it was given, so a handle
    kept open across an ``os.chdir`` must not hold a relative path. ``:memory:``, ``""``
    and ``file:`` URIs are passed through unchanged.
    """
    path = os.fspath(db_path)
    if path not in ("", ":memory:") and not path.startswith("file:"):
        path = os.path.abspath(path)
    return path, namespace


class _Lease:
    """One opened ``Memoire``, its store key, and how many calls are using it."""

    __slots__ = ("memoire", "key", "users", "retired")

    def __init__(self, memoire: Any, key: _StoreKey) -> None:
        self.memoire = memoire
        self.key = key
        self.users = 0
        self.retired = False


class _MemoireHandle:
    """Owns at most one open ``Memoire`` for one adapter instance.

    Bound to its adapter through a weak reference, so copies can tell it is not theirs
    (a shallow pydantic ``model_copy`` shares private attributes) and a
    ``weakref.finalize`` closes the handle when the adapter is collected, without a
    reference cycle. Copying or pickling yields a fresh, unbound, unopened handle.
    """

    def __init__(self, owner: Any = None) -> None:
        self._lock = threading.Lock()
        self._current: Optional[_Lease] = None
        self._owner: Optional[weakref.ref] = None
        if owner is not None:
            self._owner = weakref.ref(owner)
            # The finalizer references this handle, never the owner.
            weakref.finalize(owner, self.close)

    def owned_by(self, owner: Any) -> bool:
        return self._owner is not None and self._owner() is owner

    # A lock cannot be copied or pickled, and a copy must not share the open handle.
    def __copy__(self) -> "_MemoireHandle":
        return _MemoireHandle()

    def __deepcopy__(self, memo: dict) -> "_MemoireHandle":
        return _MemoireHandle()

    def __reduce__(self) -> tuple:
        return (_MemoireHandle, ())

    @property
    def is_open(self) -> bool:
        return self._current is not None

    @contextmanager
    def lease(self, key: _StoreKey) -> Iterator[Any]:
        """Yield the open ``Memoire`` for ``key``, opening or swapping it if needed."""
        lease = self._acquire(key)
        try:
            yield lease.memoire
        finally:
            self._release(lease)

    def close(self) -> None:
        """Release the handle. Idempotent; the next call opens a new one.

        Does not wait: a call still running keeps its handle until it returns.
        """
        with self._lock:
            lease, self._current = self._current, None
            to_close = self._retire_locked(lease) if lease is not None else None
        _close_quietly(to_close)

    def _acquire(self, key: _StoreKey) -> _Lease:
        to_close = None
        with self._lock:
            lease = self._current
            if lease is None or lease.key != key:
                # Open before retiring the old handle: if opening fails, the adapter
                # keeps its previous state and the next call simply retries.
                opened = Memoire(key[0], namespace=key[1])
                if lease is not None:
                    to_close = self._retire_locked(lease)
                lease = self._current = _Lease(opened, key)
            lease.users += 1
        _close_quietly(to_close)
        return lease

    def _release(self, lease: _Lease) -> None:
        with self._lock:
            lease.users -= 1
            last = lease.retired and lease.users == 0
        if last:
            _close_quietly(lease.memoire)

    @staticmethod
    def _retire_locked(lease: _Lease) -> Any:
        """Mark ``lease`` retired; return its ``Memoire`` if nobody is using it."""
        lease.retired = True
        return lease.memoire if lease.users == 0 else None


def _close_quietly(memoire: Any) -> None:
    if memoire is None:
        return
    try:
        memoire.close()
    except Exception:  # pragma: no cover - closing must not mask the caller's result
        pass


_BIND_LOCK = threading.Lock()


def _handle_of(adapter: Any) -> _MemoireHandle:
    """Return ``adapter``'s own handle manager, giving a copy its own on first use."""
    handle = getattr(adapter, "_memoire_handle", None)
    if isinstance(handle, _MemoireHandle) and handle.owned_by(adapter):
        return handle
    with _BIND_LOCK:
        handle = getattr(adapter, "_memoire_handle", None)
        if not (isinstance(handle, _MemoireHandle) and handle.owned_by(adapter)):
            handle = _MemoireHandle(adapter)
            adapter._memoire_handle = handle
    return handle


def _close_adapter(adapter: Any) -> None:
    # Only a handle this adapter owns: a copy must never close the original's.
    handle = getattr(adapter, "_memoire_handle", None)
    if isinstance(handle, _MemoireHandle) and handle.owned_by(adapter):
        handle.close()


# ─── LangChain ────────────────────────────────────────────────────────────────
#
# ``langchain-core`` is optional. When it is installed, ``MemoireRetriever`` is a
# real ``langchain_core.retrievers.BaseRetriever`` (a pydantic model that is also a
# Runnable: ``invoke``/``ainvoke``, ``retriever | prompt | llm``, callbacks).
# When it is not, the class still exists so ``import memoire_engine.adapters``
# never fails, but constructing it raises ``ImportError`` with install advice.

try:
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever as _LangChainBase
    from pydantic import PrivateAttr  # a langchain-core dependency

    _HAS_LANGCHAIN_CORE = True
except ImportError:  # pragma: no cover - exercised in a subprocess test
    CallbackManagerForRetrieverRun = Any  # type: ignore[assignment,misc]
    Document = Any  # type: ignore[assignment,misc]
    _LangChainBase = object  # type: ignore[assignment,misc]
    _HAS_LANGCHAIN_CORE = False

    def PrivateAttr(default: Any = None) -> Any:  # type: ignore[no-redef]  # noqa: N802
        return default


def _require_langchain_core() -> None:
    if not _HAS_LANGCHAIN_CORE:
        raise ImportError(
            "langchain-core is not installed.\n"
            "Install it:  pip install langchain-core"
        )


class MemoireRetriever(_LangChainBase):  # type: ignore[misc,valid-type]
    """
    LangChain retriever backed by Memoire.

    Subclasses ``langchain_core.retrievers.BaseRetriever`` and applies
    MemoryPolicy so only trustworthy memories (FOLLOW/HINT) reach the chain.

    Lifecycle and threads: the database is opened on the first call and that handle is
    reused by later calls, from any number of threads at once (no Python lock is held
    while the engine works; the engine serializes calls on one handle internally). Writes
    made meanwhile by other handles or processes on the same file are visible to the next
    call. Changing ``db_path`` or ``namespace`` (or the current directory, for a relative
    ``db_path``) makes the next call close the old handle and open the new store.
    ``close()``, or leaving a ``with`` block, releases the handle so the file can be
    deleted (on Windows an open handle blocks that); it does not wait for calls still
    running on other threads, and a later call opens the database again. The handle is
    also released when the retriever is garbage-collected. A copy (``model_copy``,
    ``copy.copy``, pickling) gets its own handle on first use and never closes the
    original's.

    Usage::

        from memoire_engine.adapters import MemoireRetriever

        with MemoireRetriever(db_path="agent.db", top_k=5) as retriever:
            docs = retriever.invoke("how do we handle billing precision?")

        # inside a chain:  retriever | prompt | llm

    Each returned ``Document`` carries ``memory_id``, ``score``, ``trust``,
    ``uncertainty``, ``action`` and ``state`` in its metadata.
    """

    db_path: str = "./memoire.db"
    namespace: str = "default"
    top_k: int = 5
    min_score: float = 0.0
    strict_policy: bool = False

    _memoire_handle: Any = PrivateAttr(default=None)

    def __init__(
        self,
        db_path: str = "./memoire.db",
        namespace: str = "default",
        top_k: int = 5,
        min_score: float = 0.0,
        strict_policy: bool = False,
        **kwargs: Any,
    ) -> None:
        _require_langchain_core()
        # BaseRetriever is a pydantic model: fields must be passed by keyword.
        super().__init__(
            db_path=db_path,
            namespace=namespace,
            top_k=top_k,
            min_score=min_score,
            strict_policy=strict_policy,
            **kwargs,
        )

    def close(self) -> None:
        """Release the database handle. Idempotent; a later call reopens it."""
        _close_adapter(self)

    def __enter__(self) -> "MemoireRetriever":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ``run_manager`` must stay in this signature: BaseRetriever inspects it to
    # decide whether to pass the callback manager through.
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        policy = MemoryPolicy(strict=self.strict_policy)
        key = _store_key(self.db_path, self.namespace)
        with _handle_of(self).lease(key) as m:
            memories: List[Memory] = m.recall(query, top_k=self.top_k)
        if self.min_score > 0.0:
            memories = [mem for mem in memories if mem.score >= self.min_score]

        return [
            Document(
                page_content=d.memory.content,
                metadata={
                    "memory_id": d.memory.id,
                    "score": d.memory.score,
                    "trust": d.memory.trust,
                    "uncertainty": d.memory.uncertainty,
                    "action": d.action,
                    "state": d.memory.state,
                },
            )
            for d in policy.evaluate(memories)
            if d.action in ("follow", "hint")
        ]

    # Async: BaseRetriever's default ``_aget_relevant_documents`` runs the method
    # above in an executor thread, which is correct for this blocking native call.


# ─── LlamaIndex ───────────────────────────────────────────────────────────────

def _require_llama_index() -> Any:
    try:
        # ``llama_index`` alone is a namespace package, so import the real module.
        import llama_index.core  # noqa: F401
        return llama_index.core
    except ImportError as exc:
        raise ImportError(
            "LlamaIndex is not installed.\n"
            "Install it:  pip install llama-index-core"
        ) from exc


class MemoireIndex:
    """
    LlamaIndex-compatible index backed by Memoire.

    Wraps a Memoire database as a LlamaIndex ``BaseIndex``-compatible object,
    so it can be used anywhere LlamaIndex expects an index — ``as_retriever()``,
    ``as_query_engine()``, sub-question decomposition, etc.

    MemoryPolicy is applied at retrieval time. IGNORE-ranked memories are
    excluded before LlamaIndex processes the node list.

    The database handle is opened on first retrieval and shared by every retriever
    and query engine made from this index; ``close()`` or a ``with`` block releases
    it. Threads, external writes and copies behave as described on
    ``MemoireRetriever``.

    Usage::

        from memoire_engine.adapters import MemoireIndex
        from llama_index.llms.openai import OpenAI

        index = MemoireIndex(db_path="agent.db")
        engine = index.as_query_engine(llm=OpenAI())
        response = engine.query("what patterns caused billing regressions?")

    Or as a retriever inside a query pipeline::

        retriever = index.as_retriever(top_k=5)
        nodes = retriever.retrieve("billing precision bug")
    """

    def __init__(
        self,
        db_path: str = "./memoire.db",
        namespace: str = "default",
        top_k: int = 5,
        strict_policy: bool = False,
    ) -> None:
        _require_llama_index()
        self._db_path = db_path
        self._namespace = namespace
        self._top_k = top_k
        self._policy = MemoryPolicy(strict=strict_policy)
        self._memoire_handle: Optional[_MemoireHandle] = None

    def close(self) -> None:
        """Release the database handle. Idempotent; a later retrieval reopens it."""
        _close_adapter(self)

    def __enter__(self) -> "MemoireIndex":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def retrieve_nodes(self, query: str, top_k: Optional[int] = None) -> list:
        """Return LlamaIndex ``NodeWithScore`` objects, policy-filtered."""
        from llama_index.core.schema import (  # type: ignore[import-not-found]  # pylint: disable=import-error
            NodeWithScore,
            TextNode,
        )

        k = top_k or self._top_k
        key = _store_key(self._db_path, self._namespace)
        with _handle_of(self).lease(key) as m:
            memories: List[Memory] = m.recall(query, top_k=k)
        nodes = []
        for d in self._policy.evaluate(memories):
            if d.action not in ("follow", "hint"):
                continue
            node = TextNode(
                text=d.memory.content,
                metadata={
                    "memory_id": d.memory.id,
                    "trust": d.memory.trust,
                    "uncertainty": d.memory.uncertainty,
                    "action": d.action,
                    "state": d.memory.state,
                },
            )
            nodes.append(NodeWithScore(node=node, score=d.memory.score))
        return nodes

    def as_retriever(self, top_k: Optional[int] = None) -> "_MemoireRetrieverWrapper":
        """Return a LlamaIndex-compatible retriever object."""
        return _MemoireRetrieverWrapper(self, top_k=top_k or self._top_k)

    def as_query_engine(self, llm: Any = None, **kwargs: Any) -> Any:
        """
        Return a LlamaIndex ``RetrieverQueryEngine`` using this index.

        Pass ``llm=`` to override the default LLM. Extra kwargs are forwarded
        to ``RetrieverQueryEngine.from_args()``.
        """
        from llama_index.core.query_engine import RetrieverQueryEngine  # type: ignore[import-not-found][import-not-found]  # pylint: disable=import-error

        retriever = self.as_retriever()
        build_kwargs: dict = {}
        if llm is not None:
            build_kwargs["llm"] = llm
        build_kwargs.update(kwargs)
        return RetrieverQueryEngine.from_args(retriever, **build_kwargs)


class _MemoireRetrieverWrapper:
    """
    Thin LlamaIndex ``BaseRetriever``-compatible wrapper around ``MemoireIndex``.
    Not intended for direct instantiation — use ``MemoireIndex.as_retriever()``.
    """

    def __init__(self, index: MemoireIndex, top_k: int = 5) -> None:
        self._index = index
        self._top_k = top_k

    def retrieve(self, query: Any) -> list:
        # LlamaIndex query engines call retrieve() with a ``QueryBundle``, but
        # Memoire.recall() only accepts ``str``.
        query_str = query if isinstance(query, str) else query.query_str
        return self._index.retrieve_nodes(query_str, top_k=self._top_k)

    async def aretrieve(self, query: Any) -> list:
        return self.retrieve(query)
