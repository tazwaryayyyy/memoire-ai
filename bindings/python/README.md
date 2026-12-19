# memoire-engine (Python)

Python bindings for the Memoire semantic memory engine, built as a PyO3
extension with maturin. Import name: `memoire_engine`.

This README describes `0.2.1`, the latest release on PyPI (published 2026-12-18; tag `v0.2.1`).
It supersedes `0.1.0` to `0.2.0`. `0.2.1` changes: text with fenced code keeps its prose, SQLite
busy retries, quarantined memories spared by maintenance (see `CHANGELOG.md`).

Published wheels are prebuilt `cp310-abi3` for Linux `x86_64`
(`manylinux_2_28`), macOS `arm64` and Windows `x86_64` (Python 3.10+). There is no sdist, so
`memoire-engine>=0.2.1,<0.3.0` (the range `memoire-mcp` `0.2.1` requires) cannot be installed from
PyPI on any other platform. The import name is `memoire_engine`; the unrelated PyPI project `memoire` is a different package, so
do not install it expecting this one.

```bash
pip install memoire-engine
```

On any other platform (for example Intel macOS, Linux `aarch64` or musl), or to develop, build
from a source checkout (needs a Rust toolchain; targets without a prebuilt ONNX Runtime also need
`ORT_LIB_LOCATION`, see `docs/RELEASE.md`), inside a virtualenv:

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install maturin
cd bindings/python
maturin develop --release
```

```python
from memoire_engine import Memoire

with Memoire("agent.db") as m:
    m.remember("Fixed the JWT issuer validation bug in auth middleware")
    for r in m.recall("authentication security issues", top_k=3):
        print(f"[{r.score:.3f}] {r.content}")
```

The first real `remember()`/`recall()` downloads the embedding model (about
87 MiB) unless it is already cached. The cache directory is `$HF_HOME` if set, else
`$FASTEMBED_CACHE_DIR`, else `./.fastembed_cache` relative to the working directory: when both
variables are set, `HF_HOME` wins and `FASTEMBED_CACHE_DIR` is ignored.

One `Memoire` instance may be shared between threads: calls on it are serialized and release the
GIL. Since `0.2.0`, instances in one process share a single embedding model.

`m.unquarantine(memory_id)` returns a quarantined memory to service and clears its recorded
failures. If it lost a contradiction, both memories are then live.

The optional LangChain and LlamaIndex adapters (`memoire_engine.adapters`) keep one database
handle open per instance since `0.2.0`. Call `close()` or use a `with` block before deleting the
file (on Windows an open handle blocks that).

`import_namespace(snapshot)` ignores trust metadata in the snapshot by default.
Pass `preserve_trust=True` only to restore a snapshot you exported yourself.

Tests: `cd bindings/python && pytest tests/` (needs the extension built as above).
`MEMOIRE_LIB` is not used by this package. See `docs/RELEASE.md` for releases.
