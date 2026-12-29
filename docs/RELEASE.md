# Release Guide

This guide covers technical GitHub releases, manually gated PyPI Trusted Publishing in CI, and
the manual publishing steps for crates.io and the Official MCP Registry. `0.1.0`, `0.1.1`,
`0.1.2`, `0.2.0`, `0.2.1` and `0.2.2` are already published (see [Published Releases](#published-releases)); registries
never accept the same version twice, so any fix needs a new version.

## Release Contract

Memoire ships as two layers:

- Rust native library and CLI from `cargo build --release`
- Python packages from `bindings/python` and `mcp-server`

The Python SDK (`bindings/python`, import name `memoire_engine`) is a PyO3 extension
built with maturin, so it is compiled per platform; there is no separate native
library to locate and `MEMOIRE_LIB` / `MEMOIRE_HOME` are not used by it. Prebuilt wheels exist
only for Linux `x86_64` (`manylinux_2_28`), macOS `arm64` and Windows `x86_64`; there is no
sdist, so every other platform builds it from a source checkout with a Rust toolchain.

The C library (`libmemoire.so` / `libmemoire.dylib` / `memoire.dll`) is still built
for the C FFI and attached to GitHub Releases separately.

## Published Releases

`0.2.2` (alpha): tag `v0.2.2` (commit `a2b10f923c01e7e7b9c4f98aed7565a9369bf8ff`), published
`2026-12-29` from `https://github.com/tazwaryayyyy/memoire-ai`. It supersedes `0.1.0` to `0.2.1`.

- PyPI `memoire-engine` `0.2.2`: three `cp310-abi3` wheels (`macosx_11_0_arm64` `10,730,531` B,
  `manylinux_2_28_x86_64` `13,998,423` B, `win_amd64` `11,304,023` B), static ONNX Runtime
  `1.23.2`, no sdist; upload times `2026-12-29T06:58:31Z` to `2026-12-29T06:58:36Z`. Import name
  `memoire_engine`.
- PyPI `memoire-mcp` `0.2.2`: wheel (`26,043` B, `2026-12-29T06:59:58Z`) and sdist (`57,461` B,
  `2026-12-29T06:59:59Z`); requires `memoire-engine>=0.2.2,<0.3.0`, `mcp[cli]>=1.30.0,<2`,
  `pydantic>=2,<3`, and `anyio>=4,<5`. Verified in a clean room with
  `uvx --refresh memoire-mcp==0.2.2 --warmup` (`40` packages in `3.04s`, `Warmup OK in 0.6s`).
  That check exercises package boot and inference, not an MCP client.
- crates.io `memoire-engine` `0.2.2` (library name `memoire`), created `2026-12-29T07:26:58Z`, not
  yanked (`max_version = 0.2.2`); verified in a clean room with `cargo add memoire-engine@0.2.2`
  and `cargo check` (`1m 33s`, only `unused_dependencies` warning on empty temp crate). The
  `docs.rs` page for `0.2.2` returns HTTP `200`.
- Official MCP Registry `io.github.tazwaryayyyy/memoire-mcp` `0.2.2`: `status: active`,
  `isLatest: true`, published `2026-12-29T07:29:11.516078Z`.
- Release workflow `Release #15` (`v0.2.2`): overall status `Success` (`6m 34s`, `7` artifacts).
- GitHub Release `v0.2.2 (alpha)`, published `2026-12-29T07:36:58Z` as `Latest` (`draft: false`,
  `prerelease: false`), `https://github.com/tazwaryayyyy/memoire-ai/releases/tag/v0.2.2`, with
  `SHA256SUMS.txt`, three platform zips (`memoire-linux-x86_64-v0.2.2.zip`,
  `memoire-macos-v0.2.2.zip`, `memoire-windows-x86_64-v0.2.2.zip`), the three `memoire-engine`
  wheels, and the `memoire-mcp` wheel and sdist.
- Changes against `0.2.1` are listed in `CHANGELOG.md` under `[0.2.2]`. No retrieval or trust
  default changed and no accuracy improvement is claimed for this release.

`0.2.1` (alpha): tag `v0.2.1` (commit `f0845fb`), published `2026-12-18` from
`https://github.com/tazwaryayyyy/memoire-ai`. It supersedes `0.1.0` to `0.2.0`.

- PyPI `memoire-engine` `0.2.1`: three `cp310-abi3` wheels (`manylinux_2_28_x86_64`,
  `macosx_11_0_arm64`, `win_amd64`) and no sdist; upload time `2026-12-18T11:00:30Z`. Import name
  `memoire_engine`. Published via GitHub Actions PyPI Trusted Publishing (OIDC + PEP 740
  provenance).
- PyPI `memoire-mcp` `0.2.1`: wheel and sdist; requires `memoire-engine>=0.2.1,<0.3.0`,
  `mcp[cli]>=1.30.0,<2`, `pydantic>=2,<3`, and `anyio>=4,<5`; upload time `2026-12-18T11:01:09Z`.
  Published via GitHub Actions PyPI Trusted Publishing (OIDC + PEP 740 provenance); verified in a
  clean room with `uvx --refresh memoire-mcp==0.2.1 --warmup` (exit code `0`, `0` bytes on stdout,
  `Warmup OK in 0.6s`). That check exercises package boot and inference, not an MCP client.
- crates.io `memoire-engine` `0.2.1` (library name `memoire`), created `2026-12-18T11:07:47Z`, not
  yanked; verified in a clean room with `cargo add memoire-engine@0.2.1 && cargo check`
  (`1m 15s`). The `docs.rs` page for `0.2.1` returns HTTP `200` and the build is not marked
  failed.
- Official MCP Registry `io.github.tazwaryayyyy/memoire-mcp` `0.2.1`: `status: active`,
  `isLatest: true`.
- GitHub Release `v0.2.1 (alpha)`, published as `Latest`, with `SHA256SUMS.txt` and platform
  archives.
- Changes against `0.2.0` are listed in `CHANGELOG.md` under `[0.2.1]`. No retrieval or trust
  default changed and no accuracy improvement is claimed for this release.

`0.2.0` (alpha): tag `v0.2.0` (commit `eb81e18`), published `2026-12-14` from
`https://github.com/tazwaryayyyy/memoire-ai`.

- PyPI `memoire-engine` `0.2.0`: three `cp310-abi3` wheels (`manylinux_2_28_x86_64`,
  `macosx_11_0_arm64`, `win_amd64`) and no sdist. Import name `memoire_engine`. Published via
  GitHub Actions PyPI Trusted Publishing (OIDC + PEP 740 provenance).
- PyPI `memoire-mcp` `0.2.0`: wheel and sdist; requires `memoire-engine>=0.2.0,<0.3.0`,
  `mcp[cli]>=1.30.0,<2`, `pydantic>=2,<3`, and `anyio>=4,<5`. Published via GitHub Actions
  PyPI Trusted Publishing (OIDC + PEP 740 provenance); verified in a clean room with
  `uvx --refresh memoire-mcp==0.2.0 --warmup` (`1.9s`, `0` bytes on stdout).
- crates.io `memoire-engine` `0.2.0` (library name `memoire`); verified in a clean room with
  `cargo add memoire-engine@0.2.0 && cargo check`. The `docs.rs` `0.2.0` build passed (`31s`).
- Official MCP Registry `io.github.tazwaryayyyy/memoire-mcp` `0.2.0`: verified live alongside
  `0.1.0`, `0.1.1` and `0.1.2`.
- GitHub Release `v0.2.0 (alpha)`, published as `Latest`, with `SHA256SUMS.txt`, three native
  platform zips (`memoire-linux-x86_64-v0.2.0.zip`, `memoire-macos-v0.2.0.zip`,
  `memoire-windows-x86_64-v0.2.0.zip`), the three `memoire-engine` wheels, and the `memoire-mcp`
  wheel and sdist.
- Step 12 evidence cited by this release: tag `prereg-step12-llm` (commit `cf747df`), the
  protocol and the aggregate report `eval/reports/step12_test_gemini_report.json` are in the
  repository. Raw LLM transcripts (`eval/results/` is gitignored) are not, and the committed report
  records no model, commit or run fingerprint.

`0.1.2`: tag `v0.1.2` (commit `0e21794`), published `2026-12-04` from
`https://github.com/tazwaryayyyy/memoire-ai`.

- PyPI `memoire-engine` `0.1.2`: three `cp310-abi3` wheels (`manylinux_2_28_x86_64`,
  `macosx_11_0_arm64`, `win_amd64`) and no sdist.
- PyPI `memoire-mcp` `0.1.2`: wheel and sdist; requires `memoire-engine>=0.1.2,<0.2.0`,
  `mcp[cli]>=1.30.0,<2`, `pydantic>=2,<3`, and `anyio>=4,<5`. Published via GitHub Actions
  PyPI Trusted Publishing (OIDC + PEP 740 provenance); verified in a clean room with
  `uvx --refresh memoire-mcp==0.1.2 --warmup`.
- crates.io `memoire-engine` `0.1.2` (library name `memoire`); verified in a clean room with
  `cargo add memoire-engine@0.1.2 && cargo check`.
- Official MCP Registry `io.github.tazwaryayyyy/memoire-mcp` `0.1.2`: `status: active`,
  `isLatest: true`, repository `https://github.com/tazwaryayyyy/memoire-ai`.
- GitHub Release `v0.1.2`, published as `Latest`, with `SHA256SUMS.txt` and platform archives.

`0.1.1`: tag `v0.1.1` (commit `473437c`), published `2026-11-29` from
`https://github.com/tazwaryayyyy/memoire-ai`.

- PyPI `memoire-engine` `0.1.1`: three `cp310-abi3` wheels (`manylinux_2_28_x86_64`,
  `macosx_11_0_arm64`, `win_amd64`) and no sdist. Bundles the full 381-crate
  `THIRD_PARTY_NOTICES.md` inventory and links to `memoire-ai`.
- PyPI `memoire-mcp` `0.1.1`: wheel and sdist; requires `mcp[cli]>=1.30.0,<2` and
  `memoire-engine>=0.1.1,<0.2.0`. Verified in a clean room with
  `uvx --refresh memoire-mcp==0.1.1 --warmup`.
- crates.io `memoire-engine` `0.1.1` (library name `memoire`), published
  `2026-11-29T06:40:30Z`; verified in a clean room with
  `cargo add memoire-engine@0.1.1 && cargo check`.
- Official MCP Registry `io.github.tazwaryayyyy/memoire-mcp` `0.1.1`: `status: active`,
  `isLatest: true`, repository `https://github.com/tazwaryayyyy/memoire-ai`.
- GitHub Release `v0.1.1`, published as `Latest`, with `SHA256SUMS.txt` and platform archives.

`0.1.0` (alpha):

- PyPI `memoire-engine` `0.1.0`: three `cp310-abi3` wheels (`manylinux_2_28_x86_64`,
  `macosx_11_0_arm64`, `win_amd64`) and no sdist. Import name `memoire_engine`.
- PyPI `memoire-mcp` `0.1.0`: wheel and sdist; requires `mcp[cli]==1.27.1` and
  `memoire-engine>=0.1.0,<0.2.0`.
- crates.io `memoire-engine` `0.1.0` (library name `memoire`).
- Official MCP Registry `io.github.tazwaryayyyy/memoire-mcp` `0.1.0`.
- GitHub Release `v0.1.0 (alpha)`, tag `v0.1.0` (commit `e69154d`).

Known, immutable provenance differences in `0.1.0`:

1. The PyPI wheels and the MCP Registry entry come from `e69154d` (earlier draft
   `THIRD_PARTY_NOTICES.md` and pre-rename README). The crates.io crate was built from `71357c9`
   and, like `main`, carries the full 381-crate inventory; `glama.json` exists only on `main`.
2. Published `0.1.0` metadata on PyPI, crates.io and the MCP Registry still links to the old
   `Memorie-AI` repository name (GitHub redirects it) until a new version is published.
3. `memoire-server`, `dashboard/`, `bindings/node/`, `bindings/go/` and `wasm` are experimental or
   unmaintained and are not part of the supported surface.

Never move or delete a published tag, and never reuse a published version number.

## Next Release

No next release version, scope, or date is assigned after `v0.2.2`.

Open verification notes carried over from `v0.2.1`:

- **No live MCP client run exists yet for `v0.2.2`.** Only `v0.2.1` has a recorded live-client
  run (`remember`, `recall`, restart the client, `recall`), in Claude Desktop on Windows `10 Pro
  22H2` (see [`testing/claude-desktop-windows-0.2.1.md`](testing/claude-desktop-windows-0.2.1.md)).
  Claude Code, Cursor, Linux, and macOS are not yet verified live. Clean-room `--warmup` runs do
  not exercise a client, and GUI clients often do not inherit `HF_HOME` or `FASTEMBED_CACHE_DIR`
  from a shell, so those must be set in the client's own `env` block.
- This guide does not record a passing Windows run of
  `store::tests::external_commits_during_concurrent_use_never_duplicate_results` on the tagged
  `v0.2.1` commit, which is what would confirm the `0.2.1` busy-timeout and retry change (see
  `CHANGELOG.md`, `[0.2.1]`, Fixed).

Any further fix needs a new version: registries never accept the same version twice, and a
published tag is never moved.

## Tag Release

1. Update versions in:
   - `Cargo.toml`
   - `bindings/python/pyproject.toml`
   - `mcp-server/pyproject.toml`
   - `bindings/python/memoire_engine/__init__.py`
   - `mcp-server/server.json` (both `version` and `packages[0].version`)
   - the `memoire-engine` pin in `mcp-server/pyproject.toml`, written as `>=X.Y.Z,<A.B.C` (the
     lower bound is the engine version `memoire-mcp` needs; `scripts/check_release_metadata.py`
     fails when the pin does not admit the engine version or is not in that form)
   - then refresh `Cargo.lock` and `mcp-server/uv.lock` (the workspace crate and the two editable
     packages carry the version) and regenerate the notices as described below.
   `dashboard/package.json` and `bindings/node/package.json` are not release artifacts and are
   versioned independently.
2. Update `CHANGELOG.md`.
3. Run:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --locked

cd mcp-server
uv sync --locked --extra dev
uv run pytest
```

4. Create and push a tag:

```bash
git tag vX.Y.Z      # X.Y.Z from step 1; `v0.1.0` already exists and must not be moved
git push origin vX.Y.Z
```

Before tagging, exercise the whole pipeline without a tag: GitHub -> Actions -> Release -> "Run
workflow" on the release branch. It builds and smoke-tests everything and creates no release.

On a `v*` tag, `.github/workflows/release.yml`:

1. fails unless the tag equals `v` + the version in `Cargo.toml` and both `pyproject.toml` files
   (`scripts/check_release_metadata.py`, which also checks `mcp-server/server.json` and that the
   `THIRD_PARTY_NOTICES.md` inventory matches `Cargo.lock`);
2. builds native-library zips (Linux, macOS, Windows), `memoire-engine` wheels (Linux x86_64
   `manylinux_2_28`, macOS arm64, Windows x86_64; abi3, so one wheel per platform covers Python
   >= 3.10) and the `memoire-mcp` sdist and wheel;
3. inspects the wheels (`scripts/inspect_wheel.py`: size under 90 MB, `LICENSE` and
   `THIRD_PARTY_NOTICES.md` present, no generic top-level modules, every library bundled by
   `auditwheel` named in the wheel's own notices, registry marker in the `memoire-mcp`
   metadata);
4. installs the built wheels into fresh virtualenvs on all three platforms, with only
   `scripts/` checked out, and runs `scripts/smoke_installed.py` (real embedding, recall,
   MCP health);
5. creates a **draft** GitHub Release with the artifacts and `SHA256SUMS.txt`;
6. pauses at the protected `pypi` environment (`Required reviewers` + `v*` tag rule) for manual
   approval before each sequential PyPI OIDC publish job: `publish-pypi-engine` publishes
   `memoire-engine` first (and waits for PyPI's JSON API), then `publish-pypi-mcp` publishes
   `memoire-mcp` second via PyPI Trusted Publishing (OIDC + PEP 740 provenance attestations).

`workflow_dispatch` runs never create a release or publish; `crates.io` and the Official MCP
Registry remain manual steps.

After any `Cargo.lock` change, regenerate the third-party inventory (needs `cargo`; it uses
`--all-features` so the optional `pyo3` dependencies are included) and commit both copies:

```bash
python scripts/generate_third_party_notices.py          # rewrite
python scripts/generate_third_party_notices.py --check  # exit 1 if stale (also verifies licenses)
```

## Publishing (only with the owner's explicit go-ahead)

Order matters because each later step checks or depends on the earlier one:

1. **PyPI (`memoire-engine`, then `memoire-mcp`) — manually gated CI (`publish-pypi-engine`, `publish-pypi-mcp`)**:
   A `v*` tag triggers `.github/workflows/release.yml`, which builds, smoke-tests, creates the draft
   GitHub Release, and pauses at the protected `pypi` environment (`Required reviewers` + `v*` tag
   rule) before each sequential PyPI publish job. After manual approval in GitHub Actions,
   `publish-pypi-engine` publishes the three `memoire-engine` wheels via PyPI Trusted Publishing
   (OIDC + PEP 740 provenance attestations) and waits for
   `https://pypi.org/pypi/memoire-engine/<version>/json` to return HTTP 200; once approved,
   `publish-pypi-mcp` then publishes the `memoire-mcp` wheel and sdist (which depend on the
   `memoire-engine` range in `mcp-server/pyproject.toml`, currently `>=0.2.2,<0.3.0`, and require
   `mcp-name: io.github.tazwaryayyyy/memoire-mcp` in the README).
2. **crates.io (manual)**: publish `memoire-engine` (`cargo publish --dry-run --locked` first,
   then `cargo publish --locked`).
3. **Official MCP Registry (manual)**: from `mcp-server/`, `mcp-publisher validate`, then
   `mcp-publisher login github` and `mcp-publisher publish`. The registry only accepts a
   `server.json` whose package version is already on PyPI.
4. **Clean-room verification**: verify the live packages in clean environments (e.g.,
   `uvx --refresh memoire-mcp==X.Y.Z --warmup` and `cargo add memoire-engine@X.Y.Z && cargo check`).
5. **GitHub Release publishing**: review the draft GitHub Release created by `release.yml` (assets
   and `SHA256SUMS.txt`) and publish it.

`memoire-engine` and `memoire-mcp` on PyPI, `memoire-engine` on crates.io and the MCP Registry name
are already registered to this project, so each new release needs a new version in all three
manifests and in `mcp-server/server.json`.
Wheel platforms: Linux x86_64, macOS arm64, Windows x86_64 only. There is no sdist for
`memoire-engine`, so other platforms cannot install it from PyPI; the `memoire-mcp` install fails
there too.

## Technical User Install

```bash
git clone https://github.com/tazwaryayyyy/memoire-ai
cd memoire-ai
python -m venv .venv
. .venv/bin/activate                  # Windows: .venv\Scripts\activate
python -m pip install maturin
python -m pip install ./bindings/python        # builds the PyO3 extension
python -m pip install "mcp[cli]>=1.30.0,<2"
python -m pip install --no-deps ./mcp-server

python -c "from memoire_engine.client import _get_lib; print(_get_lib())"
python -c "import memoire_mcp.server as s; print(s.startup_health_check())"
python -c "import importlib.util as u; assert u.find_spec('server') is None and u.find_spec('memoire') is None"
```

## Model Download And Offline Use

The first real `remember()` or `recall()` call initializes FastEmbed and may download `all-MiniLM-L6-v2` (about 87 MiB: a 86.2 MiB `model.onnx` plus tokenizer and config files) into the model cache: `$HF_HOME` if set, else `$FASTEMBED_CACHE_DIR`, else `./.fastembed_cache` relative to the working directory. Set `FASTEMBED_CACHE_DIR` to share one cache. `memoire_health` checks that the native extension imports and reports `model_loaded_in_process` (whether the server process has loaded the model yet); it never opens a database or downloads the model. `memoire-mcp --warmup` downloads the model if needed and verifies a real `remember` + `recall` in a separate, short-lived process; the server still builds its own ONNX session from the cache (see `mcp-server/README.md`).

For offline machines, populate a cache on a connected machine, copy it, and point the engine at it. The model repository is `Qdrant/all-MiniLM-L6-v2-onnx`, and fastembed uses the cache directory as-is: the model lands in `<cache>/models--Qdrant--all-MiniLM-L6-v2-onnx/`, with no `hub/` level.

Preferred (these run the engine's own download path):

```bash
export FASTEMBED_CACHE_DIR=/path/to/cache
memoire-mcp --warmup            # or: memoire-cli cache-models
```

Fallback for a machine that can run neither (needs `huggingface_hub`; downloads only the five files the engine reads):

```bash
python scripts/download_model.py --cache-dir /path/to/cache
python scripts/download_model.py --cache-dir /path/to/cache --verify   # offline check
```

Copy the whole cache directory to the target machine and set `FASTEMBED_CACHE_DIR` (or `HF_HOME`, which takes precedence if set) to its location. A cache made by other Hugging Face tools keeps its repositories under `<HF_HOME>/hub/`; to reuse one, point fastembed at that `hub` directory, not at `HF_HOME` itself.

## ONNX Runtime Linking

ONNX Runtime is **linked into** the Rust library, the CLI/server and the Python extension; it is not
located at runtime. `ort/load-dynamic` must stay disabled: it makes `ort-sys` skip linking and
`dlopen`/`LoadLibrary` `libonnxruntime`/`onnxruntime.dll` by bare name, which fails wherever no
runtime is on the loader path and, on Windows, can load an unrelated `System32\onnxruntime.dll`.
`tests/ort_smoke.rs` guards this on every CI OS.

- **Build needs network** the first time: `ort-sys` downloads pyke's prebuilt static ONNX Runtime
  (1.23.2) into its cache (`~/.cache/ort.pyke.io`, `~/Library/Caches/ort.pyke.io`, `%LOCALAPPDATA%\ort.pyke.io`). Offline or
  unsupported targets can set `ORT_LIB_LOCATION` (and `ORT_PREFER_DYNAMIC_LINK=1` for a shared
  library, which then becomes a runtime dependency).
- **Prebuilt targets** (ort 2.0.0-rc.11): Windows MSVC x86_64/aarch64, Linux **gnu** x86_64/aarch64,
  macOS aarch64. No `x86_64-apple-darwin` and no musl: build those with `ORT_LIB_LOCATION`.
- **Windows:** do not add `-C target-feature=+crt-static`; the prebuilt libraries are expected to use
  the dynamic CRT (verify before changing).
- **Size:** artifacts and every test binary now contain ONNX Runtime. Measure the release
  `memoire_engine` wheel/extension before publishing (PyPI's default per-file limit is 100 MB).

## Current Non-Goals

- No PyPI sdist or prebuilt wheels beyond Linux `x86_64` (`manylinux_2_28`), macOS `arm64`, and Windows `x86_64`.
- No automatic model vendoring inside GitHub release artifacts or PyPI wheels.
