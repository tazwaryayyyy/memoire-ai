#!/usr/bin/env python3
"""
Fallback downloader for Memoire's embedding model (offline / air-gapped setup).

Prefer the built-in warm-ups. They use the exact code path the engine uses at runtime:

    memoire-mcp --warmup          (MCP server)
    memoire-cli cache-models      (Rust CLI)

Use this script only on a machine that can run neither. It needs `huggingface_hub`
(it offers to install it) and downloads only the five files the engine reads from
`Qdrant/all-MiniLM-L6-v2-onnx`.

Cache directory (matches fastembed 5.13.2 as used by Memoire):

    --cache-dir  >  $HF_HOME  >  $FASTEMBED_CACHE_DIR  >  ./.fastembed_cache

The directory is used as-is, with NO `hub/` level: the model lands in
`<cache>/models--Qdrant--all-MiniLM-L6-v2-onnx/`. Copy the whole `<cache>` directory to the
offline machine and point `FASTEMBED_CACHE_DIR` (or `HF_HOME`, which wins if set) at it.

Usage:
    python scripts/download_model.py --cache-dir /opt/models
    python scripts/download_model.py --cache-dir /opt/models --verify   # no network
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

MODEL_REPO = "Qdrant/all-MiniLM-L6-v2-onnx"

# The files fastembed 5.13.2 reads for AllMiniLML6V2.
REQUIRED_FILES = (
    "model.onnx",
    "tokenizer.json",
    "config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
)


def resolve_cache_dir(explicit=None):
    """Mirror the engine's precedence. Blank environment values count as unset."""
    for candidate in (explicit, os.environ.get("HF_HOME"), os.environ.get("FASTEMBED_CACHE_DIR")):
        if candidate and candidate.strip():
            return Path(candidate.strip())
    return Path(".fastembed_cache")


def repo_dir(cache_dir, model):
    return cache_dir / ("models--" + model.replace("/", "--"))


def verify(cache_dir, model):
    """Return a list of problems; an empty list means the cache is complete."""
    root = repo_dir(cache_dir, model)
    if not root.is_dir():
        return [f"{root} does not exist"]
    ref = root / "refs" / "main"
    if not ref.is_file():
        return [f"{ref} is missing (the engine resolves the snapshot through refs/main)"]
    sha = ref.read_text(encoding="utf-8").strip()
    snapshot = root / "snapshots" / sha
    if not sha or not snapshot.is_dir():
        return [f"snapshot directory for revision '{sha}' is missing under {root / 'snapshots'}"]
    # Path.exists() follows symlinks, so a dangling blob link counts as missing.
    return [f"missing {snapshot / name}" for name in REQUIRED_FILES if not (snapshot / name).exists()]


def ensure_huggingface_hub():
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        print("huggingface_hub is not installed; installing it with pip...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub"])


def download(cache_dir, model):
    ensure_huggingface_hub()
    from huggingface_hub import snapshot_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=model, cache_dir=str(cache_dir), allow_patterns=list(REQUIRED_FILES))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Fallback downloader for Memoire's embedding model. "
        "Prefer `memoire-mcp --warmup` or `memoire-cli cache-models`."
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Cache directory (default: $HF_HOME, else $FASTEMBED_CACHE_DIR, else ./.fastembed_cache)",
    )
    parser.add_argument(
        "--model",
        default=MODEL_REPO,
        help=f"HuggingFace repo to download (default: {MODEL_REPO}, the only model Memoire uses)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only verify the model is cached, don't download",
    )
    args = parser.parse_args(argv)

    cache_dir = resolve_cache_dir(args.cache_dir)
    print(f"Cache dir: {cache_dir}")

    if not args.verify:
        print(f"Downloading {args.model} ...")
        download(cache_dir, args.model)

    problems = verify(cache_dir, args.model)
    if problems:
        print("Model cache is NOT ready:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print(f"OK: model is cached at {repo_dir(cache_dir, args.model)}")
    print(f"On the offline machine, set FASTEMBED_CACHE_DIR={cache_dir.resolve()}")
    print("(HF_HOME takes precedence over FASTEMBED_CACHE_DIR if it is set.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
