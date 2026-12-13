//! The process-wide default embedder cache, exercised through its real statics.
//!
//! The cache key comes from `FASTEMBED_CACHE_DIR` / `HF_HOME`, and setting variables in
//! a multi-threaded test process is unsound, so the scenario runs in a child process:
//! this test binary re-executed with `--exact env_child` and the variables set on the
//! `Command` only. `env_child` does nothing unless `MEMOIRE_ENV_CHILD` is set, so it
//! passes trivially in a normal run; the parent requires the child's marker and
//! libtest's `1 passed`, so a filter that selected nothing cannot pass vacuously.
//!
//! The child points both cache variables at an empty directory and `HF_ENDPOINT` at a
//! closed local port, so loading the model fails fast without network access. That is
//! the failure path `default_embedder_loaded()` must survive. The success path needs
//! the real model; `tests/ort_smoke.rs` and the Python warmup cover it.

use std::process::Command;
use std::sync::Arc;

use memoire::embedder::{default_embedder_generation, default_embedder_loaded, EmbedProvider};
use memoire::error::MemoireError;
use memoire::Memoire;

const CHILD: &str = "MEMOIRE_ENV_CHILD";
const DONE: &str = "ENV_CHILD_DONE";

struct Fixed;

impl EmbedProvider for Fixed {
    fn embed(&self, texts: Vec<String>) -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|_| vec![0.5_f32; 8]).collect())
    }
    fn dim(&self) -> usize {
        8
    }
}

fn expect_embedding_error(attempt: &str) {
    match Memoire::in_memory() {
        Err(MemoireError::Embedding(e)) => println!("{attempt}: embedding error: {e}"),
        Err(other) => panic!("{attempt}: expected an embedding error, got {other:?}"),
        Ok(_) => panic!("{attempt}: the model loaded from an empty cache and a dead endpoint"),
    }
    assert!(
        !default_embedder_loaded(),
        "{attempt}: a failed load set the flag"
    );
    assert_eq!(
        default_embedder_generation(),
        0,
        "{attempt}: generation moved"
    );
}

#[test]
fn env_child() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    assert!(!default_embedder_loaded());
    assert_eq!(default_embedder_generation(), 0);

    // A caller-owned provider never touches the default cache.
    let provider: Arc<dyn EmbedProvider> = Arc::new(Fixed);
    let a = Memoire::in_memory_with_shared_embedder(provider.clone()).unwrap();
    let b = Memoire::in_memory_ns_with_shared_embedder("other", provider.clone()).unwrap();
    a.remember("Always validate external inputs").unwrap();
    b.remember("Rule: parameterize every query").unwrap();
    assert!(!default_embedder_loaded());
    assert_eq!(default_embedder_generation(), 0);

    // A failed default load leaves the flag false and does not break the next attempt
    // (a second failure must still be the real embedding error, not a poisoned lock).
    expect_embedding_error("first attempt");
    expect_embedding_error("second attempt");
    let file_db = std::env::temp_dir().join(format!("memoire-env-child-{}.db", std::process::id()));
    assert!(
        Memoire::new(file_db.to_str().unwrap()).is_err(),
        "file constructor must fail the same way"
    );
    assert!(
        !file_db.exists(),
        "the embedder loads before the database is created"
    );

    // The custom-provider handles keep working after the default failures.
    assert_eq!(a.count().unwrap(), 1);
    assert_eq!(b.count().unwrap(), 1);
    println!("{DONE}");
}

#[test]
fn failed_default_load_leaves_the_process_usable() {
    let empty = tempfile::tempdir().unwrap();
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "env_child", "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .env("FASTEMBED_CACHE_DIR", empty.path())
        .env("HF_HOME", empty.path())
        .env("HF_ENDPOINT", "http://127.0.0.1:9")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let context = format!("--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}");
    assert!(out.status.success(), "child failed: {context}");
    assert!(
        stdout.lines().any(|l| l.trim_end().ends_with(DONE)),
        "child never finished: {context}"
    );
    assert!(stdout.contains("1 passed"), "filter ran no test: {context}");
    assert!(
        std::fs::read_dir(empty.path()).is_ok(),
        "the cache directory is still readable"
    );
}
