use anyhow::Result;
use fastembed::{
    EmbeddingModel, InitOptions, RerankInitOptions, RerankerModel, TextEmbedding, TextRerank,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// `(FASTEMBED_CACHE_DIR, HF_HOME)` as fastembed 5.13.2 reads them (`common.rs`).
type CacheEnvKey = (Option<String>, Option<String>);
/// One cached value, the env key it was loaded under and its load generation.
type CacheSlot<T> = Option<(CacheEnvKey, u64, Arc<T>)>;

/// Process-wide default ONNX session keyed by cache env vars so tests that
/// override `FASTEMBED_CACHE_DIR` / `HF_HOME` never inherit a stale session.
static DEFAULT_EMBEDDER: Mutex<CacheSlot<Embedder>> = Mutex::new(None);
/// Number of default sessions successfully loaded in this process (0 = none yet).
static DEFAULT_EMBEDDER_GEN: AtomicU64 = AtomicU64::new(0);
static DEFAULT_EMBEDDER_LOADED: AtomicBool = AtomicBool::new(false);

/// The cache key for the default embedder.
///
/// Mirrors fastembed 5.13.2 exactly: `get_cache_dir` and `pull_from_hf` read both
/// variables with `env::var`, so a non-UTF-8 value acts as unset there and here, and an
/// empty value counts as set in both. `HF_ENDPOINT` is deliberately not part of the key:
/// it changes where a missing model is downloaded from, not which cached files load.
fn cache_env_key() -> CacheEnvKey {
    (
        std::env::var("FASTEMBED_CACHE_DIR").ok(),
        std::env::var("HF_HOME").ok(),
    )
}

/// Lock a process-wide cache, recovering the guard if an earlier holder panicked.
///
/// Every cache in this crate assigns its slot only after the loader has returned, so a
/// panic inside a loader (ONNX Runtime or model initialisation) leaves the previous,
/// consistent value behind. Propagating the poison instead would turn one failed load
/// into a process in which no later `Memoire` can ever be constructed, even though the
/// Python and C bindings catch the panic and keep the process alive.
pub(crate) fn lock_cache<T>(cache: &Mutex<T>) -> MutexGuard<'_, T> {
    cache.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Return the cached value for `key`, or load, cache and return a new one.
///
/// A different key evicts the old entry; existing holders keep their `Arc`. The
/// generation counter and the `loaded` flag change only after `load` succeeded, so a
/// failed (or panicking) load leaves the slot, the counter and the flag untouched and
/// the next call simply tries again.
fn get_or_load<T>(
    slot: &mut CacheSlot<T>,
    key: CacheEnvKey,
    generations: &AtomicU64,
    loaded: &AtomicBool,
    load: impl FnOnce() -> Result<Arc<T>>,
) -> Result<(Arc<T>, u64)> {
    if let Some((cached_key, generation, value)) = slot.as_ref() {
        if *cached_key == key {
            return Ok((Arc::clone(value), *generation));
        }
    }
    let value = load()?;
    // The caller holds the slot's mutex, so `Relaxed` cannot hand out a duplicate.
    let generation = generations.fetch_add(1, Ordering::Relaxed) + 1;
    *slot = Some((key, generation, Arc::clone(&value)));
    loaded.store(true, Ordering::Release);
    Ok((value, generation))
}

pub struct Embedder {
    model: Mutex<TextEmbedding>,
    pub dim: usize,
}

impl Embedder {
    pub fn new() -> Result<Self> {
        log::info!("Initialising local embedding model (all-MiniLM-L6-v2)...");
        let model = TextEmbedding::try_new(
            InitOptions::new(EmbeddingModel::AllMiniLML6V2).with_show_download_progress(true),
        )?;
        log::info!("Embedding model ready.");
        Ok(Self {
            model: Mutex::new(model),
            dim: 384,
        })
    }

    pub fn embed(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let mut model = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("embedder mutex poisoned"))?;
        model.embed(texts, None)
    }

    pub fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let mut r = self.embed(vec![text.to_string()])?;
        r.pop()
            .ok_or_else(|| anyhow::anyhow!("embedder returned empty result"))
    }
}

/// Return the process-wide default embedding provider, loading the ONNX model
/// on first use. The cache is intentionally lazy: status/count-only callers
/// that never construct a `Memoire` do not trigger model initialisation.
pub fn default_embedder() -> Result<Arc<dyn EmbedProvider>> {
    Ok(default_embedder_with_generation()?.0)
}

/// [`default_embedder`] plus the generation of the returned session.
///
/// The generation increases by one each time a new default ONNX session is loaded in
/// this process (first use, or a changed `FASTEMBED_CACHE_DIR` / `HF_HOME`), so equal
/// generations mean the same session. [`crate::Memoire`] uses it to reuse the default
/// scoring prototypes. The cache lock is held during the load, so concurrent first
/// callers wait for one load instead of each loading their own model.
pub fn default_embedder_with_generation() -> Result<(Arc<dyn EmbedProvider>, u64)> {
    let mut guard = lock_cache(&DEFAULT_EMBEDDER);
    let (embedder, generation) = get_or_load(
        &mut guard,
        cache_env_key(),
        &DEFAULT_EMBEDDER_GEN,
        &DEFAULT_EMBEDDER_LOADED,
        || Embedder::new().map(Arc::new),
    )?;
    Ok((embedder, generation))
}

/// Lock-free check for whether this process has constructed a default ONNX embedder.
///
/// Stays `false` after a failed load. Once `true` it stays `true`: a later failed load
/// under different cache variables does not unload the session that already exists.
pub fn default_embedder_loaded() -> bool {
    DEFAULT_EMBEDDER_LOADED.load(Ordering::Acquire)
}

/// Lock-free count of default ONNX sessions loaded in this process (0 = none).
///
/// Diagnostic only: two handles built while this stays at 1 share one session.
pub fn default_embedder_generation() -> u64 {
    DEFAULT_EMBEDDER_GEN.load(Ordering::Acquire)
}

/// Embedding backend abstraction.
///
/// Implement this trait to swap `all-MiniLM-L6-v2` for any model — BERT-large,
/// an OpenAI API wrapper, or a proprietary encoder — without recompiling the
/// Rust core. Pass the custom backend via [`crate::Memoire::new_with_embedder`].
///
/// # Example
///
/// ```rust,no_run
/// use memoire::embedder::EmbedProvider;
///
/// struct MyEmbedder;
/// impl EmbedProvider for MyEmbedder {
///     fn embed(&self, texts: Vec<String>) -> anyhow::Result<Vec<Vec<f32>>> {
///         // call your model here
///         Ok(texts.iter().map(|_| vec![0.0_f32; 768]).collect())
///     }
///     fn dim(&self) -> usize { 768 }
/// }
/// ```
pub trait EmbedProvider: Send + Sync {
    /// Embed a batch of texts. Returns one output vector per input.
    fn embed(&self, texts: Vec<String>) -> anyhow::Result<Vec<Vec<f32>>>;

    /// Embed a single text. Default implementation calls `embed`.
    fn embed_one(&self, text: &str) -> anyhow::Result<Vec<f32>> {
        let mut r = self.embed(vec![text.to_string()])?;
        r.pop()
            .ok_or_else(|| anyhow::anyhow!("embedder returned empty result"))
    }

    /// Dimensionality of the output vectors produced by this backend.
    fn dim(&self) -> usize;
}

impl EmbedProvider for Embedder {
    fn embed(&self, texts: Vec<String>) -> anyhow::Result<Vec<Vec<f32>>> {
        let mut model = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("embedder mutex poisoned"))?;
        model.embed(texts, None)
    }

    fn dim(&self) -> usize {
        self.dim
    }
}

/// Cross-encoder reranking backend abstraction.
pub trait Reranker: Send + Sync {
    /// Returns one relevance score per `(query, candidate)` pair.
    /// Higher score means more relevant.
    fn rerank(&self, query: &str, candidates: &[&str]) -> anyhow::Result<Vec<f32>>;
}

pub struct FastEmbedReranker {
    model: Mutex<TextRerank>,
}

impl FastEmbedReranker {
    pub fn new() -> Result<Self> {
        log::info!("Initialising reranker model (BAAI/bge-reranker-base)...");
        let model = TextRerank::try_new(
            RerankInitOptions::new(RerankerModel::BGERerankerBase)
                .with_show_download_progress(true),
        )?;
        log::info!("Reranker model ready.");
        Ok(Self {
            model: Mutex::new(model),
        })
    }
}

impl Reranker for FastEmbedReranker {
    fn rerank(&self, query: &str, candidates: &[&str]) -> anyhow::Result<Vec<f32>> {
        if candidates.is_empty() {
            return Ok(vec![]);
        }

        let mut model = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("reranker mutex poisoned"))?;
        let results = model.rerank(query, candidates, false, None)?;
        let mut scores = vec![f32::NEG_INFINITY; candidates.len()];
        for result in results {
            if result.index < scores.len() {
                scores[result.index] = result.score;
            }
        }
        Ok(scores)
    }
}

#[cfg(test)]
mod default_cache_tests {
    //! The process-wide default cache is exercised through `get_or_load` with local
    //! counters and slots, so these tests never set `FASTEMBED_CACHE_DIR` / `HF_HOME`
    //! (unsound while other test threads read the environment) and never load ONNX.
    //! `tests/default_embedder_env.rs` covers the real statics in a child process.
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn key(fastembed: Option<&str>, hf_home: Option<&str>) -> CacheEnvKey {
        (fastembed.map(str::to_owned), hf_home.map(str::to_owned))
    }

    struct Counters {
        generations: AtomicU64,
        loaded: AtomicBool,
        loads: AtomicUsize,
    }

    impl Counters {
        fn new() -> Self {
            Self {
                generations: AtomicU64::new(0),
                loaded: AtomicBool::new(false),
                loads: AtomicUsize::new(0),
            }
        }

        fn load(
            &self,
            slot: &mut CacheSlot<String>,
            key: CacheEnvKey,
            value: &str,
        ) -> Result<(Arc<String>, u64)> {
            get_or_load(slot, key, &self.generations, &self.loaded, || {
                self.loads.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(value.to_owned()))
            })
        }

        fn fail(
            &self,
            slot: &mut CacheSlot<String>,
            key: CacheEnvKey,
        ) -> Result<(Arc<String>, u64)> {
            get_or_load(slot, key, &self.generations, &self.loaded, || {
                self.loads.fetch_add(1, Ordering::SeqCst);
                anyhow::bail!("model files missing")
            })
        }

        fn state(&self) -> (u64, bool, usize) {
            (
                self.generations.load(Ordering::SeqCst),
                self.loaded.load(Ordering::SeqCst),
                self.loads.load(Ordering::SeqCst),
            )
        }
    }

    #[test]
    fn same_key_reuses_the_loaded_value_without_loading_again() {
        let c = Counters::new();
        let mut slot = None;
        let (first, g1) = c
            .load(&mut slot, key(Some("/c"), None), "session-a")
            .unwrap();
        let (second, g2) = c
            .load(&mut slot, key(Some("/c"), None), "session-b")
            .unwrap();

        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!((g1, g2), (1, 1));
        assert_eq!(c.state(), (1, true, 1));
    }

    #[test]
    fn a_changed_variable_loads_a_new_generation_and_evicts_the_old_entry() {
        let c = Counters::new();
        let mut slot = None;
        let (old, g1) = c.load(&mut slot, key(Some("/a"), None), "a").unwrap();
        let (new, g2) = c
            .load(&mut slot, key(Some("/a"), Some("/hf")), "b")
            .unwrap();

        assert!(!Arc::ptr_eq(&old, &new));
        assert_eq!((g1, g2), (1, 2));
        assert_eq!(slot.as_ref().unwrap().0, key(Some("/a"), Some("/hf")));
        // The evicted session stays alive for holders that still have it.
        assert_eq!(old.as_str(), "a");
        assert_eq!(Arc::strong_count(&old), 1);

        // Switching back is a new load too: only one entry is cached.
        let (_, g3) = c.load(&mut slot, key(Some("/a"), None), "c").unwrap();
        assert_eq!(g3, 3);
        assert_eq!(c.state(), (3, true, 3));
    }

    #[test]
    fn set_but_empty_is_a_different_key_from_unset() {
        // fastembed treats `FASTEMBED_CACHE_DIR=""` as set (an empty cache dir), so it
        // must not reuse a session loaded with the variable unset.
        let c = Counters::new();
        let mut slot = None;
        c.load(&mut slot, key(None, None), "default-dir").unwrap();
        let (_, g) = c.load(&mut slot, key(Some(""), None), "empty-dir").unwrap();
        assert_eq!(g, 2);
    }

    #[test]
    fn a_failed_first_load_changes_nothing_and_the_next_attempt_succeeds() {
        let c = Counters::new();
        let mut slot = None;
        let err = c.fail(&mut slot, key(None, None)).unwrap_err();

        assert!(err.to_string().contains("model files missing"));
        assert!(slot.is_none());
        assert_eq!(c.state(), (0, false, 1), "no generation, not loaded");

        let (value, generation) = c.load(&mut slot, key(None, None), "ok").unwrap();
        assert_eq!((value.as_str(), generation), ("ok", 1));
        assert_eq!(c.state(), (1, true, 2));
    }

    #[test]
    fn a_failed_load_under_new_variables_keeps_the_existing_session() {
        let c = Counters::new();
        let mut slot = None;
        let (kept, _) = c.load(&mut slot, key(Some("/good"), None), "good").unwrap();
        assert!(c.fail(&mut slot, key(Some("/bad"), None)).is_err());

        assert_eq!(
            c.state(),
            (1, true, 2),
            "loaded stays true, generation unchanged"
        );
        let (again, g) = c
            .load(&mut slot, key(Some("/good"), None), "unused")
            .unwrap();
        assert!(Arc::ptr_eq(&kept, &again));
        assert_eq!(g, 1);
        assert_eq!(c.state().2, 2, "served from the cache");
    }

    #[test]
    fn a_panicking_load_does_not_poison_later_attempts() {
        let cache: Arc<Mutex<CacheSlot<String>>> = Arc::new(Mutex::new(None));
        let counters = Arc::new(Counters::new());

        let (cache2, counters2) = (Arc::clone(&cache), Arc::clone(&counters));
        let joined = std::thread::spawn(move || {
            let mut guard = lock_cache(&cache2);
            let _ = get_or_load(
                &mut guard,
                key(None, None),
                &counters2.generations,
                &counters2.loaded,
                || -> Result<Arc<String>> { panic!("simulated ONNX Runtime panic") },
            );
        })
        .join();
        assert!(joined.is_err(), "the loader panicked");
        assert!(cache.is_poisoned());

        let mut guard = lock_cache(&cache);
        assert!(guard.is_none(), "the slot was never written");
        assert_eq!(counters.state(), (0, false, 0));
        let (value, generation) = counters.load(&mut guard, key(None, None), "ok").unwrap();
        assert_eq!((value.as_str(), generation), ("ok", 1));
    }
}
