use crate::panic_guard::catch_panic;
use crate::quality::{
    AdmissionMode, ContradictionMode, ScoringConfig, FOLLOW_THRESHOLD, HINT_THRESHOLD,
    STRICT_FOLLOW_THRESHOLD, STRICT_HINT_THRESHOLD,
};
use crate::{store::Memory, Memoire};
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

pyo3::create_exception!(memoire_engine, MemoireError, PyException);

#[pyclass(name = "Memory")]
#[derive(Clone)]
pub struct PyMemory {
    #[pyo3(get)]
    pub id: i64,
    #[pyo3(get)]
    pub content: String,
    #[pyo3(get)]
    pub score: f32,
    #[pyo3(get)]
    pub trust: f32,
    #[pyo3(get)]
    pub trust_variance: f64,
    #[pyo3(get)]
    pub trust_samples: i64,
    #[pyo3(get)]
    pub trust_last_session_id: Option<String>,
    #[pyo3(get)]
    pub effective_weight: f32,
    #[pyo3(get)]
    pub reinforcement_count: i64,
    #[pyo3(get)]
    pub ingestion_driver: String,
    #[pyo3(get)]
    pub uncertainty: f32,
    #[pyo3(get)]
    pub state: String,
    /// `"follow"`, `"hint"`, `"trial"` (unverified), `"hidden"` or `"plain"`.
    #[pyo3(get)]
    pub exposure: String,
    #[pyo3(get)]
    pub created_at: i64,
    #[pyo3(get)]
    pub last_used_at: Option<i64>,
}

#[pymethods]
impl PyMemory {
    fn __repr__(&self) -> String {
        let preview = crate::text::preview(&self.content, 60);
        format!(
            "Memory(id={}, score={:.3}, trust={:.3}, uncertainty={:.3}, state={:?}, exposure={:?}, content={:?})",
            self.id, self.score, self.trust, self.uncertainty, self.state, self.exposure, preview
        )
    }
}

fn py_memory(m: Memory) -> PyMemory {
    PyMemory {
        id: m.id,
        content: m.content,
        score: m.score,
        trust: m.trust,
        trust_variance: m.trust_variance,
        trust_samples: m.trust_samples,
        trust_last_session_id: m.trust_last_session_id,
        effective_weight: m.effective_weight,
        reinforcement_count: m.reinforcement_count,
        ingestion_driver: m.ingestion_driver,
        uncertainty: m.uncertainty,
        state: m.state,
        exposure: m.exposure,
        created_at: m.created_at,
        last_used_at: m.last_used_at,
    }
}

#[pyclass(name = "RecallAttribution")]
#[derive(Clone)]
pub struct PyRecallAttribution {
    #[pyo3(get)]
    pub memory: PyMemory,
    #[pyo3(get)]
    pub semantic_score: f32,
    #[pyo3(get)]
    pub trust: f32,
    #[pyo3(get)]
    pub uncertainty: f32,
    #[pyo3(get)]
    pub effective_weight: f32,
    #[pyo3(get)]
    pub rank_score: f32,
    #[pyo3(get)]
    pub reasons: Vec<String>,
}

#[pyclass(name = "Memoire")]
pub struct PyMemoire {
    /// Wrapped in Arc<Mutex> so the Python object is safe to share across
    /// threads and concurrent calls block instead of panicking. Always access
    /// it through [`PyMemoire::with_inner`].
    inner: Arc<Mutex<Memoire>>,
}

fn db_err(e: impl ToString) -> PyErr {
    PyErr::new::<MemoireError, _>(e.to_string())
}

fn panic_err(what: &str, msg: String) -> PyErr {
    PyErr::new::<MemoireError, _>(format!("internal error: panic in {what}: {msg}"))
}

/// Stringify an engine error inside a closure that runs with the GIL released.
///
/// Such closures must not build a `PyErr` (or any other Python object): that needs the
/// GIL. They return plain Rust errors, and [`Failure::into_py_err`] converts them once
/// the GIL has been re-acquired.
fn err_msg(e: impl ToString) -> String {
    e.to_string()
}

/// Why a native call failed, as plain data that is safe to build without the GIL.
enum Failure {
    /// An error returned by the engine.
    Engine(String),
    /// A Rust panic caught while the call ran.
    Panic { what: &'static str, msg: String },
    /// An earlier panic poisoned the instance's lock.
    Poisoned,
}

impl Failure {
    /// Build the Python exception. Call only with the GIL held.
    fn into_py_err(self) -> PyErr {
        match self {
            Failure::Engine(msg) => db_err(msg),
            Failure::Panic { what, msg } => panic_err(what, msg),
            Failure::Poisoned => {
                db_err("Memoire instance is unusable: an earlier internal panic poisoned its lock")
            }
        }
    }
}

impl PyMemoire {
    /// Release the GIL, lock the inner `Memoire` and run `f` on it, converting a Rust
    /// panic into `MemoireError`.
    ///
    /// **GIL.** Embedding, SQLite and HNSW work can take seconds. Holding the GIL for
    /// that long freezes every other Python thread, including an `asyncio` event loop in
    /// the same process, so the whole call runs inside `Python::allow_threads`. The
    /// closure and its result therefore cannot touch Python objects: `f` returns a plain
    /// `Result<T, String>`, `T` is plain Rust data, and the Python exception and any
    /// Python-visible wrapper (`PyMemory`, ...) are built by the caller only after the
    /// GIL is back.
    ///
    /// **Lock order.** The mutex is taken *inside* the released section. Taking it while
    /// still holding the GIL would deadlock two threads: one would wait for the mutex
    /// with the GIL held, while the mutex holder needs the GIL to finish its call.
    /// Concurrent calls on one instance still run one at a time, as before, but a waiting
    /// call no longer blocks other Python threads.
    ///
    /// **Panics.** The panic is caught while the guard is still held, so the guard is
    /// dropped normally and the mutex is not poisoned. Without this, PyO3
    /// would still stop the panic at the Python boundary, but as a
    /// `PanicException` (a `BaseException`, not caught by `except Exception`)
    /// and the poisoned lock would fail every later call on the instance.
    /// State that `f` had half-updated is not rolled back; locks inside
    /// `Memoire` held at the panic point stay poisoned and later calls report
    /// an error.
    fn with_inner<T: Send>(
        &self,
        py: Python<'_>,
        what: &'static str,
        f: impl FnOnce(&mut Memoire) -> Result<T, String> + Send,
    ) -> PyResult<T> {
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || -> Result<T, Failure> {
            let mut guard = inner.lock().map_err(|_| Failure::Poisoned)?;
            match catch_panic(|| f(&mut guard)) {
                Ok(Ok(value)) => Ok(value),
                Ok(Err(msg)) => Err(Failure::Engine(msg)),
                Err(msg) => Err(Failure::Panic { what, msg }),
            }
        })
        .map_err(Failure::into_py_err)
    }
}

#[pymethods]
impl PyMemoire {
    #[new]
    #[pyo3(signature = (
        db_path = "./memoire.db",
        namespace = "default",
        admission = None,
        contradiction = None,
        trial_cap = None,
        quality_gate_threshold = None,
        trial_min_cos = None,
        verified_min_cos = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        db_path: &str,
        namespace: &str,
        admission: Option<&str>,
        contradiction: Option<&str>,
        trial_cap: Option<usize>,
        quality_gate_threshold: Option<f32>,
        trial_min_cos: Option<f32>,
        verified_min_cos: Option<f32>,
    ) -> PyResult<Self> {
        // Validate options before the (expensive) store/embedder is built.
        let mut config = ScoringConfig::default();
        if let Some(name) = admission {
            config.admission = AdmissionMode::parse(name).ok_or_else(|| {
                MemoireError::new_err(format!(
                    "unknown admission mode {name:?} (expected \"admit_all\" or \"quality_gate\")"
                ))
            })?;
        }
        if let Some(name) = contradiction {
            config.contradiction_mode = ContradictionMode::parse(name).ok_or_else(|| {
                MemoireError::new_err(format!(
                    "unknown contradiction mode {name:?} (expected \"off\", \"legacy\" or \"nli\")"
                ))
            })?;
        }
        if let Some(cap) = trial_cap {
            config.trial_cap = cap;
        }
        if let Some(threshold) = quality_gate_threshold {
            if !(0.0..=1.0).contains(&threshold) {
                return Err(MemoireError::new_err(format!(
                    "quality_gate_threshold must be a number in [0.0, 1.0], got {threshold}"
                )));
            }
            config.quality_gate_threshold = threshold;
        }
        for (name, value, slot) in [
            ("trial_min_cos", trial_min_cos, &mut config.trial_min_cos),
            (
                "verified_min_cos",
                verified_min_cos,
                &mut config.verified_min_cos,
            ),
        ] {
            if let Some(floor) = value {
                if !(0.0..=1.0).contains(&floor) {
                    return Err(MemoireError::new_err(format!(
                        "{name} must be a number in [0.0, 1.0], got {floor}"
                    )));
                }
                *slot = floor;
            }
        }
        // Opening loads the embedding model (and may download it), so the GIL is released.
        // Opening can also panic (e.g. ONNX Runtime / model initialisation), and
        // there is no lock to protect yet, so catch it here too.
        let built = py
            .allow_threads(|| -> Result<Memoire, Failure> {
                let opened = catch_panic(|| {
                    if db_path == ":memory:" {
                        Memoire::in_memory_ns(namespace)
                    } else {
                        Memoire::new_ns(db_path, namespace)
                    }
                })
                .map_err(|msg| Failure::Panic {
                    what: "Memoire::new",
                    msg,
                })?;
                opened
                    .map(|memoire| memoire.with_scoring_config(config))
                    .map_err(|e| Failure::Engine(e.to_string()))
            })
            .map_err(Failure::into_py_err)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(built)),
        })
    }

    fn remember(&self, py: Python<'_>, content: &str) -> PyResult<usize> {
        self.with_inner(py, "remember", |m| {
            m.remember(content).map(|ids| ids.len()).map_err(err_msg)
        })
    }

    /// Like `remember`, but returns the row ids that were actually inserted.
    /// The list is shorter than the chunk count (possibly empty) when a chunk is
    /// an exact duplicate of an existing memory or is rejected at ingestion.
    fn remember_ids(&self, py: Python<'_>, content: &str) -> PyResult<Vec<i64>> {
        self.with_inner(py, "remember_ids", |m| m.remember(content).map_err(err_msg))
    }

    /// `include_hidden=True` also returns hidden rows (`shadow`, `probationary`,
    /// `quarantined`) and skips the trial cap; the default returns live rows only.
    #[pyo3(signature = (query, top_k, include_hidden = false))]
    fn recall(
        &self,
        py: Python<'_>,
        query: &str,
        top_k: usize,
        include_hidden: bool,
    ) -> PyResult<Vec<PyMemory>> {
        let memories = self.with_inner(py, "recall", |m| {
            m.recall_with_options(query, top_k, include_hidden)
                .map_err(err_msg)
        })?;
        Ok(memories.into_iter().map(py_memory).collect())
    }

    /// Plain cosine top-k over every stored memory: no trust, no state filter, no
    /// trial cap, no database writes. The baseline for evaluation.
    fn recall_plain(&self, py: Python<'_>, query: &str, top_k: usize) -> PyResult<Vec<PyMemory>> {
        let memories = self.with_inner(py, "recall_plain", |m| {
            m.recall_plain(query, top_k).map_err(err_msg)
        })?;
        Ok(memories.into_iter().map(py_memory).collect())
    }

    #[pyo3(signature = (query, top_k, mmr_lambda = 0.5))]
    fn recall_mmr(
        &self,
        py: Python<'_>,
        query: &str,
        top_k: usize,
        mmr_lambda: f32,
    ) -> PyResult<Vec<PyMemory>> {
        let memories = self.with_inner(py, "recall_mmr", |m| {
            m.recall_mmr(query, top_k, mmr_lambda).map_err(err_msg)
        })?;
        Ok(memories.into_iter().map(py_memory).collect())
    }

    fn recall_reranked(
        &self,
        py: Python<'_>,
        query: &str,
        top_k: usize,
    ) -> PyResult<Vec<PyMemory>> {
        let memories = self.with_inner(py, "recall_reranked", |m| {
            m.recall_reranked(query, top_k).map_err(err_msg)
        })?;
        Ok(memories.into_iter().map(py_memory).collect())
    }

    #[pyo3(signature = (query, top_k, include_hidden = false))]
    fn recall_explained(
        &self,
        py: Python<'_>,
        query: &str,
        top_k: usize,
        include_hidden: bool,
    ) -> PyResult<Vec<PyRecallAttribution>> {
        let attributions = self.with_inner(py, "recall_explained", |m| {
            m.recall_explained_with_options(query, top_k, include_hidden)
                .map_err(err_msg)
        })?;
        Ok(attributions
            .into_iter()
            .map(|a| PyRecallAttribution {
                memory: py_memory(a.memory),
                semantic_score: a.semantic_score,
                trust: a.trust,
                uncertainty: a.uncertainty,
                effective_weight: a.effective_weight,
                rank_score: a.rank_score,
                reasons: a.reasons,
            })
            .collect())
    }

    fn recompute_prototypes(&self, py: Python<'_>) -> PyResult<()> {
        self.with_inner(py, "recompute_prototypes", |m| {
            m.recompute_prototypes().map_err(err_msg)
        })
    }

    fn forget(&self, py: Python<'_>, memory_id: i64) -> PyResult<bool> {
        self.with_inner(py, "forget", |m| m.forget(memory_id).map_err(err_msg))
    }

    fn count(&self, py: Python<'_>) -> PyResult<i64> {
        self.with_inner(py, "count", |m| m.count().map_err(err_msg))
    }

    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.with_inner(py, "clear", |m| m.clear().map_err(err_msg))
    }

    fn export_namespace(&self, py: Python<'_>) -> PyResult<String> {
        self.with_inner(py, "export_namespace", |m| {
            let value = m.export_namespace().map_err(err_msg)?;
            serde_json::to_string(&value).map_err(err_msg)
        })
    }

    /// Export non-archived memories including quarantined rows and `failure_count`.
    /// Not a full database backup (excludes archived/superseded history,
    /// `feedback_events`, `prototype_checkpoints`, and internal/decay/session fields).
    fn export_namespace_full(&self, py: Python<'_>) -> PyResult<String> {
        self.with_inner(py, "export_namespace_full", |m| {
            let value = m.export_namespace_full().map_err(err_msg)?;
            serde_json::to_string(&value).map_err(err_msg)
        })
    }

    /// `preserve_trust=False` (default) imports content only; `True` restores the
    /// snapshot's trust metadata within bounds. See `memoire::ImportTrust`.
    #[pyo3(signature = (snapshot_str, preserve_trust = false))]
    fn import_namespace(
        &self,
        py: Python<'_>,
        snapshot_str: &str,
        preserve_trust: bool,
    ) -> PyResult<usize> {
        // A snapshot can be large: parse it without the GIL, and before taking the lock.
        let snapshot: serde_json::Value = py
            .allow_threads(|| serde_json::from_str(snapshot_str))
            .map_err(db_err)?;
        let policy = if preserve_trust {
            crate::ImportTrust::PreserveBounded
        } else {
            crate::ImportTrust::Reset
        };
        self.with_inner(py, "import_namespace", |m| {
            m.import_namespace_with(&snapshot, policy).map_err(err_msg)
        })
    }

    fn resolve_contradictions(&self, py: Python<'_>, memory_id: i64) -> PyResult<bool> {
        self.with_inner(py, "resolve_contradictions", |m| {
            let report = m
                .resolve_contradictions_detailed(memory_id)
                .map_err(err_msg)?;
            Ok(report.memory_exists && report.skipped_reason.is_none())
        })
    }

    fn resolve_contradictions_detailed(&self, py: Python<'_>, memory_id: i64) -> PyResult<String> {
        self.with_inner(py, "resolve_contradictions_detailed", |m| {
            let report = m
                .resolve_contradictions_detailed(memory_id)
                .map_err(err_msg)?;
            serde_json::to_string(&report).map_err(err_msg)
        })
    }

    #[pyo3(signature = (memory_id, agent_output, task_succeeded, session_id = None))]
    fn reinforce_if_used(
        &self,
        py: Python<'_>,
        memory_id: i64,
        agent_output: &str,
        task_succeeded: bool,
        session_id: Option<&str>,
    ) -> PyResult<bool> {
        self.with_inner(py, "reinforce_if_used", |m| {
            m.reinforce_if_used_with_session(memory_id, agent_output, task_succeeded, session_id)
                .map_err(err_msg)
        })
    }

    /// Reinforce a memory the agent declared it used, with no text gate. The caller
    /// asserts both the declaration and the task success.
    #[pyo3(signature = (memory_id, session_id = None))]
    fn reinforce_declared(
        &self,
        py: Python<'_>,
        memory_id: i64,
        session_id: Option<&str>,
    ) -> PyResult<bool> {
        self.with_inner(py, "reinforce_declared", |m| {
            m.reinforce_declared(memory_id, session_id).map_err(err_msg)
        })
    }

    /// Operator action: return a quarantined memory to service (clears its failures).
    fn unquarantine(&self, py: Python<'_>, memory_id: i64) -> PyResult<bool> {
        self.with_inner(py, "unquarantine", |m| {
            m.unquarantine(memory_id).map_err(err_msg)
        })
    }

    /// Promote a hidden shadow/probationary memory to the live set.
    fn promote_shadow(&self, py: Python<'_>, memory_id: i64) -> PyResult<bool> {
        self.with_inner(py, "promote_shadow", |m| {
            m.promote_shadow(memory_id).map_err(err_msg)
        })
    }

    /// Penalize memories behind a failed outcome. `failure_severity` is a gate: any
    /// finite value > 0 records one failure, <= 0 / NaN / inf records none. `event_id`
    /// (optional) makes the call idempotent per (memory, event_id); `None` or blank
    /// means no cross-call deduplication.
    #[pyo3(signature = (memory_ids, failure_severity, event_id = None))]
    fn penalize_if_used(
        &self,
        py: Python<'_>,
        memory_ids: Vec<i64>,
        failure_severity: f32,
        event_id: Option<&str>,
    ) -> PyResult<String> {
        self.with_inner(py, "penalize_if_used", |m| {
            let outcomes = m
                .penalize_if_used_with_event(&memory_ids, failure_severity, event_id)
                .map_err(err_msg)?;
            serde_json::to_string(&outcomes).map_err(err_msg)
        })
    }

    /// Spawn the background maintenance task.
    fn start_background_maintenance(
        &self,
        py: Python<'_>,
        interval_secs: u64,
        threshold: u32,
    ) -> PyResult<()> {
        self.with_inner(py, "start_background_maintenance", |m| {
            m.start_background_maintenance(interval_secs, threshold);
            Ok(())
        })
    }
}

/// Diagnostic, not a stable API: how many default ONNX sessions this process has loaded
/// (0 = none). Every `Memoire(...)` uses the process-wide default embedder, so handles
/// built while this stays at 1 share one session. Lock-free; never loads the model.
#[pyfunction]
fn _default_embedder_generation() -> u64 {
    crate::embedder::default_embedder_generation()
}

#[pymodule]
fn memoire_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMemoire>()?;
    m.add_function(wrap_pyfunction!(_default_embedder_generation, m)?)?;
    m.add_class::<PyMemory>()?;
    m.add_class::<PyRecallAttribution>()?;
    m.add("MemoireError", m.py().get_type_bound::<MemoireError>())?;
    // Trust thresholds: Rust owns them; Python MemoryPolicy and the MCP server read these.
    m.add("FOLLOW_THRESHOLD", FOLLOW_THRESHOLD)?;
    m.add("HINT_THRESHOLD", HINT_THRESHOLD)?;
    m.add("STRICT_FOLLOW_THRESHOLD", STRICT_FOLLOW_THRESHOLD)?;
    m.add("STRICT_HINT_THRESHOLD", STRICT_HINT_THRESHOLD)?;
    Ok(())
}
