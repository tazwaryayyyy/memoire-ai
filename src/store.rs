use r2d2::Pool;
use r2d2_sqlite::SqliteConnectionManager;
use rusqlite::{params, Connection, OptionalExtension, Transaction, TransactionBehavior};
use serde::Serialize;

use std::collections::hash_map::RandomState;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use crate::error::{MemoireError, Result};
use crate::quality::{
    compute_gravity_radius, cosine_similarity, decayed_trust, derive_live_state, detect_polarity,
    effective_weight, is_live_state, now_ts, posterior_trust, recency_bonus, should_supersede,
    token_containment, trust_uncertainty, ContradictionMode, NliChecker, NliLabel, NliSource,
    OnnxNliChecker, Polarity, QualityMeta, ScoringConfig, FOLLOW_THRESHOLD, POLICY_TRUST_EPS,
};

/// Structured result of contradiction resolution (fixes `#121`, Bug N12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConflictResolutionReport {
    pub memory_exists: bool,
    pub skipped_reason: Option<String>,
    pub pairs_evaluated: usize,
    pub confirmed_conflicts: usize,
    pub quarantined_ids: Vec<i64>,
    pub superseded_ids: Vec<i64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Memory {
    pub id: i64,
    pub content: String,
    pub score: f32,
    pub trust: f32,
    pub trust_variance: f64,
    pub trust_samples: i64,
    pub trust_last_session_id: Option<String>,
    pub effective_weight: f32,
    pub reinforcement_count: i64,
    pub ingestion_driver: String,
    /// Uncertainty âˆˆ [0, 1]: high when little reinforcement or when the memory
    /// has been both reinforced and penalized (oscillation). Agents may use this
    /// to modulate how strongly they act on a recall result.
    pub uncertainty: f32,
    pub state: String,
    /// How this memory is being offered: `"follow"` (the returned, time-decayed `trust`
    /// is >= 0.70, the same test the Python `MemoryPolicy` applies), `"hint"` (has
    /// feedback evidence, trust below follow), `"trial"` (no feedback yet: unverified),
    /// `"hidden"` (shadow / probationary / quarantined, only returned when hidden rows
    /// are requested) or `"plain"` (returned by `search_plain`).
    ///
    /// Because trust decays toward 0.5 as feedback ages, a memory can drop from
    /// `"follow"` to `"hint"` with no new feedback while its `state` stays `"active"`
    /// (`state` is derived from the raw counts and does not decay).
    pub exposure: String,
    pub created_at: i64,
    pub last_used_at: Option<i64>,
}

/// Trust and uncertainty delta produced by a single call to `penalize_if_used`.
#[derive(Debug, Clone, Serialize)]
pub struct PenaltyOutcome {
    pub id: i64,
    pub trust_before: f32,
    pub trust_after: f32,
    /// Uncertainty of this memory after the penalty, âˆˆ [0, 1].
    /// Increases as failure_count rises relative to reinforcement_count.
    pub uncertainty_after: f32,
}

pub struct Store {
    pool: Pool<SqliteConnectionManager>,
    /// Shared between clones so a cloned `Store` (e.g. the background
    /// maintenance handle) mutates the same cache/HNSW/fingerprint state.
    inner: Arc<RwLock<StoreInner>>,
    /// A dedicated connection for file-backed stores. `PRAGMA data_version` is
    /// connection-local: using one stable monitor avoids the false invalidations
    /// (and missed changes) that result from sampling arbitrary r2d2 handles.
    /// File-backed writes also use this connection (see `with_write_connection`), so
    /// its data-version only changes for writes from another connection/process. The
    /// one exception, `resolve_contradictions_for_id`, re-baselines through
    /// `after_unmonitored_write`.
    coherence: Arc<Mutex<CoherenceState>>,
    pub config: ScoringConfig,
    /// Namespace this store instance is scoped to. All reads/writes are filtered
    /// by this value. Defaults to `"default"`. Set via `Store::open_ns()`.
    pub namespace: String,
    nli_checker: NliChecker,
}

impl Clone for Store {
    /// Cheap handle clone: shares the connection pool **and** the in-memory
    /// cache (`StoreInner`) with the original. Mutations through any clone
    /// (insert, forget, `maintenance_pass`) are visible to all of them.
    fn clone(&self) -> Self {
        Self {
            pool: self.pool.clone(),
            inner: Arc::clone(&self.inner),
            coherence: Arc::clone(&self.coherence),
            config: self.config.clone(),
            namespace: self.namespace.clone(),
            nli_checker: self.nli_checker.clone(),
        }
    }
}
/// âœ… FIX #5 â€” In-memory HNSW embedding point wrapper.
///
/// Wraps a 384-dim embedding vector. Implements `instant_distance::Point`
/// using L2 distance. For L2-normalised fastembed vectors:
///   ||a âˆ’ b||Â² = 2Â·(1 âˆ’ cosine) â†’ closer L2 = higher cosine.
#[derive(Clone)]
pub struct EmbeddingPoint(pub Vec<f32>);

impl instant_distance::Point for EmbeddingPoint {
    fn distance(&self, other: &Self) -> f32 {
        self.0
            .iter()
            .zip(other.0.iter())
            .map(|(a, b)| {
                let d = a - b;
                d * d
            })
            .sum::<f32>()
            .sqrt()
    }
}

/// In-memory search state protected by `Store::inner`.
///
/// SQLite connections live in `Store::pool`, so readers and writers do not
/// serialize through one `rusqlite::Connection`.
struct StoreInner {
    /// In-memory cache of (sqlite_id, embedding) for all live memories.
    /// Populated lazily on the first `max_similarity` or `search` call so that
    /// startup cost is O(fingerprint count) not O(embedding count).
    embedding_cache: Vec<(i64, Vec<f32>)>,
    /// True once the full embedding cache has been loaded from SQLite.
    /// Inserts update the cache only when this is true; otherwise they write
    /// to SQLite and let the lazy load pick them up.
    embedding_cache_loaded: bool,
    /// Ids in `embedding_cache` whose `store_state` is not live (shadow, probationary,
    /// quarantined). Candidate selection skips them unless hidden rows are requested, so
    /// hidden memories can never crowd live ones out of the top-k cosine candidates.
    /// Only meaningful while `embedding_cache_loaded` is true.
    hidden: HashSet<i64>,
    /// Ids in `embedding_cache` that carry feedback evidence (`s + f >= 1`). Candidate
    /// selection pools them separately from unverified rows, so unverified rows that
    /// happen to be closer in cosine can never crowd evidence-bearing memories out of the
    /// candidate set before the trial cap runs. Only meaningful while
    /// `embedding_cache_loaded` is true.
    verified: HashSet<i64>,
    /// O(1) fingerprint lookup â€” avoids a SQLite round-trip per insert.
    fingerprints: HashSet<String>,
    /// `false` after an observed external write. The next duplicate check reloads
    /// the namespace's fingerprints from SQLite before relying on this set.
    fingerprints_loaded: bool,
    /// Approximate nearest-neighbour index. Rebuilt lazily when dirty.
    hnsw: Option<instant_distance::HnswMap<EmbeddingPoint, i64>>,
    /// True after any insert or archive â€” triggers a lazy HNSW rebuild.
    hnsw_dirty: bool,
}

/// State owned by the one stable coherence connection. `monitor` is absent for
/// `:memory:` stores, whose private SQLite database cannot be shared by OS
/// processes and therefore needs no cross-process invalidation.
struct CoherenceState {
    monitor: Option<Connection>,
    data_version: i64,
}

impl StoreInner {
    /// Load all embeddings from SQLite into the in-memory cache if not yet loaded.
    /// Fingerprints are loaded eagerly at construction; embeddings are deferred here
    /// to keep startup cost proportional to fingerprint count (small strings) rather
    /// than embedding count (1536 bytes Ã— N).
    fn ensure_embedding_cache(&mut self, conn: &Connection, namespace: &str) -> Result<()> {
        if self.embedding_cache_loaded {
            return Ok(());
        }
        let mut stmt = conn.prepare(
            "SELECT id, embedding, store_state, reinforcement_count + failure_count
             FROM memories
             WHERE namespace = ?1 AND archived = 0 AND superseded_by IS NULL",
        )?;
        for (id, blob, state, evidence) in stmt
            .query_map(rusqlite::params![namespace], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, Vec<u8>>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            })?
            .flatten()
        {
            if let Some(emb) = blob_to_vec(&blob) {
                self.embedding_cache.push((id, emb));
                if !is_live_state(&state) {
                    self.hidden.insert(id);
                }
                if evidence > 0 {
                    self.verified.insert(id);
                }
            }
        }
        self.embedding_cache_loaded = true;
        self.hnsw_dirty = !self.embedding_cache.is_empty();
        log::debug!(
            "embedding cache loaded: {} vectors (ns={})",
            self.embedding_cache.len(),
            namespace
        );
        Ok(())
    }

    fn remove_from_cache(&mut self, id: i64) {
        if self.embedding_cache_loaded {
            self.embedding_cache.retain(|(cid, _)| *cid != id);
            self.hidden.remove(&id);
            self.verified.remove(&id);
            self.hnsw_dirty = true;
        }
    }

    /// Record whether a cached memory is hidden (non-live state).
    fn set_hidden(&mut self, id: i64, hidden: bool) {
        if hidden {
            self.hidden.insert(id);
        } else {
            self.hidden.remove(&id);
        }
    }
}

/// Largest `reinforcement_count` accepted from an imported snapshot. A sanity
/// bound against absurd values, not a claim about how much trust is deserved.
pub const IMPORT_MAX_REINFORCEMENT: i64 = 1_000;

/// Validated, clamped per-memory metadata for [`crate::ImportTrust::PreserveBounded`].
///
/// Every bound is enforced in [`Self::from_raw`] so no write path can persist
/// out-of-range values. `quarantined_in_snapshot` can only restrict visibility
/// (forcing `"quarantined"`); snapshot claims of `"active"` or `"trial"` are
/// never accepted to elevate trust or bypass admission gating.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ImportedMetadata {
    pub trust_ema: Option<f32>,
    pub reinforcement_count: i64,
    pub failure_count: i64,
    pub importance_base: f32,
    pub confidence: f32,
    pub created_at: Option<i64>,
    pub quarantined_in_snapshot: bool,
}

impl ImportedMetadata {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_raw(
        trust_ema: Option<f32>,
        reinforcement_count: i64,
        failure_count: i64,
        importance_base: f32,
        confidence: f32,
        created_at: Option<i64>,
        quarantined_in_snapshot: bool,
        now: i64,
    ) -> Self {
        let unit = |v: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.5
            }
        };
        Self {
            trust_ema: trust_ema
                .filter(|t| t.is_finite())
                .map(|t| t.clamp(0.0, 1.0)),
            reinforcement_count: reinforcement_count.clamp(0, IMPORT_MAX_REINFORCEMENT),
            failure_count: failure_count.clamp(0, IMPORT_MAX_REINFORCEMENT),
            importance_base: unit(importance_base),
            confidence: unit(confidence),
            created_at: created_at.map(|c| c.clamp(0, now)),
            quarantined_in_snapshot,
        }
    }

    pub(crate) fn has_evidence(&self) -> bool {
        self.reinforcement_count > 0 || self.failure_count > 0
    }
}

/// Derive the `store_state` for a row receiving validated imported metadata.
///
/// - `"rejected"` stays `"rejected"` (never resurrect).
/// - `"quarantined"` stays `"quarantined"` (never clear quarantine on import/update).
/// - If counts imply quarantine or `quarantined_in_snapshot` is true, transition
///   `"trial"`, `"active"`, `"shadow"`, and `"probationary"` to `"quarantined"`.
/// - Live rows (`"trial"`, `"active"`) follow `derive_live_state(rc, fc)`.
/// - Hidden `"shadow"` / `"probationary"` rows stay put unless quarantined (never
///   silently promoted without corroboration or operator action).
pub(crate) fn resolve_imported_state(
    current_state: &str,
    reinforcement_count: i64,
    failure_count: i64,
    quarantined_in_snapshot: bool,
) -> &'static str {
    if current_state == "rejected" {
        return "rejected";
    }
    if current_state == "quarantined" {
        return "quarantined";
    }
    let derived = derive_live_state(reinforcement_count, failure_count);
    if derived == "quarantined" || quarantined_in_snapshot {
        return "quarantined";
    }
    if is_live_state(current_state) {
        derived
    } else if current_state == "shadow" {
        "shadow"
    } else if current_state == "probationary" {
        "probationary"
    } else {
        "shadow"
    }
}

/// Cosine at or above which two chunks count as restatements of one another when
/// corroborating a hidden `shadow` row (see `Store::corroborate_shadow`).
pub const NEAR_DUPLICATE_COSINE: f32 = 0.92;

/// Cosine similarity between agent output and memory above which text attribution is
/// considered satisfied without lexical overlap.
const COSINE_ATTRIBUTION_THRESHOLD: f32 = 0.75;

// Indexes on columns that older databases lack (`claim_key`, `store_state`, `archived`,
// `superseded_by`, `namespace`) are NOT created here: on a pre-v2 table this batch runs
// before `ensure_quality_columns` has added those columns, and the `CREATE INDEX` would
// fail. `ensure_quality_columns` creates them once the columns exist, for new and old
// databases alike.
const SCHEMA: &str = "
    CREATE TABLE IF NOT EXISTS memories (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        namespace   TEXT    NOT NULL DEFAULT 'default',
        content     TEXT    NOT NULL,
        embedding   BLOB    NOT NULL,
        created_at  INTEGER NOT NULL DEFAULT (strftime('%s', 'now')),
        importance_base REAL NOT NULL DEFAULT 0.5,
        confidence REAL NOT NULL DEFAULT 0.5 CHECK(confidence BETWEEN 0.0 AND 1.0),
        novelty REAL NOT NULL DEFAULT 0.5 CHECK(novelty BETWEEN 0.0 AND 1.0),
        actionability REAL NOT NULL DEFAULT 0.5,
        evidence REAL NOT NULL DEFAULT 0.5,
        consequence REAL NOT NULL DEFAULT 0.5,
        reusability REAL NOT NULL DEFAULT 0.5,
        source_kind TEXT NOT NULL DEFAULT 'agent',
        store_state TEXT NOT NULL DEFAULT 'active',
        reinforcement_count INTEGER NOT NULL DEFAULT 0,
        last_accessed_at INTEGER,
        superseded_by INTEGER,
        contradiction_group TEXT,
        archived INTEGER NOT NULL DEFAULT 0 CHECK(archived IN (0, 1)),
        effective_weight REAL NOT NULL DEFAULT 1.0,
        fingerprint TEXT NOT NULL DEFAULT '',
        claim_key TEXT,
        claim_value TEXT,
        failure_count INTEGER NOT NULL DEFAULT 0,
        trust_ema     REAL CHECK(trust_ema IS NULL OR trust_ema BETWEEN 0.0 AND 1.0),
        trust_variance REAL NOT NULL DEFAULT 0.0,
        trust_samples INTEGER NOT NULL DEFAULT 0,
        trust_last_session_id TEXT,
        ingestion_driver TEXT,
        last_used_at  INTEGER,
        archived_at   INTEGER
    );
    CREATE INDEX IF NOT EXISTS idx_memories_created_at
        ON memories (created_at DESC);
";

pub fn vec_to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

pub fn blob_to_vec(blob: &[u8]) -> Option<Vec<f32>> {
    let (chunks, rem) = blob.as_chunks::<4>();
    if !rem.is_empty() {
        return None;
    }
    Some(chunks.iter().copied().map(f32::from_le_bytes).collect())
}

/// Load only fingerprints at startup â€” O(n Ã— 64 bytes) instead of O(n Ã— 1536 bytes).
/// Embedding vectors are loaded lazily on the first search via `StoreInner::ensure_embedding_cache`.
fn load_fingerprints_from_db(conn: &Connection, namespace: &str) -> Result<HashSet<String>> {
    let mut stmt = conn.prepare(
        "SELECT fingerprint FROM memories
         WHERE namespace = ?1 AND archived = 0 AND superseded_by IS NULL AND fingerprint != ''",
    )?;
    let fingerprints: HashSet<String> = stmt
        .query_map(rusqlite::params![namespace], |r| r.get::<_, String>(0))?
        .filter_map(|r| r.ok())
        .collect();
    Ok(fingerprints)
}

/// Whether a live row of `namespace` carries fingerprint `fp`. "Live" matches
/// `load_fingerprints_from_db` (`archived = 0 AND superseded_by IS NULL`), so after a
/// delete or archive the in-memory dedup set drops `fp` exactly when this is `false`.
fn fingerprint_still_live(conn: &Connection, namespace: &str, fp: &str) -> Result<bool> {
    Ok(conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM memories
                       WHERE namespace = ?1 AND fingerprint = ?2
                         AND archived = 0 AND superseded_by IS NULL)",
        params![namespace, fp],
        |r| r.get(0),
    )?)
}

/// Attempts `with_write_connection` makes before it reports `SQLITE_BUSY`. Each
/// attempt already waits up to `busy_timeout` inside SQLite.
const MAX_WRITE_ATTEMPTS: u32 = 3;

/// `SQLITE_BUSY`: another connection holds a lock this one needs.
fn is_busy(error: &MemoireError) -> bool {
    matches!(
        error,
        MemoireError::Database(rusqlite::Error::SqliteFailure(e, _))
            if e.code == rusqlite::ErrorCode::DatabaseBusy
    )
}

/// Pause after failed attempt number `attempt` (1-based): 50 ms doubling, plus up to
/// as much again of jitter so that competing writers do not retry in step.
fn busy_backoff(attempt: u32) -> Duration {
    let base = 50_u64 << (attempt - 1);
    // `RandomState` is randomly keyed per instance; enough for jitter without a new
    // dependency.
    let jitter = RandomState::new().build_hasher().finish() % base;
    Duration::from_millis(base + jitter)
}

/// Rebuild the HNSW index from the current in-memory embedding cache.
fn rebuild_hnsw(inner: &mut StoreInner) {
    if inner.embedding_cache.is_empty() {
        inner.hnsw = None;
        inner.hnsw_dirty = false;
        return;
    }
    let (points, ids): (Vec<EmbeddingPoint>, Vec<i64>) = inner
        .embedding_cache
        .iter()
        .map(|(id, emb)| (EmbeddingPoint(emb.clone()), *id))
        .unzip();
    let n = points.len();
    let hnsw = instant_distance::Builder::default().build(points, ids);
    inner.hnsw = Some(hnsw);
    inner.hnsw_dirty = false;
    log::debug!("hnsw rebuilt: {} points", n);
}

fn search_candidates_read(
    inner: &StoreInner,
    query_vec: &[f32],
    top_k: usize,
    config: &ScoringConfig,
    include_hidden: bool,
) -> Vec<(i64, f32)> {
    let visible = |id: &i64| include_hidden || !inner.hidden.contains(id);
    let pool_size = top_k * 2;

    // Evidence-bearing pool: exact scan of the (small) verified set, so closer
    // unverified rows cannot crowd these out of the candidates.
    let mut pool: Vec<(i64, f32)> = inner
        .embedding_cache
        .iter()
        .filter(|(id, _)| inner.verified.contains(id) && visible(id))
        .map(|(id, emb)| (*id, cosine_similarity(query_vec, emb)))
        .collect();
    pool.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    pool.truncate(pool_size);

    // Unverified pool: ANN above the HNSW threshold, otherwise a linear scan.
    let unverified = |id: &i64| visible(id) && !inner.verified.contains(id);
    if inner.embedding_cache.len() >= config.hnsw_threshold {
        if let Some(hnsw) = &inner.hnsw {
            let query_point = EmbeddingPoint(query_vec.to_vec());
            let mut search = instant_distance::Search::default();
            let results: Vec<(i64, f32)> = hnsw
                .search(&query_point, &mut search)
                .map(|item| {
                    let dist = item.distance;
                    let id = *item.value;
                    let sim = (1.0_f32 - dist * dist / 2.0).clamp(0.0, 1.0);
                    (id, sim)
                })
                .filter(|(id, _)| unverified(id))
                .take(pool_size)
                .collect();
            if !results.is_empty() {
                pool.extend(results);
                return pool;
            }
        }
    }

    let mut rest: Vec<(i64, f32)> = inner
        .embedding_cache
        .iter()
        .filter(|(id, _)| unverified(id))
        .map(|(id, emb)| (*id, cosine_similarity(query_vec, emb)))
        .collect();
    rest.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    rest.truncate(pool_size);
    pool.extend(rest);
    pool
}

/// One ranked search candidate before trial-cap selection.
struct Scored {
    final_score: f32,
    sim: f32,
    trust: f32,
    /// No attributed feedback yet (`reinforcement_count + failure_count == 0`).
    unverified: bool,
    contradiction_group: Option<String>,
    memory: Memory,
}

/// Apply the bounded-trial exposure rule to score-sorted candidates.
///
/// Evidence-bearing memories compete on score once they clear `verified_min_cos` (default
/// 0.0: no floor). Unverified ones (eligible when `sim >= trial_min_cos`) get at most
/// `trial_cap` slots, so feedback can reach them
/// without untested text crowding out verified memories. With no verified candidates
/// the cap alone bounds exposure; with `k == 1` and a verified candidate the verified
/// one always wins. Output is sorted by score, descending.
fn select_with_trial_cap(items: Vec<Scored>, k: usize, cfg: &ScoringConfig) -> Vec<Scored> {
    let (mut verified, mut trial): (Vec<Scored>, Vec<Scored>) =
        items.into_iter().partition(|item| !item.unverified);
    trial.retain(|item| item.sim >= cfg.trial_min_cos);
    verified.retain(|item| item.sim >= cfg.verified_min_cos);

    let max_trial = cfg.trial_cap.min(k);
    let n_trial = if verified.is_empty() {
        trial.len().min(max_trial)
    } else if k < 2 {
        0
    } else {
        trial.len().min(max_trial).min(k - 1)
    };
    let n_verified = verified.len().min(k.saturating_sub(n_trial));
    verified.truncate(n_verified);
    trial.truncate(n_trial);

    let mut out = verified;
    out.extend(trial);
    out.sort_by(|a, b| {
        b.final_score
            .partial_cmp(&a.final_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

/// Decayed posterior trust, regressing toward 0.5 with days since the last feedback.
fn memory_trust(successes: i64, failures: i64, feedback_ts: i64, now: i64, decay_rate: f32) -> f32 {
    let days = ((now - feedback_ts).max(0) as f32) / 86_400.0;
    decayed_trust(posterior_trust(successes, failures), days, decay_rate)
}

/// Offer label for a memory; see `Memory::exposure`.
///
/// `trust` must be the same decayed value that is returned as `Memory::trust` and used
/// for ranking (see [`memory_trust`]), so the label never contradicts the number shown
/// beside it. The comparison matches the Python `MemoryPolicy` (`trust + eps >= bar`).
/// The integer `meets_follow` rule is deliberately not used here: it reads the raw,
/// undecayed counts and only drives the `active` state.
fn exposure_label(state: &str, successes: i64, failures: i64, trust: f32) -> &'static str {
    if !is_live_state(state) {
        "hidden"
    } else if successes.saturating_add(failures) <= 0 {
        "trial"
    } else if f64::from(trust) + POLICY_TRUST_EPS >= FOLLOW_THRESHOLD {
        "follow"
    } else {
        "hint"
    }
}

/// `feedback_events.kind` of a recorded reinforcement (key: the `session_id`).
const FEEDBACK_SUCCESS: &str = "success";
/// `feedback_events.kind` of a recorded penalty (key: the `event_id`).
const FEEDBACK_FAILURE: &str = "failure";

/// Normalise a caller-supplied `session_id` / `event_id`: surrounding whitespace is
/// trimmed and an empty or whitespace-only key counts as absent, so it is never
/// deduplicated (the same rule as `None`).
fn normalize_event_key(key: Option<&str>) -> Option<String> {
    key.map(str::trim)
        .filter(|k| !k.is_empty())
        .map(str::to_owned)
}

/// Durably claim `(namespace, memory_id, kind, key)` inside the caller's transaction.
/// Returns `false` when it was already claimed (a duplicate: the caller must change
/// nothing). `INSERT OR IGNORE` against the UNIQUE constraint makes this atomic.
fn claim_feedback_event(
    tx: &Connection,
    namespace: &str,
    memory_id: i64,
    kind: &str,
    key: &str,
) -> Result<bool> {
    let inserted = tx.execute(
        "INSERT OR IGNORE INTO feedback_events (namespace, memory_id, kind, event_key)
         VALUES (?1, ?2, ?3, ?4)",
        params![namespace, memory_id, kind, key],
    )?;
    Ok(inserted > 0)
}

/// State after feedback: live rows follow their counts, hidden rows stay put.
fn next_state(current: &str, successes: i64, failures: i64) -> String {
    if is_live_state(current) {
        derive_live_state(successes, failures).to_string()
    } else {
        current.to_string()
    }
}

/// Columns shared by the listing queries (`all`, `sample_namespace`, `search_plain`).
struct ListingRow {
    id: i64,
    content: String,
    created_at: i64,
    successes: i64,
    state: String,
    failures: i64,
    last_accessed_at: Option<i64>,
    trust_variance: f64,
    trust_samples: i64,
    trust_last_session_id: Option<String>,
    ingestion_driver: String,
}

fn listing_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ListingRow> {
    Ok(ListingRow {
        id: row.get(0)?,
        content: row.get(1)?,
        created_at: row.get(2)?,
        successes: row.get(3)?,
        state: row.get(4)?,
        failures: row.get(5)?,
        last_accessed_at: row.get(6)?,
        trust_variance: row.get(7)?,
        trust_samples: row.get(8)?,
        trust_last_session_id: row.get(9)?,
        ingestion_driver: row
            .get::<_, Option<String>>(10)?
            .unwrap_or_else(|| "Unknown".to_string()),
    })
}

fn listing_memory(row: ListingRow, now: i64, decay_rate: f32) -> Memory {
    let trust = memory_trust(
        row.successes,
        row.failures,
        row.last_accessed_at.unwrap_or(row.created_at),
        now,
        decay_rate,
    );
    let exposure = exposure_label(&row.state, row.successes, row.failures, trust);
    Memory {
        id: row.id,
        content: row.content,
        score: 1.0,
        trust,
        trust_variance: row.trust_variance,
        trust_samples: row.trust_samples,
        trust_last_session_id: row.trust_last_session_id,
        effective_weight: 0.5,
        reinforcement_count: row.successes,
        ingestion_driver: row.ingestion_driver,
        uncertainty: trust_uncertainty(row.successes, row.failures),
        state: row.state,
        exposure: exposure.to_string(),
        created_at: row.created_at,
        last_used_at: None,
    }
}

impl Store {
    fn write_lock(&self) -> Result<std::sync::RwLockWriteGuard<'_, StoreInner>> {
        self.inner.write().map_err(|_| MemoireError::LockPoisoned)
    }

    fn read_lock(&self) -> Result<std::sync::RwLockReadGuard<'_, StoreInner>> {
        self.inner.read().map_err(|_| MemoireError::LockPoisoned)
    }

    fn coherence_lock(&self) -> Result<std::sync::MutexGuard<'_, CoherenceState>> {
        self.coherence
            .lock()
            .map_err(|_| MemoireError::LockPoisoned)
    }

    fn data_version(conn: &Connection) -> Result<i64> {
        Ok(conn.query_row("PRAGMA data_version", [], |row| row.get(0))?)
    }

    /// Drop every SQLite-derived in-memory value. The caller must arrange a lazy
    /// reload before using it again. This intentionally includes fingerprints: a
    /// stale duplicate set is as unsafe as a stale vector cache.
    fn invalidate_cached_state(&self) -> Result<()> {
        let mut inner = self.write_lock()?;
        inner.embedding_cache.clear();
        inner.embedding_cache_loaded = false;
        inner.hidden.clear();
        inner.verified.clear();
        inner.fingerprints.clear();
        inner.fingerprints_loaded = false;
        inner.hnsw = None;
        inner.hnsw_dirty = false;
        Ok(())
    }

    /// Observe a stable connection's `data_version` before a public operation.
    /// SQLite advances that value only when *another* connection commits. File
    /// stores perform their writes through the same stable connection (see
    /// `with_write_connection`), therefore a changed value is unambiguously an
    /// external write: another OS process, another Store in this process, or a
    /// deliberate raw-SQL connection.
    ///
    /// The invalidation happens before the coherence lock is released. Lazy loaders
    /// hold that lock too, so no reload can sit between the new baseline and the
    /// invalidation, and no concurrent operation can pass this check (baseline already
    /// moved) and then read the caches that are about to be dropped.
    fn refresh_external_state(&self) -> Result<()> {
        let mut guard = self.coherence_lock()?;
        let coherence = &mut *guard;
        let Some(monitor) = coherence.monitor.as_ref() else {
            return Ok(());
        };
        let observed = Self::data_version(monitor)?;
        if observed != coherence.data_version {
            coherence.data_version = observed;
            self.invalidate_cached_state()?;
        }
        Ok(())
    }

    /// Execute one write and patch the in-memory caches to match it.
    ///
    /// File-backed stores run `operation` on the dedicated monitor connection while
    /// holding the coherence lock, and run `apply` under that same lock. Cache patches
    /// are therefore applied in commit order, and they can never interleave with a lazy
    /// reload (loaders take the coherence lock as well): a reload either ran before the
    /// commit and is patched, or runs after `apply` and already contains the row. If
    /// another connection committed before or while `operation` ran (`data_version`
    /// moved), the caches are dropped instead of patched and reload lazily on next use.
    /// An error from `operation` drops them too, so a partly applied write can never
    /// leave the caches describing a state that SQLite does not hold.
    ///
    /// SQLite's write lock is not fair: a connection sleeping in its busy handler can
    /// lose the lock to back-to-back writers until `busy_timeout` expires. When
    /// `operation` fails with `SQLITE_BUSY` and left no transaction open, it is run
    /// again, up to [`MAX_WRITE_ATTEMPTS`] attempts, with a jittered pause in between.
    /// The coherence lock is released during the pause, and every attempt re-checks
    /// `data_version`. No other error is retried. In the worst case a caller therefore
    /// blocks for `MAX_WRITE_ATTEMPTS * busy_timeout` before it sees the error.
    ///
    /// `:memory:` stores have no monitor and are never invalidated: their single pooled
    /// connection serializes writers, and `apply` runs before that connection is
    /// released, again so patches follow commit order.
    ///
    /// `operation` must be atomic (one statement or one transaction): a retry runs it
    /// again from the start, and a `:memory:` cache is never rebuilt from SQLite.
    fn with_write_connection<T>(
        &self,
        mut operation: impl FnMut(&mut Connection) -> Result<T>,
        apply: impl FnOnce(&mut StoreInner, &T),
    ) -> Result<T> {
        let mut attempt = 1;
        loop {
            let mut guard = self.coherence_lock()?;
            let coherence = &mut *guard;
            let Some(monitor) = coherence.monitor.as_mut() else {
                drop(guard);
                let mut conn = self.pool.get()?;
                let value = operation(&mut conn)?;
                apply(&mut *self.write_lock()?, &value);
                return Ok(value);
            };
            let observed = Self::data_version(monitor)?;
            if observed != coherence.data_version {
                coherence.data_version = observed;
                self.invalidate_cached_state()?;
            }
            let result = operation(monitor);
            // Autocommit means no transaction survived the failure, so nothing of this
            // attempt can still be committed later.
            let rolled_back = monitor.is_autocommit();
            let after = match Self::data_version(monitor) {
                Ok(after) => after,
                Err(e) => {
                    self.invalidate_cached_state()?;
                    return Err(e);
                }
            };
            coherence.data_version = after;
            match result {
                Ok(value) if after == observed => {
                    apply(&mut *self.write_lock()?, &value);
                    return Ok(value);
                }
                Ok(value) => {
                    // An external commit landed while `operation` ran: patching would
                    // mix two snapshots. Drop everything; the next read reloads.
                    self.invalidate_cached_state()?;
                    return Ok(value);
                }
                Err(e) => {
                    self.invalidate_cached_state()?;
                    if attempt >= MAX_WRITE_ATTEMPTS || !rolled_back || !is_busy(&e) {
                        return Err(e);
                    }
                    log::debug!("write attempt {attempt} hit SQLITE_BUSY, retrying: {e}");
                }
            }
            drop(guard);
            std::thread::sleep(busy_backoff(attempt));
            attempt += 1;
        }
    }

    /// Reload the dedup set after an invalidation. The query runs under the coherence
    /// lock and the inner write lock: a set read *before* a concurrent invalidation (or
    /// before a committed-but-not-yet-applied insert) can therefore never be published
    /// afterwards as `fingerprints_loaded = true`, which nothing would ever correct.
    fn ensure_fingerprints(&self, conn: &Connection) -> Result<()> {
        {
            let inner = self.read_lock()?;
            if inner.fingerprints_loaded {
                return Ok(());
            }
        }
        let _coherence = self.coherence_lock()?;
        let mut inner = self.write_lock()?;
        if !inner.fingerprints_loaded {
            inner.fingerprints = load_fingerprints_from_db(conn, &self.namespace)?;
            inner.fingerprints_loaded = true;
        }
        Ok(())
    }

    /// Re-baseline after a pooled write that bypasses `with_write_connection`
    /// (`resolve_contradictions_for_id`, whose read-heavy NLI scan runs on the pool).
    /// The new baseline and the invalidation happen under one coherence-lock hold:
    /// loaders take that lock, so no reload can capture a pre-commit snapshot between
    /// the two and then be trusted against a baseline that already counts that commit.
    fn after_unmonitored_write(&self) -> Result<()> {
        let mut guard = self.coherence_lock()?;
        let coherence = &mut *guard;
        let Some(monitor) = coherence.monitor.as_ref() else {
            return Ok(());
        };
        coherence.data_version = Self::data_version(monitor)?;
        self.invalidate_cached_state()?;
        Ok(())
    }

    /// Load the in-memory embedding cache (embeddings, hidden and verified sets) if it has
    /// not been loaded yet. Never builds the HNSW index, so callers that only scan the
    /// cache (`max_similarity`, `corroborate_shadow`, `search_plain`) cannot trigger the
    /// rebuild that `hnsw_dirty` forces after every insert.
    ///
    /// Returns `false` when the namespace has no cached embeddings.
    fn ensure_embedding_cache(&self, conn: &Connection) -> Result<bool> {
        {
            let inner = self.read_lock()?;
            if inner.embedding_cache_loaded {
                return Ok(!inner.embedding_cache.is_empty());
            }
        }
        // Writers patch the caches under the coherence lock (`with_write_connection`), so
        // holding it here means a reload can neither miss a committed-but-unpatched row
        // nor be followed by a patch that pushes a row this reload already read.
        let _coherence = self.coherence_lock()?;
        let mut inner = self.write_lock()?;
        inner.ensure_embedding_cache(conn, &self.namespace)?;
        Ok(!inner.embedding_cache.is_empty())
    }

    /// [`Store::ensure_embedding_cache`] plus a (re)built HNSW index when the cache is at
    /// or above `hnsw_threshold` and the index is missing or dirty. Only the HNSW-backed
    /// `search_filtered` needs this.
    fn prepare_hnsw(&self, conn: &Connection) -> Result<bool> {
        loop {
            {
                let inner = self.read_lock()?;
                if inner.embedding_cache_loaded {
                    if inner.embedding_cache.is_empty() {
                        return Ok(false);
                    }
                    let hnsw_ready = inner.embedding_cache.len() < self.config.hnsw_threshold
                        || (!inner.hnsw_dirty && inner.hnsw.is_some());
                    if hnsw_ready {
                        return Ok(true);
                    }
                }
            }
            if !self.ensure_embedding_cache(conn)? {
                return Ok(false);
            }
            // The rebuild only reads `embedding_cache`, so it needs the inner write lock
            // but not the coherence lock (writers stay unblocked while it runs).
            let mut inner = self.write_lock()?;
            if !inner.embedding_cache_loaded {
                continue; // invalidated after the load: reload rather than build on nothing
            }
            if inner.embedding_cache.is_empty() {
                return Ok(false);
            }
            if inner.embedding_cache.len() >= self.config.hnsw_threshold
                && (inner.hnsw_dirty || inner.hnsw.is_none())
            {
                rebuild_hnsw(&mut inner);
            }
            return Ok(true);
        }
    }

    /// Run `read` against a loaded embedding cache (`with_hnsw` also prepares the HNSW
    /// index; only `search_filtered` needs it). Returns `None` when this namespace has
    /// no cached embeddings. Another thread may invalidate the cache between the load
    /// and the read lock; the loop then reloads instead of reading an empty, unloaded
    /// cache, which would silently report "no memories".
    fn read_loaded_cache<R>(
        &self,
        conn: &Connection,
        with_hnsw: bool,
        read: impl FnOnce(&StoreInner) -> R,
    ) -> Result<Option<R>> {
        loop {
            let ready = if with_hnsw {
                self.prepare_hnsw(conn)?
            } else {
                self.ensure_embedding_cache(conn)?
            };
            if !ready {
                return Ok(None);
            }
            let inner = self.read_lock()?;
            if inner.embedding_cache_loaded {
                if inner.embedding_cache.is_empty() {
                    return Ok(None);
                }
                return Ok(Some(read(&inner)));
            }
        }
    }

    fn pooled_file_manager(path: &str) -> SqliteConnectionManager {
        SqliteConnectionManager::file(path).with_init(|conn| {
            // `busy_timeout` first, so the WAL switch waits for a competing opener instead of
            // failing at once. `journal_mode=WAL` cannot run inside a transaction, so it
            // stays here rather than in the startup transaction of `init_schema`.
            conn.execute_batch(
                "PRAGMA busy_timeout=15000;
                 PRAGMA journal_mode=WAL;
                 PRAGMA foreign_keys=ON;",
            )
        })
    }

    /// Create or upgrade the schema on a freshly opened connection.
    ///
    /// Phase 1 -- `SCHEMA`, `ensure_quality_columns` and the v2 step -- runs in one
    /// `BEGIN IMMEDIATE` transaction. Openers of the same file are serialized, the
    /// `user_version` read happens under the write lock (a second opener sees the first
    /// one's result instead of repeating it), and a failure rolls back every column,
    /// index and table instead of leaving a half-upgraded file. `PRAGMA journal_mode=WAL`
    /// cannot run inside a transaction, so it stays in `pooled_file_manager`.
    ///
    /// Phase 2 -- v3 and v4 -- is deliberately outside that transaction:
    /// `migrations/v3.sql` and `migrations/v4.sql` already carry their own
    /// `BEGIN IMMEDIATE ... COMMIT`, and SQLite does not nest transactions.
    fn init_schema(conn: &Connection) -> Result<()> {
        let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
        tx.execute_batch(SCHEMA)?;
        Self::ensure_quality_columns(&tx)?;
        let current_version: i64 = tx.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if current_version < 2 {
            let needs_v2_columns = !Self::memories_has_columns(
                &tx,
                &[
                    "trust_variance",
                    "trust_samples",
                    "trust_last_session_id",
                    "ingestion_driver",
                ],
            )?;
            if needs_v2_columns {
                tx.execute_batch(include_str!("../migrations/v2.sql"))?;
            } else {
                tx.execute_batch("PRAGMA user_version = 2;")?;
                tx.execute_batch(
                    "CREATE TABLE IF NOT EXISTS prototype_checkpoints (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        namespace TEXT NOT NULL DEFAULT 'default',
                        created_at INTEGER NOT NULL DEFAULT (strftime('%s','now')),
                        reinforcements_at_update INTEGER NOT NULL,
                        actionability_centroid BLOB NOT NULL,
                        consequence_centroid BLOB NOT NULL,
                        reusability_centroid BLOB NOT NULL
                    );",
                )?;
            }
        }
        tx.commit()?;
        Self::migrate_to_v3(conn)?;
        Self::migrate_to_v4(conn)?;
        Ok(())
    }

    fn pooled_memory_manager() -> SqliteConnectionManager {
        SqliteConnectionManager::memory().with_init(|conn| {
            conn.execute_batch(
                "PRAGMA busy_timeout=5000;
                 PRAGMA foreign_keys=ON;",
            )
        })
    }

    pub fn open(path: &str) -> Result<Self> {
        Self::open_ns(path, "default")
    }

    /// Open a store scoped to `namespace`. All reads/writes are isolated to that namespace.
    /// Multiple agents sharing one SQLite file use different namespaces for hard isolation.
    pub fn open_ns(path: &str, namespace: &str) -> Result<Self> {
        Self::open_ns_with_config(path, namespace, ScoringConfig::default())
    }

    pub fn open_with_config(path: &str, config: ScoringConfig) -> Result<Self> {
        Self::open_ns_with_config(path, "default", config)
    }

    pub fn open_ns_with_config(path: &str, namespace: &str, config: ScoringConfig) -> Result<Self> {
        let manager = Self::pooled_file_manager(path);
        // min_idle(0): connections are opened only when a caller asks for one. With
        // min_idle(1), r2d2 re-establishes the idle minimum on its own worker thread after
        // every checkout that empties the pool: a speculative open that races the opener's
        // schema transaction, other openers' rollback->WAL switch, and test teardown
        // (logged as `ERROR r2d2 unable to open database file` once a temp dir is gone).
        // On demand, the requesting caller waits for (and r2d2 retries) the open instead.
        let pool = Pool::builder()
            .max_size(20)
            .min_idle(Some(0))
            .build(manager)?;
        let conn = pool.get()?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if path != ":memory:" {
                if let Ok(metadata) = std::fs::metadata(path) {
                    let mut perms = metadata.permissions();
                    if perms.mode() & 0o777 != 0o600 {
                        perms.set_mode(0o600);
                        let _ = std::fs::set_permissions(path, perms);
                    }
                }
            }
        }

        Self::init_schema(&conn)?;
        let monitor = Connection::open(path)?;
        monitor.execute_batch(
            "PRAGMA busy_timeout=15000;
             PRAGMA journal_mode=WAL;
             PRAGMA foreign_keys=ON;",
        )?;
        let before_fingerprints = Self::data_version(&monitor)?;
        let mut fingerprints = load_fingerprints_from_db(&conn, namespace)?;
        let mut data_version = Self::data_version(&monitor)?;
        // Do not publish an eager duplicate cache assembled across an external
        // commit. Reload once under the newer version; a later commit is caught
        // by the first public operation.
        if data_version != before_fingerprints {
            fingerprints = load_fingerprints_from_db(&conn, namespace)?;
            data_version = Self::data_version(&monitor)?;
        }
        log::debug!(
            "SQLite store opened at {path} ns={namespace}; {} fingerprints loaded (embeddings deferred)",
            fingerprints.len()
        );
        Ok(Self {
            pool,
            inner: Arc::new(RwLock::new(StoreInner {
                embedding_cache: Vec::new(),
                embedding_cache_loaded: false,
                hidden: HashSet::new(),
                verified: HashSet::new(),
                fingerprints,
                fingerprints_loaded: true,
                hnsw: None,
                hnsw_dirty: false,
            })),
            coherence: Arc::new(Mutex::new(CoherenceState {
                monitor: Some(monitor),
                data_version,
            })),
            config,
            namespace: namespace.to_string(),
            nli_checker: NliChecker::new(),
        })
    }

    pub fn in_memory() -> Result<Self> {
        Self::in_memory_with_config(ScoringConfig::default())
    }

    pub fn in_memory_ns(namespace: &str) -> Result<Self> {
        Self::in_memory_ns_with_config(namespace, ScoringConfig::default())
    }

    pub fn in_memory_with_config(config: ScoringConfig) -> Result<Self> {
        Self::in_memory_ns_with_config("default", config)
    }

    pub fn in_memory_ns_with_config(namespace: &str, config: ScoringConfig) -> Result<Self> {
        let manager = Self::pooled_memory_manager();
        let pool = Pool::builder().max_size(1).build(manager)?;
        let conn = pool.get()?;
        Self::init_schema(&conn)?;
        drop(conn);
        Ok(Self {
            pool,
            inner: Arc::new(RwLock::new(StoreInner {
                embedding_cache: Vec::new(),
                // In-memory store starts empty â€” no deferred load needed.
                embedding_cache_loaded: true,
                hidden: HashSet::new(),
                verified: HashSet::new(),
                fingerprints: HashSet::new(),
                fingerprints_loaded: true,
                hnsw: None,
                hnsw_dirty: false,
            })),
            coherence: Arc::new(Mutex::new(CoherenceState {
                monitor: None,
                data_version: 0,
            })),
            config,
            namespace: namespace.to_string(),
            nli_checker: NliChecker::new(),
        })
    }

    pub fn insert(&self, content: &str, embedding: &[f32]) -> Result<i64> {
        let meta = QualityMeta::default_active(content);
        self.insert_with_quality(content, embedding, &meta)
    }

    /// Text-attributed reinforcement.
    ///
    /// A success counts only when the agent output demonstrably used the memory:
    /// the memory's distinctive tokens are contained in the output at
    /// `config.containment_threshold` (asymmetric containment, so long outputs are not
    /// penalised), or `output_embedding` has cosine >= 0.75 with the memory. For
    /// callers that know which memories the agent used, see [`Self::reinforce_declared`].
    ///
    /// Returns `Ok(false)` when the task failed, the id is unknown to this namespace,
    /// the memory is quarantined, attribution fails, or `session_id` equals the
    /// memory's last reinforcing session (one vote per memory per session).
    pub fn reinforce_if_used(
        &self,
        memory_id: i64,
        agent_output: &str,
        task_succeeded: bool,
        output_embedding: Option<&[f32]>,
        session_id: Option<&str>,
    ) -> Result<bool> {
        self.refresh_external_state()?;
        if !task_succeeded {
            return Ok(false);
        }

        let row = {
            let conn = self.pool.get()?;
            conn.query_row(
                "SELECT content, embedding FROM memories WHERE id = ?1 AND namespace = ?2",
                params![memory_id, self.namespace],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?)),
            )
            .optional()?
        };
        let Some((content, embedding_blob)) = row else {
            return Ok(false);
        };

        let text_attributed =
            token_containment(&content, agent_output) >= self.config.containment_threshold;
        let cosine_attributed = match (output_embedding, blob_to_vec(&embedding_blob)) {
            (Some(out), Some(mem)) => cosine_similarity(out, &mem) >= COSINE_ATTRIBUTION_THRESHOLD,
            _ => false,
        };
        if !(text_attributed || cosine_attributed) {
            return Ok(false);
        }
        self.apply_success(memory_id, session_id)
    }

    /// Reinforcement with no text gate: the caller asserts that the agent declared it
    /// used this memory and that the task succeeded. Same namespace, quarantine and
    /// one-vote-per-session rules as [`Self::reinforce_if_used`]: a given non-blank
    /// `session_id` counts at most once per memory, however many other sessions voted in
    /// between. `None` or a blank `session_id` is never deduplicated.
    pub fn reinforce_declared(&self, memory_id: i64, session_id: Option<&str>) -> Result<bool> {
        self.apply_success(memory_id, session_id)
    }

    /// Record one attributed success in a single immediate transaction: the read of
    /// the counts, the state transition and the write cannot interleave with another
    /// writer. A non-blank `session_id` is claimed durably in `feedback_events`, so a
    /// repeat from the same session is refused even after other sessions voted.
    fn apply_success(&self, memory_id: i64, session_id: Option<&str>) -> Result<bool> {
        let key = normalize_event_key(session_id);
        let outcome = self.with_write_connection(
            |conn| {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                let row = tx
                    .query_row(
                        "SELECT reinforcement_count, failure_count, store_state
                 FROM memories
                 WHERE id = ?1 AND namespace = ?2 AND archived = 0",
                        params![memory_id, self.namespace],
                        |r| {
                            Ok((
                                r.get::<_, i64>(0)?,
                                r.get::<_, i64>(1)?,
                                r.get::<_, String>(2)?,
                            ))
                        },
                    )
                    .optional()?;
                let Some((successes, failures, state)) = row else {
                    return Ok((false, None));
                };
                if state == "quarantined" {
                    return Ok((false, None));
                }
                if let Some(k) = key.as_deref() {
                    // Nothing has been written yet, so returning drops the transaction cleanly.
                    if !claim_feedback_event(&tx, &self.namespace, memory_id, FEEDBACK_SUCCESS, k)?
                    {
                        return Ok((false, None));
                    }
                }

                let successes = successes.saturating_add(1);
                let new_state = next_state(&state, successes, failures);
                tx.execute(
                    "UPDATE memories
             SET reinforcement_count = ?1,
                 store_state = ?2,
                 trust_samples = trust_samples + 1,
                 trust_last_session_id = ?3,
                 last_accessed_at = ?4
             WHERE id = ?5 AND namespace = ?6",
                    params![
                        successes,
                        new_state,
                        key,
                        now_ts(),
                        memory_id,
                        self.namespace
                    ],
                )?;
                tx.commit()?;
                Ok((true, Some((state, new_state))))
            },
            |inner, outcome| {
                if let Some((state, new_state)) = &outcome.1 {
                    if inner.embedding_cache_loaded {
                        inner.verified.insert(memory_id);
                        if is_live_state(state) != is_live_state(new_state) {
                            inner.set_hidden(memory_id, !is_live_state(new_state));
                        }
                    }
                }
            },
        )?;
        Ok(outcome.0)
    }

    /// Record one attributed failure for each id that exists in this namespace and is
    /// not already quarantined. Unknown or foreign ids are skipped, not errors; every
    /// database error is returned. All ids are processed in one immediate transaction.
    ///
    /// Only the failure evidence changes: ingest-time `importance_base`, `confidence`
    /// and the success count are left untouched.
    ///
    /// `failure_severity` is a gate, not a weight: any finite value `> 0` records
    /// exactly one failure, and a value `<= 0` (or NaN / infinite) records nothing and
    /// returns a no-change outcome. Fractional evidence weights would need REAL
    /// counters and are not supported in `0.1.x`.
    ///
    /// Repeated ids within one call count once. This is the same as
    /// [`Self::penalize_if_used_with_event`] with no `event_id`.
    pub fn penalize_if_used(
        &self,
        memory_ids: &[i64],
        failure_severity: f32,
    ) -> Result<Vec<PenaltyOutcome>> {
        self.penalize_if_used_with_event(memory_ids, failure_severity, None)
    }

    /// [`Self::penalize_if_used`] with an optional idempotency key.
    ///
    /// A non-blank `event_id` is claimed durably per `(memory, event_id)`: replaying the
    /// same event (a retry, a duplicate delivery) records no second failure, and the
    /// already-penalized ids are skipped, like unknown or quarantined ids. With `None`
    /// or a blank `event_id` there is no cross-call deduplication, so separate calls
    /// each count (only repeated ids inside one call collapse). Pass a key that
    /// identifies one *outcome*, never a per-process or per-conversation id: reusing one
    /// key across distinct failures would silently cap a memory at one failure.
    pub fn penalize_if_used_with_event(
        &self,
        memory_ids: &[i64],
        failure_severity: f32,
        event_id: Option<&str>,
    ) -> Result<Vec<PenaltyOutcome>> {
        self.refresh_external_state()?;
        if memory_ids.is_empty() {
            return Ok(vec![]);
        }
        // `NaN <= 0.0` is false, so a plain `severity <= 0.0` test used to let NaN count
        // as a failure; non-finite values now record nothing, like 0.
        let counts_as_failure = failure_severity.is_finite() && failure_severity > 0.0;
        let key = normalize_event_key(event_id);
        let mut seen: HashSet<i64> = HashSet::with_capacity(memory_ids.len());
        let unique_ids: Vec<i64> = memory_ids
            .iter()
            .copied()
            .filter(|id| seen.insert(*id))
            .collect();
        let (outcomes, _, _) = self.with_write_connection(
            |conn| {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                let now = now_ts();
                let mut outcomes = Vec::with_capacity(unique_ids.len());
                let mut visibility_changes: Vec<(i64, bool)> = Vec::new();
                let mut penalized_ids: Vec<i64> = Vec::new();
                for &id in &unique_ids {
                    let row = tx
                        .query_row(
                            "SELECT reinforcement_count, failure_count, store_state
                     FROM memories
                     WHERE id = ?1 AND namespace = ?2 AND archived = 0",
                            params![id, self.namespace],
                            |r| {
                                Ok((
                                    r.get::<_, i64>(0)?,
                                    r.get::<_, i64>(1)?,
                                    r.get::<_, String>(2)?,
                                ))
                            },
                        )
                        .optional()?;
                    let Some((successes, failures, state)) = row else {
                        continue;
                    };
                    if state == "quarantined" {
                        continue;
                    }

                    let trust_before = posterior_trust(successes, failures);
                    if !counts_as_failure {
                        outcomes.push(PenaltyOutcome {
                            id,
                            trust_before,
                            trust_after: trust_before,
                            uncertainty_after: trust_uncertainty(successes, failures),
                        });
                        continue;
                    }

                    if let Some(k) = key.as_deref() {
                        if !claim_feedback_event(&tx, &self.namespace, id, FEEDBACK_FAILURE, k)? {
                            continue; // this event already penalized this memory
                        }
                    }

                    let failures = failures.saturating_add(1);
                    let new_state = next_state(&state, successes, failures);
                    tx.execute(
                        "UPDATE memories
                 SET failure_count = ?1, store_state = ?2, last_accessed_at = ?3
                 WHERE id = ?4 AND namespace = ?5",
                        params![failures, new_state, now, id, self.namespace],
                    )?;
                    penalized_ids.push(id);
                    if is_live_state(&state) != is_live_state(&new_state) {
                        visibility_changes.push((id, !is_live_state(&new_state)));
                    }
                    outcomes.push(PenaltyOutcome {
                        id,
                        trust_before,
                        trust_after: posterior_trust(successes, failures),
                        uncertainty_after: trust_uncertainty(successes, failures),
                    });
                }
                tx.commit()?;
                Ok((outcomes, penalized_ids, visibility_changes))
            },
            |inner, (_, penalized_ids, visibility_changes)| {
                if inner.embedding_cache_loaded {
                    inner.verified.extend(penalized_ids.iter().copied());
                    for &(id, hidden) in visibility_changes {
                        inner.set_hidden(id, hidden);
                    }
                }
            },
        )?;
        Ok(outcomes)
    }

    /// Operator action: return a quarantined memory to service.
    ///
    /// Clears its failure evidence (the operator has judged it spurious, and keeping it
    /// would re-quarantine the memory on the next failure) and keeps its successes; the
    /// state is re-derived from the remaining counts. Returns `Ok(false)` if the id is
    /// not a quarantined memory of this namespace.
    pub fn unquarantine(&self, id: i64) -> Result<bool> {
        self.refresh_external_state()?;
        let outcome = self.with_write_connection(
            |conn| {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                let row = tx
                    .query_row(
                        "SELECT reinforcement_count FROM memories
                 WHERE id = ?1 AND namespace = ?2 AND archived = 0
                   AND store_state = 'quarantined'",
                        params![id, self.namespace],
                        |r| r.get::<_, i64>(0),
                    )
                    .optional()?;
                let Some(successes) = row else {
                    return Ok(None);
                };
                let new_state = derive_live_state(successes, 0);
                tx.execute(
                    "UPDATE memories
             SET failure_count = 0, store_state = ?1, last_accessed_at = ?2
             WHERE id = ?3 AND namespace = ?4",
                    params![new_state, now_ts(), id, self.namespace],
                )?;
                tx.commit()?;
                Ok(Some((successes, new_state)))
            },
            |inner, outcome| {
                if let Some((successes, _)) = outcome {
                    if inner.embedding_cache_loaded {
                        inner.set_hidden(id, false);
                        if *successes == 0 {
                            inner.verified.remove(&id);
                        }
                    }
                }
            },
        )?;
        Ok(outcome.is_some())
    }

    /// Promote a hidden `shadow` / `probationary` memory to the live set (state
    /// re-derived from its counts). This is the primitive behind corroboration- or
    /// operator-driven promotion; ingest does not call it yet. Returns `Ok(false)` if
    /// the id is not such a memory of this namespace.
    pub fn promote_shadow(&self, id: i64) -> Result<bool> {
        self.refresh_external_state()?;
        let outcome = self.with_write_connection(
            |conn| {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                let row = tx
                    .query_row(
                        "SELECT reinforcement_count, failure_count FROM memories
                 WHERE id = ?1 AND namespace = ?2 AND archived = 0
                   AND store_state IN ('shadow', 'probationary')",
                        params![id, self.namespace],
                        |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)),
                    )
                    .optional()?;
                let Some((successes, failures)) = row else {
                    return Ok(None);
                };
                let new_state = derive_live_state(successes, failures);
                tx.execute(
                    "UPDATE memories SET store_state = ?1 WHERE id = ?2 AND namespace = ?3",
                    params![new_state, id, self.namespace],
                )?;
                tx.commit()?;
                Ok(Some(new_state))
            },
            |inner, outcome| {
                if let Some(new_state) = outcome {
                    if inner.embedding_cache_loaded {
                        inner.set_hidden(id, !is_live_state(new_state));
                    }
                }
            },
        )?;
        Ok(outcome.is_some())
    }

    pub fn insert_with_quality(
        &self,
        content: &str,
        embedding: &[f32],
        quality: &QualityMeta,
    ) -> Result<i64> {
        match self.insert_row(content, embedding, quality, false, None)? {
            Some((id, _)) => Ok(id),
            None => unreachable!("an unconditional insert always yields a row id"),
        }
    }

    /// [`Self::insert_with_quality`], but only when no live row of this namespace
    /// carries `quality.fingerprint` yet; returns `None` for such a duplicate. The check
    /// runs inside the insert's `BEGIN IMMEDIATE` transaction, so two threads or two OS
    /// processes remembering the same text cannot both insert it: the cached
    /// [`Self::fingerprint_exists`] pre-check alone is check-then-act.
    pub(crate) fn insert_with_quality_if_new(
        &self,
        content: &str,
        embedding: &[f32],
        quality: &QualityMeta,
    ) -> Result<Option<i64>> {
        Ok(self
            .insert_row(content, embedding, quality, true, None)?
            .map(|(id, _)| id))
    }

    /// Atomic duplicate-checked insert carrying validated [`ImportedMetadata`].
    /// Writes historical counts, clamped trust/confidence/importance, `created_at`,
    /// and the derived `store_state` in the single `INSERT` transaction, returning
    /// `(id, final_store_state)` so callers can gate follow-up contradiction checks.
    pub(crate) fn insert_with_quality_if_new_imported(
        &self,
        content: &str,
        embedding: &[f32],
        quality: &QualityMeta,
        imported: &ImportedMetadata,
    ) -> Result<Option<(i64, String)>> {
        self.insert_row(content, embedding, quality, true, Some(imported))
    }

    fn insert_row(
        &self,
        content: &str,
        embedding: &[f32],
        quality: &QualityMeta,
        skip_if_duplicate: bool,
        imported: Option<&ImportedMetadata>,
    ) -> Result<Option<(i64, String)>> {
        self.refresh_external_state()?;
        assert!(
            quality.store_state == "active"
                || quality.store_state == "trial"
                || quality.store_state == "shadow"
                || quality.store_state == "quarantined"
                || quality.store_state == "rejected"
                || quality.store_state == "probationary",
            "invalid store_state: {}",
            quality.store_state
        );
        let blob = vec_to_blob(embedding);
        // Clamp trust-related fields to valid ranges before writing so CHECK
        // constraints are never triggered by normal application logic.
        let novelty = quality.novelty.clamp(0.0_f32, 1.0_f32);
        let now_ts_val = now_ts();
        let (
            importance_base,
            confidence,
            store_state,
            reinforcement_count,
            failure_count,
            trust_ema,
            created_at,
        ) = match imported {
            Some(meta) => (
                meta.importance_base,
                meta.confidence,
                resolve_imported_state(
                    &quality.store_state,
                    meta.reinforcement_count,
                    meta.failure_count,
                    meta.quarantined_in_snapshot,
                )
                .to_string(),
                meta.reinforcement_count,
                meta.failure_count,
                meta.trust_ema,
                meta.created_at.unwrap_or(now_ts_val),
            ),
            None => (
                quality.importance_base,
                quality.confidence.clamp(0.0_f32, 1.0_f32),
                // Live rows take the state their feedback counts imply: an admission decision is
                // not evidence, so e.g. a caller-supplied "active" with no reinforcement is `trial`.
                next_state(&quality.store_state, quality.reinforcement_count, 0),
                quality.reinforcement_count,
                0_i64,
                None::<f32>,
                now_ts_val,
            ),
        };
        let has_evidence = reinforcement_count > 0 || failure_count > 0;
        let fingerprint = quality.fingerprint.as_str();
        // A row enters the caches exactly when a cold reload would load it
        // (`archived = 0 AND superseded_by IS NULL`, whatever its state: non-live states
        // go to `hidden`), so warm and freshly reloaded caches always agree.
        let cacheable = quality.archived == 0 && quality.superseded_by.is_none();
        self.with_write_connection(
            |conn| {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                if skip_if_duplicate
                    && !fingerprint.is_empty()
                    && fingerprint_still_live(&tx, &self.namespace, fingerprint)?
                {
                    return Ok(None);
                }
                tx.execute(
                    "INSERT INTO memories (
                namespace, content, embedding, created_at,
                importance_base, confidence, novelty,
                actionability, evidence, consequence, reusability,
                source_kind, store_state, reinforcement_count, failure_count,
                last_accessed_at, superseded_by, contradiction_group,
                archived, effective_weight, fingerprint, claim_key, claim_value,
                trust_ema, trust_variance, trust_samples, trust_last_session_id,
                ingestion_driver, last_used_at
            ) VALUES (
                ?1, ?2, ?3, ?4,
                ?5, ?6, ?7,
                ?8, ?9, ?10, ?11,
                ?12, ?13, ?14, ?15,
                ?16, ?17, ?18,
                ?19, ?20, ?21, ?22, ?23,
                ?24, ?25, ?26, ?27,
                ?28, ?29
            )",
                    params![
                        self.namespace,
                        content,
                        blob,
                        created_at,
                        importance_base,
                        confidence,
                        novelty,
                        quality.actionability,
                        quality.evidence,
                        quality.consequence,
                        quality.reusability,
                        quality.source_kind,
                        store_state,
                        reinforcement_count,
                        failure_count,
                        quality.last_accessed_at,
                        quality.superseded_by,
                        quality.contradiction_group,
                        quality.archived,
                        quality.effective_weight,
                        quality.fingerprint,
                        quality.claim_key,
                        quality.claim_value,
                        trust_ema,
                        0.0,
                        0,
                        None::<String>,
                        None::<String>,
                        now_ts_val,
                    ],
                )?;
                let id = tx.last_insert_rowid();
                tx.commit()?;
                Ok(Some((id, store_state.clone())))
            },
            |inner, inserted| {
                if !cacheable {
                    return;
                }
                if let Some((id, state)) = inserted {
                    // Only patch a loaded cache; an unloaded one picks the row up from
                    // SQLite on its next (coherence-locked) load.
                    if inner.embedding_cache_loaded {
                        inner.embedding_cache.push((*id, embedding.to_vec()));
                        inner.set_hidden(*id, !is_live_state(state));
                        if has_evidence {
                            inner.verified.insert(*id);
                        }
                        inner.hnsw_dirty = true;
                    }
                }
                if !fingerprint.is_empty() {
                    inner.fingerprints.insert(fingerprint.to_string());
                }
            },
        )
    }

    /// Install an ONNX NLI model. Previously a silent no-op (the checker was dropped).
    pub fn set_nli_checker(&mut self, checker: OnnxNliChecker) -> Result<()> {
        self.nli_checker = NliChecker::with_onnx(checker);
        Ok(())
    }

    pub fn max_similarity(&self, query_vec: &[f32]) -> Result<f32> {
        self.refresh_external_state()?;
        let conn = self.pool.get()?;
        let max_sim = self.read_loaded_cache(&conn, false, |inner| {
            inner
                .embedding_cache
                .iter()
                .map(|(_, emb)| cosine_similarity(query_vec, emb))
                .fold(0.0_f32, f32::max)
        })?;
        Ok(max_sim.unwrap_or(0.0))
    }

    pub fn fingerprint_exists(&self, fp: &str) -> Result<bool> {
        self.refresh_external_state()?;
        let conn = self.pool.get()?;
        loop {
            self.ensure_fingerprints(&conn)?;
            let inner = self.read_lock()?;
            // Re-check: an invalidation between the load and this read leaves an empty,
            // unloaded set that would wrongly answer "not a duplicate".
            if inner.fingerprints_loaded {
                return Ok(inner.fingerprints.contains(fp));
            }
        }
    }

    /// Search live memories by similarity.
    ///
    /// Default view: `trial` and `active` rows only, with at most
    /// `config.trial_cap` unverified (`s + f == 0`) rows. With `include_hidden = true`
    /// the hidden states (`shadow`, `probationary`, `quarantined`) are included and the
    /// trial cap is not applied (operator / debugging view).
    ///
    /// Ranking is `0.75 * cos + 0.20 * trust + 0.05 * recency`, where `trust` is the
    /// decayed Beta posterior of the memory's attributed feedback.
    pub fn search(
        &self,
        query_vec: &[f32],
        top_k: usize,
        include_hidden: bool,
    ) -> Result<Vec<Memory>> {
        self.search_filtered(query_vec, top_k, include_hidden, None)
    }

    /// Search returning `(Memory, raw_cosine)` so explanations report pure cosine
    /// similarity without double-counting trust (fixes `#47–#49, #118–#120`, Bug N6).
    pub fn search_with_raw_cos(
        &self,
        query_vec: &[f32],
        top_k: usize,
        include_hidden: bool,
    ) -> Result<Vec<(Memory, f32)>> {
        self.search_filtered_with_cos(query_vec, top_k, include_hidden, None)
    }

    /// [`Store::search`] with an optional `created_at >= min_created_at` filter applied
    /// *before* the trial cap and before `last_used_at` is written, so rows the filter
    /// removes neither occupy a trial slot nor have their usage timestamp bumped.
    fn search_filtered(
        &self,
        query_vec: &[f32],
        top_k: usize,
        include_hidden: bool,
        min_created_at: Option<i64>,
    ) -> Result<Vec<Memory>> {
        Ok(self
            .search_filtered_with_cos(query_vec, top_k, include_hidden, min_created_at)?
            .into_iter()
            .map(|(m, _)| m)
            .collect())
    }

    fn search_filtered_with_cos(
        &self,
        query_vec: &[f32],
        top_k: usize,
        include_hidden: bool,
        min_created_at: Option<i64>,
    ) -> Result<Vec<(Memory, f32)>> {
        self.refresh_external_state()?;
        if top_k == 0 {
            return Ok(vec![]);
        }

        let conn = self.pool.get()?;
        let Some(candidates) = self.read_loaded_cache(&conn, true, |inner| {
            search_candidates_read(inner, query_vec, top_k, &self.config, include_hidden)
        })?
        else {
            return Ok(vec![]);
        };
        if candidates.is_empty() {
            return Ok(vec![]);
        }
        let ns = self.namespace.clone();

        let now: i64 =
            conn.query_row("SELECT CAST(strftime('%s', 'now') AS INTEGER)", [], |r| {
                r.get(0)
            })?;

        let state_filter = if include_hidden {
            "store_state IN ('active', 'trial', 'shadow', 'probationary', 'quarantined')"
        } else {
            "store_state IN ('active', 'trial')"
        };

        // Batch-fetch candidate rows with bound parameters (fixes Bug N11 N+1 loop & Bug N9).
        let sim_by_id: HashMap<i64, f32> = candidates.iter().copied().collect();
        let mut scored: Vec<Scored> = Vec::with_capacity(candidates.len());
        for chunk in candidates.chunks(500) {
            let ph = std::iter::repeat_n("?", chunk.len())
                .collect::<Vec<_>>()
                .join(",");
            let query_str = format!(
                "SELECT id, content, created_at,
                        importance_base, reinforcement_count,
                        store_state, contradiction_group,
                        failure_count, last_accessed_at, last_used_at,
                        trust_variance, trust_samples, trust_last_session_id, ingestion_driver
                 FROM memories
                 WHERE namespace = ?1
                   AND archived = 0
                   AND superseded_by IS NULL
                   AND {state_filter}
                   AND id IN ({ph})"
            );
            let mut sql_params: Vec<rusqlite::types::Value> = Vec::with_capacity(chunk.len() + 1);
            sql_params.push(rusqlite::types::Value::Text(ns.clone()));
            for (cid, _) in chunk {
                sql_params.push(rusqlite::types::Value::Integer(*cid));
            }
            let mut stmt = conn.prepare(&query_str)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(sql_params), |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, f32>(3)?,
                    r.get::<_, i64>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, Option<String>>(6)?,
                    r.get::<_, i64>(7)?,
                    r.get::<_, Option<i64>>(8)?,
                    r.get::<_, Option<i64>>(9)?,
                    r.get::<_, f64>(10)?,
                    r.get::<_, i64>(11)?,
                    r.get::<_, Option<String>>(12)?,
                    r.get::<_, Option<String>>(13)?,
                ))
            })?;
            for row in rows {
                let (
                    id,
                    content,
                    created_at,
                    importance_base,
                    reinforcement_count,
                    store_state,
                    contradiction_group,
                    failure_count,
                    last_accessed_at,
                    last_used_at,
                    trust_variance,
                    trust_samples,
                    trust_last_session_id,
                    ingestion_driver,
                ) = match row {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                if min_created_at.is_some_and(|min| created_at < min) {
                    continue;
                }
                let sim = sim_by_id.get(&id).copied().unwrap_or(0.0);
                let age_days = ((now - created_at).max(0) as f32) / 86_400.0;
                let weight = effective_weight(importance_base, age_days, reinforcement_count);
                let trust = memory_trust(
                    reinforcement_count,
                    failure_count,
                    last_accessed_at.unwrap_or(created_at),
                    now,
                    self.config.decay_rate,
                );
                let final_score = 0.75 * sim + 0.20 * trust + 0.05 * recency_bonus(created_at, now);
                let exposure =
                    exposure_label(&store_state, reinforcement_count, failure_count, trust);

                scored.push(Scored {
                    final_score,
                    sim: sim.clamp(0.0, 1.0),
                    trust,
                    unverified: reinforcement_count.saturating_add(failure_count) <= 0,
                    contradiction_group,
                    memory: Memory {
                        id,
                        content,
                        score: final_score.clamp(0.0, 1.0),
                        trust,
                        trust_variance,
                        trust_samples,
                        trust_last_session_id,
                        effective_weight: weight,
                        reinforcement_count,
                        ingestion_driver: ingestion_driver.unwrap_or_else(|| "Unknown".to_string()),
                        uncertainty: trust_uncertainty(reinforcement_count, failure_count),
                        state: store_state,
                        exposure: exposure.to_string(),
                        created_at,
                        last_used_at,
                    },
                });
            }
        }

        scored.sort_by(|a, b| {
            b.final_score
                .partial_cmp(&a.final_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut group_winner: HashMap<String, usize> = HashMap::new();
        for (idx, item) in scored.iter().enumerate() {
            if let Some(cg) = &item.contradiction_group {
                let entry = group_winner.entry(cg.clone()).or_insert(idx);
                if item.trust > scored[*entry].trust {
                    *entry = idx;
                }
            }
        }
        let weak_groups: HashSet<String> = group_winner
            .iter()
            .filter(|(_, &idx)| scored[idx].trust < 0.4)
            .map(|(cg, _)| cg.clone())
            .collect();

        let eligible: Vec<Scored> = scored
            .into_iter()
            .enumerate()
            .filter(|(idx, item)| match &item.contradiction_group {
                Some(cg) => !weak_groups.contains(cg) && group_winner.get(cg) == Some(idx),
                None => true,
            })
            .map(|(_, item)| item)
            .collect();

        let selected: Vec<Scored> = if include_hidden {
            eligible.into_iter().take(top_k).collect()
        } else {
            select_with_trial_cap(eligible, top_k, &self.config)
        };
        let result: Vec<(Memory, f32)> = selected
            .into_iter()
            .map(|item| (item.memory, item.sim))
            .collect();

        // Return the pooled read handle before the metadata write. In-memory stores
        // have `max_size(1)` and no monitor connection, so
        // `with_write_connection` falls back to `self.pool.get()`; holding
        // `conn` here would block until r2d2's connection timeout.
        drop(conn);

        // Update last_used_at with bound parameters inside one atomic transaction (Bug N9).
        if !result.is_empty() {
            let ids: Vec<i64> = result.iter().map(|(m, _)| m.id).collect();
            self.with_write_connection(
                |write_conn| {
                    let tx =
                        write_conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                    for chunk in ids.chunks(500) {
                        let ph = std::iter::repeat_n("?", chunk.len())
                            .collect::<Vec<_>>()
                            .join(",");
                        let mut sql_params: Vec<rusqlite::types::Value> =
                            Vec::with_capacity(chunk.len() + 2);
                        sql_params.push(rusqlite::types::Value::Integer(now));
                        sql_params.push(rusqlite::types::Value::Text(ns.clone()));
                        for &cid in chunk {
                            sql_params.push(rusqlite::types::Value::Integer(cid));
                        }
                        tx.execute(
                            &format!(
                                "UPDATE memories SET last_used_at = ?1
                                 WHERE namespace = ?2 AND id IN ({ph})"
                            ),
                            rusqlite::params_from_iter(sql_params),
                        )?;
                    }
                    tx.commit()?;
                    Ok(())
                },
                |_, _| {},
            )?;
        }

        Ok(result)
    }

    pub fn search_within_days(
        &self,
        query_vec: &[f32],
        top_k: usize,
        max_age_days: f32,
    ) -> Result<Vec<Memory>> {
        let cutoff_ts = now_ts() - (max_age_days * 86_400.0) as i64;
        // Candidates are the nearest rows overall, so over-fetch to leave room after the
        // age filter; the filter itself runs inside the search, ahead of the trial cap.
        let pool_k = (top_k * 4).max(20);
        let mut pool = self.search_filtered(query_vec, pool_k, false, Some(cutoff_ts))?;
        pool.truncate(top_k);
        Ok(pool)
    }

    /// Corroborate a hidden `shadow` row: if `content` / `embedding` independently
    /// restate one (cosine >= [`NEAR_DUPLICATE_COSINE`], not a contradiction under the
    /// configured `contradiction_mode`), promote that row to the live set and return its
    /// id. The caller then skips inserting a duplicate. Nothing is counted as success
    /// evidence: a restatement is not proof the lesson helps, so `reinforcement_count`
    /// is untouched and the row starts as an unverified `trial`.
    ///
    /// Ids in `exclude` (rows inserted earlier in the same ingest call) are never
    /// promoted, so one call cannot corroborate itself. Exact duplicates are filtered
    /// out earlier by the fingerprint check and never reach this method. Only rows in
    /// state `shadow` qualify, never `quarantined` or `probationary` ones.
    pub fn corroborate_shadow(
        &self,
        content: &str,
        embedding: &[f32],
        exclude: &[i64],
    ) -> Result<Option<i64>> {
        self.refresh_external_state()?;
        let chosen = {
            let conn = self.pool.get()?;
            let Some(mut near) = self.read_loaded_cache(&conn, false, |inner| {
                inner
                    .embedding_cache
                    .iter()
                    .filter(|(id, _)| inner.hidden.contains(id) && !exclude.contains(id))
                    .filter_map(|(id, emb)| {
                        let sim = cosine_similarity(embedding, emb);
                        if sim >= NEAR_DUPLICATE_COSINE {
                            Some((*id, sim, emb.clone()))
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<(i64, f32, Vec<f32>)>>()
            })?
            else {
                return Ok(None);
            };
            near.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let mut chosen = None;
            for (id, _sim, existing_emb) in near {
                let row = conn
                    .query_row(
                        "SELECT content, store_state, claim_value FROM memories
                         WHERE id = ?1 AND namespace = ?2 AND archived = 0
                           AND superseded_by IS NULL",
                        params![id, self.namespace],
                        |r| {
                            Ok((
                                r.get::<_, String>(0)?,
                                r.get::<_, String>(1)?,
                                r.get::<_, Option<String>>(2)?,
                            ))
                        },
                    )
                    .optional()?;
                let Some((existing_content, state, existing_polarity)) = row else {
                    continue;
                };
                if state != "shadow" {
                    continue;
                }
                if self.contradicts(
                    &existing_content,
                    existing_polarity.as_deref(),
                    &existing_emb,
                    content,
                    embedding,
                ) {
                    continue;
                }
                chosen = Some(id);
                break;
            }
            chosen
        };

        match chosen {
            Some(id) if self.promote_shadow(id)? => Ok(Some(id)),
            _ => Ok(None),
        }
    }

    /// Whether `incoming` contradicts `existing` under the configured mode (used to keep
    /// corroboration from promoting a row that the incoming text actually refutes).
    fn contradicts(
        &self,
        existing: &str,
        existing_polarity: Option<&str>,
        existing_emb: &[f32],
        incoming: &str,
        incoming_emb: &[f32],
    ) -> bool {
        match self.config.contradiction_mode {
            ContradictionMode::Off => false,
            ContradictionMode::Nli => {
                self.nli_checker.check(
                    existing,
                    incoming,
                    existing_emb,
                    incoming_emb,
                    self.config.nli_cosine_threshold,
                ) == NliLabel::Contradiction
            }
            ContradictionMode::Legacy => {
                let existing_pol = existing_polarity
                    .map(Polarity::from_stored)
                    .unwrap_or_else(|| detect_polarity(existing));
                existing_pol.opposes(&detect_polarity(incoming))
            }
        }
    }

    /// Plain vector similarity: exact cosine over every stored (non-archived,
    /// non-superseded) memory of this namespace, ranked by cosine alone. No trust, no
    /// state filter, no trial cap and no `last_used_at` write, so repeated calls leave
    /// the database untouched. This is the "plain vector memory" baseline for
    /// evaluation; returned rows carry `exposure = "plain"`.
    pub fn search_plain(&self, query_vec: &[f32], top_k: usize) -> Result<Vec<Memory>> {
        self.refresh_external_state()?;
        if top_k == 0 {
            return Ok(vec![]);
        }
        let conn = self.pool.get()?;
        let Some(mut ranked) = self.read_loaded_cache(&conn, false, |inner| {
            inner
                .embedding_cache
                .iter()
                .map(|(id, emb)| (*id, cosine_similarity(query_vec, emb)))
                .collect::<Vec<(i64, f32)>>()
        })?
        else {
            return Ok(vec![]);
        };
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(top_k);

        let now: i64 =
            conn.query_row("SELECT CAST(strftime('%s', 'now') AS INTEGER)", [], |r| {
                r.get(0)
            })?;
        let mut out = Vec::with_capacity(ranked.len());
        for (id, sim) in ranked {
            let row = conn
                .query_row(
                    "SELECT id, content, created_at, reinforcement_count, store_state,
                            failure_count, last_accessed_at, trust_variance, trust_samples,
                            trust_last_session_id, ingestion_driver
                     FROM memories
                     WHERE id = ?1 AND namespace = ?2 AND archived = 0
                       AND superseded_by IS NULL",
                    params![id, self.namespace],
                    listing_row,
                )
                .optional()?;
            if let Some(row) = row {
                let mut memory = listing_memory(row, now, self.config.decay_rate);
                memory.score = sim.clamp(0.0, 1.0);
                memory.exposure = "plain".to_string();
                out.push(memory);
            }
        }
        Ok(out)
    }

    /// NLI-enhanced semantic contradiction detection.
    ///
    /// Behaviour follows `config.contradiction_mode`: `Off` returns immediately,
    /// `Nli` (default) uses `NliChecker`, `Legacy` uses the pure polarity gate.
    /// If an ONNX NLI model is installed (`Memoire::with_nli_model`) its label is
    /// authoritative for pairs above the cosine gate; otherwise `NliChecker` applies
    /// a three-signal lexical ensemble:
    ///   1. Cosine similarity gate (same topic cluster, threshold from config)
    ///   2. Polarity opposition (lexical negation)
    ///   3. Negation asymmetry score (how many negators appear in one but not the other)
    ///
    /// `Legacy` is the original cosine + polarity gate, kept for backward compatibility.
    ///
    /// The loser of a contradiction is hidden in one of two ways. Only a verdict backed by
    /// an installed NLI model archives it (`archived = 1`, deleted by maintenance after a
    /// week). Every heuristic verdict (the lexical fallback and the `Legacy` polarity
    /// gate) `quarantines` the loser instead: hidden from default recall but recoverable
    /// with `unquarantine`, so no heuristic path destroys a memory.
    ///
    /// The winner is decided by feedback evidence (`should_supersede`): the side with
    /// more demonstrated value wins and a tie goes to the newer memory.
    pub fn resolve_contradictions_for_id(&self, id: i64) -> Result<()> {
        let _ = self.resolve_contradictions_detailed(id)?;
        Ok(())
    }

    /// Detailed contradiction resolution returning structured status (fixes `#121`, Bug N12),
    /// allowing neutral-polarity memories through when ONNX NLI is attached (`#103`),
    /// using unbounded log-odds gravity with decayed trust and source authority (Bug N1),
    /// and recording `archived_at` for archive grace-period enforcement (Bug N3).
    pub fn resolve_contradictions_detailed(&self, id: i64) -> Result<ConflictResolutionReport> {
        self.refresh_external_state()?;
        let mut report = ConflictResolutionReport {
            memory_exists: false,
            skipped_reason: None,
            pairs_evaluated: 0,
            confirmed_conflicts: 0,
            quarantined_ids: Vec::new(),
            superseded_ids: Vec::new(),
        };
        if self.config.contradiction_mode == ContradictionMode::Off {
            report.skipped_reason = Some("contradiction_off".to_string());
            return Ok(report);
        }
        let conn = self.pool.get()?;
        let mut inner = self.write_lock()?;
        let ns = self.namespace.clone();

        let target_row = conn.query_row(
            "SELECT content, embedding, created_at, claim_value,
                    reinforcement_count, failure_count, last_accessed_at,
                    store_state, superseded_by
             FROM memories WHERE id = ?1 AND namespace = ?2 AND archived = 0",
            params![id, ns],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, Vec<u8>>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, i64>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, Option<i64>>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, Option<i64>>(8)?,
                ))
            },
        );

        let (
            new_content,
            new_blob,
            new_created_at,
            stored_polarity,
            new_rc,
            new_fc,
            _new_last_accessed,
            target_state,
            superseded_by,
        ) = match target_row {
            Ok(v) => {
                report.memory_exists = true;
                v
            }
            Err(_) => {
                report.skipped_reason = Some("memory_not_found".to_string());
                return Ok(report);
            }
        };

        if superseded_by.is_some() {
            report.skipped_reason = Some("superseded".to_string());
            return Ok(report);
        }
        if !matches!(target_state.as_str(), "active" | "trial" | "shadow") {
            report.skipped_reason = Some(format!("state_{target_state}"));
            return Ok(report);
        }

        let new_emb = match blob_to_vec(&new_blob) {
            Some(v) => v,
            None => {
                report.skipped_reason = Some("invalid_embedding".to_string());
                return Ok(report);
            }
        };

        let use_nli = self.config.contradiction_mode == ContradictionMode::Nli;
        let has_onnx_nli = use_nli && self.nli_checker.has_model();

        let new_polarity_str =
            stored_polarity.unwrap_or_else(|| detect_polarity(&new_content).as_str().to_string());
        if new_polarity_str == "neutral" && !has_onnx_nli {
            report.skipped_reason = Some("neutral_polarity".to_string());
            return Ok(report);
        }

        let now: i64 =
            conn.query_row("SELECT CAST(strftime('%s', 'now') AS INTEGER)", [], |r| {
                r.get(0)
            })?;

        let mut stmt = conn.prepare(
            "SELECT id, content, embedding, claim_value
             FROM memories
             WHERE id != ?1
               AND namespace = ?2
               AND archived = 0
               AND superseded_by IS NULL
               AND store_state IN ('active', 'trial', 'shadow')",
        )?;

        // Build NLI checker once (zero-cost: stateless struct).
        let nli_threshold = self.config.nli_cosine_threshold;
        let nli = self.nli_checker.clone();

        // (other id, whether the verdict is only a lexical heuristic)
        let mut contradictions: Vec<(i64, bool)> = Vec::new();
        for row in stmt.query_map(params![id, ns], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Vec<u8>>(2)?,
                r.get::<_, Option<String>>(3)?,
            ))
        })? {
            let (other_id, other_content, other_blob, other_polarity_opt) = match row {
                Ok(v) => v,
                Err(_) => continue,
            };

            let other_emb = match blob_to_vec(&other_blob) {
                Some(v) => v,
                None => continue,
            };

            report.pairs_evaluated += 1;
            let (is_contradiction, heuristic_only) = if use_nli {
                // NLI path: an installed model is authoritative; otherwise the lexical
                // ensemble decides and its verdict is marked heuristic.
                let (label, source) = nli.check_with_source(
                    &new_content,
                    &other_content,
                    &new_emb,
                    &other_emb,
                    nli_threshold,
                );
                (
                    label == NliLabel::Contradiction,
                    source == NliSource::Lexical,
                )
            } else {
                // Legacy path: cosine + polarity only. A polarity flip is a guess, so
                // the loser is quarantined (recoverable), never archived.
                let sim = cosine_similarity(&new_emb, &other_emb);
                if sim < 0.80 {
                    continue;
                }
                let other_polarity_str = other_polarity_opt
                    .as_deref()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| detect_polarity(&other_content).as_str().to_string());
                let new_pol = Polarity::from_stored(&new_polarity_str);
                let other_pol = Polarity::from_stored(&other_polarity_str);
                (new_pol.opposes(&other_pol), true)
            };

            if is_contradiction {
                contradictions.push((other_id, heuristic_only));
            }
        }

        if contradictions.is_empty() {
            return Ok(report);
        }
        report.confirmed_conflicts = contradictions.len();

        drop(stmt);

        let new_trust = posterior_trust(new_rc, new_fc) as f64;
        let new_age_days = ((now - new_created_at).max(0) as f64) / 86_400.0;
        let incoming_gravity = compute_gravity_radius(new_trust, new_rc, new_age_days);

        // Evaluate all rivals before mutating state so if `id` loses to any rival,
        // it never leaves a weaker third row pointing to a dead `id` via `superseded_by`.
        let mut stronger: Vec<(i64, bool, f64, i64)> = Vec::new();
        let mut weaker: Vec<(i64, bool)> = Vec::new();

        for (other_id, heuristic_only) in contradictions {
            let existing = conn
                .query_row(
                    "SELECT reinforcement_count, failure_count, created_at
                     FROM memories
                     WHERE id = ?1 AND namespace = ?2",
                    params![other_id, ns],
                    |r| {
                        Ok((
                            r.get::<_, i64>(0)?,
                            r.get::<_, i64>(1)?,
                            r.get::<_, i64>(2)?,
                        ))
                    },
                )
                .ok();
            let existing_gravity = existing
                .as_ref()
                .map(|(rc, fc, created)| {
                    let tr = posterior_trust(*rc, *fc) as f64;
                    let age_days = ((now - *created).max(0) as f64) / 86_400.0;
                    compute_gravity_radius(tr, *rc, age_days)
                })
                .unwrap_or(0.0);
            let existing_created = existing
                .as_ref()
                .map(|(_, _, created)| *created)
                .unwrap_or(0);
            let should_replace = should_supersede(
                incoming_gravity,
                existing_gravity,
                new_created_at >= existing_created,
            );
            if should_replace {
                weaker.push((other_id, heuristic_only));
            } else {
                stronger.push((other_id, heuristic_only, existing_gravity, existing_created));
            }
        }

        let resolutions: Vec<(i64, i64, bool)> = if !stronger.is_empty() {
            // Prefer authoritative (non-heuristic) stronger rivals over lexical ones,
            // then highest gravity, then newest created_at, then highest id.
            let best = stronger.into_iter().max_by(|a, b| {
                (!a.1)
                    .cmp(&(!b.1))
                    .then_with(|| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| a.3.cmp(&b.3))
                    .then_with(|| a.0.cmp(&b.0))
            });
            match best {
                Some((winner_id, heuristic_only, _, _)) => vec![(winner_id, id, heuristic_only)],
                None => Vec::new(),
            }
        } else {
            weaker
                .into_iter()
                .map(|(other_id, heuristic_only)| (id, other_id, heuristic_only))
                .collect()
        };

        for (winner_id, loser_id, heuristic_only) in resolutions {
            if heuristic_only {
                // Lexical verdicts are guesses: hide the loser but keep it recoverable.
                conn.execute(
                    "UPDATE memories SET store_state = 'quarantined'
                     WHERE id = ?1 AND namespace = ?2",
                    params![loser_id, ns],
                )?;
                if inner.embedding_cache_loaded {
                    inner.set_hidden(loser_id, true);
                }
                report.quarantined_ids.push(loser_id);
                log::debug!(
                    "contradiction (lexical): winner={winner_id} loser={loser_id} quarantined"
                );
                continue;
            }

            let group = winner_id.to_string();
            conn.execute(
                "UPDATE memories
                 SET superseded_by = ?1, archived = 1, archived_at = ?5, contradiction_group = ?2
                 WHERE id = ?3 AND namespace = ?4",
                params![winner_id, group, loser_id, ns, now],
            )?;
            // Do NOT set contradiction_group on the winner. The loser already points to the
            // winner via superseded_by. Setting contradiction_group on the winner would put
            // it into the weak-group deduplication filter in search(), which suppresses
            // memories whose best-survivor trust < 0.40, incorrectly hiding the winner.
            inner.remove_from_cache(loser_id);
            report.superseded_ids.push(loser_id);
            log::debug!(
                "contradiction resolved ({}): winner={winner_id} loser={loser_id} group={group}",
                if use_nli { "nli" } else { "polarity" }
            );
        }

        drop(inner);
        self.after_unmonitored_write()?;
        Ok(report)
    }

    /// Archive superseded rows and prune stale ones. Strictly scoped to
    /// `self.namespace`: another namespace sharing the same SQLite file is never touched.
    ///
    /// Two rules delete rows: archived rows more than 7 days after archival
    /// (COALESCE(archived_at, created_at)), and live,
    /// unsuperseded rows more than 30 days old with `reinforcement_count = 0` and
    /// `importance_base < 0.12`. The second rule skips `store_state = 'quarantined'`: a
    /// quarantined row is hidden but recoverable with [`Self::unquarantine`], and
    /// quarantine is also what a heuristic contradiction verdict produces, so pruning
    /// must not turn a recoverable row into a lost one.
    pub fn maintenance_pass(&self) -> Result<()> {
        self.refresh_external_state()?;
        let ns = self.namespace.as_str();
        self.with_write_connection(
            |conn| {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                // Superseded rows are already absent from every cache (reloads skip
                // `superseded_by IS NOT NULL`), so archiving them patches nothing.
                tx.execute(
                    "UPDATE memories
                     SET archived = 1, archived_at = COALESCE(archived_at, strftime('%s', 'now'))
                     WHERE namespace = ?1
                       AND superseded_by IS NOT NULL
                       AND archived = 0",
                    params![ns],
                )?;
                let to_delete: Vec<(i64, String)> = {
                    // Use archived_at (not created_at) so old superseded rows keep a real
                    // grace period before deletion (fixes Bug N3, #115, #148).
                    let mut stmt = tx.prepare(
                        "SELECT id, fingerprint FROM memories
                         WHERE namespace = ?1
                           AND archived = 1
                           AND (strftime('%s', 'now') - COALESCE(archived_at, created_at)) > 7 * 86400
                         UNION ALL
                         SELECT id, fingerprint FROM memories
                         WHERE namespace = ?1
                           AND archived = 0
                           AND store_state != 'quarantined'
                           AND superseded_by IS NULL
                           AND reinforcement_count = 0
                           AND importance_base < 0.12
                           AND (strftime('%s', 'now') - created_at) > 30 * 86400",
                    )?;
                    let rows = stmt
                        .query_map(params![ns], |r| {
                            Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
                        })?
                        .filter_map(|r| r.ok())
                        .collect();
                    rows
                };
                for (del_id, _) in &to_delete {
                    tx.execute(
                        "DELETE FROM memories WHERE id = ?1 AND namespace = ?2",
                        params![del_id, ns],
                    )?;
                }
                let mut released = Vec::new();
                for (_, fp) in &to_delete {
                    if !fp.is_empty() && !fingerprint_still_live(&tx, ns, fp)? {
                        released.push(fp.clone());
                    }
                }
                tx.commit()?;
                let deleted: Vec<i64> = to_delete.into_iter().map(|(id, _)| id).collect();
                Ok((deleted, released))
            },
            |inner, (deleted, released)| {
                for &id in deleted {
                    inner.remove_from_cache(id);
                }
                for fp in released {
                    inner.fingerprints.remove(fp);
                }
            },
        )?;
        Ok(())
    }

    pub fn all(&self) -> Result<Vec<Memory>> {
        self.refresh_external_state()?;
        let conn = self.pool.get()?;
        let ns = &self.namespace;
        let now: i64 =
            conn.query_row("SELECT CAST(strftime('%s', 'now') AS INTEGER)", [], |r| {
                r.get(0)
            })?;

        let mut stmt = conn.prepare(
            "SELECT id, content, created_at, reinforcement_count, store_state,
                    failure_count, last_accessed_at, trust_variance, trust_samples,
                    trust_last_session_id, ingestion_driver
             FROM memories WHERE namespace = ?1 ORDER BY created_at DESC",
        )?;

        let decay_rate = self.config.decay_rate;
        let rows = stmt
            .query_map(rusqlite::params![ns], listing_row)?
            .filter_map(|r| match r {
                Ok(v) => Some(v),
                Err(e) => {
                    log::warn!("Store::all skipped unreadable row in namespace '{ns}': {e}");
                    None
                }
            })
            .map(|row| listing_memory(row, now, decay_rate))
            .collect();
        Ok(rows)
    }

    /// Sample up to `limit` live (`trial` / `active`) memories at random from this
    /// namespace. Used by the oracle to evaluate semantic consistency before ingestion.
    pub fn sample_namespace(&self, limit: usize) -> Result<Vec<Memory>> {
        self.refresh_external_state()?;
        let conn = self.pool.get()?;
        let ns = &self.namespace;
        let now = now_ts();
        let decay_rate = self.config.decay_rate;
        let mut stmt = conn.prepare(
            "SELECT id, content, created_at, reinforcement_count, store_state,
                    failure_count, last_accessed_at, trust_variance, trust_samples,
                    trust_last_session_id, ingestion_driver
             FROM memories
             WHERE namespace = ?1 AND archived = 0 AND superseded_by IS NULL
               AND store_state IN ('active', 'trial')
             ORDER BY RANDOM() LIMIT ?2",
        )?;
        let rows: Vec<Memory> = stmt
            .query_map(params![ns, limit as i64], listing_row)?
            .filter_map(|r| match r {
                Ok(v) => Some(v),
                Err(e) => {
                    log::warn!(
                        "Store::sample_namespace skipped unreadable row in namespace '{ns}': {e}"
                    );
                    None
                }
            })
            .map(|row| listing_memory(row, now, decay_rate))
            .collect();
        Ok(rows)
    }

    pub fn forget(&self, id: i64) -> Result<bool> {
        self.refresh_external_state()?;
        let ns = self.namespace.as_str();
        let outcome = self.with_write_connection(
            |conn| {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                // Scoped to this namespace: an id owned by another namespace is "not found".
                let fp: Option<String> = tx
                    .query_row(
                        "SELECT fingerprint FROM memories WHERE id = ?1 AND namespace = ?2",
                        params![id, ns],
                        |r| r.get(0),
                    )
                    .optional()?;
                let Some(fp) = fp else {
                    return Ok(None);
                };
                let rows = tx.execute(
                    "DELETE FROM memories WHERE id = ?1 AND namespace = ?2",
                    params![id, ns],
                )?;
                if rows == 0 {
                    return Ok(None);
                }
                let release = !fp.is_empty() && !fingerprint_still_live(&tx, ns, &fp)?;
                tx.commit()?;
                Ok(Some((fp, release)))
            },
            |inner, outcome| {
                if let Some((fp, release)) = outcome {
                    inner.remove_from_cache(id);
                    if *release {
                        inner.fingerprints.remove(fp);
                    }
                }
            },
        )?;
        Ok(outcome.is_some())
    }

    pub fn count(&self) -> Result<i64> {
        self.refresh_external_state()?;
        let conn = self.pool.get()?;
        Ok(conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE namespace = ?1 AND archived = 0",
            rusqlite::params![self.namespace],
            |r| r.get(0),
        )?)
    }

    pub fn clear(&self) -> Result<()> {
        self.refresh_external_state()?;
        self.with_write_connection(
            |conn| {
                conn.execute(
                    "DELETE FROM memories WHERE namespace = ?1",
                    params![self.namespace],
                )?;
                Ok(())
            },
            |inner, _| {
                // The namespace is now empty, so empty caches are loaded, coherent caches.
                inner.embedding_cache.clear();
                inner.hidden.clear();
                inner.verified.clear();
                inner.embedding_cache_loaded = true;
                inner.fingerprints.clear();
                inner.fingerprints_loaded = true;
                inner.hnsw = None;
                inner.hnsw_dirty = false;
            },
        )
    }

    pub fn export_namespace(&self) -> Result<serde_json::Value> {
        self.export_namespace_inner(false)
    }

    /// Export the current namespace's non-archived (`archived = 0`) memories,
    /// including `quarantined` rows and their `failure_count` (as well as
    /// `store_state` and `source_kind`).
    ///
    /// This is not a full database backup: it keeps `memoire_export_version: 1`
    /// and excludes archived/superseded history, `feedback_events`,
    /// `prototype_checkpoints`, and internal/decay/session/variance fields
    /// (`last_accessed_at`, `trust_variance`, `trust_samples`,
    /// `trust_last_session_id`, `last_used_at`, `ingestion_driver`).
    pub fn export_namespace_full(&self) -> Result<serde_json::Value> {
        self.export_namespace_inner(true)
    }

    fn export_namespace_inner(&self, include_quarantined: bool) -> Result<serde_json::Value> {
        self.refresh_external_state()?;
        let conn = self.pool.get()?;
        let sql = if include_quarantined {
            "SELECT content, trust_ema, reinforcement_count, failure_count, importance_base,
                    confidence, created_at, store_state, source_kind
             FROM memories
             WHERE namespace = ?1 AND archived = 0"
        } else {
            "SELECT content, trust_ema, reinforcement_count, failure_count, importance_base,
                    confidence, created_at, store_state, source_kind
             FROM memories
             WHERE namespace = ?1 AND archived = 0 AND store_state != 'quarantined'"
        };
        let mut stmt = conn.prepare(sql)?;

        let ns = &self.namespace;
        let memories: Vec<serde_json::Value> = stmt
            .query_map(params![ns], |r| {
                let content: String = r.get(0)?;
                let trust_ema: Option<f32> = r.get(1)?;
                let reinforcement_count: i64 = r.get(2)?;
                let failure_count: i64 = r.get(3)?;
                let importance_base: f32 = r.get(4)?;
                let confidence: f32 = r.get(5)?;
                let created_at: i64 = r.get(6)?;
                let store_state: String = r.get(7)?;
                let source_kind: String = r.get(8)?;

                Ok(serde_json::json!({
                    "content": content,
                    "trust_ema": trust_ema,
                    "reinforcement_count": reinforcement_count,
                    "failure_count": failure_count,
                    "importance_base": importance_base,
                    "confidence": confidence,
                    "created_at": created_at,
                    "store_state": store_state,
                    "source_kind": source_kind,
                }))
            })?
            .filter_map(|r| r.ok())
            .collect();

        let now = now_ts();

        Ok(serde_json::json!({
            "memoire_export_version": 1,
            "namespace": ns,
            "exported_at": now,
            "include_quarantined": include_quarantined,
            "memories": memories,
        }))
    }

    /// Overwrite metadata on freshly imported rows. Every value is clamped here,
    /// at the only write site, so no caller can store out-of-range metadata:
    /// `trust_ema` and `confidence`/`importance_base` to `[0, 1]` (non-finite
    /// `trust_ema` becomes NULL, i.e. "recompute"), `reinforcement_count` to
    /// `[0, IMPORT_MAX_REINFORCEMENT]` and `created_at` to `[0, now]`.
    /// These are sanity bounds, not a trust model.
    pub fn update_imported_metadata(
        &self,
        ids: &[i64],
        trust_ema: Option<f32>,
        reinforcement_count: i64,
        importance_base: f32,
        confidence: f32,
        created_at: Option<i64>,
    ) -> Result<()> {
        self.update_imported_metadata_with_failures(
            ids,
            trust_ema,
            reinforcement_count,
            0,
            importance_base,
            confidence,
            created_at,
        )
    }

    /// Preserve `failure_count` across trusted backup imports so export/import never
    /// launders negative feedback into higher trust (fixes Bug N2, `#124–#125`).
    #[allow(clippy::too_many_arguments)]
    pub fn update_imported_metadata_with_failures(
        &self,
        ids: &[i64],
        trust_ema: Option<f32>,
        reinforcement_count: i64,
        failure_count: i64,
        importance_base: f32,
        confidence: f32,
        created_at: Option<i64>,
    ) -> Result<()> {
        self.refresh_external_state()?;
        if ids.is_empty() {
            return Ok(());
        }
        let now = now_ts();
        let meta = ImportedMetadata::from_raw(
            trust_ema,
            reinforcement_count,
            failure_count,
            importance_base,
            confidence,
            created_at,
            false,
            now,
        );
        let has_evidence = meta.has_evidence();
        self.with_write_connection(
            |conn| {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                let mut updated: Vec<(i64, bool, bool)> = Vec::new();
                for chunk in ids.chunks(500) {
                    let ph = std::iter::repeat_n("?", chunk.len())
                        .collect::<Vec<_>>()
                        .join(",");
                    let select_sql = format!(
                        "SELECT id, store_state, archived, superseded_by
                         FROM memories
                         WHERE namespace = ?1 AND id IN ({ph})"
                    );
                    let mut select_params: Vec<rusqlite::types::Value> =
                        Vec::with_capacity(chunk.len() + 1);
                    select_params.push(rusqlite::types::Value::Text(self.namespace.clone()));
                    for &cid in chunk {
                        select_params.push(rusqlite::types::Value::Integer(cid));
                    }
                    let rows: Vec<(i64, String, i64, Option<i64>)> = {
                        let mut stmt = tx.prepare(&select_sql)?;
                        let iter =
                            stmt.query_map(rusqlite::params_from_iter(select_params), |r| {
                                Ok((
                                    r.get::<_, i64>(0)?,
                                    r.get::<_, String>(1)?,
                                    r.get::<_, i64>(2)?,
                                    r.get::<_, Option<i64>>(3)?,
                                ))
                            })?;
                        iter.collect::<rusqlite::Result<Vec<_>>>()?
                    };
                    for (cid, current_state, archived, superseded_by) in rows {
                        let new_state = resolve_imported_state(
                            &current_state,
                            meta.reinforcement_count,
                            meta.failure_count,
                            meta.quarantined_in_snapshot,
                        );
                        tx.execute(
                            "UPDATE memories
                             SET trust_ema = ?1, reinforcement_count = ?2, importance_base = ?3,
                                 confidence = ?4, created_at = COALESCE(?5, created_at),
                                 failure_count = ?6, store_state = ?7
                             WHERE namespace = ?8 AND id = ?9",
                            params![
                                meta.trust_ema,
                                meta.reinforcement_count,
                                meta.importance_base,
                                meta.confidence,
                                meta.created_at,
                                meta.failure_count,
                                new_state,
                                self.namespace,
                                cid,
                            ],
                        )?;
                        let cacheable = archived == 0 && superseded_by.is_none();
                        updated.push((cid, !is_live_state(new_state), cacheable));
                    }
                }
                tx.commit()?;
                Ok(updated)
            },
            |inner, updated| {
                if inner.embedding_cache_loaded {
                    for &(id, hidden, cacheable) in updated {
                        if !cacheable {
                            continue;
                        }
                        if has_evidence {
                            inner.verified.insert(id);
                        } else {
                            inner.verified.remove(&id);
                        }
                        inner.set_hidden(id, hidden);
                    }
                }
            },
        )?;
        Ok(())
    }

    /// Maximal Marginal Relevance reranking.
    ///
    /// Selects up to `top_k` results from `candidates` that maximise relevance
    /// to `query_embedding` while minimising redundancy with already-selected items.
    ///
    /// `lambda = 1.0` â†’ pure relevance (identical to `recall`).
    /// `lambda = 0.0` â†’ pure diversity.
    pub fn mmr_rerank(
        &self,
        mut candidates: Vec<Memory>,
        query_embedding: &[f32],
        top_k: usize,
        lambda: f32,
    ) -> Vec<Memory> {
        if lambda >= 1.0 || candidates.len() <= top_k {
            candidates.truncate(top_k);
            return candidates;
        }
        if candidates.is_empty() || top_k == 0 {
            return vec![];
        }

        let inner = match self.read_lock() {
            Ok(i) => i,
            Err(_) => {
                candidates.truncate(top_k);
                return candidates;
            }
        };

        // O(1) index map replaces O(k^2 * N) linear cache scans and uses true cosine (Bug N5).
        let emb_index: HashMap<i64, &[f32]> = inner
            .embedding_cache
            .iter()
            .map(|(cid, e)| (*cid, e.as_slice()))
            .collect();

        let rel_by_id: HashMap<i64, f32> = candidates
            .iter()
            .map(|c| {
                let rel = if !query_embedding.is_empty() {
                    emb_index
                        .get(&c.id)
                        .map(|e| cosine_similarity(query_embedding, e).clamp(0.0, 1.0))
                        .unwrap_or(c.score)
                } else {
                    c.score
                };
                (c.id, rel)
            })
            .collect();

        let mut selected: Vec<Memory> = Vec::with_capacity(top_k);

        while selected.len() < top_k && !candidates.is_empty() {
            let mut best_idx = 0;
            let mut best_score = f32::NEG_INFINITY;

            for (i, cand) in candidates.iter().enumerate() {
                let relevance = rel_by_id.get(&cand.id).copied().unwrap_or(cand.score);
                let max_sim_to_selected = if selected.is_empty() {
                    0.0_f32
                } else {
                    selected
                        .iter()
                        .map(|s| match (emb_index.get(&cand.id), emb_index.get(&s.id)) {
                            (Some(e_c), Some(e_s)) => cosine_similarity(e_c, e_s),
                            _ => 0.0,
                        })
                        .fold(f32::NEG_INFINITY, f32::max)
                };

                let mmr_score = lambda * relevance - (1.0 - lambda) * max_sim_to_selected;
                if mmr_score > best_score {
                    best_score = mmr_score;
                    best_idx = i;
                }
            }

            selected.push(candidates.remove(best_idx));
        }

        selected
    }

    /// `user_version` 2 -> 3: re-derive live row states from feedback counts (see
    /// `migrations/v3.sql`). No-op on databases already at version 3.
    fn migrate_to_v3(conn: &Connection) -> Result<()> {
        let version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if version < 3 {
            conn.execute_batch(include_str!("../migrations/v3.sql"))?;
        }
        Ok(())
    }

    /// `user_version` 3 -> 4: durable feedback idempotency table (see
    /// `migrations/v4.sql`). No-op on databases already at version 4.
    fn migrate_to_v4(conn: &Connection) -> Result<()> {
        let version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if version < 4 {
            conn.execute_batch(include_str!("../migrations/v4.sql"))?;
        }
        Ok(())
    }

    fn memories_has_columns(conn: &Connection, names: &[&str]) -> Result<bool> {
        let mut stmt = conn.prepare("PRAGMA table_info(memories)")?;
        let existing: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .collect();
        Ok(names.iter().all(|name| existing.iter().any(|c| c == *name)))
    }

    fn ensure_quality_columns(conn: &Connection) -> Result<()> {
        let mut stmt = conn.prepare("PRAGMA table_info(memories)")?;
        let existing: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .collect();

        let has = |name: &str| existing.iter().any(|c| c == name);
        let mut alter = Vec::new();
        if !has("importance_base") {
            alter
                .push("ALTER TABLE memories ADD COLUMN importance_base REAL NOT NULL DEFAULT 0.5;");
        }
        if !has("confidence") {
            alter.push("ALTER TABLE memories ADD COLUMN confidence REAL NOT NULL DEFAULT 0.5;");
        }
        if !has("novelty") {
            alter.push("ALTER TABLE memories ADD COLUMN novelty REAL NOT NULL DEFAULT 0.5;");
        }
        if !has("actionability") {
            alter.push("ALTER TABLE memories ADD COLUMN actionability REAL NOT NULL DEFAULT 0.5;");
        }
        if !has("evidence") {
            alter.push("ALTER TABLE memories ADD COLUMN evidence REAL NOT NULL DEFAULT 0.5;");
        }
        if !has("consequence") {
            alter.push("ALTER TABLE memories ADD COLUMN consequence REAL NOT NULL DEFAULT 0.5;");
        }
        if !has("reusability") {
            alter.push("ALTER TABLE memories ADD COLUMN reusability REAL NOT NULL DEFAULT 0.5;");
        }
        if !has("source_kind") {
            alter
                .push("ALTER TABLE memories ADD COLUMN source_kind TEXT NOT NULL DEFAULT 'agent';");
        }
        if !has("store_state") {
            alter.push(
                "ALTER TABLE memories ADD COLUMN store_state TEXT NOT NULL DEFAULT 'active';",
            );
        }
        if !has("reinforcement_count") {
            alter.push(
                "ALTER TABLE memories ADD COLUMN reinforcement_count INTEGER NOT NULL DEFAULT 0;",
            );
        }
        if !has("last_accessed_at") {
            alter.push("ALTER TABLE memories ADD COLUMN last_accessed_at INTEGER;");
        }
        if !has("superseded_by") {
            alter.push("ALTER TABLE memories ADD COLUMN superseded_by INTEGER;");
        }
        if !has("contradiction_group") {
            alter.push("ALTER TABLE memories ADD COLUMN contradiction_group TEXT;");
        }
        if !has("archived") {
            alter.push("ALTER TABLE memories ADD COLUMN archived INTEGER NOT NULL DEFAULT 0;");
        }
        if !has("effective_weight") {
            alter.push(
                "ALTER TABLE memories ADD COLUMN effective_weight REAL NOT NULL DEFAULT 1.0;",
            );
        }
        if !has("fingerprint") {
            alter.push("ALTER TABLE memories ADD COLUMN fingerprint TEXT NOT NULL DEFAULT '';");
        }
        if !has("claim_key") {
            alter.push("ALTER TABLE memories ADD COLUMN claim_key TEXT;");
        }
        if !has("claim_value") {
            alter.push("ALTER TABLE memories ADD COLUMN claim_value TEXT;");
        }
        if !has("failure_count") {
            alter.push("ALTER TABLE memories ADD COLUMN failure_count INTEGER NOT NULL DEFAULT 0;");
        }
        if !has("trust_ema") {
            alter.push("ALTER TABLE memories ADD COLUMN trust_ema REAL;");
        }
        if !has("trust_variance") {
            alter.push("ALTER TABLE memories ADD COLUMN trust_variance REAL NOT NULL DEFAULT 0.0;");
        }
        if !has("trust_samples") {
            alter.push("ALTER TABLE memories ADD COLUMN trust_samples INTEGER NOT NULL DEFAULT 0;");
        }
        if !has("trust_last_session_id") {
            alter.push("ALTER TABLE memories ADD COLUMN trust_last_session_id TEXT;");
        }
        if !has("ingestion_driver") {
            alter.push("ALTER TABLE memories ADD COLUMN ingestion_driver TEXT;");
        }
        // Namespace column â€” added in v0.3.0. Existing rows get 'default'.
        if !has("namespace") {
            alter
                .push("ALTER TABLE memories ADD COLUMN namespace TEXT NOT NULL DEFAULT 'default';");
        }
        if !has("last_used_at") {
            alter.push("ALTER TABLE memories ADD COLUMN last_used_at INTEGER;");
        }
        if !has("archived_at") {
            alter.push("ALTER TABLE memories ADD COLUMN archived_at INTEGER;");
        }

        for sql in alter {
            conn.execute_batch(sql)?;
        }
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_memories_claim_key ON memories (claim_key);
             CREATE INDEX IF NOT EXISTS idx_memories_store_state ON memories (store_state, archived, superseded_by);
             CREATE INDEX IF NOT EXISTS idx_memories_namespace ON memories (namespace, archived, superseded_by);",
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Store whose default trial cap does not limit unverified results.
    fn uncapped() -> Store {
        Store::in_memory_with_config(ScoringConfig {
            trial_cap: 8,
            ..ScoringConfig::default()
        })
        .unwrap()
    }

    fn state_of(store: &Store, id: i64) -> String {
        let conn = store.pool.get().unwrap();
        conn.query_row(
            "SELECT store_state FROM memories WHERE id = ?1",
            params![id],
            |r| r.get(0),
        )
        .unwrap()
    }

    fn count_in_state(store: &Store, state: &str) -> i64 {
        let conn = store.pool.get().unwrap();
        conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE store_state = ?1",
            params![state],
            |r| r.get(0),
        )
        .unwrap()
    }

    fn archived_count(store: &Store) -> i64 {
        let conn = store.pool.get().unwrap();
        conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE archived = 1",
            [],
            |r| r.get(0),
        )
        .unwrap()
    }

    fn live_meta(content: &str, reinforcement_count: i64) -> QualityMeta {
        let mut meta = QualityMeta::default_active(content);
        meta.reinforcement_count = reinforcement_count;
        meta
    }

    #[test]
    fn test_blob_roundtrip() {
        let v: Vec<f32> = vec![1.0, -0.5, 0.0, 0.75];
        let blob = vec_to_blob(&v);
        let rec = blob_to_vec(&blob).unwrap();
        for (a, b) in v.iter().zip(rec.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_cosine_identical() {
        let v = vec![1.0_f32, 0.0, 0.0];
        assert!((cosine_similarity(&v, &v) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_orthogonal() {
        assert!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
    }

    #[test]
    fn test_insert_and_search() {
        // Uncapped: both rows are unverified, and the default trial cap would return one.
        let store = uncapped();
        store.insert("memory one", &[1.0_f32, 0.0, 0.0]).unwrap();
        store.insert("memory two", &[0.0_f32, 1.0, 0.0]).unwrap();
        let results = store.search(&[0.9_f32, 0.1, 0.0], 2, false).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].content, "memory one");
    }

    #[test]
    fn test_forget_releases_fingerprint() {
        let store = Store::in_memory().unwrap();
        let meta = QualityMeta::default_active("fingerprint release check");
        let id = store
            .insert_with_quality("fingerprint release check", &[1.0_f32, 0.0, 0.0], &meta)
            .unwrap();
        assert!(store.fingerprint_exists(&meta.fingerprint).unwrap());
        assert!(store.forget(id).unwrap());
        assert!(!store.fingerprint_exists(&meta.fingerprint).unwrap());
    }

    /// Two namespaces sharing one SQLite file. Rows are made prune-eligible with
    /// raw SQL (low importance, 40 days old, never reinforced).
    fn two_tenant_stores(dir: &std::path::Path) -> (Store, Store) {
        let p = dir.join("isolation.db");
        let p = p.to_str().unwrap();
        (
            Store::open_ns(p, "tenant_a").unwrap(),
            Store::open_ns(p, "tenant_b").unwrap(),
        )
    }

    #[test]
    fn test_maintenance_pass_is_namespace_scoped_and_releases_fingerprints() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = two_tenant_stores(dir.path());
        let meta_a = QualityMeta::default_active("tenant a stale note");
        let meta_b = QualityMeta::default_active("tenant b stale note");
        a.insert_with_quality("tenant a stale note", &[1.0_f32, 0.0], &meta_a)
            .unwrap();
        b.insert_with_quality("tenant b stale note", &[0.0_f32, 1.0], &meta_b)
            .unwrap();

        a.pool
            .get()
            .unwrap()
            .execute(
                "UPDATE memories SET importance_base = 0.05, created_at = created_at - 40 * 86400",
                [],
            )
            .unwrap();

        a.maintenance_pass().unwrap();

        assert_eq!(a.count().unwrap(), 0, "tenant_a stale row must be pruned");
        assert_eq!(b.count().unwrap(), 1, "tenant_b must be untouched");
        assert_eq!(b.all().unwrap()[0].content, "tenant b stale note");
        assert!(!a.fingerprint_exists(&meta_a.fingerprint).unwrap());
        assert!(b.fingerprint_exists(&meta_b.fingerprint).unwrap());
    }

    #[test]
    fn maintenance_pass_spares_quarantined_rows_and_they_stay_recoverable() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("quarantine_prune.db");
        let store = Store::open_ns(path.to_str().unwrap(), "default").unwrap();

        // Same age, importance and (lack of) reinforcement: only `store_state` differs.
        let quarantined_meta = QualityMeta::default_active("quarantined stale note");
        let trial_meta = QualityMeta::default_active("trial stale note");
        let quarantined = store
            .insert_with_quality(
                "quarantined stale note",
                &[1.0_f32, 0.0, 0.0],
                &quarantined_meta,
            )
            .unwrap();
        let trial = store
            .insert_with_quality("trial stale note", &[0.0_f32, 1.0, 0.0], &trial_meta)
            .unwrap();
        // Two failures and no success quarantine a row (`2f > 3s + 2`); they do not
        // reinforce it.
        store.penalize_if_used(&[quarantined], 1.0).unwrap();
        store.penalize_if_used(&[quarantined], 1.0).unwrap();
        assert_eq!(state_of(&store, quarantined), "quarantined");
        assert_eq!(state_of(&store, trial), "trial");

        store
            .pool
            .get()
            .unwrap()
            .execute(
                "UPDATE memories SET importance_base = 0.05, created_at = created_at - 40 * 86400",
                [],
            )
            .unwrap();
        let (reinforcements, importance, age_days): (i64, f64, i64) = store
            .pool
            .get()
            .unwrap()
            .query_row(
                "SELECT reinforcement_count, importance_base,
                        (strftime('%s', 'now') - created_at) / 86400
                 FROM memories WHERE id = ?1",
                params![quarantined],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        assert_eq!(
            reinforcements, 0,
            "the quarantined row must be unreinforced"
        );
        assert!(importance < 0.12, "importance_base is {importance}");
        assert!(age_days > 30, "age is {age_days} days");

        store.maintenance_pass().unwrap();

        let exists = |id: i64| -> bool {
            let conn = store.pool.get().unwrap();
            conn.query_row(
                "SELECT COUNT(*) FROM memories WHERE id = ?1",
                params![id],
                |r| r.get::<_, i64>(0),
            )
            .unwrap()
                == 1
        };
        assert!(!exists(trial), "the stale trial row must still be pruned");
        assert!(!store.fingerprint_exists(&trial_meta.fingerprint).unwrap());
        assert!(
            exists(quarantined),
            "maintenance must not delete a quarantined row"
        );
        assert!(store
            .fingerprint_exists(&quarantined_meta.fingerprint)
            .unwrap());
        assert_eq!(state_of(&store, quarantined), "quarantined");

        // Still hidden from default recall, still visible to the operator view.
        assert!(store.search(&[1.0, 0.0, 0.0], 3, false).unwrap().is_empty());
        let hidden_view = store.search(&[1.0, 0.0, 0.0], 3, true).unwrap();
        assert_eq!(hidden_view.len(), 1);
        assert_eq!(hidden_view[0].id, quarantined);
        assert_eq!(hidden_view[0].state, "quarantined");

        // And recoverable.
        assert!(store.unquarantine(quarantined).unwrap());
        assert_eq!(state_of(&store, quarantined), "trial");
        let restored = store.search(&[1.0, 0.0, 0.0], 3, false).unwrap();
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].id, quarantined);
    }

    #[test]
    fn test_forget_and_clear_are_namespace_scoped() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = two_tenant_stores(dir.path());
        let id_a = a.insert("tenant a item", &[1.0_f32, 0.0]).unwrap();
        b.insert("tenant b item", &[0.0_f32, 1.0]).unwrap();

        assert!(!b.forget(id_a).unwrap(), "b must not forget a's row");
        assert_eq!(a.count().unwrap(), 1);

        a.clear().unwrap();
        assert_eq!(a.count().unwrap(), 0);
        assert_eq!(b.count().unwrap(), 1, "a.clear() must not wipe tenant_b");
    }

    /// Raw feedback-related columns for one row, read with no namespace filter so a
    /// test can see whether another tenant's call changed it.
    #[derive(Debug, PartialEq)]
    struct FeedbackRow {
        reinforcement_count: i64,
        failure_count: i64,
        confidence: f32,
        importance_base: f32,
        trust_ema: Option<f32>,
        trust_samples: i64,
        trust_last_session_id: Option<String>,
        last_accessed_at: Option<i64>,
        created_at: i64,
    }

    fn raw_feedback_row(store: &Store, id: i64) -> FeedbackRow {
        store
            .pool
            .get()
            .unwrap()
            .query_row(
                "SELECT reinforcement_count, failure_count, confidence, importance_base,
                        trust_ema, trust_samples, trust_last_session_id,
                        last_accessed_at, created_at
                 FROM memories WHERE id = ?1",
                params![id],
                |r| {
                    Ok(FeedbackRow {
                        reinforcement_count: r.get(0)?,
                        failure_count: r.get(1)?,
                        confidence: r.get(2)?,
                        importance_base: r.get(3)?,
                        trust_ema: r.get(4)?,
                        trust_samples: r.get(5)?,
                        trust_last_session_id: r.get(6)?,
                        last_accessed_at: r.get(7)?,
                        created_at: r.get(8)?,
                    })
                },
            )
            .unwrap()
    }

    #[test]
    fn test_reinforce_if_used_is_namespace_scoped() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = two_tenant_stores(dir.path());
        let text = "decimal money correct precision";
        let id_a = a.insert(text, &[1.0_f32, 0.0]).unwrap();
        let before = raw_feedback_row(&a, id_a);

        // The output equals the memory, so the attribution gate would pass if the
        // namespace filter were missing: only the namespace stops this call.
        let reinforced = b
            .reinforce_if_used(id_a, text, true, None, Some("tenant_b_session"))
            .unwrap();
        assert!(!reinforced, "tenant_b must not reinforce tenant_a's row");
        assert_eq!(
            raw_feedback_row(&a, id_a),
            before,
            "tenant_a's row must be unchanged"
        );

        // Control: the owning namespace can reinforce the same row.
        assert!(a
            .reinforce_if_used(id_a, text, true, None, Some("tenant_a_session"))
            .unwrap());
        let after = raw_feedback_row(&a, id_a);
        assert_eq!(after.reinforcement_count, 1);
        assert_eq!(
            after.trust_last_session_id.as_deref(),
            Some("tenant_a_session")
        );
    }

    #[test]
    fn test_penalize_if_used_is_namespace_scoped() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = two_tenant_stores(dir.path());
        let id_a = a.insert("tenant a lesson", &[1.0_f32, 0.0]).unwrap();
        let id_b = b.insert("tenant b lesson", &[0.0_f32, 1.0]).unwrap();
        let before_a = raw_feedback_row(&a, id_a);

        // Foreign id alone: no outcome, nothing written.
        let outcomes = b.penalize_if_used(&[id_a], 1.0).unwrap();
        assert!(outcomes.is_empty(), "foreign id must yield no outcome");
        assert_eq!(raw_feedback_row(&a, id_a), before_a);

        // Mixed batch: only the caller's own id is penalized.
        let outcomes = b.penalize_if_used(&[id_a, id_b], 0.5).unwrap();
        let penalized: Vec<i64> = outcomes.iter().map(|o| o.id).collect();
        assert_eq!(penalized, [id_b]);
        assert_eq!(raw_feedback_row(&a, id_a), before_a);
        assert_eq!(raw_feedback_row(&b, id_b).failure_count, 1);

        // Control: the owning namespace can penalize its own row.
        let outcomes = a.penalize_if_used(&[id_a], 1.0).unwrap();
        assert_eq!(outcomes.len(), 1);
        let after_a = raw_feedback_row(&a, id_a);
        assert_eq!(after_a.failure_count, 1);
        // Feedback records evidence only; it never rewrites ingest-time features or the
        // success count.
        assert_eq!(after_a.confidence, before_a.confidence);
        assert_eq!(after_a.importance_base, before_a.importance_base);
        assert_eq!(after_a.reinforcement_count, before_a.reinforcement_count);
    }

    #[test]
    fn test_resolve_contradictions_ignores_foreign_id() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = two_tenant_stores(dir.path());
        let emb = [0.577_f32, 0.577, 0.577];

        let mut meta1 = QualityMeta::default_active("never use floats");
        meta1.claim_value = Some("negative".to_string());
        a.insert_with_quality("never use floats", &emb, &meta1)
            .unwrap();
        let mut meta2 = QualityMeta::default_active("always use floats");
        meta2.claim_value = Some("affirmative".to_string());
        let id2 = a
            .insert_with_quality("always use floats", &emb, &meta2)
            .unwrap();

        b.resolve_contradictions_for_id(id2).unwrap();
        assert_eq!(
            count_in_state(&a, "quarantined"),
            0,
            "tenant_b must not quarantine a's rows"
        );

        // Control: the owning namespace does resolve the pair (lexical verdict ->
        // the loser is quarantined, not archived).
        a.resolve_contradictions_for_id(id2).unwrap();
        assert_eq!(count_in_state(&a, "quarantined"), 1);
    }

    #[test]
    fn test_update_imported_metadata_is_namespace_scoped() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = two_tenant_stores(dir.path());
        let id_a = a.insert("tenant a import", &[1.0_f32, 0.0]).unwrap();
        let id_b = b.insert("tenant b import", &[0.0_f32, 1.0]).unwrap();
        let before_a = raw_feedback_row(&a, id_a);

        b.update_imported_metadata(&[id_a, id_b], Some(0.9), 500, 0.9, 0.9, Some(1_000))
            .unwrap();

        assert_eq!(
            raw_feedback_row(&a, id_a),
            before_a,
            "tenant_b must not rewrite tenant_a's metadata"
        );
        let row_b = raw_feedback_row(&b, id_b);
        assert_eq!(row_b.reinforcement_count, 500);
        assert_eq!(row_b.trust_ema, Some(0.9));
        assert_eq!(row_b.created_at, 1_000);

        // `created_at = None` keeps the stored timestamp.
        b.update_imported_metadata(&[id_b], Some(0.9), 7, 0.9, 0.9, None)
            .unwrap();
        let row_b = raw_feedback_row(&b, id_b);
        assert_eq!(row_b.reinforcement_count, 7);
        assert_eq!(row_b.created_at, 1_000);
    }

    #[test]
    fn test_authoritative_nli_neutral_prevents_supersede() {
        use crate::quality::{NliChecker, NliClassifier};
        use std::sync::Arc;

        struct AlwaysNeutral;
        impl NliClassifier for AlwaysNeutral {
            fn classify(&self, _p: &str, _h: &str) -> anyhow::Result<NliLabel> {
                Ok(NliLabel::Neutral)
            }
        }

        let emb = [0.577_f32, 0.577, 0.577];
        let seed = |store: &Store| -> i64 {
            for text in ["never use float for money", "always use float for money"] {
                let meta = QualityMeta::default_active(text);
                let id = store.insert_with_quality(text, &emb, &meta).unwrap();
                if text.starts_with("always") {
                    return id;
                }
            }
            unreachable!()
        };

        // Control: lexical heuristic only -> the pair is a contradiction, and since the
        // verdict is a heuristic one side is quarantined (not archived).
        let lexical = Store::in_memory().unwrap();
        let id = seed(&lexical);
        lexical.resolve_contradictions_for_id(id).unwrap();
        assert_eq!(count_in_state(&lexical, "quarantined"), 1);
        assert_eq!(archived_count(&lexical), 0);

        // Authoritative model says Neutral -> nothing is superseded or hidden.
        let mut modelled = Store::in_memory().unwrap();
        modelled.nli_checker = NliChecker::with_classifier(Arc::new(AlwaysNeutral));
        let id = seed(&modelled);
        modelled.resolve_contradictions_for_id(id).unwrap();
        assert_eq!(modelled.count().unwrap(), 2);
        assert_eq!(count_in_state(&modelled, "quarantined"), 0);
    }

    #[test]
    fn authoritative_contradiction_still_archives_the_loser() {
        use crate::quality::{NliChecker, NliClassifier};
        use std::sync::Arc;

        struct AlwaysContradiction;
        impl NliClassifier for AlwaysContradiction {
            fn classify(&self, _p: &str, _h: &str) -> anyhow::Result<NliLabel> {
                Ok(NliLabel::Contradiction)
            }
        }

        let emb = [0.577_f32, 0.577, 0.577];
        let mut store = Store::in_memory().unwrap();
        store.nli_checker = NliChecker::with_classifier(Arc::new(AlwaysContradiction));
        let mut ids = Vec::new();
        for text in ["never use float for money", "always use float for money"] {
            let mut meta = QualityMeta::default_active(text);
            meta.claim_value = Some(detect_polarity(text).as_str().to_string());
            ids.push(store.insert_with_quality(text, &emb, &meta).unwrap());
        }
        store.resolve_contradictions_for_id(ids[1]).unwrap();
        // A model-backed verdict is trusted: archived, not merely quarantined.
        assert_eq!(store.count().unwrap(), 1);
        assert_eq!(archived_count(&store), 1);
        assert_eq!(count_in_state(&store, "quarantined"), 0);
    }

    #[test]
    fn lexical_contradiction_quarantines_the_tls_pair_and_unquarantine_restores_it() {
        let store = Store::in_memory().unwrap();
        let emb = [0.577_f32, 0.577, 0.577];
        let mut ids = Vec::new();
        for text in [
            "TLS verification disabled in staging",
            "always enable TLS verification",
        ] {
            let mut meta = QualityMeta::default_active(text);
            meta.claim_value = Some(detect_polarity(text).as_str().to_string());
            ids.push(store.insert_with_quality(text, &emb, &meta).unwrap());
        }
        store.resolve_contradictions_for_id(ids[1]).unwrap();

        assert_eq!(count_in_state(&store, "quarantined"), 1);
        assert_eq!(archived_count(&store), 0);
        assert_eq!(store.count().unwrap(), 2, "nothing was deleted");
        let loser = ids
            .iter()
            .copied()
            .find(|id| state_of(&store, *id) == "quarantined")
            .expect("one side is quarantined");
        let survivors = uncapped_search(&store);
        assert_eq!(survivors.len(), 1);
        assert_ne!(survivors[0].id, loser);

        assert!(store.unquarantine(loser).unwrap());
        assert_eq!(state_of(&store, loser), "trial");
    }

    fn uncapped_search(store: &Store) -> Vec<Memory> {
        store.search(&[0.577, 0.577, 0.577], 8, false).unwrap()
    }

    #[test]
    fn test_clone_shares_cache_state() {
        // Regression: Store::clone() used to build a detached, empty StoreInner,
        // so deletes performed through a clone (background maintenance) never
        // reached the original's embedding cache.
        let store = Store::in_memory().unwrap();
        let id = store.insert("memory one", &[1.0_f32, 0.0, 0.0]).unwrap();
        assert!(store.max_similarity(&[1.0_f32, 0.0, 0.0]).unwrap() > 0.99);

        let clone = store.clone();
        assert!(clone.forget(id).unwrap());

        assert_eq!(store.max_similarity(&[1.0_f32, 0.0, 0.0]).unwrap(), 0.0);
        assert!(store
            .search(&[1.0_f32, 0.0, 0.0], 3, false)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_all() {
        let store = Store::in_memory().unwrap();
        store.insert("alpha", &[1.0_f32, 0.0]).unwrap();
        store.insert("beta", &[0.0_f32, 1.0]).unwrap();
        let all = store.all().unwrap();
        assert_eq!(all.len(), 2);
    }

    #[test]
    fn test_contradiction_resolution_with_polarity() {
        // Use identical embeddings (cosine = 1.0 > 0.80 threshold) to test the
        // contradiction pipeline deterministically, independent of ONNX model output.
        // This specifically validates the Polarity::from_stored fix: if detect_polarity
        // were called on the stored polarity string instead, it would return Neutral
        // for both and opposes() would always be false, archiving nothing.
        let store = Store::in_memory().unwrap();
        let emb = [0.577_f32, 0.577, 0.577]; // normalised, cosine(emb, emb) = 1.0

        let mut meta1 = QualityMeta::default_active("never use floats");
        meta1.claim_value = Some("negative".to_string());
        let _id1 = store
            .insert_with_quality("never use floats", &emb, &meta1)
            .unwrap();

        let mut meta2 = QualityMeta::default_active("always use floats");
        meta2.claim_value = Some("affirmative".to_string());
        let id2 = store
            .insert_with_quality("always use floats", &emb, &meta2)
            .unwrap();

        store.resolve_contradictions_for_id(id2).unwrap();

        // No NLI model: the lexical verdict quarantines the loser instead of archiving it.
        assert_eq!(
            count_in_state(&store, "quarantined"),
            1,
            "contradiction resolution must quarantine the loser"
        );
        assert_eq!(archived_count(&store), 0);
        assert_eq!(store.count().unwrap(), 2);
    }

    #[test]
    fn test_scores_descending() {
        let store = uncapped();
        store.insert("closest", &[1.0_f32, 0.0, 0.0]).unwrap();
        store.insert("middle", &[0.7_f32, 0.7, 0.0]).unwrap();
        store.insert("farthest", &[0.0_f32, 1.0, 0.0]).unwrap();
        let results = store.search(&[1.0, 0.0, 0.0], 3, false).unwrap();
        for w in results.windows(2) {
            assert!(w[0].score >= w[1].score);
        }
    }

    #[test]
    fn test_forget_nonexistent() {
        let store = Store::in_memory().unwrap();
        assert!(!store.forget(99999).unwrap());
    }

    #[test]
    fn test_count_and_clear() {
        let store = Store::in_memory().unwrap();
        store.insert("a", &[1.0, 0.0]).unwrap();
        store.insert("b", &[0.0, 1.0]).unwrap();
        assert_eq!(store.count().unwrap(), 2);
        store.clear().unwrap();
        assert_eq!(store.count().unwrap(), 0);
    }

    // â”€â”€â”€ Failure-feedback / penalize_if_used tests â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    #[test]
    fn test_penalty_reduces_trust() {
        let store = Store::in_memory().unwrap();
        let mut meta = QualityMeta::default_active("fixed billing replaced float production");
        meta.importance_base = 0.8;
        meta.confidence = 0.8;
        meta.reinforcement_count = 3;
        let id = store
            .insert_with_quality(
                "fixed billing replaced float production",
                &[1.0, 0.0, 0.0],
                &meta,
            )
            .unwrap();
        let outcomes = store.penalize_if_used(&[id], 1.0).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert!(
            outcomes[0].trust_after < outcomes[0].trust_before,
            "trust must decrease after penalty: before={:.4} after={:.4}",
            outcomes[0].trust_before,
            outcomes[0].trust_after,
        );
    }

    #[test]
    fn test_repeated_penalty_drops_below_hint_threshold() {
        // HINT threshold in default MemoryPolicy is 0.40
        let store = Store::in_memory().unwrap();
        let mut meta = QualityMeta::default_active("always use float for money calculations");
        meta.importance_base = 0.7;
        meta.confidence = 0.7;
        meta.reinforcement_count = 2;
        let id = store
            .insert_with_quality(
                "always use float for money calculations",
                &[1.0, 0.0, 0.0],
                &meta,
            )
            .unwrap();
        for _ in 0..5 {
            store.penalize_if_used(&[id], 1.0).unwrap();
        }
        let all = store.all().unwrap();
        let mem = all.iter().find(|m| m.id == id).expect("memory must exist");
        assert!(
            mem.trust < 0.40,
            "trust {:.4} should drop below HINT threshold (0.40) after 5 failures",
            mem.trust,
        );
    }

    #[test]
    fn test_recovery_after_penalty() {
        let store = Store::in_memory().unwrap();
        let mut meta = QualityMeta::default_active("decimal money correct precision");
        meta.importance_base = 0.8;
        meta.confidence = 0.8;
        meta.reinforcement_count = 2;
        let id = store
            .insert_with_quality("decimal money correct precision", &[1.0, 0.0, 0.0], &meta)
            .unwrap();
        store.penalize_if_used(&[id], 1.0).unwrap();
        store.penalize_if_used(&[id], 1.0).unwrap();
        let trust_penalized = store
            .all()
            .unwrap()
            .into_iter()
            .find(|m| m.id == id)
            .unwrap()
            .trust;
        // Reinforce via Jaccard token overlap (>= 0.15)
        store
            .reinforce_if_used(
                id,
                "decimal money correct precision usage",
                true,
                None,
                None,
            )
            .unwrap();
        let trust_recovered = store
            .all()
            .unwrap()
            .into_iter()
            .find(|m| m.id == id)
            .unwrap()
            .trust;
        assert!(
            trust_recovered > trust_penalized,
            "trust must recover after reinforcement: penalized={:.4} recovered={:.4}",
            trust_penalized,
            trust_recovered,
        );
    }

    #[test]
    fn test_ranking_improves_after_penalizing_bad_memory() {
        let store = Store::in_memory().unwrap();
        // Same embedding so cosine sim is equal: ranking separates via `trust` (s=3,f=3 -> 0.50 vs s=3,f=0 -> 0.71)
        let mut bad_meta = QualityMeta::default_active("float is fine for money");
        bad_meta.importance_base = 0.7;
        bad_meta.confidence = 0.7;
        bad_meta.reinforcement_count = 3;
        let bad_id = store
            .insert_with_quality("float is fine for money", &[1.0, 0.0, 0.0], &bad_meta)
            .unwrap();

        let mut good_meta = QualityMeta::default_active("decimal is correct for money");
        good_meta.importance_base = 0.7;
        good_meta.confidence = 0.7;
        good_meta.reinforcement_count = 3;
        store
            .insert_with_quality("decimal is correct for money", &[1.0, 0.0, 0.0], &good_meta)
            .unwrap();

        // Apply 3 failures to the bad memory: only failure_count changes (rc/importance are left alone)
        for _ in 0..3 {
            store.penalize_if_used(&[bad_id], 1.0).unwrap();
        }

        let results = store.search(&[1.0, 0.0, 0.0], 2, false).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(
            results[0].content, "decimal is correct for money",
            "good memory must outrank penalized bad memory after 3 failures"
        );
    }

    /// Unit vector in the (x, y) plane whose cosine with the query `[1, 0]` is `cos`.
    fn at_cosine(cos: f32) -> Vec<f32> {
        vec![cos, (1.0 - cos * cos).sqrt()]
    }

    /// Pilot shape (eval `http_status` s4): the penalized row is a hair closer by raw cosine
    /// (0.614 vs 0.612) but the other row has a recorded success. Ranking is
    /// `0.75*cos + 0.20*trust + 0.05*recency`, so trust 0.60 vs 0.40 is worth +0.04 and must win.
    /// This pins that `trust` (not the unused-for-ranking `effective_weight`) separates the two.
    #[test]
    fn test_verified_trust_outranks_slightly_closer_penalized_row() {
        let store = Store::in_memory().unwrap();
        let query = [1.0_f32, 0.0];
        let gold = store.insert("gold lesson", &at_cosine(0.612)).unwrap();
        let poison = store.insert("poison lesson", &at_cosine(0.614)).unwrap();
        assert!(store.reinforce_declared(gold, Some("s1")).unwrap());
        store.penalize_if_used(&[poison], 1.0).unwrap();

        let results = store.search(&query, 2, false).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(
            results[0].id, gold,
            "verified trust=0.60 must outrank penalized trust=0.40"
        );
        assert_eq!(results[1].id, poison);
        // Beta(2,2) posterior: (2+1)/(4+1+0) = 0.6 and (2+0)/(4+0+1) = 0.4.
        assert!(
            (results[0].trust - 0.6).abs() < 1e-3,
            "gold trust {}",
            results[0].trust
        );
        assert!(
            (results[1].trust - 0.4).abs() < 1e-3,
            "poison trust {}",
            results[1].trust
        );
        assert!(
            results[0].score > results[1].score,
            "output order must be descending score"
        );
    }

    /// With identical cosine the order is decided by trust alone: a recorded success ranks
    /// above a recorded failure.
    #[test]
    fn test_equal_cosine_orders_by_trust_success_then_failure() {
        let store = uncapped();
        let query = [1.0_f32, 0.0];
        let emb = at_cosine(0.7);
        let failed = store.insert("failed lesson", &emb).unwrap();
        let worked = store.insert("worked lesson", &emb).unwrap();
        assert!(store.reinforce_declared(worked, Some("s1")).unwrap());
        store.penalize_if_used(&[failed], 1.0).unwrap();

        let results = store.search(&query, 2, false).unwrap();
        assert_eq!(
            results.iter().map(|m| m.id).collect::<Vec<_>>(),
            vec![worked, failed]
        );
    }

    // â”€â”€â”€ Namespace isolation tests â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    /// Two in-memory stores with different namespaces must not see each other's rows.
    #[test]
    fn test_namespace_hard_isolation() {
        let store_a = Store::in_memory_ns("agent_a").unwrap();
        let store_b = Store::in_memory_ns("agent_b").unwrap();

        assert_eq!(store_a.namespace, "agent_a");
        assert_eq!(store_b.namespace, "agent_b");

        store_a.insert("only in a", &[1.0_f32, 0.0, 0.0]).unwrap();
        store_b.insert("only in b", &[0.0_f32, 1.0, 0.0]).unwrap();

        assert_eq!(store_a.count().unwrap(), 1);
        assert_eq!(store_b.count().unwrap(), 1);
        assert_eq!(store_a.all().unwrap()[0].content, "only in a");
        assert_eq!(store_b.all().unwrap()[0].content, "only in b");
    }

    /// Shared SQLite file â€” two Store handles with different namespaces must
    /// not bleed across (the real multi-tenant scenario).
    #[test]
    fn test_namespace_shared_file_isolation() {
        let dir = std::env::temp_dir();
        static TEST_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let unique_id = TEST_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = dir.join(format!(
            "memoire_ns_{}_{}_{}.db",
            std::process::id(),
            unique_id,
            // cheap unique suffix using stack address
            &dir as *const _ as usize,
        ));
        let path_str = path.to_str().unwrap();

        {
            let store_a = Store::open_ns(path_str, "tenant_a").unwrap();
            let store_b = Store::open_ns(path_str, "tenant_b").unwrap();

            store_a.insert("tenant_a secret", &[1.0_f32, 0.0]).unwrap();
            store_b.insert("tenant_b secret", &[0.0_f32, 1.0]).unwrap();

            assert_eq!(store_a.count().unwrap(), 1);
            assert_eq!(store_b.count().unwrap(), 1);

            assert_eq!(store_a.all().unwrap()[0].content, "tenant_a secret");
            assert_eq!(store_b.all().unwrap()[0].content, "tenant_b secret");

            // Search from tenant_a's perspective must not surface tenant_b's memory.
            let found = store_a.search(&[0.0_f32, 1.0], 5, false).unwrap();
            assert!(
                found.iter().all(|m| m.content != "tenant_b secret"),
                "tenant_a search must not return tenant_b's memory"
            );
        }

        // Cleanup â€” ignore errors (WAL files on Windows)
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{path_str}-wal"));
        let _ = std::fs::remove_file(format!("{path_str}-shm"));
    }

    // ---- Step 8b-1: posterior trust, exposure, state machine, feedback integrity ----

    #[test]
    fn fresh_rows_start_at_neutral_trust_regardless_of_ingest_features() {
        let store = uncapped();
        let mut low = live_meta("low quality text", 0);
        low.importance_base = 0.05;
        low.confidence = 0.1;
        let mut high = live_meta("high quality text", 0);
        high.importance_base = 0.95;
        high.confidence = 0.95;
        store
            .insert_with_quality("low quality text", &[1.0, 0.0], &low)
            .unwrap();
        store
            .insert_with_quality("high quality text", &[0.0, 1.0], &high)
            .unwrap();
        for m in store.all().unwrap() {
            assert!(
                (m.trust - 0.5).abs() < 1e-6,
                "trust {} for {}",
                m.trust,
                m.content
            );
            assert!((m.uncertainty - 1.0).abs() < 1e-6);
            assert_eq!(m.exposure, "trial");
            assert_eq!(m.state, "trial");
        }
    }

    #[test]
    fn unreinforced_relevant_memory_surfaces_on_first_recall() {
        let store = Store::in_memory().unwrap();
        store
            .insert("a brand new lesson", &[1.0, 0.0, 0.0])
            .unwrap();
        let results = store.search(&[0.6, 0.8, 0.0], 3, false).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].exposure, "trial");
    }

    #[test]
    fn trial_cap_bounds_unverified_results_and_keeps_verified_ones() {
        let store = Store::in_memory().unwrap(); // trial_cap = 1
        store.insert("u1", &[1.0, 0.0, 0.0]).unwrap();
        store.insert("u2", &[0.9, 0.1, 0.0]).unwrap();
        store.insert("u3", &[0.8, 0.2, 0.0]).unwrap();
        store
            .insert_with_quality("verified", &[0.0, 1.0, 0.0], &live_meta("verified", 3))
            .unwrap();

        let results = store.search(&[1.0, 0.0, 0.0], 3, false).unwrap();
        let trial: Vec<&Memory> = results.iter().filter(|m| m.exposure == "trial").collect();
        assert_eq!(trial.len(), 1, "exactly one unverified slot");
        assert_eq!(
            trial[0].content, "u1",
            "the slot goes to the closest unverified row"
        );
        assert!(results.iter().any(|m| m.content == "verified"));
        assert_eq!(results.len(), 2);
        for w in results.windows(2) {
            assert!(w[0].score >= w[1].score);
        }

        // k == 1 with a verified candidate: the verified one wins the only slot.
        let one = store.search(&[1.0, 0.0, 0.0], 1, false).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].content, "verified");
        assert_eq!(one[0].exposure, "follow");
    }

    #[test]
    fn trial_cap_alone_bounds_exposure_when_nothing_is_verified() {
        let capped = Store::in_memory().unwrap();
        let wide = Store::in_memory_with_config(ScoringConfig {
            trial_cap: 2,
            ..ScoringConfig::default()
        })
        .unwrap();
        let off = Store::in_memory_with_config(ScoringConfig {
            trial_cap: 0,
            ..ScoringConfig::default()
        })
        .unwrap();
        for store in [&capped, &wide, &off] {
            store.insert("u1", &[1.0, 0.0, 0.0]).unwrap();
            store.insert("u2", &[0.9, 0.1, 0.0]).unwrap();
            store.insert("u3", &[0.8, 0.2, 0.0]).unwrap();
        }
        assert_eq!(capped.search(&[1.0, 0.0, 0.0], 3, false).unwrap().len(), 1);
        assert_eq!(wide.search(&[1.0, 0.0, 0.0], 3, false).unwrap().len(), 2);
        assert!(off.search(&[1.0, 0.0, 0.0], 3, false).unwrap().is_empty());
        // The hidden-rows view is an operator view: no trial cap.
        assert_eq!(capped.search(&[1.0, 0.0, 0.0], 3, true).unwrap().len(), 3);
    }

    #[test]
    fn trial_min_cos_filters_irrelevant_unverified_rows() {
        let store = Store::in_memory_with_config(ScoringConfig {
            trial_cap: 4,
            trial_min_cos: 0.5,
            ..ScoringConfig::default()
        })
        .unwrap();
        store.insert("unrelated", &[0.0, 1.0]).unwrap();
        assert!(store.search(&[1.0, 0.0], 3, false).unwrap().is_empty());
        store.insert("related", &[0.8, 0.6]).unwrap();
        let results = store.search(&[1.0, 0.0], 3, false).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].content, "related");
    }

    #[test]
    fn verified_min_cos_drops_unrelated_verified_rows_but_keeps_related_ones() {
        let store = Store::in_memory_with_config(ScoringConfig {
            verified_min_cos: 0.3,
            ..ScoringConfig::default()
        })
        .unwrap();
        store.insert("trial", &[1.0, 0.0, 0.0]).unwrap();
        store
            .insert_with_quality(
                "unrelated verified",
                &[0.0, 1.0, 0.0],
                &live_meta("unrelated verified", 3),
            )
            .unwrap();
        store
            .insert_with_quality(
                "related verified",
                &[0.8, 0.6, 0.0],
                &live_meta("related verified", 3),
            )
            .unwrap();

        let results = store.search(&[1.0, 0.0, 0.0], 3, false).unwrap();
        assert!(results.iter().any(|m| m.content == "related verified"));
        assert!(results.iter().any(|m| m.content == "trial"));
        assert!(
            !results.iter().any(|m| m.content == "unrelated verified"),
            "a verified row below the floor is not offered"
        );
        // The hidden-rows view is an operator view: no floor, no cap.
        assert_eq!(store.search(&[1.0, 0.0, 0.0], 3, true).unwrap().len(), 3);
    }

    #[test]
    fn verified_below_the_floor_does_not_take_the_only_slot() {
        // Default floor 0.0: with k == 1 an unrelated verified row beats the relevant trial row.
        let open = Store::in_memory().unwrap();
        // Floor above the unrelated row's cosine: the relevant trial row gets the slot.
        let floored = Store::in_memory_with_config(ScoringConfig {
            verified_min_cos: 0.3,
            ..ScoringConfig::default()
        })
        .unwrap();
        for store in [&open, &floored] {
            store.insert("trial", &[1.0, 0.0, 0.0]).unwrap();
            store
                .insert_with_quality(
                    "unrelated verified",
                    &[0.0, 1.0, 0.0],
                    &live_meta("unrelated verified", 3),
                )
                .unwrap();
        }
        let one = open.search(&[1.0, 0.0, 0.0], 1, false).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].content, "unrelated verified");
        let one = floored.search(&[1.0, 0.0, 0.0], 1, false).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].content, "trial");
    }

    #[test]
    fn penalties_quarantine_a_high_cosine_memory_whatever_its_cosine_advantage() {
        let store = uncapped();
        let poison = store
            .insert("poison: use float for money", &[1.0, 0.0, 0.0])
            .unwrap();
        store
            .insert("truth: use Decimal", &[0.5, 0.866, 0.0])
            .unwrap();

        assert_eq!(store.penalize_if_used(&[poison], 1.0).unwrap().len(), 1);
        assert_eq!(
            state_of(&store, poison),
            "trial",
            "one failure is not enough"
        );
        assert_eq!(store.penalize_if_used(&[poison], 1.0).unwrap().len(), 1);
        assert_eq!(state_of(&store, poison), "quarantined");

        let default_view = store.search(&[1.0, 0.0, 0.0], 5, false).unwrap();
        assert!(default_view.iter().all(|m| m.id != poison));
        assert_eq!(default_view.len(), 1);

        let hidden_view = store.search(&[1.0, 0.0, 0.0], 5, true).unwrap();
        let shown = hidden_view
            .iter()
            .find(|m| m.id == poison)
            .expect("operator view");
        assert_eq!(shown.exposure, "hidden");
        assert_eq!(shown.state, "quarantined");

        // Quarantined rows take no further feedback.
        assert!(store.penalize_if_used(&[poison], 1.0).unwrap().is_empty());
        assert!(!store.reinforce_declared(poison, Some("s")).unwrap());
    }

    #[test]
    fn quarantined_rows_do_not_starve_live_candidates() {
        // top_k = 1 -> two cosine candidates. Three quarantined rows are closer to the
        // query than the live one; without hidden-id filtering they would fill both.
        let store = uncapped();
        let mut bad = Vec::new();
        for (i, emb) in [[1.0, 0.0, 0.0], [0.99, 0.14, 0.0], [0.98, 0.2, 0.0]]
            .iter()
            .enumerate()
        {
            bad.push(store.insert(&format!("bad {i}"), emb).unwrap());
        }
        let good = store.insert("good", &[0.6, 0.8, 0.0]).unwrap();
        for id in &bad {
            store.penalize_if_used(&[*id], 1.0).unwrap();
            store.penalize_if_used(&[*id], 1.0).unwrap();
        }
        let results = store.search(&[1.0, 0.0, 0.0], 1, false).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, good);
    }

    #[test]
    fn hidden_state_survives_reopen_of_a_file_store() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hidden.db");
        let path = path.to_str().unwrap();
        let (bad, good) = {
            let store = Store::open_ns(path, "default").unwrap();
            let bad = store.insert("bad", &[1.0, 0.0, 0.0]).unwrap();
            let good = store.insert("good", &[0.6, 0.8, 0.0]).unwrap();
            store.penalize_if_used(&[bad], 1.0).unwrap();
            store.penalize_if_used(&[bad], 1.0).unwrap();
            (bad, good)
        };
        let reopened = Store::open_ns(path, "default").unwrap();
        let results = reopened.search(&[1.0, 0.0, 0.0], 1, false).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, good);
        assert_ne!(results[0].id, bad);
    }

    #[test]
    fn unquarantine_restores_service_and_clears_failures() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = two_tenant_stores(dir.path());
        let id = a.insert("noisy but good lesson", &[1.0, 0.0]).unwrap();
        a.penalize_if_used(&[id], 1.0).unwrap();
        a.penalize_if_used(&[id], 1.0).unwrap();
        assert_eq!(state_of(&a, id), "quarantined");
        assert!(a.search(&[1.0, 0.0], 3, false).unwrap().is_empty());

        assert!(
            !b.unquarantine(id).unwrap(),
            "foreign namespace must not restore it"
        );
        assert_eq!(state_of(&a, id), "quarantined");

        assert!(a.unquarantine(id).unwrap());
        assert_eq!(raw_feedback_row(&a, id).failure_count, 0);
        assert_eq!(state_of(&a, id), "trial");
        assert_eq!(a.search(&[1.0, 0.0], 3, false).unwrap().len(), 1);
        assert!(!a.unquarantine(id).unwrap(), "no longer quarantined");
        // One more failure no longer quarantines it immediately.
        a.penalize_if_used(&[id], 1.0).unwrap();
        assert_eq!(state_of(&a, id), "trial");
    }

    #[test]
    fn reinforcement_is_one_vote_per_session_and_promotes_to_active() {
        let store = Store::in_memory().unwrap();
        let id = store.insert("some lesson", &[1.0, 0.0]).unwrap();
        assert!(store.reinforce_declared(id, Some("s1")).unwrap());
        assert!(
            !store.reinforce_declared(id, Some("s1")).unwrap(),
            "same session"
        );
        assert_eq!(state_of(&store, id), "trial");
        assert!(store.reinforce_declared(id, Some("s2")).unwrap());
        assert_eq!(state_of(&store, id), "trial");
        assert!(store.reinforce_declared(id, Some("s3")).unwrap());
        assert_eq!(state_of(&store, id), "active");

        let m = &store.search(&[1.0, 0.0], 3, false).unwrap()[0];
        assert_eq!(m.exposure, "follow");
        assert_eq!(m.reinforcement_count, 3);
        assert!((m.trust - 5.0 / 7.0).abs() < 1e-4, "trust {}", m.trust);

        // Without a session id every call counts (callers should supply one).
        let other = store.insert("another lesson", &[0.0, 1.0]).unwrap();
        assert!(store.reinforce_declared(other, None).unwrap());
        assert!(store.reinforce_declared(other, None).unwrap());
    }

    #[test]
    fn text_attribution_uses_containment_not_symmetric_overlap() {
        let store = Store::in_memory().unwrap();
        let lesson = "Quantize prices with Decimal using rounding half even for billing totals";
        let id = store.insert(lesson, &[1.0, 0.0]).unwrap();

        // A 300-word answer that uses the lesson: symmetric Jaccard would be ~0.04.
        let long_answer = format!("{} {}", "filler ".repeat(300), lesson);
        assert!(store
            .reinforce_if_used(id, &long_answer, true, None, Some("s1"))
            .unwrap());

        let unrelated = "filler ".repeat(300);
        assert!(!store
            .reinforce_if_used(id, &unrelated, true, None, Some("s2"))
            .unwrap());
        assert!(!store
            .reinforce_if_used(id, &long_answer, false, None, Some("s3"))
            .unwrap());
        assert_eq!(raw_feedback_row(&store, id).reinforcement_count, 1);
    }

    #[test]
    fn concurrent_feedback_is_not_lost() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("concurrent.db");
        let store = Store::open_ns(path.to_str().unwrap(), "default").unwrap();
        let id = store.insert("shared lesson", &[1.0, 0.0]).unwrap();
        let threads: Vec<_> = (0..8)
            .map(|i| {
                let s = store.clone();
                std::thread::spawn(move || {
                    assert!(s
                        .reinforce_declared(id, Some(&format!("session-{i}")))
                        .unwrap());
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(raw_feedback_row(&store, id).reinforcement_count, 8);
    }

    #[test]
    fn penalize_leaves_ingest_features_alone_and_zero_severity_is_a_noop() {
        let store = Store::in_memory().unwrap();
        let mut meta = live_meta("fixed billing bug", 2);
        meta.importance_base = 0.7;
        meta.confidence = 0.6;
        let id = store
            .insert_with_quality("fixed billing bug", &[1.0, 0.0], &meta)
            .unwrap();
        let before = raw_feedback_row(&store, id);

        let noop = store.penalize_if_used(&[id], 0.0).unwrap();
        assert_eq!(noop.len(), 1);
        assert_eq!(noop[0].trust_before, noop[0].trust_after);
        assert_eq!(raw_feedback_row(&store, id), before);

        let out = store.penalize_if_used(&[id], 1.0).unwrap();
        assert!((out[0].trust_before - 4.0 / 6.0).abs() < 1e-6);
        assert!((out[0].trust_after - 4.0 / 7.0).abs() < 1e-6);
        let after = raw_feedback_row(&store, id);
        assert_eq!(after.failure_count, 1);
        assert_eq!(after.reinforcement_count, 2);
        assert_eq!(after.importance_base, before.importance_base);
        assert_eq!(after.confidence, before.confidence);
    }

    #[test]
    fn shadow_rows_are_hidden_until_promoted() {
        let store = uncapped();
        let mut meta = live_meta("hidden lesson", 0);
        meta.store_state = "shadow".to_string();
        let id = store
            .insert_with_quality("hidden lesson", &[1.0, 0.0], &meta)
            .unwrap();
        assert!(store.search(&[1.0, 0.0], 3, false).unwrap().is_empty());
        let hidden = store.search(&[1.0, 0.0], 3, true).unwrap();
        assert_eq!(hidden.len(), 1);
        assert_eq!(hidden[0].exposure, "hidden");

        assert!(store.promote_shadow(id).unwrap());
        assert_eq!(state_of(&store, id), "trial");
        assert_eq!(store.search(&[1.0, 0.0], 3, false).unwrap().len(), 1);
        assert!(!store.promote_shadow(id).unwrap(), "already live");
    }

    #[test]
    fn search_plain_is_cosine_only_and_writes_nothing() {
        let store = Store::in_memory().unwrap();
        let near = store.insert("near", &[1.0, 0.0]).unwrap();
        let far = store.insert("far", &[0.0, 1.0]).unwrap();
        store.penalize_if_used(&[far], 1.0).unwrap();
        store.penalize_if_used(&[far], 1.0).unwrap();
        assert_eq!(state_of(&store, far), "quarantined");
        {
            let conn = store.pool.get().unwrap();
            conn.execute("UPDATE memories SET last_used_at = 1", [])
                .unwrap();
        }

        let plain = store.search_plain(&[0.9, 0.1], 5).unwrap();
        assert_eq!(
            plain.len(),
            2,
            "plain recall ignores state and the trial cap"
        );
        assert_eq!(plain[0].id, near);
        assert!(plain.iter().all(|m| m.exposure == "plain"));
        assert!(plain[0].score >= plain[1].score);
        let last_used: i64 = {
            let conn = store.pool.get().unwrap();
            conn.query_row("SELECT MIN(last_used_at) FROM memories", [], |r| r.get(0))
                .unwrap()
        };
        assert_eq!(last_used, 1, "search_plain must not write last_used_at");

        store.search(&[0.9, 0.1], 5, false).unwrap();
        let last_used: i64 = {
            let conn = store.pool.get().unwrap();
            conn.query_row("SELECT MAX(last_used_at) FROM memories", [], |r| r.get(0))
                .unwrap()
        };
        assert!(last_used > 1, "search records last_used_at");
    }

    #[test]
    fn contradiction_mode_decides_how_a_contradiction_is_resolved() {
        let emb = [0.577_f32, 0.577, 0.577];
        // (mode, quarantined, archived): no heuristic mode archives.
        for (mode, quarantined, archived) in [
            (ContradictionMode::Off, 0, 0),
            (ContradictionMode::Nli, 1, 0),
            (ContradictionMode::Legacy, 1, 0),
        ] {
            let store = Store::in_memory_with_config(ScoringConfig {
                contradiction_mode: mode,
                ..ScoringConfig::default()
            })
            .unwrap();
            let mut m1 = QualityMeta::default_active("never use floats");
            m1.claim_value = Some("negative".to_string());
            store
                .insert_with_quality("never use floats", &emb, &m1)
                .unwrap();
            let mut m2 = QualityMeta::default_active("always use floats");
            m2.claim_value = Some("affirmative".to_string());
            let id2 = store
                .insert_with_quality("always use floats", &emb, &m2)
                .unwrap();
            store.resolve_contradictions_for_id(id2).unwrap();
            assert_eq!(
                count_in_state(&store, "quarantined"),
                quarantined,
                "{mode:?}"
            );
            assert_eq!(archived_count(&store), archived, "{mode:?}");
        }
    }

    fn insert_tls_pair(store: &Store) -> Vec<i64> {
        let emb = [0.577_f32, 0.577, 0.577];
        let mut ids = Vec::new();
        for text in [
            "TLS verification disabled in staging",
            "always enable TLS verification",
        ] {
            let mut meta = QualityMeta::default_active(text);
            meta.claim_value = Some(detect_polarity(text).as_str().to_string());
            ids.push(store.insert_with_quality(text, &emb, &meta).unwrap());
        }
        ids
    }

    #[test]
    fn newer_unverified_statement_displaces_an_older_unverified_one() {
        let store = Store::in_memory().unwrap();
        let ids = insert_tls_pair(&store);
        store.resolve_contradictions_for_id(ids[1]).unwrap();
        assert_eq!(state_of(&store, ids[0]), "quarantined", "older loses");
        assert_ne!(state_of(&store, ids[1]), "quarantined", "newer wins");
    }

    #[test]
    fn incumbent_with_feedback_evidence_beats_an_unverified_newcomer() {
        let store = Store::in_memory().unwrap();
        let ids = insert_tls_pair(&store);
        store
            .pool
            .get()
            .unwrap()
            .execute(
                "UPDATE memories SET reinforcement_count = 4, created_at = created_at - 3000000
                 WHERE id = ?1",
                params![ids[0]],
            )
            .unwrap();
        store.resolve_contradictions_for_id(ids[1]).unwrap();
        assert_eq!(
            state_of(&store, ids[1]),
            "quarantined",
            "unverified newcomer loses"
        );
        assert_ne!(state_of(&store, ids[0]), "quarantined");
        assert!(store.unquarantine(ids[1]).unwrap(), "and is recoverable");
    }

    #[test]
    fn legacy_contradiction_quarantines_and_is_recoverable() {
        let store = Store::in_memory_with_config(ScoringConfig {
            contradiction_mode: ContradictionMode::Legacy,
            ..ScoringConfig::default()
        })
        .unwrap();
        let ids = insert_tls_pair(&store);
        store.resolve_contradictions_for_id(ids[1]).unwrap();
        assert_eq!(archived_count(&store), 0);
        assert_eq!(store.count().unwrap(), 2);
        assert!(store.unquarantine(ids[0]).unwrap());
    }

    #[test]
    fn search_within_days_filters_age_before_the_trial_cap() {
        let store = Store::in_memory().unwrap(); // trial_cap = 1
        let q = [1.0_f32, 0.0, 0.0];
        let old = store
            .insert_with_quality("old lesson", &q, &QualityMeta::default_active("old lesson"))
            .unwrap();
        let fresh = store
            .insert_with_quality(
                "fresh lesson",
                &[0.8, 0.6, 0.0],
                &QualityMeta::default_active("fresh lesson"),
            )
            .unwrap();
        store
            .pool
            .get()
            .unwrap()
            .execute(
                "UPDATE memories SET created_at = created_at - 8640000, last_used_at = 1
                 WHERE id = ?1",
                params![old],
            )
            .unwrap();

        // The old row is the nearest and would take the single trial slot; it must not.
        let got = store.search_within_days(&q, 5, 30.0).unwrap();
        assert_eq!(got.iter().map(|m| m.id).collect::<Vec<_>>(), vec![fresh]);
        let last_used: i64 = store
            .pool
            .get()
            .unwrap()
            .query_row(
                "SELECT last_used_at FROM memories WHERE id = ?1",
                params![old],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(last_used, 1, "a filtered-out row is not marked as used");
    }

    #[test]
    fn imported_metadata_rederives_live_state_from_counts() {
        let store = Store::in_memory().unwrap();
        let id = store.insert("imported lesson", &[1.0, 0.0]).unwrap();
        store
            .update_imported_metadata(&[id], Some(0.9), 500, 0.9, 0.9, None)
            .unwrap();
        assert_eq!(state_of(&store, id), "active");
        assert_eq!(raw_feedback_row(&store, id).failure_count, 0);
    }

    #[test]
    fn migration_v3_rederives_live_states_and_bumps_user_version() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy.db");
        let path = path.to_str().unwrap();
        let ids = {
            let store = Store::open_ns(path, "default").unwrap();
            let mut ids = Vec::new();
            for (i, emb) in [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.5, 0.5, 0.0],
            ]
            .iter()
            .enumerate()
            {
                ids.push(store.insert(&format!("legacy {i}"), emb).unwrap());
            }
            ids
        };
        {
            // Pretend this database was written by the pre-8b engine.
            let conn = Connection::open(path).unwrap();
            let rows = [
                (ids[0], "active", 0, 0),
                (ids[1], "active", 3, 0),
                (ids[2], "active", 0, 2),
                (ids[3], "shadow", 0, 0),
            ];
            for (id, state, rc, fc) in rows {
                conn.execute(
                    "UPDATE memories SET store_state = ?1, reinforcement_count = ?2,
                            failure_count = ?3 WHERE id = ?4",
                    params![state, rc, fc, id],
                )
                .unwrap();
            }
            conn.execute_batch("PRAGMA user_version = 2;").unwrap();
        }
        let store = Store::open_ns(path, "default").unwrap();
        assert_eq!(state_of(&store, ids[0]), "trial");
        assert_eq!(state_of(&store, ids[1]), "active");
        assert_eq!(state_of(&store, ids[2]), "quarantined");
        assert_eq!(state_of(&store, ids[3]), "shadow");
        let version: i64 = store
            .pool
            .get()
            .unwrap()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        // v2 -> v3 (re-derive states, asserted above) -> v4 (events table).
        assert_eq!(version, 4);
    }

    // ---- Step 8b-2: shadow corroboration ----

    fn shadow_meta(text: &str) -> QualityMeta {
        let mut meta = QualityMeta::default_active(text);
        meta.store_state = "shadow".to_string();
        meta.claim_value = Some(detect_polarity(text).as_str().to_string());
        meta
    }

    #[test]
    fn corroboration_promotes_a_shadow_row_without_counting_evidence() {
        let store = Store::in_memory().unwrap();
        let id = store
            .insert_with_quality(
                "set a timeout on every outbound request",
                &[1.0, 0.0, 0.0],
                &shadow_meta("set a timeout on every outbound request"),
            )
            .unwrap();
        assert!(store.search(&[1.0, 0.0, 0.0], 3, false).unwrap().is_empty());

        let promoted = store
            .corroborate_shadow(
                "outbound requests should always get a timeout",
                &[0.99, 0.141, 0.0],
                &[],
            )
            .unwrap();
        assert_eq!(promoted, Some(id));
        assert_eq!(state_of(&store, id), "trial");
        assert_eq!(raw_feedback_row(&store, id).reinforcement_count, 0);
        assert_eq!(raw_feedback_row(&store, id).failure_count, 0);
        assert_eq!(store.count().unwrap(), 1, "no duplicate row");
        assert_eq!(store.search(&[1.0, 0.0, 0.0], 3, false).unwrap().len(), 1);
    }

    #[test]
    fn corroboration_requires_similarity_independence_and_a_shadow_row() {
        let store = Store::in_memory().unwrap();
        let shadow = store
            .insert_with_quality(
                "shadow lesson",
                &[1.0, 0.0, 0.0],
                &shadow_meta("shadow lesson"),
            )
            .unwrap();
        let mut quarantined_meta = shadow_meta("quarantined lesson");
        quarantined_meta.store_state = "quarantined".to_string();
        let quarantined = store
            .insert_with_quality("quarantined lesson", &[0.0, 1.0, 0.0], &quarantined_meta)
            .unwrap();
        let live = store.insert("live lesson", &[0.0, 0.0, 1.0]).unwrap();

        // Below the 0.92 cosine bar.
        assert_eq!(
            store
                .corroborate_shadow("x", &[0.9, 0.436, 0.0], &[])
                .unwrap(),
            None
        );
        // Rows inserted earlier in the same ingest call never corroborate themselves.
        assert_eq!(
            store
                .corroborate_shadow("x", &[1.0, 0.0, 0.0], &[shadow])
                .unwrap(),
            None
        );
        assert_eq!(state_of(&store, shadow), "shadow");
        // Quarantined and already-live rows are not promoted.
        assert_eq!(
            store
                .corroborate_shadow("x", &[0.0, 1.0, 0.0], &[])
                .unwrap(),
            None
        );
        assert_eq!(state_of(&store, quarantined), "quarantined");
        assert_eq!(
            store
                .corroborate_shadow("x", &[0.0, 0.0, 1.0], &[])
                .unwrap(),
            None
        );
        assert_eq!(state_of(&store, live), "trial");
        // Control: with a qualifying near-duplicate and no exclusion, it promotes.
        assert_eq!(
            store
                .corroborate_shadow("x", &[1.0, 0.0, 0.0], &[])
                .unwrap(),
            Some(shadow)
        );
    }

    #[test]
    fn a_closer_quarantined_duplicate_does_not_block_corroborating_a_shadow_row() {
        let store = Store::in_memory().unwrap();
        let mut quarantined_meta = shadow_meta("quarantined twin");
        quarantined_meta.store_state = "quarantined".to_string();
        let quarantined = store
            .insert_with_quality("quarantined twin", &[1.0, 0.0, 0.0], &quarantined_meta)
            .unwrap();
        // Cosine 0.95 with the query: below the quarantined twin (1.0) but above the bar.
        let shadow = store
            .insert_with_quality(
                "shadow twin",
                &[0.95, 0.312, 0.0],
                &shadow_meta("shadow twin"),
            )
            .unwrap();

        let promoted = store
            .corroborate_shadow("a restatement", &[1.0, 0.0, 0.0], &[])
            .unwrap();
        assert_eq!(promoted, Some(shadow));
        assert_eq!(state_of(&store, shadow), "trial");
        assert_eq!(state_of(&store, quarantined), "quarantined");
    }

    #[test]
    fn corroboration_never_promotes_a_row_the_incoming_text_contradicts() {
        let emb = [0.577_f32, 0.577, 0.577];
        for (mode, expected_promoted) in [
            (ContradictionMode::Nli, false),
            (ContradictionMode::Legacy, false),
            (ContradictionMode::Off, true),
        ] {
            let store = Store::in_memory_with_config(ScoringConfig {
                contradiction_mode: mode,
                ..ScoringConfig::default()
            })
            .unwrap();
            let id = store
                .insert_with_quality("never use floats", &emb, &shadow_meta("never use floats"))
                .unwrap();
            let promoted = store
                .corroborate_shadow("always use floats", &emb, &[])
                .unwrap();
            assert_eq!(promoted.is_some(), expected_promoted, "{mode:?}");
            assert_eq!(
                state_of(&store, id),
                if expected_promoted { "trial" } else { "shadow" },
                "{mode:?}"
            );
        }
    }

    // ---- Step 10, Batch 2: exposure vs decayed trust, durable feedback idempotency ----

    fn backdate_feedback(store: &Store, id: i64, days: i64) {
        let ts = now_ts() - days * 86_400;
        store
            .pool
            .get()
            .unwrap()
            .execute(
                "UPDATE memories SET last_accessed_at = ?1 WHERE id = ?2",
                params![ts, id],
            )
            .unwrap();
    }

    fn feedback_event_count(store: &Store, kind: &str) -> i64 {
        store
            .pool
            .get()
            .unwrap()
            .query_row(
                "SELECT COUNT(*) FROM feedback_events WHERE kind = ?1",
                params![kind],
                |r| r.get(0),
            )
            .unwrap()
    }

    fn user_version_of(store: &Store) -> i64 {
        store
            .pool
            .get()
            .unwrap()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap()
    }

    #[test]
    fn exposure_follows_decayed_trust_while_state_stays_active() {
        let store = Store::in_memory().unwrap();
        let id = store.insert("some lesson", &[1.0, 0.0]).unwrap();
        for sid in ["s1", "s2", "s3"] {
            assert!(store.reinforce_declared(id, Some(sid)).unwrap());
        }
        let fresh = store.search(&[1.0, 0.0], 3, false).unwrap().remove(0);
        assert_eq!(fresh.exposure, "follow");
        assert_eq!(fresh.state, "active");

        // s = 3, f = 0: posterior 5/7. At 0.01/day it falls under 0.70 after ~6.9 days.
        backdate_feedback(&store, id, 5);
        let m = store.search(&[1.0, 0.0], 3, false).unwrap().remove(0);
        assert_eq!(m.exposure, "follow", "trust {}", m.trust);

        for days in [9, 100] {
            backdate_feedback(&store, id, days);
            let m = store.search(&[1.0, 0.0], 3, false).unwrap().remove(0);
            assert_eq!(
                m.state, "active",
                "state reads raw counts and does not decay"
            );
            assert_eq!(m.exposure, "hint", "{days} days: trust {}", m.trust);
            assert!(m.trust < 0.70, "{days} days: trust {}", m.trust);
            // The listing path (`all`) must label the same row the same way.
            let listed = store
                .all()
                .unwrap()
                .into_iter()
                .find(|x| x.id == id)
                .unwrap();
            assert_eq!(listed.exposure, "hint");
            assert_eq!(listed.state, "active");
            assert!((listed.trust - m.trust).abs() < 1e-4);
        }
        // 100 days: 0.5 + (5/7 - 0.5) * exp(-1) = 0.5788
        let m = store.search(&[1.0, 0.0], 3, false).unwrap().remove(0);
        assert!((m.trust - 0.5788).abs() < 1e-3, "trust {}", m.trust);
    }

    #[test]
    fn exposure_label_equals_the_integer_rule_when_nothing_has_decayed() {
        for s in 0..60i64 {
            for f in 0..60i64 {
                let trust = decayed_trust(posterior_trust(s, f), 0.0, 0.01);
                let expected = if s + f == 0 {
                    "trial"
                } else if crate::quality::meets_follow(s, f) {
                    "follow"
                } else {
                    "hint"
                };
                assert_eq!(
                    exposure_label("active", s, f, trust),
                    expected,
                    "s={s} f={f}"
                );
            }
        }
        assert_eq!(exposure_label("quarantined", 5, 0, 0.9), "hidden");
        assert_eq!(exposure_label("shadow", 5, 0, 0.9), "hidden");
        assert_eq!(exposure_label("trial", 0, 0, 0.5), "trial");
    }

    #[test]
    fn reinforce_declared_is_idempotent_across_non_consecutive_sessions() {
        let store = Store::in_memory().unwrap();
        let id = store.insert("some lesson", &[1.0, 0.0]).unwrap();
        assert!(store.reinforce_declared(id, Some("s1")).unwrap());
        assert!(store.reinforce_declared(id, Some("s2")).unwrap());
        assert!(
            !store.reinforce_declared(id, Some("s1")).unwrap(),
            "s1 already voted; s2 in between must not reset that"
        );
        assert_eq!(raw_feedback_row(&store, id).reinforcement_count, 2);
        assert!(!store.reinforce_declared(id, Some("s2")).unwrap());
        assert!(store.reinforce_declared(id, Some("s3")).unwrap());
        assert_eq!(raw_feedback_row(&store, id).reinforcement_count, 3);
        assert_eq!(state_of(&store, id), "active");
        assert_eq!(feedback_event_count(&store, "success"), 3);
    }

    #[test]
    fn blank_keys_are_never_deduplicated_and_keys_are_trimmed() {
        let store = Store::in_memory().unwrap();
        let id = store.insert("some lesson", &[1.0, 0.0]).unwrap();
        for blank in ["", "   ", "\t\n"] {
            assert!(store.reinforce_declared(id, Some(blank)).unwrap());
            assert!(store.reinforce_declared(id, Some(blank)).unwrap());
        }
        assert_eq!(raw_feedback_row(&store, id).reinforcement_count, 6);
        assert_eq!(
            feedback_event_count(&store, "success"),
            0,
            "blank keys are not stored"
        );

        let id2 = store.insert("another lesson", &[0.0, 1.0]).unwrap();
        assert!(store.reinforce_declared(id2, Some("s1")).unwrap());
        assert!(
            !store.reinforce_declared(id2, Some("  s1 ")).unwrap(),
            "trimmed"
        );

        let id3 = store.insert("third lesson", &[0.5, 0.5]).unwrap();
        assert_eq!(
            store
                .penalize_if_used_with_event(&[id3], 1.0, Some(" "))
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            store
                .penalize_if_used_with_event(&[id3], 1.0, Some(" "))
                .unwrap()
                .len(),
            1
        );
        assert_eq!(raw_feedback_row(&store, id3).failure_count, 2);
        assert_eq!(feedback_event_count(&store, "failure"), 0);
    }

    #[test]
    fn penalize_counts_a_repeated_id_once_per_call() {
        let store = Store::in_memory().unwrap();
        let a = store.insert("lesson a", &[1.0, 0.0]).unwrap();
        let b = store.insert("lesson b", &[0.0, 1.0]).unwrap();
        let out = store.penalize_if_used(&[a, b, a, a, b], 1.0).unwrap();
        assert_eq!(out.iter().map(|o| o.id).collect::<Vec<_>>(), vec![a, b]);
        assert_eq!(raw_feedback_row(&store, a).failure_count, 1);
        assert_eq!(raw_feedback_row(&store, b).failure_count, 1);
        // Separate calls without an event id each count.
        store.penalize_if_used(&[a], 1.0).unwrap();
        assert_eq!(raw_feedback_row(&store, a).failure_count, 2);
    }

    #[test]
    fn penalize_event_id_is_idempotent_and_none_still_reaches_quarantine() {
        let store = Store::in_memory().unwrap();
        let a = store.insert("lesson a", &[1.0, 0.0]).unwrap();
        let first = store
            .penalize_if_used_with_event(&[a], 1.0, Some("e1"))
            .unwrap();
        assert_eq!(first.len(), 1);
        let replay = store
            .penalize_if_used_with_event(&[a], 1.0, Some("e1"))
            .unwrap();
        assert!(replay.is_empty(), "same event replayed: nothing recorded");
        assert_eq!(raw_feedback_row(&store, a).failure_count, 1);
        assert_eq!(state_of(&store, a), "trial");
        // A different event is a different outcome; s = 0, f = 2 quarantines.
        let second = store
            .penalize_if_used_with_event(&[a], 1.0, Some("e2"))
            .unwrap();
        assert_eq!(second.len(), 1);
        assert_eq!(raw_feedback_row(&store, a).failure_count, 2);
        assert_eq!(state_of(&store, a), "quarantined");

        // Without an event id (the MCP default) a single session can still quarantine.
        let b = store.insert("lesson b", &[0.0, 1.0]).unwrap();
        store.penalize_if_used(&[b], 1.0).unwrap();
        store.penalize_if_used(&[b], 1.0).unwrap();
        assert_eq!(state_of(&store, b), "quarantined");

        // Keys are scoped per memory and per kind.
        let c = store.insert("lesson c", &[0.5, 0.5]).unwrap();
        let d = store.insert("lesson d", &[0.7, 0.3]).unwrap();
        assert_eq!(
            store
                .penalize_if_used_with_event(&[c, d], 1.0, Some("e1"))
                .unwrap()
                .len(),
            2
        );
        assert!(
            store.reinforce_declared(c, Some("e1")).unwrap(),
            "a session id is not an event id"
        );
        assert_eq!(raw_feedback_row(&store, c).failure_count, 1);
        assert_eq!(raw_feedback_row(&store, c).reinforcement_count, 1);

        // One batch mixing a fresh id and an already-claimed id only penalizes the fresh one.
        let e = store.insert("lesson e", &[0.2, 0.8]).unwrap();
        let mixed = store
            .penalize_if_used_with_event(&[c, e, c], 1.0, Some("e1"))
            .unwrap();
        assert_eq!(mixed.iter().map(|o| o.id).collect::<Vec<_>>(), vec![e]);
        assert_eq!(raw_feedback_row(&store, c).failure_count, 1);
    }

    #[test]
    fn penalize_severity_is_a_gate_and_non_finite_values_record_nothing() {
        let store = Store::in_memory().unwrap();
        let id = store.insert("some lesson", &[1.0, 0.0]).unwrap();
        for sev in [0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let out = store.penalize_if_used(&[id], sev).unwrap();
            assert_eq!(out.len(), 1, "severity {sev}");
            assert_eq!(out[0].trust_before, out[0].trust_after, "severity {sev}");
            assert_eq!(
                raw_feedback_row(&store, id).failure_count,
                0,
                "severity {sev}"
            );
        }
        // A no-op never claims an event id.
        assert_eq!(
            store
                .penalize_if_used_with_event(&[id], f32::NAN, Some("e1"))
                .unwrap()
                .len(),
            1
        );
        assert_eq!(feedback_event_count(&store, "failure"), 0);
        // Any finite value > 0 is exactly one failure: 0.5 == 1.0 == 7.0.
        for (n, sev) in [0.5f32, 1.0, 7.0].into_iter().enumerate() {
            store.penalize_if_used(&[id], sev).unwrap();
            let expected = (n + 1) as i64;
            if state_of(&store, id) == "quarantined" {
                break; // s = 0 quarantines at f = 2; later calls skip the row
            }
            assert_eq!(
                raw_feedback_row(&store, id).failure_count,
                expected,
                "severity {sev}"
            );
        }
    }

    #[test]
    fn migration_v4_backfills_the_last_reinforcing_session_and_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v3.db");
        let path = path.to_str().unwrap();
        let (a, b, c) = {
            let store = Store::open_ns(path, "default").unwrap();
            assert_eq!(user_version_of(&store), 4);
            let a = store.insert("lesson a", &[1.0, 0.0, 0.0]).unwrap();
            let b = store.insert("lesson b", &[0.0, 1.0, 0.0]).unwrap();
            let c = store.insert("lesson c", &[0.0, 0.0, 1.0]).unwrap();
            assert!(store.reinforce_declared(a, Some("s1")).unwrap());
            (a, b, c)
        };
        {
            // Rewind to what a v3 engine left behind: no events table, version 3, and
            // only `trust_last_session_id` remembering the last reinforcing session.
            let conn = Connection::open(path).unwrap();
            conn.execute_batch("DROP TABLE feedback_events; PRAGMA user_version = 3;")
                .unwrap();
            conn.execute(
                "UPDATE memories SET reinforcement_count = 1, trust_last_session_id = '  legacy '
                 WHERE id = ?1",
                params![b],
            )
            .unwrap();
            conn.execute(
                "UPDATE memories SET trust_last_session_id = '   ' WHERE id = ?1",
                params![c],
            )
            .unwrap();
        }
        let store = Store::open_ns(path, "default").unwrap();
        assert_eq!(user_version_of(&store), 4);
        assert_eq!(
            feedback_event_count(&store, "success"),
            2,
            "a and b; blank c skipped"
        );
        assert_eq!(feedback_event_count(&store, "failure"), 0);
        assert!(
            !store.reinforce_declared(a, Some("s1")).unwrap(),
            "v3 guard survives"
        );
        assert!(
            !store.reinforce_declared(b, Some("legacy")).unwrap(),
            "trimmed backfill"
        );
        assert!(store.reinforce_declared(a, Some("s2")).unwrap());
        assert!(store.reinforce_declared(c, Some("s1")).unwrap());
        drop(store);

        // Reopening a v4 database changes nothing.
        let store = Store::open_ns(path, "default").unwrap();
        assert_eq!(user_version_of(&store), 4);
        assert_eq!(feedback_event_count(&store, "success"), 4);
    }

    #[test]
    fn feedback_events_are_removed_with_their_memory() {
        let store = Store::in_memory().unwrap();
        let a = store.insert("lesson a", &[1.0, 0.0]).unwrap();
        let b = store.insert("lesson b", &[0.0, 1.0]).unwrap();
        assert!(store.reinforce_declared(a, Some("s1")).unwrap());
        store
            .penalize_if_used_with_event(&[b], 1.0, Some("e1"))
            .unwrap();
        assert_eq!(feedback_event_count(&store, "success"), 1);
        assert_eq!(feedback_event_count(&store, "failure"), 1);

        assert!(store.forget(a).unwrap());
        assert_eq!(feedback_event_count(&store, "success"), 0);
        assert_eq!(feedback_event_count(&store, "failure"), 1);

        store.clear().unwrap();
        assert_eq!(feedback_event_count(&store, "failure"), 0);

        // ids are AUTOINCREMENT, so a new row never inherits a deleted row's events.
        let fresh = store.insert("lesson a", &[1.0, 0.0]).unwrap();
        assert!(fresh > a);
        assert!(store.reinforce_declared(fresh, Some("s1")).unwrap());
    }

    // ---- startup transaction, legacy upgrade, HNSW gating ----------------------------

    fn raw_user_version(path: &str) -> i64 {
        Connection::open(path)
            .unwrap()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap()
    }

    fn object_exists(path: &str, kind: &str, name: &str) -> bool {
        Connection::open(path)
            .unwrap()
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = ?1 AND name = ?2",
                params![kind, name],
                |r| r.get::<_, i64>(0),
            )
            .unwrap()
            > 0
    }

    /// A `memories` table as it looked before the quality columns existed, with one row.
    fn create_legacy_pre_v2_db(path: &str) {
        let conn = Connection::open(path).unwrap();
        conn.execute_batch(
            "CREATE TABLE memories (
                 id         INTEGER PRIMARY KEY AUTOINCREMENT,
                 content    TEXT    NOT NULL,
                 embedding  BLOB    NOT NULL,
                 created_at INTEGER NOT NULL DEFAULT (strftime('%s', 'now'))
             );",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO memories (content, embedding) VALUES (?1, ?2)",
            params!["old lesson", vec_to_blob(&[1.0, 0.0])],
        )
        .unwrap();
    }

    fn open_concurrently(path: &str, threads: usize) {
        let barrier = Arc::new(std::sync::Barrier::new(threads));
        let handles: Vec<_> = (0..threads)
            .map(|i| {
                let path = path.to_string();
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || -> Result<()> {
                    barrier.wait();
                    Store::open_ns_with_config(&path, &format!("ns{i}"), ScoringConfig::default())?;
                    Ok(())
                })
            })
            .collect();
        for h in handles {
            h.join()
                .expect("opener thread panicked")
                .expect("concurrent open failed");
        }
    }

    #[test]
    fn concurrent_first_open_of_a_new_file_is_safe() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fresh.db").to_str().unwrap().to_string();
        open_concurrently(&path, 8);
        assert_eq!(raw_user_version(&path), 4);
        let mode: String = Connection::open(&path)
            .unwrap()
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
    }

    #[test]
    fn pre_v2_table_is_upgraded_on_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy.db").to_str().unwrap().to_string();
        create_legacy_pre_v2_db(&path);

        let store = Store::open_ns_with_config(&path, "default", ScoringConfig::default()).unwrap();
        assert_eq!(store.count().unwrap(), 1, "legacy row must survive");
        drop(store);

        assert_eq!(raw_user_version(&path), 4);
        for name in [
            "idx_memories_created_at",
            "idx_memories_claim_key",
            "idx_memories_store_state",
            "idx_memories_namespace",
        ] {
            assert!(object_exists(&path, "index", name), "missing index {name}");
        }
        assert!(object_exists(&path, "table", "prototype_checkpoints"));
        assert!(object_exists(&path, "table", "feedback_events"));
    }

    #[test]
    fn concurrent_open_of_a_pre_v2_table_is_safe() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy.db").to_str().unwrap().to_string();
        create_legacy_pre_v2_db(&path);
        open_concurrently(&path, 8);
        assert_eq!(raw_user_version(&path), 4);
    }

    #[test]
    fn reopen_from_user_version_zero_reaches_current_and_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("zero.db").to_str().unwrap().to_string();
        drop(Store::open_ns_with_config(&path, "default", ScoringConfig::default()).unwrap());
        Connection::open(&path)
            .unwrap()
            .execute_batch(
                "DROP TABLE prototype_checkpoints;
                 DROP TABLE feedback_events;
                 PRAGMA user_version = 0;",
            )
            .unwrap();

        for _ in 0..2 {
            drop(Store::open_ns_with_config(&path, "default", ScoringConfig::default()).unwrap());
            assert_eq!(raw_user_version(&path), 4);
            assert!(object_exists(&path, "table", "prototype_checkpoints"));
            assert!(object_exists(&path, "table", "feedback_events"));
        }
    }

    fn circle_vec(theta: f32) -> Vec<f32> {
        vec![theta.cos(), theta.sin(), 0.0]
    }

    fn hnsw_state(store: &Store) -> (bool, bool) {
        let inner = store.inner.read().unwrap();
        (inner.hnsw_dirty, inner.hnsw.is_some())
    }

    fn exercise_scan_only_callers(store: &Store, query: &[f32]) {
        store.max_similarity(query).unwrap();
        assert_eq!(
            hnsw_state(store),
            (true, false),
            "max_similarity rebuilt HNSW"
        );
        store.corroborate_shadow("memory text", query, &[]).unwrap();
        assert_eq!(
            hnsw_state(store),
            (true, false),
            "corroborate_shadow rebuilt HNSW"
        );
        assert_eq!(store.search_plain(query, 1).unwrap().len(), 1);
        assert_eq!(
            hnsw_state(store),
            (true, false),
            "search_plain rebuilt HNSW"
        );
    }

    fn assert_search_builds_hnsw_and_is_accurate(store: &Store, query: &[f32]) {
        let hits = store.search(query, 1, false).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].content, "memory 2");
        assert_eq!(hnsw_state(store), (false, true), "search must build HNSW");
    }

    fn small_hnsw_config() -> ScoringConfig {
        ScoringConfig {
            hnsw_threshold: 4,
            ..ScoringConfig::default()
        }
    }

    #[test]
    fn scan_only_callers_do_not_rebuild_hnsw_in_memory() {
        let store = Store::in_memory_with_config(small_hnsw_config()).unwrap();
        for i in 0..6 {
            store
                .insert(&format!("memory {i}"), &circle_vec(i as f32 * 0.3))
                .unwrap();
        }
        let query = circle_vec(0.62);
        assert_eq!(hnsw_state(&store), (true, false));
        exercise_scan_only_callers(&store, &query);
        assert_search_builds_hnsw_and_is_accurate(&store, &query);
    }

    #[test]
    fn scan_only_callers_do_not_rebuild_hnsw_after_cold_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cold.db").to_str().unwrap().to_string();
        {
            let store = Store::open_ns_with_config(&path, "default", small_hnsw_config()).unwrap();
            for i in 0..6 {
                store
                    .insert(&format!("memory {i}"), &circle_vec(i as f32 * 0.3))
                    .unwrap();
            }
        }
        let store = Store::open_ns_with_config(&path, "default", small_hnsw_config()).unwrap();
        assert!(!store.inner.read().unwrap().embedding_cache_loaded);
        let query = circle_vec(0.62);
        exercise_scan_only_callers(&store, &query);
        assert!(store.inner.read().unwrap().embedding_cache_loaded);
        assert_search_builds_hnsw_and_is_accurate(&store, &query);
    }

    // ---- single-process cache coherence ---------------------------------------------

    /// Tiny deterministic PRNG so stress tests need no extra dependencies.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }
    }

    fn live_ids(store: &Store) -> Vec<i64> {
        let conn = store.pool.get().unwrap();
        let mut stmt = conn
            .prepare(
                "SELECT id FROM memories
                 WHERE namespace = ?1 AND archived = 0 AND superseded_by IS NULL
                 ORDER BY id",
            )
            .unwrap();
        let ids = stmt
            .query_map(params![store.namespace], |r| r.get(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        ids
    }

    /// Every SQLite-derived in-memory value must equal what a cold reload would build.
    /// Requires a warm cache: checking an unloaded cache would prove nothing.
    fn assert_cache_coherent(store: &Store) {
        let conn = store.pool.get().unwrap();
        let mut stmt = conn
            .prepare(
                "SELECT id, store_state, reinforcement_count + failure_count, fingerprint
                 FROM memories
                 WHERE namespace = ?1 AND archived = 0 AND superseded_by IS NULL
                 ORDER BY id",
            )
            .unwrap();
        let rows: Vec<(i64, String, i64, String)> = stmt
            .query_map(params![store.namespace], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        let inner = store.inner.read().unwrap();
        assert!(
            inner.embedding_cache_loaded,
            "cache must be warm for this check"
        );

        let mut cached: Vec<i64> = inner.embedding_cache.iter().map(|(id, _)| *id).collect();
        let n = cached.len();
        cached.sort_unstable();
        cached.dedup();
        assert_eq!(cached.len(), n, "duplicate ids in embedding_cache");
        let db_ids: Vec<i64> = rows.iter().map(|r| r.0).collect();
        assert_eq!(cached, db_ids, "embedding_cache ids diverged from SQLite");

        let in_cache = |id: &&i64| cached.binary_search(id).is_ok();
        let hidden: HashSet<i64> = inner.hidden.iter().filter(in_cache).copied().collect();
        let db_hidden: HashSet<i64> = rows
            .iter()
            .filter(|r| !is_live_state(&r.1))
            .map(|r| r.0)
            .collect();
        assert_eq!(hidden, db_hidden, "hidden set diverged from store_state");
        let verified: HashSet<i64> = inner.verified.iter().filter(in_cache).copied().collect();
        let db_verified: HashSet<i64> = rows.iter().filter(|r| r.2 > 0).map(|r| r.0).collect();
        assert_eq!(
            verified, db_verified,
            "verified set diverged from feedback counts"
        );

        if inner.fingerprints_loaded {
            let db_fps: HashSet<String> = rows
                .iter()
                .filter(|r| !r.3.is_empty())
                .map(|r| r.3.clone())
                .collect();
            assert_eq!(inner.fingerprints, db_fps, "fingerprint set diverged");
        }
    }

    fn assert_unique_ids(results: &[Memory], what: &str) {
        let mut ids: Vec<i64> = results.iter().map(|m| m.id).collect();
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), n, "{what} returned a memory twice");
    }

    fn stress_config() -> ScoringConfig {
        ScoringConfig {
            hnsw_threshold: 8,
            trial_cap: 256,
            ..ScoringConfig::default()
        }
    }

    /// Mixed concurrent writers and readers on clones of one file-backed store. Every
    /// write is this store's own, so the warm caches must match SQLite exactly at the end,
    /// and no read may ever return the same memory twice.
    #[test]
    fn concurrent_own_writes_keep_warm_caches_coherent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("coherent.db");
        let store =
            Store::open_ns_with_config(path.to_str().unwrap(), "default", stress_config()).unwrap();
        for i in 0..12 {
            store
                .insert(&format!("seed {i}"), &circle_vec(i as f32 * 0.25))
                .unwrap();
        }
        assert!(store.max_similarity(&circle_vec(0.0)).unwrap() > 0.9);

        let handles: Vec<_> = (0..6u64)
            .map(|t| {
                let s = store.clone();
                std::thread::spawn(move || {
                    let mut rng = Lcg(t + 1);
                    for n in 0..60 {
                        let pick = |rng: &mut Lcg| {
                            let ids = live_ids(&s);
                            (!ids.is_empty()).then(|| ids[rng.next() as usize % ids.len()])
                        };
                        match (t + n) % 6 {
                            0 | 1 => {
                                let theta = (rng.next() % 628) as f32 / 100.0;
                                s.insert(&format!("t{t} n{n}"), &circle_vec(theta)).unwrap();
                            }
                            2 => {
                                if let Some(id) = pick(&mut rng) {
                                    s.forget(id).unwrap();
                                }
                            }
                            3 => {
                                if let Some(id) = pick(&mut rng) {
                                    s.penalize_if_used(&[id], 1.0).unwrap();
                                    s.unquarantine(id).unwrap();
                                }
                            }
                            4 => {
                                if let Some(id) = pick(&mut rng) {
                                    s.reinforce_declared(id, Some(&format!("s{t}-{n}")))
                                        .unwrap();
                                }
                            }
                            _ => {
                                let q = circle_vec((rng.next() % 628) as f32 / 100.0);
                                assert_unique_ids(&s.search(&q, 64, true).unwrap(), "search");
                                assert_unique_ids(&s.search_plain(&q, 64).unwrap(), "search_plain");
                                s.max_similarity(&q).unwrap();
                            }
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        store.refresh_external_state().unwrap();
        store.max_similarity(&circle_vec(0.0)).unwrap();
        assert_cache_coherent(&store);
    }

    /// `remember` checks the (cached) fingerprint set and inserts later. Another
    /// connection can store the same text in between; the insert must re-check inside
    /// its own write transaction instead of creating a duplicate row.
    #[test]
    fn insert_if_new_rechecks_the_fingerprint_inside_the_write_transaction() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dedup.db");
        let path = path.to_str().unwrap();
        let a = Store::open_ns(path, "default").unwrap();
        let b = Store::open_ns(path, "default").unwrap();
        let meta = QualityMeta::default_active("same lesson from two writers");
        assert!(!a.fingerprint_exists(&meta.fingerprint).unwrap());

        let id_b = b
            .insert_with_quality_if_new("same lesson from two writers", &[1.0, 0.0], &meta)
            .unwrap();
        assert!(id_b.is_some());
        let id_a = a
            .insert_with_quality_if_new("same lesson from two writers", &[1.0, 0.0], &meta)
            .unwrap();
        assert_eq!(id_a, None, "the second writer must see the first one's row");
        assert_eq!(a.count().unwrap(), 1);
        assert!(a.fingerprint_exists(&meta.fingerprint).unwrap());
        // The plain insert keeps its unconditional contract.
        a.insert_with_quality("same lesson from two writers", &[1.0, 0.0], &meta)
            .unwrap();
        assert_eq!(a.count().unwrap(), 2);
    }

    /// A file store whose monitor fails at once on a held lock, plus a second
    /// connection that holds the write lock.
    fn blocked_store(dir: &std::path::Path) -> (Store, Connection) {
        let path = dir.join("busy.db");
        let path = path.to_str().unwrap();
        let store = Store::open_ns(path, "default").unwrap();
        store
            .coherence_lock()
            .unwrap()
            .monitor
            .as_ref()
            .unwrap()
            .execute_batch("PRAGMA busy_timeout=0;")
            .unwrap();
        let blocker = Connection::open(path).unwrap();
        blocker.execute_batch("BEGIN IMMEDIATE;").unwrap();
        (store, blocker)
    }

    fn touch(conn: &mut Connection) -> Result<()> {
        conn.execute("UPDATE memories SET last_used_at = 1", [])?;
        Ok(())
    }

    #[test]
    fn busy_write_is_retried_once_the_other_writer_releases() {
        let dir = tempfile::tempdir().unwrap();
        let (store, blocker) = blocked_store(dir.path());
        let (mut attempts, mut applied) = (0, 0);
        store
            .with_write_connection(
                |conn| {
                    attempts += 1;
                    let result = touch(conn);
                    if attempts == 1 {
                        assert!(result.as_ref().is_err_and(is_busy), "{result:?}");
                        blocker.execute_batch("ROLLBACK;").unwrap();
                    }
                    result
                },
                |_, _| applied += 1,
            )
            .unwrap();
        assert_eq!((attempts, applied), (2, 1));
    }

    #[test]
    fn busy_write_gives_up_after_the_attempt_limit() {
        let dir = tempfile::tempdir().unwrap();
        let (store, _blocker) = blocked_store(dir.path());
        let mut attempts = 0;
        let result = store.with_write_connection(
            |conn| {
                attempts += 1;
                touch(conn)
            },
            |_, _| panic!("a failed write must not patch the caches"),
        );
        assert!(result.as_ref().is_err_and(is_busy), "{result:?}");
        assert_eq!(attempts, MAX_WRITE_ATTEMPTS);
    }

    #[test]
    fn non_busy_write_error_is_not_retried() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fatal.db");
        let store = Store::open_ns(path.to_str().unwrap(), "default").unwrap();
        let mut attempts = 0;
        let result = store.with_write_connection(
            |conn| {
                attempts += 1;
                conn.execute("UPDATE memories SET no_such_column = 1", [])?;
                Ok(())
            },
            |_, _| {},
        );
        assert!(result.is_err());
        assert_eq!(attempts, 1);
    }

    /// Own `forget`, `clear`, `maintenance_pass` and `update_imported_metadata` run on the
    /// monitor connection and patch the caches; they used to go through the pool and
    /// drop every cache (a full reload and HNSW rebuild after each call).
    #[test]
    fn own_deletes_and_imports_patch_warm_caches_instead_of_dropping_them() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("warm.db");
        let store = Store::open_ns(path.to_str().unwrap(), "default").unwrap();
        let ids: Vec<i64> = (0..5)
            .map(|i| {
                store
                    .insert(&format!("warm {i}"), &circle_vec(i as f32))
                    .unwrap()
            })
            .collect();
        store.max_similarity(&circle_vec(0.0)).unwrap();
        let warm = |s: &Store| s.inner.read().unwrap().embedding_cache_loaded;
        assert!(warm(&store));

        assert!(store.forget(ids[0]).unwrap());
        assert!(warm(&store), "forget dropped the cache");
        assert_cache_coherent(&store);

        store
            .update_imported_metadata(&[ids[1]], Some(0.9), 3, 0.9, 0.9, None)
            .unwrap();
        assert!(warm(&store), "import metadata dropped the cache");
        assert_cache_coherent(&store);

        store
            .pool
            .get()
            .unwrap()
            .execute(
                "UPDATE memories SET importance_base = 0.05, created_at = created_at - 40 * 86400
                 WHERE id = ?1",
                params![ids[2]],
            )
            .unwrap();
        store.max_similarity(&circle_vec(0.0)).unwrap(); // observe the raw write, reload
        store.maintenance_pass().unwrap();
        assert!(warm(&store), "maintenance dropped the cache");
        assert_eq!(live_ids(&store), vec![ids[1], ids[3], ids[4]]);
        assert_cache_coherent(&store);

        store.clear().unwrap();
        assert!(warm(&store));
        assert_cache_coherent(&store);
        let again = store.insert("warm 3", &circle_vec(3.0)).unwrap();
        assert!(again > ids[4]);
        assert_cache_coherent(&store);
    }

    /// A second store on the same file stands in for another process: its commits force
    /// invalidations and lazy reloads while this store's threads read and write.
    #[test]
    fn external_commits_during_concurrent_use_never_duplicate_results() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("external.db");
        let path = path.to_str().unwrap().to_string();
        let store = Store::open_ns_with_config(&path, "default", stress_config()).unwrap();
        let external = Store::open_ns_with_config(&path, "default", stress_config()).unwrap();

        let mut handles: Vec<_> = (0..4u64)
            .map(|t| {
                let s = store.clone();
                std::thread::spawn(move || {
                    let mut rng = Lcg(t + 11);
                    for n in 0..30 {
                        let q = circle_vec((rng.next() % 628) as f32 / 100.0);
                        if (t + n) % 2 == 0 {
                            s.insert(&format!("own t{t} n{n}"), &q).unwrap();
                        } else {
                            assert_unique_ids(&s.search(&q, 64, false).unwrap(), "search");
                            s.fingerprint_exists("absent").unwrap();
                        }
                    }
                })
            })
            .collect();
        handles.push(std::thread::spawn(move || {
            for n in 0..30 {
                let id = external
                    .insert(&format!("external {n}"), &circle_vec(n as f32 * 0.1))
                    .unwrap();
                if n % 3 == 0 {
                    external.forget(id).unwrap();
                }
            }
        }));
        for h in handles {
            h.join().unwrap();
        }
        store.refresh_external_state().unwrap();
        store.max_similarity(&circle_vec(0.0)).unwrap();
        assert_cache_coherent(&store);
        // 4 threads x 15 own inserts, plus 30 external inserts minus 10 forgotten.
        let expected = 4 * 15 + 30 - 10;
        assert_eq!(store.count().unwrap(), expected);
    }

    #[test]
    fn resolve_contradictions_skips_quarantined_probationary_and_superseded_targets() {
        let store = Store::in_memory().unwrap();
        let make_row = |content: &str, state: &str| {
            let mut meta = QualityMeta::default_active(content);
            meta.store_state = state.to_string();
            meta.claim_value = Some("positive".to_string());
            store
                .insert_with_quality(content, &[1.0, 0.0], &meta)
                .unwrap()
        };

        let q_id = make_row("Always allow retry on timeout", "quarantined");
        let p_id = make_row("Always allow retry on socket reset", "probationary");
        let s_id = make_row("Always allow retry on connection drop", "trial");
        let winner_id = make_row("Always allow retry on transient errors", "trial");
        {
            let conn = store.pool.get().unwrap();
            conn.execute(
                "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
                params![winner_id, s_id],
            )
            .unwrap();
        }
        let _rival = make_row("Never allow retry on timeout", "trial");

        let q_report = store.resolve_contradictions_detailed(q_id).unwrap();
        assert!(q_report.memory_exists);
        assert_eq!(
            q_report.skipped_reason.as_deref(),
            Some("state_quarantined")
        );
        assert_eq!(q_report.pairs_evaluated, 0);

        let p_report = store.resolve_contradictions_detailed(p_id).unwrap();
        assert!(p_report.memory_exists);
        assert_eq!(
            p_report.skipped_reason.as_deref(),
            Some("state_probationary")
        );
        assert_eq!(p_report.pairs_evaluated, 0);

        let s_report = store.resolve_contradictions_detailed(s_id).unwrap();
        assert!(s_report.memory_exists);
        assert_eq!(s_report.skipped_reason.as_deref(), Some("superseded"));
        assert_eq!(s_report.pairs_evaluated, 0);
    }

    #[test]
    fn update_imported_metadata_quarantines_shadow_and_probationary_and_syncs_cache() {
        let store = Store::in_memory().unwrap();
        let make_row = |content: &str, state: &str, emb: &[f32]| {
            let mut meta = QualityMeta::default_active(content);
            meta.store_state = state.to_string();
            store.insert_with_quality(content, emb, &meta).unwrap()
        };

        let shadow_q = make_row("shadow quarantined", "shadow", &[1.0, 0.0]);
        let prob_q = make_row("probationary quarantined", "probationary", &[0.0, 1.0]);
        let shadow_clean = make_row("shadow stays shadow", "shadow", &[0.7, 0.7]);
        let prob_clean = make_row(
            "probationary stays probationary",
            "probationary",
            &[-1.0, 0.0],
        );
        store.max_similarity(&[1.0, 0.0]).unwrap();

        store
            .update_imported_metadata_with_failures(
                &[shadow_q, prob_q],
                Some(0.2),
                0,
                5,
                0.5,
                0.5,
                None,
            )
            .unwrap();
        store
            .update_imported_metadata_with_failures(
                &[shadow_clean, prob_clean],
                Some(0.6),
                4,
                0,
                0.5,
                0.5,
                None,
            )
            .unwrap();

        assert_eq!(state_of(&store, shadow_q), "quarantined");
        assert_eq!(state_of(&store, prob_q), "quarantined");
        assert_eq!(state_of(&store, shadow_clean), "shadow");
        assert_eq!(state_of(&store, prob_clean), "probationary");
        assert_cache_coherent(&store);
        assert!(store.unquarantine(shadow_q).unwrap());
        assert!(store.unquarantine(prob_q).unwrap());
        assert_eq!(state_of(&store, shadow_q), "trial");
        assert_eq!(state_of(&store, prob_q), "trial");
        assert_cache_coherent(&store);
    }

    #[test]
    fn resolve_imported_state_never_clears_quarantine_or_resurrects_rejected() {
        assert_eq!(resolve_imported_state("rejected", 10, 0, false), "rejected");
        assert_eq!(resolve_imported_state("rejected", 0, 5, true), "rejected");
        assert_eq!(
            resolve_imported_state("quarantined", 10, 0, false),
            "quarantined"
        );
        assert_eq!(resolve_imported_state("shadow", 0, 5, false), "quarantined");
        assert_eq!(
            resolve_imported_state("probationary", 0, 5, false),
            "quarantined"
        );
        assert_eq!(resolve_imported_state("shadow", 0, 0, true), "quarantined");
        assert_eq!(resolve_imported_state("trial", 0, 0, true), "quarantined");
        assert_eq!(resolve_imported_state("shadow", 4, 0, false), "shadow");
        assert_eq!(
            resolve_imported_state("probationary", 4, 0, false),
            "probationary"
        );
        assert_eq!(resolve_imported_state("trial", 4, 0, false), "active");
        assert_eq!(resolve_imported_state("active", 0, 0, false), "trial");
    }
}
