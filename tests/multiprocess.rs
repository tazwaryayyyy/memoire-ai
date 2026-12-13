//! Separate-OS-process coherence tests for one shared WAL SQLite file.
//!
//! The parent test keeps a `Memoire` handle open with warm caches (a recall has loaded
//! the embedding cache and fingerprints and built the HNSW index, because the row count
//! is above the test's `hnsw_threshold`) while child processes mutate the same file. The
//! parent's very next call must observe each mutation.
//!
//! Children are this test binary re-executed with `--exact mp_child` and a role in
//! `MEMOIRE_MP_ROLE`. `mp_child` does nothing without that variable, so it passes
//! trivially in a normal run. The parent requires the child's `MP_CHILD_DONE` marker and
//! libtest's `1 passed`, so a filter that selected no test can never pass vacuously.
//!
//! A deterministic hashing embedder stands in for the ONNX model: no download, and
//! identical vectors in every process.

use std::collections::HashSet;
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};

use memoire::embedder::EmbedProvider;
use memoire::quality::{ContradictionMode, ScoringConfig};
use memoire::store::Memory;
use memoire::Memoire;

const ROLE: &str = "MEMOIRE_MP_ROLE";
const DB: &str = "MEMOIRE_MP_DB";
const ARG: &str = "MEMOIRE_MP_ARG";
const DIM: usize = 64;
const ALL: usize = 200;

/// Bag-of-words hashed into `DIM` buckets (FNV-1a), L2-normalised.
struct HashEmbedder;

fn embed_text(text: &str) -> Vec<f32> {
    let mut v = vec![0.0_f32; DIM];
    for word in text.split_whitespace() {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in word.to_lowercase().bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        v[(h % DIM as u64) as usize] += 1.0;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    } else {
        v[0] = 1.0;
    }
    v
}

impl EmbedProvider for HashEmbedder {
    fn embed(&self, texts: Vec<String>) -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| embed_text(t)).collect())
    }
    fn dim(&self) -> usize {
        DIM
    }
}

/// Test-only config (production defaults are untouched): every live row is returned
/// (`trial_cap`), HNSW is built from 4 rows on, and contradiction resolution is off so
/// that only the operations under test change row state.
fn open(db: &Path) -> Memoire {
    Memoire::new_ns_with_embedder(db.to_str().unwrap(), "default", Box::new(HashEmbedder))
        .unwrap()
        .with_scoring_config(ScoringConfig {
            trial_cap: 64,
            hnsw_threshold: 4,
            contradiction_mode: ContradictionMode::Off,
            ..ScoringConfig::default()
        })
}

fn seed_text(i: usize) -> String {
    format!("alpha topic note {i} kilo lima")
}

const BRAVO: &str = "bravo cross process note from the child";

fn live(m: &Memoire) -> Vec<Memory> {
    let all = m
        .recall_with_options("alpha topic note", ALL, false)
        .unwrap();
    assert_unique(&all);
    all
}

fn with_hidden(m: &Memoire) -> Vec<Memory> {
    let all = m
        .recall_with_options("alpha topic note", ALL, true)
        .unwrap();
    assert_unique(&all);
    all
}

fn find(rows: &[Memory], id: i64) -> Option<&Memory> {
    rows.iter().find(|m| m.id == id)
}

fn by_content<'a>(rows: &'a [Memory], content: &str) -> &'a Memory {
    rows.iter()
        .find(|m| m.content == content)
        .unwrap_or_else(|| panic!("{content:?} not recalled"))
}

fn assert_unique(rows: &[Memory]) {
    let ids: HashSet<i64> = rows.iter().map(|m| m.id).collect();
    assert_eq!(ids.len(), rows.len(), "a memory was returned twice");
}

fn one_id(ids: Vec<i64>) -> i64 {
    assert_eq!(
        ids.len(),
        1,
        "expected exactly one stored chunk, got {ids:?}"
    );
    ids[0]
}

// ---- child side ---------------------------------------------------------------------

#[test]
fn mp_child() {
    let Ok(role) = std::env::var(ROLE) else {
        return; // not a child process: nothing to do
    };
    // Surface any r2d2 connection error on stderr; the parent fails on it.
    let _ = env_logger::Builder::new()
        .parse_filters("r2d2=error")
        .try_init();
    let db = std::env::var(DB).expect("MEMOIRE_MP_DB");
    let arg = std::env::var(ARG).unwrap_or_default();
    let m = open(Path::new(&db));
    let ids = || -> Vec<i64> { arg.split(',').map(|s| s.parse().unwrap()).collect() };

    match role.as_str() {
        "insert" => {
            let bravo = one_id(m.remember(BRAVO).unwrap());
            // `arg` is a text the parent already stored: a duplicate here.
            assert!(m.remember(&arg).unwrap().is_empty(), "duplicate was stored");
            println!("MP_OUT bravo={bravo}");
        }
        "feedback" => {
            let (reinforce, penalize) = (ids()[0], ids()[1]);
            assert!(m
                .reinforce_declared(reinforce, Some("child-session"))
                .unwrap());
            assert_eq!(m.penalize_if_used(&[penalize], 1.0).unwrap().len(), 1);
            assert_eq!(m.penalize_if_used(&[penalize], 1.0).unwrap().len(), 1);
            let hidden = with_hidden(&m);
            assert_eq!(find(&hidden, penalize).unwrap().state, "quarantined");
        }
        "unquarantine" => assert!(m.unquarantine(ids()[0]).unwrap()),
        "forget" => assert!(m.forget(ids()[0]).unwrap()),
        "clear" => {
            m.clear().unwrap();
            assert_eq!(m.count().unwrap(), 0);
        }
        "worker" => worker(&m, &arg),
        other => panic!("unknown role {other}"),
    }
    drop(m);
    println!("MP_CHILD_DONE role={role}");
}

const SHARED: usize = 6;
const ROUNDS: usize = 8;
const WORKERS: usize = 3;
const SHARED_EVENT: &str = "one-failed-outcome";

fn contended_text(round: usize) -> String {
    format!("contended papa {round} quebec")
}

/// One round of the overlapping workload, run by every child and by the parent: a
/// duplicate of a shared text, a brand-new text that every process races to insert
/// first (at most one may store it), one unique insert, a recall, a reinforcement of
/// the first shared memory under a fresh session, and a replay of one shared failure
/// event.
fn workload_round(m: &Memoire, who: &str, round: usize) {
    assert!(m.remember(&seed_text(round % SHARED)).unwrap().is_empty());
    assert!(m.remember(&contended_text(round)).unwrap().len() <= 1);
    one_id(
        m.remember(&format!("{who} round {round} oscar note"))
            .unwrap(),
    );
    let rows = live(m);
    let first = by_content(&rows, &seed_text(0)).id;
    let second = by_content(&rows, &seed_text(1)).id;
    assert!(m
        .reinforce_declared(first, Some(&format!("{who}-round-{round}")))
        .unwrap());
    m.penalize_if_used_with_event(&[second], 1.0, Some(SHARED_EVENT))
        .unwrap();
}

fn worker(m: &Memoire, index: &str) {
    for round in 0..ROUNDS {
        workload_round(m, &format!("worker{index}"), round);
    }
}

// ---- parent side --------------------------------------------------------------------

fn child_command(role: &str, db: &Path, arg: &str) -> Command {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "mp_child", "--nocapture", "--test-threads=1"])
        .env(ROLE, role)
        .env(DB, db)
        .env(ARG, arg)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd
}

/// Check that the child ran the requested role to completion, and return its `MP_OUT`
/// lines.
fn checked(role: &str, out: Output) -> Vec<String> {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let context = format!("child {role}\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}");
    assert!(out.status.success(), "{} failed: {context}", out.status);
    let done = format!("MP_CHILD_DONE role={role}");
    // libtest prints `test mp_child ... ` without a newline before running the test,
    // so the child's first line can share a line with it: match markers anywhere.
    assert!(
        stdout.lines().any(|l| l.trim_end().ends_with(&done)),
        "role never completed: {context}"
    );
    assert!(
        stdout.contains("1 passed"),
        "--exact mp_child did not run exactly one test: {context}"
    );
    assert!(!stderr.contains("r2d2"), "pool error logged: {context}");
    stdout
        .lines()
        .filter_map(|l| {
            l.split_once("MP_OUT ")
                .map(|(_, rest)| rest.trim().to_owned())
        })
        .collect()
}

fn run_child(role: &str, db: &Path, arg: &str) -> Vec<String> {
    let out = child_command(role, db, arg).output().unwrap();
    checked(role, out)
}

fn spawn_child(role: &str, db: &Path, arg: &str) -> Child {
    child_command(role, db, arg).spawn().unwrap()
}

fn out_value(lines: &[String], key: &str) -> i64 {
    lines
        .iter()
        .find_map(|l| l.strip_prefix(&format!("{key}=")))
        .unwrap_or_else(|| panic!("child did not report {key}: {lines:?}"))
        .parse()
        .unwrap()
}

#[test]
fn warm_handle_observes_writes_from_another_os_process() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("shared.db");
    let a = open(&db);
    let seed: Vec<i64> = (0..6)
        .map(|i| one_id(a.remember(&seed_text(i)).unwrap()))
        .collect();

    // Warm every cache: embeddings + hidden/verified sets + HNSW (6 rows >= 4) via
    // recall, fingerprints via the duplicate check.
    assert_eq!(live(&a).len(), 6);
    assert!(a.remember(&seed_text(0)).unwrap().is_empty());

    // (a) external insert, and its duplicate rejection in both directions.
    let out = run_child("insert", &db, &seed_text(1));
    let bravo = out_value(&out, "bravo");
    let rows = live(&a);
    assert_eq!(rows.len(), 7);
    assert_eq!(
        find(&rows, bravo)
            .expect("child insert not visible")
            .content,
        BRAVO
    );
    assert!(
        a.remember(BRAVO).unwrap().is_empty(),
        "warm fingerprints missed the child's insert"
    );
    assert_eq!(a.count().unwrap(), 7);

    // (b) external reinforce + penalize -> quarantine hides the row here.
    let (x, y) = (seed[2], seed[3]);
    run_child("feedback", &db, &format!("{x},{y}"));
    let rows = live(&a);
    let xm = find(&rows, x).expect("reinforced row must stay visible");
    assert_eq!(xm.reinforcement_count, 1);
    assert_eq!(xm.exposure, "hint");
    assert!(find(&rows, y).is_none(), "quarantined row still recalled");
    assert_eq!(rows.len(), 6);
    assert_eq!(find(&with_hidden(&a), y).unwrap().state, "quarantined");
    assert!(
        !a.reinforce_declared(x, Some("child-session")).unwrap(),
        "the child's session already voted"
    );

    // (c) external unquarantine restores it.
    run_child("unquarantine", &db, &y.to_string());
    let rows = live(&a);
    assert_eq!(
        find(&rows, y)
            .expect("unquarantined row not restored")
            .state,
        "trial"
    );
    assert_eq!(rows.len(), 7);

    // (d) external forget releases the fingerprint; external clear empties everything.
    run_child("forget", &db, &x.to_string());
    let rows = live(&a);
    assert!(find(&rows, x).is_none(), "forgotten row still recalled");
    assert_eq!(a.count().unwrap(), 6);
    let reinserted = one_id(a.remember(&seed_text(2)).unwrap());
    assert!(reinserted > bravo);
    assert_eq!(find(&live(&a), reinserted).unwrap().content, seed_text(2));

    run_child("clear", &db, "");
    assert_eq!(a.count().unwrap(), 0);
    assert!(a.recall("alpha topic note", ALL).unwrap().is_empty());
    let fresh = one_id(a.remember(&seed_text(0)).unwrap());
    assert_eq!(live(&a).iter().map(|m| m.id).collect::<Vec<_>>(), [fresh]);

    drop(a); // close every handle before the temp dir is removed (Windows)
    drop(dir);
}

#[test]
fn overlapping_processes_keep_one_consistent_database() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("overlap.db");
    let a = open(&db);
    for i in 0..SHARED {
        one_id(a.remember(&seed_text(i)).unwrap());
    }
    assert_eq!(live(&a).len(), SHARED);

    let children: Vec<Child> = (0..WORKERS)
        .map(|w| spawn_child("worker", &db, &w.to_string()))
        .collect();
    for round in 0..ROUNDS {
        workload_round(&a, "parent", round);
    }
    for child in children {
        checked("worker", child.wait_with_output().unwrap());
    }

    let writers = WORKERS + 1;
    // Seeds, one unique row per writer and round, and each contended text exactly once.
    let expected = SHARED + writers * ROUNDS + ROUNDS;
    assert_eq!(a.count().unwrap() as usize, expected);
    let rows = live(&a);
    assert_eq!(rows.len(), expected, "warm recall disagrees with count()");
    let first = by_content(&rows, &seed_text(0));
    assert_eq!(first.reinforcement_count as usize, writers * ROUNDS);
    assert_eq!(first.state, "active");
    assert_eq!(by_content(&rows, &seed_text(1)).state, "trial");

    // Independent check straight from SQLite.
    {
        let conn = rusqlite::Connection::open(&db).unwrap();
        let ids_in_db: HashSet<i64> = conn
            .prepare("SELECT id FROM memories WHERE archived = 0 AND superseded_by IS NULL")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        let recalled: HashSet<i64> = rows.iter().map(|m| m.id).collect();
        assert_eq!(
            recalled, ids_in_db,
            "warm caches diverged from the shared file"
        );
        let duplicated: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM (SELECT fingerprint FROM memories
                 GROUP BY namespace, fingerprint HAVING COUNT(*) > 1)",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(duplicated, 0, "a fingerprint was stored twice");
        let failures: i64 = conn
            .query_row(
                "SELECT failure_count FROM memories WHERE content = ?1",
                [seed_text(1)],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(failures, 1, "one event id must count once across processes");
        let votes: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM feedback_events WHERE kind = 'success'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(votes as usize, writers * ROUNDS);
    }

    drop(a);
    drop(dir);
}
