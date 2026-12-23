//! Imported snapshots are untrusted input: by default only `content` is used,
//! and even the opt-in "restore" mode clamps every metadata field.

use memoire::quality::{
    AdmissionMode, IngestionOracle, ScoringConfig, StrongVerifyResult, WeakVerifyResult,
};
use memoire::store::{Memory, IMPORT_MAX_REINFORCEMENT};
use memoire::{embedder::EmbedProvider, ImportTrust, Memoire};
use serde_json::json;

const CONTENT: &str = "always validate external inputs before processing user data";
const QUERY: &str = "validate external inputs";

/// Deterministic bag-of-words embedder so these tests run offline.
struct TestEmbedder;

impl TestEmbedder {
    const DIM: usize = 384;
}

impl EmbedProvider for TestEmbedder {
    fn embed(&self, texts: Vec<String>) -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|text| {
                let mut v = vec![0.0_f32; Self::DIM];
                for token in text.split(|c: char| !c.is_ascii_alphanumeric()) {
                    if token.is_empty() {
                        continue;
                    }
                    let h = token
                        .to_ascii_lowercase()
                        .bytes()
                        .fold(0xcbf29ce484222325_u64, |h, b| {
                            (h ^ b as u64).wrapping_mul(0x100000001b3)
                        });
                    v[h as usize % Self::DIM] += 1.0;
                }
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 0.0 {
                    v.iter_mut().for_each(|x| *x /= norm);
                }
                v
            })
            .collect())
    }

    fn dim(&self) -> usize {
        Self::DIM
    }
}

fn fresh() -> Memoire {
    Memoire::in_memory_with_embedder(Box::new(TestEmbedder)).expect("in-memory Memoire")
}

fn now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64
}

fn snapshot(entry: serde_json::Value) -> serde_json::Value {
    let mut entry = entry;
    entry["content"] = json!(CONTENT);
    json!({ "memoire_export_version": 1, "namespace": "default", "memories": [entry] })
}

fn hostile() -> serde_json::Value {
    snapshot(json!({
        "trust_ema": 1.0,
        "reinforcement_count": 9_999_999,
        "importance_base": 1.0,
        "confidence": 1.0,
        "created_at": 9_999_999_999_i64,
    }))
}

#[test]
fn default_import_ignores_hostile_metadata() {
    let imported = fresh();
    assert_eq!(imported.import_namespace(&hostile()).unwrap(), 1);

    let baseline = fresh();
    baseline.remember(CONTENT).unwrap();

    let got = imported.recall(QUERY, 1).unwrap().remove(0);
    let want = baseline.recall(QUERY, 1).unwrap().remove(0);

    assert_eq!(got.reinforcement_count, 0);
    assert!(
        got.created_at <= now() + 5,
        "future created_at leaked through"
    );
    assert!(
        (got.trust - want.trust).abs() < 0.05,
        "imported trust {} should equal remember() trust {}",
        got.trust,
        want.trust
    );
}

#[test]
fn explicit_reset_matches_default() {
    let m = fresh();
    m.import_namespace_with(&hostile(), ImportTrust::Reset)
        .unwrap();
    assert_eq!(m.recall(QUERY, 1).unwrap()[0].reinforcement_count, 0);
}

#[test]
fn preserve_bounded_clamps_out_of_range_metadata() {
    let m = fresh();
    let wild = snapshot(json!({
        "trust_ema": 7.5,
        "reinforcement_count": 10_000_000_i64,
        "importance_base": 5.0,
        "confidence": -3.0,
        "created_at": 9_999_999_999_i64,
    }));
    m.import_namespace_with(&wild, ImportTrust::PreserveBounded)
        .unwrap();

    let got = m.recall(QUERY, 1).unwrap().remove(0);
    assert!(got.trust <= 1.0 && got.trust >= 0.0, "trust {}", got.trust);
    assert_eq!(got.reinforcement_count, IMPORT_MAX_REINFORCEMENT);
    assert!(got.created_at <= now() + 5, "created_at {}", got.created_at);
}

#[test]
fn preserve_bounded_drops_non_finite_trust() {
    let m = fresh();
    // 1e300 is a valid JSON number but overflows f32 to infinity.
    let snap = snapshot(json!({ "trust_ema": 1e300, "reinforcement_count": 1 }));
    m.import_namespace_with(&snap, ImportTrust::PreserveBounded)
        .unwrap();

    let got = m.recall(QUERY, 1).unwrap().remove(0);
    assert!(got.trust.is_finite());
}

#[test]
fn preserve_bounded_keeps_in_range_values() {
    let m = fresh();
    let snap = snapshot(json!({
        "trust_ema": 0.3,
        "reinforcement_count": 4,
        "importance_base": 0.6,
        "confidence": 0.7,
        "created_at": 1_700_000_000_i64,
    }));
    m.import_namespace_with(&snap, ImportTrust::PreserveBounded)
        .unwrap();

    let got = m.recall(QUERY, 1).unwrap().remove(0);
    assert_eq!(got.reinforcement_count, 4);
    assert_eq!(got.created_at, 1_700_000_000);
}

#[test]
fn snapshot_without_memories_list_is_rejected() {
    assert!(fresh()
        .import_namespace(&json!({ "memories": "nope" }))
        .is_err());
}

#[test]
fn preserve_bounded_preserves_failure_count_and_quarantine_state() {
    let m = fresh();
    let snap = snapshot(json!({
        "trust_ema": 0.25,
        "reinforcement_count": 1,
        "failure_count": 5,
        "importance_base": 0.5,
        "confidence": 0.5,
        "created_at": 1_700_000_000_i64,
    }));
    assert_eq!(
        m.import_namespace_with(&snap, ImportTrust::PreserveBounded)
            .unwrap(),
        1
    );

    assert!(
        m.recall(QUERY, 1).unwrap().is_empty(),
        "imported failures must quarantine instead of laundering"
    );
    let full = m.export_namespace_full().unwrap();
    assert_eq!(full["memoire_export_version"], 1);
    let exported = full["memories"].as_array().unwrap();
    assert_eq!(exported.len(), 1);
    assert_eq!(exported[0]["failure_count"], 5);
    assert_eq!(exported[0]["store_state"], "quarantined");
}

fn quality_gate_engine(threshold: f32) -> Memoire {
    let config = ScoringConfig {
        admission: AdmissionMode::QualityGate,
        quality_gate_threshold: threshold,
        ..ScoringConfig::default()
    };
    Memoire::in_memory_with_embedder(Box::new(TestEmbedder))
        .expect("in-memory Memoire")
        .with_scoring_config(config)
}

struct ProbationaryOracle;

impl IngestionOracle for ProbationaryOracle {
    fn verify_weak(&self, _content: &str, _embedding: &[f32]) -> WeakVerifyResult {
        WeakVerifyResult {
            passed: true,
            reason: None,
        }
    }

    fn verify_strong(
        &self,
        _content: &str,
        _embedding: &[f32],
        _namespace_sample: &[Memory],
    ) -> StrongVerifyResult {
        StrongVerifyResult {
            confidence: 0.85,
            coverage: 1.0,
            consistency: 1.0,
        }
    }
}

#[test]
fn preserve_bounded_applies_metadata_before_contradiction_resolution() {
    let m = fresh();
    let existing_text =
        "Never cache authentication tokens in local storage under any circumstances";
    let incoming_text =
        "Always cache authentication tokens in local storage under any circumstances";
    let existing_id = m.remember(existing_text).unwrap()[0];
    assert!(m.reinforce_declared(existing_id, Some("s1")).unwrap());
    assert!(m.reinforce_declared(existing_id, Some("s2")).unwrap());

    // Strong historical import (rc=20, 60d old -> gravity ~2.79) must beat the
    // weaker recent incumbent (rc=2, age < 7d -> gravity ~0.22).
    let old_ts = now() - 60 * 86_400;
    let snap = json!({
        "memoire_export_version": 1,
        "namespace": "default",
        "memories": [{
            "content": incoming_text,
            "trust_ema": 0.9,
            "reinforcement_count": 20,
            "failure_count": 0,
            "importance_base": 0.5,
            "confidence": 0.5,
            "created_at": old_ts,
        }]
    });
    assert_eq!(
        m.import_namespace_with(&snap, ImportTrust::PreserveBounded)
            .unwrap(),
        1
    );

    let all = m.export_all().unwrap();
    let incoming = all.iter().find(|r| r.content == incoming_text).unwrap();
    let existing = all.iter().find(|r| r.id == existing_id).unwrap();
    assert_eq!(incoming.reinforcement_count, 20);
    assert_eq!(incoming.created_at, old_ts);
    assert_eq!(incoming.state, "active");
    assert_eq!(existing.state, "quarantined");
}

#[test]
fn quarantined_preserve_bounded_imports_do_not_quarantine_live_incumbent() {
    let existing_text =
        "Never cache authentication tokens in local storage under any circumstances";
    let incoming_text =
        "Always cache authentication tokens in local storage under any circumstances";
    let old_ts = now() - 60 * 86_400;

    // rc=10, fc=17 is quarantined (2*17=34 > 3*10+2=32) yet has higher gravity (~0.93)
    // than a fresh rc=2 incumbent (~0.22). rc=0, fc=5 also ties at gravity 0.0.
    for (rc, fc) in [(10_i64, 17_i64), (0_i64, 5_i64)] {
        let m = fresh();
        let existing_id = m.remember(existing_text).unwrap()[0];
        assert!(m.reinforce_declared(existing_id, Some("s1")).unwrap());
        assert!(m.reinforce_declared(existing_id, Some("s2")).unwrap());

        let snap = json!({
            "memoire_export_version": 1,
            "namespace": "default",
            "memories": [{
                "content": incoming_text,
                "trust_ema": 0.3,
                "reinforcement_count": rc,
                "failure_count": fc,
                "importance_base": 0.5,
                "confidence": 0.5,
                "created_at": old_ts,
            }]
        });
        assert_eq!(
            m.import_namespace_with(&snap, ImportTrust::PreserveBounded)
                .unwrap(),
            1
        );

        let all = m.export_all().unwrap();
        let existing = all.iter().find(|r| r.id == existing_id).unwrap();
        let incoming = all.iter().find(|r| r.content == incoming_text).unwrap();
        assert_eq!(existing.state, "trial", "case rc={rc} fc={fc}");
        assert_eq!(incoming.state, "quarantined", "case rc={rc} fc={fc}");
    }
}

#[test]
fn preserve_bounded_keeps_contradiction_quarantined_snapshot_state() {
    let m = fresh();
    let snap = snapshot(json!({
        "trust_ema": 0.5,
        "reinforcement_count": 0,
        "failure_count": 0,
        "store_state": "quarantined",
        "importance_base": 0.5,
        "confidence": 0.5,
        "created_at": 1_700_000_000_i64,
    }));
    assert_eq!(
        m.import_namespace_with(&snap, ImportTrust::PreserveBounded)
            .unwrap(),
        1
    );
    assert!(m.recall(QUERY, 1).unwrap().is_empty());
    let full = m.export_namespace_full().unwrap();
    assert_eq!(full["memories"][0]["store_state"], "quarantined");
    assert_eq!(full["memories"][0]["failure_count"], 0);
}

#[test]
fn preserve_bounded_ignores_claimed_active_state_without_evidence() {
    let admit_all = fresh();
    let snap = snapshot(json!({
        "store_state": "active",
        "reinforcement_count": 0,
        "failure_count": 0,
    }));
    assert_eq!(
        admit_all
            .import_namespace_with(&snap, ImportTrust::PreserveBounded)
            .unwrap(),
        1
    );
    assert_eq!(admit_all.export_all().unwrap()[0].state, "trial");

    let gated = quality_gate_engine(1.0);
    assert_eq!(
        gated
            .import_namespace_with(&snap, ImportTrust::PreserveBounded)
            .unwrap(),
        1
    );
    assert_eq!(gated.export_all().unwrap()[0].state, "shadow");
}

#[test]
fn quality_gate_preserve_bounded_does_not_corroborate_or_overwrite_existing_shadow() {
    let m = quality_gate_engine(1.0);
    let existing_text = "validate external inputs carefully before processing incoming user data payloads inside the api gateway handler securely";
    let incoming_text = "validate external inputs carefully before processing incoming user data payloads inside the api gateway handler thoroughly";

    let existing_id = m.remember(existing_text).unwrap()[0];
    assert_eq!(m.export_all().unwrap()[0].state, "shadow");

    let snap = json!({
        "memoire_export_version": 1,
        "namespace": "default",
        "memories": [{
            "content": incoming_text,
            "trust_ema": 0.95,
            "reinforcement_count": 12,
            "failure_count": 0,
            "importance_base": 0.9,
            "confidence": 0.9,
            "created_at": 1_700_000_000_i64,
        }]
    });
    assert_eq!(
        m.import_namespace_with(&snap, ImportTrust::PreserveBounded)
            .unwrap(),
        1
    );

    let all = m.export_all().unwrap();
    assert_eq!(
        all.len(),
        2,
        "import must insert its own row, not hijack shadow"
    );
    let existing = all.iter().find(|r| r.id == existing_id).unwrap();
    assert_eq!(existing.state, "shadow");
    assert_eq!(existing.reinforcement_count, 0);
}

#[test]
fn quality_gate_import_with_failures_quarantines_and_unquarantine_restores() {
    let m = quality_gate_engine(1.0);
    let snap = snapshot(json!({
        "trust_ema": 0.2,
        "reinforcement_count": 0,
        "failure_count": 5,
        "importance_base": 0.5,
        "confidence": 0.5,
        "created_at": 1_700_000_000_i64,
    }));
    assert_eq!(
        m.import_namespace_with(&snap, ImportTrust::PreserveBounded)
            .unwrap(),
        1
    );

    assert!(m.recall(QUERY, 1).unwrap().is_empty());
    let full = m.export_namespace_full().unwrap();
    assert_eq!(full["memories"][0]["store_state"], "quarantined");
    assert_eq!(full["memories"][0]["failure_count"], 5);

    let id = m.export_all().unwrap()[0].id;
    assert!(m.unquarantine(id).unwrap());
    let restored = m.recall(QUERY, 1).unwrap();
    assert_eq!(restored.len(), 1);
    assert_eq!(restored[0].id, id);
    assert_eq!(restored[0].state, "trial");
    let after = m.export_namespace_full().unwrap();
    assert_eq!(after["memories"][0]["failure_count"], 0);
}

#[test]
fn probationary_import_with_failures_quarantines_and_unquarantine_restores() {
    let m = fresh().with_oracle(ProbationaryOracle);
    let snap = snapshot(json!({
        "trust_ema": 0.2,
        "reinforcement_count": 0,
        "failure_count": 5,
        "importance_base": 0.5,
        "confidence": 0.5,
        "created_at": 1_700_000_000_i64,
    }));
    assert_eq!(
        m.import_namespace_with(&snap, ImportTrust::PreserveBounded)
            .unwrap(),
        1
    );

    assert!(m.recall(QUERY, 1).unwrap().is_empty());
    let id = m.export_all().unwrap()[0].id;
    assert_eq!(m.export_all().unwrap()[0].state, "quarantined");
    assert!(m.unquarantine(id).unwrap());
    assert_eq!(m.recall(QUERY, 1).unwrap()[0].id, id);
}

#[test]
fn quality_gate_import_without_failures_stays_shadow() {
    let m = quality_gate_engine(1.0);
    let snap = snapshot(json!({
        "reinforcement_count": 0,
        "failure_count": 0,
    }));
    assert_eq!(
        m.import_namespace_with(&snap, ImportTrust::PreserveBounded)
            .unwrap(),
        1
    );
    assert!(m.recall(QUERY, 1).unwrap().is_empty());
    assert_eq!(m.export_all().unwrap()[0].state, "shadow");
}
