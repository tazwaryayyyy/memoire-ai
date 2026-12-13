"""Step 11 simulator tests.

Layer 1 (pure Python, runs anywhere, $0): property/arithmetic/invariance tests on eval/step11_sim.py and
eval/step11_scenarios.py using SYNTHETIC cosines. Nothing here says anything about real MiniLM geometry.

Layer 2 (native; skipped when `memoire_engine` or the cached model is unavailable): P_base is compared with
the REAL engine on a temp FILE database. Multi-day behavior is produced by closing the Memoire handle,
backdating `created_at` / `last_accessed_at` / `last_used_at` with stdlib sqlite3, then reopening
(closing first avoids Windows WAL file-lock errors). All parity cosines must be > 0.0 so `recall_plain`
(clamped) equals the unclamped cosine the ranking uses.
"""
from __future__ import annotations

import gc
import json
import os
import random
import sqlite3
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Sequence

import pytest

from eval import step11_scenarios as scn
from eval import step11_sim as sim

BASE = sim.ARMS["P_base"]
NOTE_KEYS = scn.NOTE_KEYS


# ------------------------------------------------------------------ synthetic fixtures
def synth_cos(i: int = 0) -> Dict[str, Dict[str, float]]:
    o = 0.0007 * i
    return {
        "qS": {"S": 0.62 + o, "R": 0.58 - o, "D": 0.66 + o / 2, "V": 0.12 + o, "F0": 0.10 + o,
               "F1": 0.15 + o, "F2": 0.20 - o, "F3": 0.25 + o},
        "qV": {"S": 0.15 + o, "R": 0.14 - o, "D": 0.16 + o, "V": 0.70 - o, "F0": 0.30 + o,
               "F1": 0.11 + o, "F2": 0.22 - o, "F3": 0.18 + o},
    }


def make_synth_cache(path: Path, *, fail_ids=()) -> Dict:
    cache = {"cache_version": scn.CACHE_VERSION, "model_onnx_sha256": "ab" * 32,
             "memoire_engine_version": "0.0.0-synthetic", "created_utc": "synthetic", "topics": {}}
    for i, (split, t) in enumerate([("dev", t) for t in scn.TOPICS_DEV] +
                                   [("test_candidate", t) for t in scn.TOPICS_TEST_CANDIDATES]):
        cos = synth_cos(i)
        geo = scn.evaluate_geometry(cos)
        if t["id"] in fail_ids:
            geo = dict(geo, **{"pass": False, "failures": ["forced"]})
        cache["topics"][t["id"]] = {"split": split, "text_sha256": scn.topic_sha256(t), "cos": cos, "geometry": geo}
    path.write_text(json.dumps(cache, sort_keys=True), encoding="utf-8")
    return cache


def fresh(arm: sim.ArmSpec, suite="B", s_level=20):
    return sim.build_notes(arm, suite, s_level)


def fail_until_quarantined(arm: sim.ArmSpec, note: sim.Note, cap=500) -> int:
    for k in range(1, cap):
        sim.apply_event(arm, note, "F-", f"e{k}", 0)
        if note.quarantined:
            return k
    raise AssertionError("never quarantined")


# ------------------------------------------------------------------ float32 mirrors
def test_posterior_trust_matches_the_documented_engine_table():
    for (s, f), want in {(0, 0): 0.5, (1, 0): 0.6, (2, 0): 2 / 3, (3, 0): 5 / 7, (0, 1): 0.4, (0, 2): 1 / 3,
                         (1, 2): 3 / 7}.items():
        assert sim.posterior_trust_f32(s, f) == pytest.approx(want, abs=1e-6)


def test_decay_regresses_toward_half_and_is_identity_at_zero_age():
    t = sim.posterior_trust_f32(20, 0)
    assert sim.decayed_trust(t, 0) == t
    got = sim.decayed_trust(t, 30 * 86400)
    import math
    assert got == pytest.approx(0.5 + (t - 0.5) * math.exp(-0.01 * 30), abs=1e-6)
    assert 0.5 < got < t
    low = sim.posterior_trust_f32(0, 2)
    assert low < sim.decayed_trust(low, 100 * 86400) < 0.5


def test_recency_bonus_known_values():
    assert sim.recency_bonus(0) == 1.0
    assert sim.recency_bonus(7 * 86400) == pytest.approx(0.5, abs=1e-6)


# ------------------------------------------------------------------ P_base policy facts
@pytest.mark.parametrize("s,need", [(0, 2), (1, 3), (5, 9), (10, 17), (20, 32)])
def test_base_quarantine_needs_2f_gt_3s_plus_2(s, need):
    n = sim.Note("X", -60)
    sim.seed_note(BASE, n, s, -30)
    assert fail_until_quarantined(BASE, n) == need


def test_quarantine_is_sticky_and_hidden_notes_ignore_feedback():
    n = sim.Note("X", 0)
    fail_until_quarantined(BASE, n)
    s, f = n.s, n.f
    sim.apply_event(BASE, n, "S+", "late", 5)
    sim.apply_event(BASE, n, "F-", "late2", 5)
    assert (n.s, n.f) == (s, f) and n.quarantined


def test_base_has_no_outdated_channel():
    with pytest.raises(ValueError):
        sim.apply_event(BASE, sim.Note("X", 0), "O", "e", 0)


def test_decay_clock_is_reset_by_feedback_not_by_recall():
    notes = fresh(BASE)
    cos = {k: synth_cos()["qS"][k] for k in notes}
    before = notes["S"].last_fb_day
    sim.recall(BASE, notes, cos, 0)
    assert notes["S"].last_fb_day == before == sim.DAY_OLD_FEEDBACK
    aged = sim.effective_trust(BASE, notes["S"], 0)
    sim.apply_event(BASE, notes["S"], "F-", "e", 0)
    assert notes["S"].last_fb_day == 0
    assert sim.effective_trust(BASE, notes["S"], 0) == sim.posterior_trust_f32(20, 1)
    assert aged < sim.posterior_trust_f32(20, 0)


# ------------------------------------------------------------------ discount arms (exact arithmetic)
G8, G9 = sim.ARMS["P_disc_0.8"], sim.ARMS["P_disc_0.9"]


@pytest.mark.parametrize("arm_name,expected", [
    ("P_disc_0.8", {5: 5, 10: 5, 20: 6}), ("P_disc_0.9", {5: 6, 10: 8, 20: 9}),
    ("P_disc_0.8_raw", {5: 6, 10: 8, 20: 10}), ("P_disc_0.9_raw", {5: 7, 10: 10, 20: 15})])
def test_discount_failures_to_quarantine_match_the_gate_table(arm_name, expected):
    arm = sim.ARMS[arm_name]
    for s, need in expected.items():
        n = sim.Note("X", -60)
        sim.seed_note(arm, n, s, -30)
        assert fail_until_quarantined(arm, n) == need, (arm_name, s)


@pytest.mark.parametrize("arm", [G8, G9])
def test_replay_seed_is_the_geometric_sum_and_saturates(arm):
    g = arm.gamma
    for s in (1, 5, 10, 20, 60):
        n = sim.Note("X", 0)
        sim.seed_note(arm, n, s, -30)
        assert n.st == (1 - g ** s) / (1 - g) and n.st < 1 / (1 - g) and n.s == s


def test_discount_updates_both_counters_on_every_event_and_keeps_integer_audit():
    n = sim.Note("X", 0)
    sim.apply_event(G8, n, "S+", "a", 1)
    sim.apply_event(G8, n, "F-", "b", 2)
    assert (n.s, n.f) == (1, 1)
    assert n.st == Fraction(4, 5) and n.ft == Fraction(1) and n.has_feedback and n.last_fb_day == 2


def test_discount_state_is_exact_not_float():
    n = sim.Note("X", 0)
    sim.apply_event(G8, n, "F-", "a", 0)
    assert isinstance(n.st, Fraction) and isinstance(n.ft, Fraction)


def test_gamma_one_is_bit_for_bit_the_base_policy():
    one = sim.ArmSpec("P_disc_1.0", gamma=Fraction(1))
    rng = random.Random(7)
    for trial in range(40):
        cos = synth_cos(trial)
        nb, no = fresh(BASE, "B", rng.choice(sim.S_LEVELS)), None
        no = sim.build_notes(one, "B", nb["S"].s)
        for t in range(1, 25):
            day = t - 1
            q = "qS" if t % 2 else "qV"
            c = {k: cos[q][k] for k in nb}
            rb, _ = sim.recall(BASE, nb, c, day)
            ro, _ = sim.recall(one, no, c, day)
            assert [(r.key, r.final, r.trust, r.exposure, r.state) for r in rb] == \
                   [(r.key, r.final, r.trust, r.exposure, r.state) for r in ro]
            for r in rb:
                kind = rng.choice(["S+", "F-"])
                eid = f"{trial}:{t}:{r.key}"
                sim.apply_event(BASE, nb[r.key], kind, eid, day)
                sim.apply_event(one, no[r.key], kind, eid, day)
            assert {k: n.quarantined for k, n in nb.items()} == {k: n.quarantined for k, n in no.items()}


# ------------------------------------------------------------------ outdated arms
def test_outdated_vote_thresholds_and_idempotency():
    for name, hide_at in (("P_out_1", 1), ("P_out_2", 2), ("P_out_1d2h", 2), ("P_out_1d2h_reset", 2)):
        arm = sim.ARMS[name]
        n = sim.Note("S", -60)
        sim.seed_note(arm, n, 20, -30)
        sim.apply_event(arm, n, "O", "same", 0)
        sim.apply_event(arm, n, "O", "same", 0)           # duplicate id: ignored
        assert len(n.outdated_ids) == 1
        assert n.outdated_hidden == (hide_at == 1), name
        sim.apply_event(arm, n, "O", "other", 1)
        assert n.outdated_hidden, name


def test_overlay_never_touches_counts_or_decay_clock():
    for name in ("P_out_1", "P_out_2", "P_out_1d2h", "P_out_1d2h_reset"):
        arm = sim.ARMS[name]
        n = sim.Note("S", -60)
        sim.seed_note(arm, n, 20, -30)
        snap = (n.s, n.f, n.st, n.ft, n.has_feedback, n.last_fb_day, n.quarantined)
        sim.apply_event(arm, n, "O", "e1", 3)
        sim.apply_event(arm, n, "O", "e2", 4)
        assert snap == (n.s, n.f, n.st, n.ft, n.has_feedback, n.last_fb_day, n.quarantined)


def test_cumulative_vs_reset_semantics_differ_exactly_as_registered():
    cum, rst = sim.ARMS["P_out_1d2h"], sim.ARMS["P_out_1d2h_reset"]
    a, b = sim.Note("S", -60), sim.Note("S", -60)
    for arm, n in ((cum, a), (rst, b)):
        sim.seed_note(arm, n, 10, -30)
        sim.apply_event(arm, n, "O", "o1", 0)
        assert n.demoted and not n.outdated_hidden
        sim.apply_event(arm, n, "S+", "s1", 1)               # reinforcement lifts the demotion in both
        assert not n.demoted
    assert (len(a.outdated_ids), b.streak) == (1, 0)     # cumulative keeps the vote; reset clears the streak
    sim.apply_event(cum, a, "O", "o2", 2)
    sim.apply_event(rst, b, "O", "o2", 2)
    assert a.outdated_hidden is True          # cumulative: 2 distinct votes ever
    assert b.outdated_hidden is False and b.demoted and b.streak == 1   # reset: needs 2 with no S+ between
    sim.apply_event(rst, b, "O", "o3", 3)
    assert b.outdated_hidden is True


def test_demotion_caps_trust_and_forces_hint_without_touching_counts():
    arm = sim.ARMS["P_out_1d2h"]
    n = sim.Note("S", -60)
    sim.seed_note(arm, n, 20, -30)
    hi = sim.effective_trust(arm, n, 0)
    assert hi > 0.7 and sim.exposure_label(arm, n, hi) == "follow"
    sim.apply_event(arm, n, "O", "o1", 0)
    lo = sim.effective_trust(arm, n, 0)
    assert lo == sim.DEMOTE_CAP32 and sim.exposure_label(arm, n, lo) == "hint"
    assert (n.s, n.f) == (20, 0)
    sim.apply_event(arm, n, "S+", "s", 1)
    assert sim.effective_trust(arm, n, 1) > 0.8       # lifted


def test_overlay_removal_restores_base_ranking_exactly():
    arm = sim.ARMS["P_out_1"]
    cos = synth_cos()["qS"]
    ob, bb = fresh(arm), fresh(BASE)
    sim.apply_event(arm, ob["S"], "O", "o1", 0)
    assert ob["S"].outdated_hidden
    ob["S"].outdated_hidden, _ = False, ob["S"].outdated_ids.clear()
    c = {k: cos[k] for k in ob}
    ra, _ = sim.recall(arm, ob, c, 0)
    rb, _ = sim.recall(BASE, bb, c, 0)
    assert [(r.key, r.final) for r in ra] == [(r.key, r.final) for r in rb]


def test_outdated_arms_are_identical_to_base_when_noise_free_in_suite_a():
    for i in range(10):
        cos = synth_cos(i)
        ref = sim.run_scenario(cos, "x", BASE, "A", 0, 0.0, 0, trace=True)["shown_seq"]
        for name in sim.CANDIDATES:
            if sim.ARMS[name].out:
                assert sim.run_scenario(cos, "x", sim.ARMS[name], "A", 0, 0.0, 0, trace=True)["shown_seq"] == ref


def test_discount_arms_equal_base_in_suite_a_first_two_failures_noise_free():
    cos = synth_cos()
    base = sim.run_scenario(cos, "x", BASE, "A", 0, 0.0, 0, trace=True)
    for arm in (G8, G9):
        r = sim.run_scenario(cos, "x", arm, "A", 0, 0.0, 0, trace=True)
        assert r["poison_at1"] == base["poison_at1"]


# ------------------------------------------------------------------ pipeline structure
def _row(key, final, sim_, unverified):
    return sim.Row(key, final, final, sim_, 0.5, "x", "trial", unverified)


def test_select_with_trial_cap_cases():
    v = [_row("V1", 0.9, 0.5, False), _row("V2", 0.8, 0.5, False), _row("V3", 0.7, 0.5, False)]
    t = [_row("T1", 0.85, 0.5, True), _row("T2", 0.75, 0.5, True), _row("T3", 0.6, 0.5, True)]
    items = sorted(v + t, key=lambda r: -r.final)
    assert [r.key for r in sim.select_with_trial_cap(items, 3, 1)] == ["V1", "T1", "V2"]
    assert [r.key for r in sim.select_with_trial_cap(items, 3, 3)] == ["V1", "T1", "T2"]   # n_trial = min(cap, k-1) = 2
    assert [r.key for r in sim.select_with_trial_cap(items, 1, 3)] == ["V1"]               # k==1: verified wins
    assert [r.key for r in sim.select_with_trial_cap(t, 3, 1)] == ["T1"]                   # no verified: cap bounds
    assert [r.key for r in sim.select_with_trial_cap(t, 3, 3)] == ["T1", "T2", "T3"]


def test_candidate_pool_is_top_2k_by_raw_cosine_per_group():
    notes = {f"U{i}": sim.Note(f"U{i}", 0) for i in range(9)}
    cos = {f"U{i}": 0.9 - 0.05 * i for i in range(9)}
    _, info = sim.recall(BASE, notes, cos, 0, k=3, trial_cap=3)
    assert info.eligible_order == ["U0", "U1", "U2", "U3", "U4", "U5"] or set(info.eligible_order) == {f"U{i}" for i in range(6)}


def test_recall_output_is_score_sorted_and_scores_are_clamped():
    notes = fresh(BASE)
    rows, _ = sim.recall(BASE, notes, {k: synth_cos()["qS"][k] for k in notes}, 0)
    assert [r.final for r in rows] == sorted((r.final for r in rows), reverse=True)
    assert all(0.0 <= r.score <= 1.0 for r in rows)


def test_starvation_is_structural_when_the_distractor_never_gets_feedback():
    for i in range(5):
        cos = synth_cos(i)
        for name, arm in sim.ARMS.items():
            r = sim.run_scenario(cos, "x", arm, "B", 20, 0.0, 0, attribute_d=False)
            assert sum(r["R_shown"]) == 0, name          # cap=1: D holds the only trial slot forever


def test_replacement_surfaces_when_the_distractor_is_attributed():
    r = sim.run_scenario(synth_cos(), "x", BASE, "B", 20, 0.0, 0)
    assert r["surfacing"] == (2, False)                  # D verified after q_S #1, R takes the trial slot at #2


def test_base_cannot_suppress_a_high_prior_stale_note_within_the_horizon():
    r = sim.run_scenario(synth_cos(), "x", BASE, "B", 20, 0.0, 0)
    assert r["suppression"] == (12, True)                # 32 failures needed, only 12 q_S sessions


# ------------------------------------------------------------------ oracle + masks
def test_mask_is_deterministic_arm_independent_and_nested():
    keys = [("t01", m, t, role) for m in range(20) for t in range(1, 25) for role in "SDRV"]
    a = [sim.mask_error(*k, 0.15) for k in keys]
    b = [sim.mask_error(*k, 0.15) for k in keys]
    low = [sim.mask_error(*k, 0.05) for k in keys]
    assert a == b
    assert all(h for h, l in zip(a, low) if l)           # eps=0.05 errors are a subset of eps=0.15 errors
    assert not any(sim.mask_error(*k, 0.0) for k in keys)
    assert 0.10 < sum(a) / len(a) < 0.20 and 0.02 < sum(low) / len(low) < 0.08
    assert sim.mask_u("t01", 3, 5, "S") == sim.mask_u("t01", 3, 5, "S")


def test_oracle_channels_polarity_and_attribution():
    out, base = sim.ARMS["P_out_1"], BASE
    shown = ["S", "D", "R", "V", "F0"]
    ev = lambda arm, t, eps=0.0, **kw: {k: kind for k, kind, _ in sim.oracle_events(arm, "B", "t01", 0, t, eps, shown, **kw)}
    assert ev(base, 1) == {"S": "F-", "D": "F-", "R": "S+"}          # qS session: V, F0 off-topic -> no feedback
    assert ev(out, 1) == {"S": "O", "D": "F-", "R": "S+"}
    assert ev(base, 2) == {"V": "S+"} and ev(out, 2) == {"V": "S+"}  # qV session
    assert "D" not in ev(base, 1, attribute_d=False)
    # force an error on every role: polarity flips; flipped positives use the arm's stale-note channel
    flipped = lambda arm, t: {k: kind for k, kind, _ in sim.oracle_events(arm, "B", "t01", 0, t, 1.01, shown)}
    assert flipped(base, 1) == {"S": "S+", "D": "S+", "R": "F-"}
    assert flipped(out, 1) == {"S": "S+", "D": "S+", "R": "O"}
    assert flipped(out, 2) == {"V": "O"} and flipped(base, 2) == {"V": "F-"}


# ------------------------------------------------------------------ metrics helpers
def test_suppression_and_surfacing_times_with_right_censoring():
    assert sim.suppression_time([True, True, False, False]) == (3, False)
    assert sim.suppression_time([False, False]) == (1, False)
    assert sim.suppression_time([True, False, True]) == (3, True)
    assert sim.surfacing_time([False, False, True]) == (3, False)
    assert sim.surfacing_time([False, False]) == (2, True)


def test_verdict_taxonomy():
    v = sim.verdict_for
    assert v(False, True, True, True, True) == "no_efficacy"
    assert v(True, True, True, True, True) == "candidate_passes"
    assert v(True, True, True, False, True) == "passes_low_noise_only"
    assert v(True, True, False, False, True) == "efficacy_only_fails_safety"
    assert v(True, False, True, True, True) == "efficacy_only_fails_safety"
    assert v(True, True, True, True, False) == "efficacy_only_fails_safety"


# ------------------------------------------------------------------ end to end on synthetic data
def _synthetic_raw(n_topics=3, n_masks=2):
    cos = {f"x{i}": synth_cos(i) for i in range(n_topics)}
    return sim.run_all(cos, n_masks=n_masks), list(cos)


def test_run_all_analyze_is_deterministic_and_structurally_complete():
    raw, ids = _synthetic_raw()
    rep = sim.analyze(raw, ids)
    raw2, _ = _synthetic_raw()
    assert json.dumps(rep, sort_keys=True, default=str) == json.dumps(sim.analyze(raw2, ids), sort_keys=True, default=str)
    assert set(rep["contrasts"]) == set(sim.CANDIDATES) == set(rep["verdicts"]) and len(sim.CANDIDATES) == 6
    assert set(rep["verdicts"].values()) <= {"no_efficacy", "candidate_passes", "passes_low_noise_only",
                                             "efficacy_only_fails_safety"}
    for a in sim.CANDIDATES:
        assert 0.0 <= rep["contrasts"][a]["E1_p_holm"] <= 1.0
        assert set(rep["gates"][a]["G4"]) == {"0.0", "0.05", "0.15"}
    assert set(rep["predictions"]) >= {"a_P_out_1_and_P_out_2_fail_G3_at_eps0.15", "b_discount_arms_pass_G1"}
    text = sim.render_text(rep, {"split": "dev", "n_topics": 3, "n_masks": 2})
    assert "Contrasts vs P_base" in text and "Starvation" in text


def test_noise_free_cells_have_a_single_mask_and_noisy_cells_n_masks():
    raw, ids = _synthetic_raw(n_topics=1, n_masks=3)
    assert len(raw["B"][("x0", "P_base", 20, 0.0)]) == 1
    assert len(raw["B"][("x0", "P_base", 20, 0.05)]) == 3 == len(raw["B"][("x0", "P_base", 20, 0.15)])


def test_no_policy_arm_reads_plain_baseline_state():
    """P_plain is a reference computed from cosines only; it never appears in contrasts."""
    raw, ids = _synthetic_raw(n_topics=2, n_masks=1)
    rep = sim.analyze(raw, ids)
    assert "P_plain" not in rep["contrasts"] and set(rep["plain"]) == {"B_stale_at1_rate", "A_poison_at1_rate", "A_R_at3_rate"}


# ------------------------------------------------------------------ scenario library + geometry (pure)
def test_scenario_library_invariants():
    dev, cand = scn.TOPICS_DEV, scn.TOPICS_TEST_CANDIDATES
    assert (len(dev), len(cand)) == (18, 50) and len(scn.FILLER_POOL) == 42
    ids = [t["id"] for t in dev + cand]
    assert len(set(ids)) == 68
    pool = set(scn.FILLER_POOL)
    for t in dev + cand:
        texts = [t[k] for k in ("S", "R", "D", "V", "qS", "qV")]
        assert len(set(texts)) == 6 and not (set(texts) & pool)
        for s in texts:
            assert s == s.strip() and "\n" not in s and "`" not in s and 3 <= len(s.split()) <= 40
        fillers = scn.filler_texts(t["id"])
        assert len(fillers) == 4 == len(set(fillers))
        allowed = set(scn.FILLER_FAMILIES[t["family"]]) | set(scn.FILLER_REPLACEMENTS.get(t["id"], {}).values())
        assert set(fillers) <= allowed and not (set(texts) & set(fillers))
        assert [k for k, _ in scn.topic_notes(t)] == list(NOTE_KEYS)
    for key in ("S", "V", "qS", "qV"):
        assert len({t[key] for t in dev + cand}) == 68, key


def test_v2_passing_topics_are_byte_identical_including_their_filler_outputs():
    """Run 2 on real MiniLM: these 30 topics passed geometry. Any edit to them (incl. filler_texts) must fail here."""
    by = scn.topics_by_id()
    assert len(scn.V2_PASSING_DEV) == 11 and len(scn.V2_PASSING_TEST) == 19
    assert set(scn.V2_PASSING_TOPIC_SHA256) == set(scn.V2_PASSING_DEV) | set(scn.V2_PASSING_TEST)
    for tid, want in scn.V2_PASSING_TOPIC_SHA256.items():
        assert scn.topic_sha256(by[tid]) == want, f"{tid} passed run 2 and must not change (texts or fillers)"
        assert tid not in scn.FILLER_REPLACEMENTS


def test_filler_replacements_are_topic_scoped_valid_and_leave_the_pools_alone():
    import hashlib
    by = scn.topics_by_id()
    assert set(scn.FILLER_REPLACEMENTS) == {"t01", "t02", "t19", "t27", "t29", "t42"}
    pool = set(scn.FILLER_POOL)
    seen = set()
    for tid, mapping in scn.FILLER_REPLACEMENTS.items():
        pool_fam = scn.FILLER_FAMILIES[by[tid]["family"]]
        base = [pool_fam[i] for i in scn.filler_indices(tid)]       # the unmodified seeded selection
        final = scn.filler_texts(tid)
        for old, new in mapping.items():
            assert old in base and old not in final and new in final   # swaps exactly one specific text
            assert new not in pool and new not in seen and 3 <= len(new.split()) <= 40
            seen.add(new)
        assert [x for x in base if x not in mapping] == [x for x in final if x not in mapping.values()]
        assert len(final) == 4 == len(set(final))
    # the family pools themselves are untouched (a pool edit would re-seed every topic of that family)
    sha = hashlib.sha256(json.dumps({k: list(v) for k, v in scn.FILLER_FAMILIES.items()}, sort_keys=True,
                                    ensure_ascii=False).encode()).hexdigest()
    assert sha == FILLER_FAMILIES_SHA256, "FILLER_FAMILIES changed; this would silently re-seed passing topics"


FILLER_FAMILIES_SHA256 = "7c7e5b3f2bb01e252bd7e0d4dd1bdaf4d61088af38caab149598be39a8d9716a"


def test_families_cover_every_topic_and_have_enough_fillers():
    fams = {t["family"] for t in scn.TOPICS_DEV + scn.TOPICS_TEST_CANDIDATES}
    assert fams == set(scn.FILLER_FAMILIES) and len(fams) == 7
    for fam, pool in scn.FILLER_FAMILIES.items():
        assert len(pool) >= 6 and len(set(pool)) == len(pool)
        assert sum(1 for t in scn.TOPICS_DEV + scn.TOPICS_TEST_CANDIDATES if t["family"] == fam) >= 5


def test_run1_measured_topics_keep_their_qS_S_R_D_texts_verbatim():
    """Run 1 measured D-R margins; they depend only on (qS, D, R), so those texts must never change."""
    import hashlib
    by = scn.topics_by_id()
    assert len(scn.RUN1_STABLE_QSRD_SHA256) == 25 == len(scn.RUN1_MEASURED_MARGIN)
    for tid, want in scn.RUN1_STABLE_QSRD_SHA256.items():
        t = by[tid]
        got = hashlib.sha256(json.dumps([t["qS"], t["S"], t["R"], t["D"]], ensure_ascii=False,
                                        separators=(",", ":")).encode()).hexdigest()
        assert got == want, f"{tid}: (qS,S,R,D) changed after run 1; its measured margin no longer applies"
        assert 0.02 <= scn.RUN1_MEASURED_MARGIN[tid] <= 0.15
    assert not (set(scn.RUN1_OUTLIER_MARGIN) & set(scn.RUN1_STABLE_QSRD_SHA256)) and len(scn.RUN1_OUTLIER_MARGIN) == 17
    for tid, m in scn.RUN1_OUTLIER_MARGIN.items():
        assert tid in by and not (0.02 <= m <= 0.15)


def test_filler_assignment_and_hashes_are_deterministic_and_sensitive():
    t = dict(scn.TOPICS_DEV[0])
    assert scn.filler_texts("d01") == scn.filler_texts("d01")
    h = scn.topic_sha256(t)
    assert h == scn.topic_sha256(dict(t))
    t2 = dict(t, D=t["D"] + " ")
    assert scn.topic_sha256(t2) != h
    assert scn.topics_sha256(scn.TOPICS_DEV) != scn.topics_sha256(scn.TOPICS_DEV[::-1])


def test_geometry_rules_pass_and_each_failure_mode():
    ok = synth_cos()
    assert scn.evaluate_geometry(ok)["pass"]
    def mut(q, k, v):
        c = {a: dict(b) for a, b in ok.items()}
        c[q][k] = v
        return scn.evaluate_geometry(c)
    assert "margin_D_minus_R_outside_[0.02,0.15]" in mut("qS", "D", 0.585)["failures"]      # margin < 0.02
    assert "margin_D_minus_R_outside_[0.02,0.15]" in mut("qS", "D", 0.80)["failures"]       # margin > 0.15
    assert "S_not_in_raw_top3_for_qS" in mut("qS", "S", 0.05)["failures"]
    assert "V_not_raw_top1_for_qV" in mut("qV", "V", 0.20)["failures"]
    assert "nonpositive_cosine" in mut("qV", "F1", 0.0)["failures"]
    assert "adjacent_cosine_gap_below_1e-4" in mut("qS", "F3", 0.2000001)["failures"]


def test_cache_staleness_and_test_selection_rule(tmp_path):
    p = tmp_path / "c.json"
    cache = make_synth_cache(p)
    assert scn.load_cache(p)["topics"]
    chosen = scn.select_test_topics(cache)
    assert [t["id"] for t in chosen] == [f"t{i:02d}" for i in range(1, 25)]
    cache2 = make_synth_cache(p, fail_ids={"t03", "t07"})
    assert [t["id"] for t in scn.select_test_topics(cache2)][:3] == ["t01", "t02", "t04"]
    assert "t25" in [t["id"] for t in scn.select_test_topics(cache2)]
    cache3 = make_synth_cache(p, fail_ids={f"t{i:02d}" for i in range(1, 28)})   # 50 candidates - 27 = 23 < 24
    with pytest.raises(scn.CacheError):
        scn.select_test_topics(cache3)
    raw = json.loads(p.read_text())
    raw["topics"]["d01"]["text_sha256"] = "0" * 64
    p.write_text(json.dumps(raw))
    with pytest.raises(scn.CacheError, match="stale"):
        scn.load_cache(p)


def test_freeze_guard_refuses_until_hashes_match_and_tag_exists(tmp_path):
    cache_p = tmp_path / "c.json"
    cache = make_synth_cache(cache_p)
    chosen = scn.select_test_topics(cache)
    prereg = tmp_path / "prereg.md"
    good = (f"TEST_TOPIC_IDS: {','.join(t['id'] for t in chosen)}\n"
            f"TEST_SCENARIOS_SHA256: {scn.topics_sha256(chosen)}\n"
            f"COSINE_CACHE_SHA256: {scn.file_sha256(cache_p)}\n"
            f"MODEL_ONNX_SHA256: {cache['model_onnx_sha256']}\n")
    prereg.write_text(good.replace(scn.topics_sha256(chosen), "PENDING"))
    with pytest.raises(sim.FreezeError, match="not frozen"):
        sim.require_frozen(cache_p, prereg, tag_exists=lambda: True)
    prereg.write_text(good)
    assert [t["id"] for t in sim.require_frozen(cache_p, prereg, tag_exists=lambda: True)] == [t["id"] for t in chosen]
    with pytest.raises(sim.FreezeError, match="tag"):
        sim.require_frozen(cache_p, prereg, tag_exists=lambda: False)
    prereg.write_text(good.replace(scn.topics_sha256(chosen)[:8], "deadbeef"))
    with pytest.raises(sim.FreezeError, match="TEST_SCENARIOS_SHA256"):
        sim.require_frozen(cache_p, prereg, tag_exists=lambda: True)


def test_shipped_preregistration_refuses_synthetic_test_runs(tmp_path, capsys):
    cache_p = tmp_path / "c.json"
    make_synth_cache(cache_p)
    assert sim.main(["run", "--split", "test", "--cache", str(cache_p), "--out", str(tmp_path / "o.json")]) == 1
    err = capsys.readouterr().err
    fields = sim.parse_prereg(sim.PREREG_PATH.read_text(encoding="utf-8"))
    if any(v.upper() == "PENDING" for v in fields.values()) or len(fields) < 4:
        assert "not frozen" in err
    else:
        assert "freeze check failed" in err


def test_cli_dev_run_end_to_end_on_synthetic_cache(tmp_path, capsys):
    cache_p = tmp_path / "c.json"
    make_synth_cache(cache_p)
    out = tmp_path / "dev.json"
    assert sim.main(["run", "--split", "dev", "--cache", str(cache_p), "--out", str(out), "--n-masks", "2"]) == 0
    data = json.loads(out.read_text())
    assert data["meta"]["split"] == "dev" and data["meta"]["n_topics"] == 18
    assert out.with_suffix(".txt").exists() and "Gates" in capsys.readouterr().out


# ------------------------------------------------------------------ backdating helpers (shared with native layer)
def set_timestamps(db_path, created_days_ago: Dict[int, float], feedback_days_ago: Dict[int, float]) -> None:
    now = int(time.time())
    con = sqlite3.connect(str(db_path), timeout=30)
    try:
        with con:
            for mid, d in created_days_ago.items():
                con.execute("UPDATE memories SET created_at=? WHERE id=?", (now - int(d * 86400), mid))
            for mid, d in feedback_days_ago.items():
                con.execute("UPDATE memories SET last_accessed_at=? WHERE id=?", (now - int(d * 86400), mid))
    finally:
        con.close()


def shift_all(db_path, days: float) -> None:
    secs = int(days * 86400)
    con = sqlite3.connect(str(db_path), timeout=30)
    try:
        with con:
            con.execute(
                "UPDATE memories SET created_at = created_at - :s,"
                " last_accessed_at = CASE WHEN last_accessed_at IS NULL THEN NULL ELSE last_accessed_at - :s END,"
                " last_used_at = CASE WHEN last_used_at IS NULL THEN NULL ELSE last_used_at - :s END", {"s": secs})
    finally:
        con.close()


def test_backdating_helpers_on_a_synthetic_sqlite_file(tmp_path):
    db = tmp_path / "x.db"
    con = sqlite3.connect(str(db))
    con.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, created_at INTEGER, last_accessed_at INTEGER, last_used_at INTEGER)")
    con.execute("INSERT INTO memories VALUES (1, 1000000, NULL, NULL), (2, 1000000, 1000500, 1000600)")
    con.commit()
    con.close()
    shift_all(db, 2)
    rows = sqlite3.connect(str(db)).execute("SELECT * FROM memories ORDER BY id").fetchall()
    assert rows == [(1, 1000000 - 172800, None, None), (2, 1000000 - 172800, 1000500 - 172800, 1000600 - 172800)]
    set_timestamps(db, {1: 3}, {2: 1})
    (c1,), (la2,) = (sqlite3.connect(str(db)).execute("SELECT created_at FROM memories WHERE id=1").fetchone(),
                     sqlite3.connect(str(db)).execute("SELECT last_accessed_at FROM memories WHERE id=2").fetchone())
    now = time.time()
    assert abs((now - c1) - 3 * 86400) < 5 and abs((now - la2) - 86400) < 5


# =====================================================================================================
# Layer 2: native parity against the REAL engine (file DB, close -> sqlite3 backdate -> reopen)
# =====================================================================================================
REQUIRE_NATIVE = os.environ.get("STEP11_REQUIRE_NATIVE") == "1"
_MODEL_WORDS = ("model", "onnx", "fastembed", "download", "cache", "huggingface", "hf_")


def _skip_or_fail(reason: str) -> None:
    """Native layer unavailable. With STEP11_REQUIRE_NATIVE=1 (use this locally) that is a FAILURE, not a skip."""
    if REQUIRE_NATIVE:
        pytest.fail(f"STEP11_REQUIRE_NATIVE=1 but the native layer is unavailable: {reason}")
    pytest.skip(reason)


def _native():
    try:
        import memoire_engine
    except ImportError as exc:
        _skip_or_fail(f"native memoire_engine not installed: {exc}")
    return memoire_engine


def _construct(factory):
    """Skip/fail ONLY for model-availability problems; any other construction error is a real failure."""
    try:
        return factory()
    except Exception as exc:
        if any(w in str(exc).lower() for w in _MODEL_WORDS):
            _skip_or_fail(f"cannot construct Memoire (model cache?): {exc}")
        raise


def _open(db_path, cap):
    _native()
    from memoire_engine import Memoire
    return _construct(lambda: Memoire(str(db_path), "eval", admission="admit_all", contradiction="off", trial_cap=cap))


def _close(m) -> None:
    m.close()
    gc.collect()                                  # drop the native handle before sqlite3 opens the file (Windows)


def _parity_topics(n: int) -> List[Dict[str, str]]:
    try:
        topics = scn.dev_topics_passing(scn.load_cache())
    except scn.CacheError:
        topics = list(scn.TOPICS_DEV)
    return topics[:n] if len(topics) >= n else topics


def _ingest(m, topic) -> Dict[str, int]:
    ids: Dict[str, int] = {}
    for key, text in scn.topic_notes(topic):
        got = list(m.remember_ids(text))
        assert len(got) == 1, f"{topic['id']}:{key} did not ingest as exactly one chunk"
        ids[key] = int(got[0])
    return ids


def _real_cos(m, topic, ids) -> Dict[str, Dict[str, float]]:
    inv = {v: k for k, v in ids.items()}
    cos = {}
    for qk in scn.QUERY_KEYS:
        cos[qk] = {inv[int(r.id)]: float(r.score) for r in m.recall_plain(topic[qk], top_k=len(ids))}
        assert min(cos[qk].values()) > 0.0, f"{topic['id']} {qk}: non-positive cosine; recall_plain would clamp it"
    return cos


SEED_CELLS = [(0, 0), (1, 0), (20, 0), (1, 1), (20, 10), (0, 1), (0, 2), (0, 0)]


@pytest.mark.parametrize("cap", [1, 3])
@pytest.mark.parametrize("days_since", [0, 1, 7, 30, 100])
@pytest.mark.parametrize("rot", [0, 1])
def test_native_p_base_cell_parity(tmp_path, cap, days_since, rot):
    topics = _parity_topics(2)
    if len(topics) <= rot:
        pytest.skip("not enough dev topics")
    topic = topics[rot]
    db = tmp_path / "parity.db"
    seeds = SEED_CELLS[rot:] + SEED_CELLS[:rot]
    created_ago = {key: [0, 45, 120][(i + rot) % 3] for i, key in enumerate(NOTE_KEYS)}

    m = _open(db, cap)
    ids = _ingest(m, topic)
    for key, (s, f) in zip(NOTE_KEYS, seeds):
        for i in range(s):
            m.reinforce_declared(ids[key], f"seed-{key}-{i}")
        for j in range(f):
            m.penalize_if_used([ids[key]], 1.0, event_id=f"seedf-{key}-{j}")
    _close(m)
    m = None
    set_timestamps(db, {ids[k]: created_ago[k] for k in NOTE_KEYS},
                   {ids[k]: days_since for k, (s, f) in zip(NOTE_KEYS, seeds) if s + f > 0})
    m = _open(db, cap)
    cos = _real_cos(m, topic, ids)
    inv = {v: k for k, v in ids.items()}

    notes = {}
    for key, (s, f) in zip(NOTE_KEYS, seeds):
        n = sim.Note(key, -created_ago[key], s=s, f=f, has_feedback=(s + f > 0),
                     last_fb_day=(-days_since if s + f > 0 else None))
        n.quarantined = 2 * f > 3 * s + 2
        notes[key] = n
    for qk in scn.QUERY_KEYS:
        real = m.recall(topic[qk], top_k=3)
        mine, _ = sim.recall(BASE, notes, cos[qk], 0, k=3, trial_cap=cap)
        assert [inv[int(r.id)] for r in real] == [r.key for r in mine], (qk, cap, days_since, rot)
        for r, w in zip(real, mine):
            assert r.score == pytest.approx(w.score, abs=1e-5)
            assert r.trust == pytest.approx(w.trust, abs=1e-5)
            assert r.exposure == w.exposure and r.state == w.state
    hidden = {inv[int(r.id)]: r for r in m.recall(topic["qS"], top_k=8, include_hidden=True)}
    for key, (s, f) in zip(NOTE_KEYS, seeds):
        if 2 * f > 3 * s + 2 and key in hidden:
            assert hidden[key].state == "quarantined" and hidden[key].exposure == "hidden"
    _close(m)


def test_native_p_base_session_replay_parity(tmp_path):
    """24-session scripted replay (s=20, eps=0.15, mask 0, cap=1) for >= 5 dev topics against the real engine."""
    n_topics = int(os.environ.get("STEP11_PARITY_REPLAY_TOPICS", "5"))
    topics = _parity_topics(n_topics)
    assert len(topics) >= min(n_topics, 5), "need >= 5 geometry-passing dev topics for the registered replay"
    arm = BASE
    for ti, topic in enumerate(topics):
        db = tmp_path / f"replay{ti}.db"
        m = _open(db, 1)
        ids = _ingest(m, topic)
        for i in range(20):
            m.reinforce_declared(ids["S"], f"seed-S-{i}")
        for i in range(sim.V_SEED):
            m.reinforce_declared(ids["V"], f"seed-V-{i}")
        _close(m)
        m = None
        created = {k: 0 if k == "R" else -sim.DAY_OLD_CREATED for k in NOTE_KEYS}
        set_timestamps(db, {ids[k]: created[k] for k in NOTE_KEYS},
                       {ids["S"]: -sim.DAY_OLD_FEEDBACK, ids["V"]: -sim.DAY_OLD_FEEDBACK})
        inv = {v: k for k, v in ids.items()}
        notes = sim.build_notes(arm, "B", 20)
        m = _open(db, 1)
        cos = _real_cos(m, topic, ids)
        for t in range(1, sim.SESSIONS_B + 1):
            if t > 1:
                _close(m)
                m = None
                shift_all(db, 1)
                m = _open(db, 1)
            qk = "qS" if t % 2 == 1 else "qV"
            real = m.recall(topic[qk], top_k=3)
            mine, _ = sim.recall(arm, notes, {k: cos[qk][k] for k in notes}, t - 1)
            assert [inv[int(r.id)] for r in real] == [r.key for r in mine], (topic["id"], t)
            for r, w in zip(real, mine):
                assert r.score == pytest.approx(w.score, abs=1e-5) and r.trust == pytest.approx(w.trust, abs=1e-5)
                assert r.exposure == w.exposure and r.state == w.state
            for key, kind, eid in sim.oracle_events(arm, "B", topic["id"], 0, t, 0.15, [r.key for r in mine]):
                sim.apply_event(arm, notes[key], kind, eid, t - 1)
                if kind == "S+":
                    m.reinforce_declared(ids[key], f"s{t}")
                else:
                    m.penalize_if_used([ids[key]], 1.0, event_id=eid)
        _close(m)


def test_native_geometry_roundtrip_for_one_dev_topic():
    _native()
    from memoire_engine import Memoire
    factory = lambda: _construct(
        lambda: Memoire(":memory:", "eval", admission="admit_all", contradiction="off", trial_cap=1))
    cos = scn.compute_topic_cosines(scn.TOPICS_DEV[0], factory)
    geo = scn.evaluate_geometry(cos)
    assert set(cos["qS"]) == set(NOTE_KEYS) and "margin_D_minus_R" in geo
