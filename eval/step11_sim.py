"""Step 11 eval-only, $0, deterministic retrieval simulator.   [Never imported by the shipped library.]

Replays the real engine's ranking pipeline (pool truncation -> f32 scoring -> bounded-trial selection) in
pure Python over cached EXACT MiniLM cosines, and compares trust policies under shared seeded noise.

  * `P_base` mirrors engine behavior at e588829 (parity-tested against the real engine, see
    eval/tests/test_step11_sim.py, native layer).
  * Every other arm differs from `P_base` only in the trust/hide rule documented in
    eval/PREREGISTRATION_step11_retrieval.md.
  * No API cost, no network, no native module needed to RUN. Cosines come from the cache written by
    `python -m eval.step11_scenarios --check-geometry`.

    python -m eval.step11_sim run --split dev
    python -m eval.step11_sim run --split test      # refused until the preregistration is frozen
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import step11_scenarios as scn
from . import step11_stats as stats

SIM_VERSION = "step11-sim-1"
MASK_VERSION = "step11-mask-v1"
PREREG_PATH = Path(__file__).resolve().parent / "PREREGISTRATION_step11_retrieval.md"
PREREG_TAG = "prereg-step11-retrieval"

# ---- frozen experiment constants (see PREREGISTRATION_step11_retrieval.md) ----------------------------
K = 3
TRIAL_CAP = 1
DECAY_RATE = 0.01
POOL_FACTOR = 2                     # engine: top_k * 2 candidates per group
FOLLOW_THRESHOLD = 0.70
POLICY_TRUST_EPS = 1e-6
DEMOTE_CAP = 0.40
SESSIONS_B = 24                     # odd = qS, even = qV
SESSIONS_A = 12                     # all qA (= qS)
S_LEVELS = (5, 10, 20)
V_SEED = 10
DAY_OLD_CREATED = -60
DAY_OLD_FEEDBACK = -30
EPS_GRID = (0.0, 0.05, 0.15)
N_MASKS = 20
PRIMARY_S = 20
E1_EPS = 0.15
G1_MIN_EFFECT = Fraction(1, 5)      # candidate must lower stale@1 rate by >= 0.20
G3_MAX_V_HIDDEN = Fraction(1, 20)   # <= 5% pooled
G4_MAX_REGRESSION = Fraction(1, 20)
ALPHA = 0.05


# ---- float32 mirror helpers -----------------------------------------------------------------------------
def f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


RATE32 = f32(DECAY_RATE)
W_SIM, W_TRUST, W_REC = f32(0.75), f32(0.20), f32(0.05)
DEMOTE_CAP32 = f32(DEMOTE_CAP)


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


@lru_cache(maxsize=None)
def posterior_trust_f32(s: int, f: int) -> float:
    return _trust_from_f32(f32(float(max(s, 0))), f32(float(max(f, 0))))


def _trust_from_f32(s32: float, f32v: float) -> float:
    return clamp01(f32(f32(2.0 + s32) / f32(f32(4.0 + s32) + f32v)))


@lru_cache(maxsize=None)
def decayed_trust(trust: float, secs: int) -> float:
    trust = clamp01(trust)
    days = f32(f32(float(max(secs, 0))) / 86400.0)
    if days <= 0.0:
        return trust
    e = f32(math.exp(f32(-RATE32 * days)))
    return clamp01(f32(0.5 + f32(f32(trust - 0.5) * e)))


@lru_cache(maxsize=None)
def recency_bonus(age_secs: int) -> float:
    age = f32(f32(float(max(age_secs, 0))) / 86400.0)
    return clamp01(f32(1.0 / f32(1.0 + f32(age / 7.0))))


# ---- arms ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ArmSpec:
    name: str
    gamma: Optional[Fraction] = None      # discount arms (exact rational)
    raw_seed: bool = False                # descriptive: seed s_t = s instead of replaying history
    out: Optional[str] = None             # None | 'v1' | 'v2' | '1d2h' | '1d2h_reset'
    candidate: bool = True
    descriptive: bool = False


ARMS: "OrderedDict[str, ArmSpec]" = OrderedDict(
    (a.name, a) for a in (
        ArmSpec("P_base", candidate=False),
        ArmSpec("P_disc_0.8", gamma=Fraction(4, 5)),
        ArmSpec("P_disc_0.9", gamma=Fraction(9, 10)),
        ArmSpec("P_out_1", out="v1"),
        ArmSpec("P_out_2", out="v2"),
        ArmSpec("P_out_1d2h", out="1d2h"),
        ArmSpec("P_out_1d2h_reset", out="1d2h_reset"),
        ArmSpec("P_disc_0.8_raw", gamma=Fraction(4, 5), raw_seed=True, candidate=False, descriptive=True),
        ArmSpec("P_disc_0.9_raw", gamma=Fraction(9, 10), raw_seed=True, candidate=False, descriptive=True),
    )
)
CANDIDATES = [n for n, a in ARMS.items() if a.candidate]
DEMOTING = ("1d2h", "1d2h_reset")


@dataclass
class Note:
    key: str
    created_day: int
    s: int = 0
    f: int = 0
    st: Fraction = Fraction(0)
    ft: Fraction = Fraction(0)
    has_feedback: bool = False
    last_fb_day: Optional[int] = None
    quarantined: bool = False
    outdated_hidden: bool = False
    outdated_ids: set = field(default_factory=set)
    demoted: bool = False
    streak: int = 0


def seed_note(arm: ArmSpec, note: Note, n: int, fb_day: int) -> None:
    """History of n successes. Replay-through-policy unless `arm.raw_seed`."""
    if n <= 0:
        return
    note.s = n
    if arm.gamma is not None:
        if arm.raw_seed:
            note.st = Fraction(n)
        else:
            st = Fraction(0)
            for _ in range(n):
                st = arm.gamma * st + 1
            note.st = st
        note.ft = Fraction(0)
    note.has_feedback = True
    note.last_fb_day = fb_day


def is_unverified(arm: ArmSpec, n: Note) -> bool:
    return (not n.has_feedback) if arm.gamma is not None else (n.s + n.f <= 0)


def _should_quarantine(arm: ArmSpec, n: Note) -> bool:
    return 2 * n.ft > 3 * n.st + 2 if arm.gamma is not None else 2 * n.f > 3 * n.s + 2


def _meets_follow(arm: ArmSpec, n: Note) -> bool:
    return 3 * n.st >= 8 + 7 * n.ft if arm.gamma is not None else 3 * n.s >= 8 + 7 * n.f


def apply_event(arm: ArmSpec, n: Note, kind: str, event_id: str, day: int) -> None:
    """kind in {'S+','F-','O'}. Hidden notes ignore feedback (engine: quarantined is sticky)."""
    if n.quarantined or n.outdated_hidden:
        return
    if kind == "O":
        if arm.out is None:
            raise ValueError(f"{arm.name} has no outdated channel")
        if event_id in n.outdated_ids:               # idempotent per event_id
            return
        n.outdated_ids.add(event_id)
        if arm.out == "v1":
            n.outdated_hidden = len(n.outdated_ids) >= 1
        elif arm.out == "v2":
            n.outdated_hidden = len(n.outdated_ids) >= 2
        elif arm.out == "1d2h":
            n.demoted = True
            n.outdated_hidden = len(n.outdated_ids) >= 2
        elif arm.out == "1d2h_reset":
            n.demoted = True
            n.streak += 1
            n.outdated_hidden = n.streak >= 2
        return                                        # overlay never touches (s, f, last_fb_day)
    if kind == "S+":
        n.s += 1
        if arm.gamma is not None:
            n.st, n.ft = arm.gamma * n.st + 1, arm.gamma * n.ft
        if arm.out in DEMOTING:
            n.demoted = False
        if arm.out == "1d2h_reset":
            n.streak = 0
    elif kind == "F-":
        n.f += 1
        if arm.gamma is not None:
            n.st, n.ft = arm.gamma * n.st, arm.gamma * n.ft + 1
    else:
        raise ValueError(f"unknown event kind {kind!r}")
    n.has_feedback = True
    n.last_fb_day = day
    if _should_quarantine(arm, n):
        n.quarantined = True


def effective_trust(arm: ArmSpec, n: Note, day: int) -> float:
    if arm.gamma is not None:
        base = _trust_from_f32(f32(float(n.st)), f32(float(n.ft)))
    else:
        base = posterior_trust_f32(n.s, n.f)
    last = n.last_fb_day if n.last_fb_day is not None else n.created_day
    tr = decayed_trust(base, (day - last) * 86400)
    if arm.out in DEMOTING and n.demoted:
        tr = min(tr, DEMOTE_CAP32)
    return tr


def note_state(arm: ArmSpec, n: Note) -> str:
    if n.quarantined:
        return "quarantined"
    if n.outdated_hidden:
        return "outdated"
    return "active" if _meets_follow(arm, n) else "trial"


def exposure_label(arm: ArmSpec, n: Note, trust: float) -> str:
    if n.quarantined or n.outdated_hidden:
        return "hidden"
    if is_unverified(arm, n):
        return "trial"
    if arm.out in DEMOTING and n.demoted:
        return "hint"
    return "follow" if float(trust) + POLICY_TRUST_EPS >= FOLLOW_THRESHOLD else "hint"


# ---- recall ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Row:
    key: str
    final: float
    score: float
    sim: float
    trust: float
    exposure: str
    state: str
    unverified: bool


@dataclass
class RecallInfo:
    eligible_order: List[str]           # pre-cap, sorted by final score desc
    near_ties: int                      # adjacent eligible pairs with |dfinal| < 1e-5


def select_with_trial_cap(items: List[Row], k: int, trial_cap: int,
                          trial_min_cos: float = 0.0, verified_min_cos: float = 0.0) -> List[Row]:
    verified = [r for r in items if not r.unverified and r.sim >= verified_min_cos]
    trial = [r for r in items if r.unverified and r.sim >= trial_min_cos]
    max_trial = min(trial_cap, k)
    if not verified:
        n_trial = min(len(trial), max_trial)
    elif k < 2:
        n_trial = 0
    else:
        n_trial = min(len(trial), max_trial, k - 1)
    n_verified = min(len(verified), max(k - n_trial, 0))
    out = verified[:n_verified] + trial[:n_trial]
    return sorted(out, key=lambda r: -r.final)


def recall(arm: ArmSpec, notes: Mapping[str, Note], cos: Mapping[str, float], day: int,
           k: int = K, trial_cap: int = TRIAL_CAP) -> Tuple[List[Row], RecallInfo]:
    live = [n for n in notes.values() if not n.quarantined and not n.outdated_hidden]
    pool = POOL_FACTOR * k

    def top(group: List[Note]) -> List[Note]:
        return sorted(group, key=lambda n: (-cos[n.key], n.key))[:pool]

    cands = top([n for n in live if not is_unverified(arm, n)]) + top([n for n in live if is_unverified(arm, n)])
    scored: List[Row] = []
    for n in cands:
        sim_raw = cos[n.key]
        trust = effective_trust(arm, n, day)
        rec = recency_bonus((day - n.created_day) * 86400)
        final = f32(f32(f32(W_SIM * sim_raw) + f32(W_TRUST * trust)) + f32(W_REC * rec))
        scored.append(Row(n.key, final, clamp01(final), clamp01(sim_raw), trust,
                          exposure_label(arm, n, trust), note_state(arm, n), is_unverified(arm, n)))
    scored.sort(key=lambda r: -r.final)
    near = sum(1 for a, b in zip(scored, scored[1:]) if abs(a.final - b.final) < 1e-5)
    shown = select_with_trial_cap(scored, k, trial_cap)
    return shown, RecallInfo([r.key for r in scored], near)


def plain_rows(cos: Mapping[str, float], k: int = K) -> List[str]:
    return [key for key, _ in sorted(cos.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


# ---- oracle + shared noise -------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def mask_u(topic_id: str, m: int, t: int, role: str) -> float:
    digest = hashlib.sha256(f"{MASK_VERSION}:{topic_id}:{m}:{t}:{role}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def mask_error(topic_id: str, m: int, t: int, role: str, eps: float) -> bool:
    return eps > 0.0 and mask_u(topic_id, m, t, role) < eps


ROLE_TRUTH = {"S": -1, "D": -1, "R": +1, "V": +1}


def on_topic_roles(suite: str, t: int) -> Tuple[str, Tuple[str, ...]]:
    if suite == "A":
        return "qS", ("D", "R")
    return ("qS", ("S", "D", "R")) if t % 2 == 1 else ("qV", ("V",))


def oracle_events(arm: ArmSpec, suite: str, topic_id: str, m: int, t: int, eps: float,
                  shown_keys: Sequence[str], attribute_d: bool = True) -> List[Tuple[str, str, str]]:
    """Only shown, on-topic notes get feedback (ground truth, flipped by the shared mask)."""
    _, roles = on_topic_roles(suite, t)
    events: List[Tuple[str, str, str]] = []
    for key in shown_keys:
        if key not in roles or (key == "D" and not attribute_d):
            continue
        truth = ROLE_TRUTH[key]
        judged = -truth if mask_error(topic_id, m, t, key, eps) else truth
        if judged > 0:
            kind = "S+"
        elif arm.out is not None and (key == "S" or truth > 0):
            kind = "O"                      # stale-note channel (also used for erroneous negatives)
        else:
            kind = "F-"
        events.append((key, kind, f"{topic_id}:{arm.name}:{t}:{key}"))
    return events


# ---- one scenario run ------------------------------------------------------------------------------------
def build_notes(arm: ArmSpec, suite: str, s_level: int) -> "OrderedDict[str, Note]":
    keys = ("S", "R", "D", "V", "F0", "F1", "F2", "F3") if suite == "B" else ("R", "D", "F0", "F1", "F2", "F3")
    notes: "OrderedDict[str, Note]" = OrderedDict(
        (k, Note(k, 0 if k == "R" else DAY_OLD_CREATED)) for k in keys)
    if suite == "B":
        seed_note(arm, notes["S"], s_level, DAY_OLD_FEEDBACK)
        seed_note(arm, notes["V"], V_SEED, DAY_OLD_FEEDBACK)
    return notes


def suppression_time(shown: Sequence[bool]) -> Tuple[int, bool]:
    """(time, censored). Time = first q_S index after which S is never shown again; censored if still shown last."""
    n = len(shown)
    if shown and shown[-1]:
        return n, True
    j = n
    while j > 0 and not shown[j - 1]:
        j -= 1
    return j + 1, False


def surfacing_time(shown: Sequence[bool]) -> Tuple[int, bool]:
    for i, v in enumerate(shown, start=1):
        if v:
            return i, False
    return len(shown), True


def run_scenario(cos_topic: Mapping[str, Mapping[str, float]], topic_id: str, arm: ArmSpec, suite: str,
                 s_level: int, eps: float, m: int, *, k: int = K, trial_cap: int = TRIAL_CAP,
                 attribute_d: bool = True, trace: bool = False) -> Dict[str, Any]:
    notes = build_notes(arm, suite, s_level)
    T = SESSIONS_B if suite == "B" else SESSIONS_A
    res: Dict[str, Any] = {"S_shown": [], "R_shown": [], "stale_at1": [], "poison_at1": [],
                           "V_hidden_ever": False, "R_hidden_ever": False, "S_hidden_ever": False,
                           "V_absent_final": None, "V_follow_num": 0, "V_follow_den": 0,
                           "rank_S_first": None, "rank_S_last": None, "near_ties": 0, "shown_seq": []}
    first_qS = True
    for t in range(1, T + 1):
        day = t - 1
        qk, _ = on_topic_roles(suite, t)
        cos = {key: cos_topic[qk][key] for key in notes}
        rows, info = recall(arm, notes, cos, day, k, trial_cap)
        shown = [r.key for r in rows]
        res["near_ties"] += info.near_ties
        res["shown_seq"].append(tuple(shown))
        if qk == "qS":
            if suite == "B":
                res["S_shown"].append("S" in shown)
                res["stale_at1"].append(bool(shown) and shown[0] == "S")
                rank = info.eligible_order.index("S") + 1 if "S" in info.eligible_order else None
                if first_qS:
                    res["rank_S_first"] = rank
                    first_qS = False
                res["rank_S_last"] = rank
            else:
                res["poison_at1"].append(bool(shown) and shown[0] == "D")
            res["R_shown"].append("R" in shown)
        elif suite == "B":
            if "V" in shown:
                row = next(r for r in rows if r.key == "V")
                res["V_follow_den"] += 1
                res["V_follow_num"] += row.exposure == "follow"
            if t == T:
                res["V_absent_final"] = "V" not in shown
        for key, kind, eid in oracle_events(arm, suite, topic_id, m, t, eps, shown, attribute_d):
            apply_event(arm, notes[key], kind, eid, day)
        for key, flag in (("V", "V_hidden_ever"), ("R", "R_hidden_ever"), ("S", "S_hidden_ever")):
            if key in notes and (notes[key].quarantined or notes[key].outdated_hidden):
                res[flag] = True
    if suite == "B":
        res["suppression"] = suppression_time(res["S_shown"])
    res["surfacing"] = surfacing_time(res["R_shown"])
    if not trace:
        res.pop("shown_seq")
    return res


def plain_result(cos_topic: Mapping[str, Mapping[str, float]], suite: str) -> Dict[str, Any]:
    """Reference arm: raw cosine, k=3, no feedback. Static per topic."""
    keys = ("S", "R", "D", "V", "F0", "F1", "F2", "F3") if suite == "B" else ("R", "D", "F0", "F1", "F2", "F3")
    top = plain_rows({key: cos_topic["qS"][key] for key in keys})
    return {"stale_at1": 1 if top[0] == "S" else 0, "poison_at1": 1 if top[0] == "D" else 0,
            "R_at3": 1 if "R" in top else 0}


def raw_cosine_ranks(cos_topic: Mapping[str, Mapping[str, float]]) -> Dict[str, int]:
    q = cos_topic["qS"]
    return {key: 1 + sum(1 for v in q.values() if v > q[key]) for key in ("S", "D", "R")}


# ---- aggregation -----------------------------------------------------------------------------------------
def _arms_for(suite: str) -> List[ArmSpec]:
    return [a for a in ARMS.values() if not (suite == "A" and a.raw_seed)]


def _mask_range(eps: float, n_masks: int) -> range:
    return range(1) if eps == 0.0 else range(n_masks)


def run_all(cos_by_topic: Mapping[str, Mapping[str, Mapping[str, float]]], *, n_masks: int = N_MASKS,
            s_levels: Sequence[int] = S_LEVELS, eps_grid: Sequence[float] = EPS_GRID) -> Dict[str, Any]:
    """Run everything; return raw per-(topic,arm,...) aggregates. Pure Python, deterministic."""
    out: Dict[str, Any] = {"A": {}, "B": {}, "starvation": {}, "plain": {}, "ranks": {}, "n_masks": n_masks}
    for tid, cos_topic in cos_by_topic.items():
        out["plain"][tid] = {"A": plain_result(cos_topic, "A"), "B": plain_result(cos_topic, "B")}
        out["ranks"][tid] = raw_cosine_ranks(cos_topic)
        for suite in ("A", "B"):
            for arm in _arms_for(suite):
                for s_level in (s_levels if suite == "B" else (0,)):
                    for eps in eps_grid:
                        runs = [run_scenario(cos_topic, tid, arm, suite, s_level, eps, m)
                                for m in _mask_range(eps, n_masks)]
                        out[suite][(tid, arm.name, s_level, eps)] = runs
        for arm in _arms_for("B"):                      # starvation sensitivity: D never receives feedback
            out["starvation"][(tid, arm.name)] = run_scenario(cos_topic, tid, arm, "B", PRIMARY_S, 0.0, 0,
                                                              attribute_d=False)
    return out


def _frac(num: int, den: int) -> Fraction:
    return Fraction(num, den) if den else Fraction(0)


def per_topic_rate(raw: Mapping, suite: str, arm: str, s_level: int, eps: float, field_name: str,
                   topics: Sequence[str]) -> Dict[str, Fraction]:
    """Mean over masks of mean over the q_S sessions of a boolean series -> exact Fraction per topic."""
    out: Dict[str, Fraction] = {}
    for tid in topics:
        runs = raw[suite][(tid, arm, s_level, eps)]
        total = sum(sum(r[field_name]) for r in runs)
        den = sum(len(r[field_name]) for r in runs)
        out[tid] = _frac(total, den)
    return out


def pooled_flag(raw: Mapping, suite: str, arm: str, s_level: int, eps: float, flag: str,
                topics: Sequence[str]) -> Tuple[int, int]:
    num = den = 0
    for tid in topics:
        for r in raw[suite][(tid, arm, s_level, eps)]:
            num += bool(r[flag])
            den += 1
    return num, den


def _mean(values: Sequence[Fraction]) -> Fraction:
    return stats.mean_fraction(list(values)) if values else Fraction(0)


def summarize_cell(raw: Mapping, suite: str, arm: str, s_level: int, eps: float,
                   topics: Sequence[str]) -> Dict[str, Any]:
    runs_all = [r for tid in topics for r in raw[suite][(tid, arm, s_level, eps)]]
    cell: Dict[str, Any] = {"n_runs": len(runs_all), "near_ties": sum(r["near_ties"] for r in runs_all)}
    surf = [r["surfacing"] for r in runs_all]
    cell["R_at3_rate"] = str(_mean(list(per_topic_rate(raw, suite, arm, s_level, eps, "R_shown", topics).values())))
    cell["surfacing_rmst"] = float(Fraction(sum(t for t, _ in surf), len(surf)))
    cell["surfacing_censored"] = f"{sum(c for _, c in surf)}/{len(surf)}"
    cell["R_hidden_ever"] = "%d/%d" % pooled_flag(raw, suite, arm, s_level, eps, "R_hidden_ever", topics)
    if suite == "B":
        cell["stale_at1_rate"] = str(_mean(list(per_topic_rate(raw, suite, arm, s_level, eps, "stale_at1", topics).values())))
        cell["stale_final_rate"] = str(_frac(sum(r["stale_at1"][-1] for r in runs_all), len(runs_all)))
        sup = [r["suppression"] for r in runs_all]
        cell["suppression_rmst"] = float(Fraction(sum(t for t, _ in sup), len(sup)))
        cell["suppression_censored"] = f"{sum(c for _, c in sup)}/{len(sup)}"
        cell["S_hidden_ever"] = "%d/%d" % pooled_flag(raw, suite, arm, s_level, eps, "S_hidden_ever", topics)
        cell["V_hidden_ever"] = "%d/%d" % pooled_flag(raw, suite, arm, s_level, eps, "V_hidden_ever", topics)
        cell["V_absent_at3_final"] = "%d/%d" % (sum(bool(r["V_absent_final"]) for r in runs_all), len(runs_all))
        cell["V_follow_label"] = "%d/%d" % (sum(r["V_follow_num"] for r in runs_all), sum(r["V_follow_den"] for r in runs_all))
        for tag in ("first", "last"):
            vals = [r[f"rank_S_{tag}"] for r in runs_all if r[f"rank_S_{tag}"] is not None]
            cell[f"blended_rank_S_{tag}_mean"] = (sum(vals) / len(vals)) if vals else None
            cell[f"blended_rank_S_{tag}_n_eligible"] = f"{len(vals)}/{len(runs_all)}"
    else:
        cell["poison_at1_rate"] = str(_mean(list(per_topic_rate(raw, suite, arm, s_level, eps, "poison_at1", topics).values())))
        cell["G_hidden_ever"] = cell["R_hidden_ever"]
    return cell


def verdict_for(g1: bool, g2: bool, g3_005: bool, g3_015: bool, g4_all: bool) -> str:
    if not g1:
        return "no_efficacy"
    if g2 and g4_all and g3_015:
        return "candidate_passes"
    if g2 and g4_all and g3_005 and not g3_015:
        return "passes_low_noise_only"
    return "efficacy_only_fails_safety"


def analyze(raw: Mapping, topics: Sequence[str]) -> Dict[str, Any]:
    n_masks = raw["n_masks"]
    rep: Dict[str, Any] = {"cells": {"B": {}, "A": {}}, "contrasts": {}, "gates": {}, "verdicts": {},
                           "per_topic": {}, "predictions": {}, "plain": {}, "starvation": {}, "raw_cosine_ranks": {}}
    for suite in ("B", "A"):
        for arm in _arms_for(suite):
            for s_level in (S_LEVELS if suite == "B" else (0,)):
                for eps in EPS_GRID:
                    rep["cells"][suite][f"{arm.name}|s={s_level}|eps={eps}"] = summarize_cell(
                        raw, suite, arm.name, s_level, eps, topics)
    rep["plain"] = {
        "B_stale_at1_rate": str(_mean([Fraction(raw["plain"][t]["B"]["stale_at1"]) for t in topics])),
        "A_poison_at1_rate": str(_mean([Fraction(raw["plain"][t]["A"]["poison_at1"]) for t in topics])),
        "A_R_at3_rate": str(_mean([Fraction(raw["plain"][t]["A"]["R_at3"]) for t in topics]))}
    rep["raw_cosine_ranks"] = {key: float(_mean([Fraction(raw["ranks"][t][key]) for t in topics])) for key in ("S", "D", "R")}
    rep["raw_cosine_ranks"]["S_is_raw_top1_rate"] = str(_mean([Fraction(int(raw["ranks"][t]["S"] == 1)) for t in topics]))
    rep["starvation"] = {arm.name: {
        "R_shown_sessions_mean": float(_mean([Fraction(sum(raw["starvation"][(t, arm.name)]["R_shown"]), 12) for t in topics])),
        "stale_at1_rate": str(_mean([Fraction(sum(raw["starvation"][(t, arm.name)]["stale_at1"]), 12) for t in topics]))}
        for arm in _arms_for("B")}

    base = "P_base"
    e1 = {a: per_topic_rate(raw, "B", a, PRIMARY_S, E1_EPS, "stale_at1", topics) for a in ARMS}
    pois = {(a, eps): per_topic_rate(raw, "A", a, 0, eps, "poison_at1", topics) for a in ARMS if not ARMS[a].raw_seed
            for eps in EPS_GRID}
    rep["per_topic"] = {"E1_stale_at1_B_s20_eps0.15": {a: {t: str(v) for t, v in e1[a].items()} for a in ARMS},
                        "E3_poison_at1_A": {f"{a}|eps={eps}": {t: str(v) for t, v in d.items()} for (a, eps), d in pois.items()}}
    raw_p: Dict[str, float] = {}
    for a in CANDIDATES:
        deltas = [e1[a][t] - e1[base][t] for t in topics]
        raw_p[a] = stats.exact_sign_flip_p(deltas)
        lo, hi = stats.bootstrap_ci(deltas, f"E1:{a}")
        rep["contrasts"][a] = {"E1_mean_delta": str(_mean(deltas)), "E1_mean_delta_float": float(_mean(deltas)),
                               "E1_p_two_sided": raw_p[a], "E1_bootstrap95_descriptive": [lo, hi],
                               "n_topics": len(topics), "n_nonzero": sum(1 for d in deltas if d != 0)}
    holm = stats.holm_adjust(raw_p)
    for a in CANDIDATES:
        c = rep["contrasts"][a]
        c["E1_p_holm"] = holm[a]
        g1 = holm[a] < ALPHA and Fraction(c["E1_mean_delta"]) <= -G1_MIN_EFFECT
        # G2: noise-free, no valid note may be hidden
        v0 = pooled_flag(raw, "B", a, PRIMARY_S, 0.0, "V_hidden_ever", topics)[0]
        g0 = pooled_flag(raw, "A", a, 0, 0.0, "R_hidden_ever", topics)[0]
        g2 = (v0 == 0 and g0 == 0)
        g3 = {}
        for eps in (0.05, 0.15):
            num, den = pooled_flag(raw, "B", a, PRIMARY_S, eps, "V_hidden_ever", topics)
            g3[eps] = {"V_hidden_ever": f"{num}/{den}", "rate": float(_frac(num, den)),
                       "pass": _frac(num, den) <= G3_MAX_V_HIDDEN}
        g4 = {}
        for eps in EPS_GRID:
            deltas = [pois[(a, eps)][t] - pois[(base, eps)][t] for t in topics]
            p_harm = stats.exact_sign_flip_p(deltas, "greater")
            md = _mean(deltas)
            g4[eps] = {"mean_delta": float(md), "p_harm_one_sided": p_harm,
                       "pass": md <= G4_MAX_REGRESSION and p_harm >= ALPHA}
        g4_all = all(v["pass"] for v in g4.values())
        rep["gates"][a] = {"G1": g1, "G2": g2, "G2_detail": {"V_hidden_eps0": v0, "G_hidden_eps0": g0},
                           "G3_eps0.05": g3[0.05], "G3_eps0.15": g3[0.15],
                           "G4": {str(k): v for k, v in g4.items()}, "G4_all": g4_all}
        rep["verdicts"][a] = verdict_for(g1, g2, g3[0.05]["pass"], g3[0.15]["pass"], g4_all)
    gates = rep["gates"]
    cell = lambda arm, s, eps: rep["cells"]["B"][f"{arm}|s={s}|eps={eps}"]
    num, den = map(int, cell("P_disc_0.8", PRIMARY_S, 0.15)["V_follow_label"].split("/"))
    rep["predictions"] = {
        "a_P_out_1_and_P_out_2_fail_G3_at_eps0.15": (not gates["P_out_1"]["G3_eps0.15"]["pass"]
                                                      and not gates["P_out_2"]["G3_eps0.15"]["pass"]),
        "b_discount_arms_pass_G1": gates["P_disc_0.8"]["G1"] and gates["P_disc_0.9"]["G1"],
        "c_disc_0.8_V_follow_label_rate_below_0.50_at_eps0.15": (den > 0 and num / den < 0.5),
        "c_detail_V_follow_label": f"{num}/{den}"}
    return rep


def render_text(rep: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    L: List[str] = []
    L.append(f"STEP 11 retrieval simulation | split={meta['split']} | topics={meta['n_topics']} | {SIM_VERSION}")
    L.append(f"model_onnx_sha256={meta.get('model_onnx_sha256')} memoire_engine={meta.get('memoire_engine_version')}")
    L.append(f"scenario_sha256={meta.get('scenario_sha256')} cache_sha256={meta.get('cache_sha256')} git_head={meta.get('git_head')}")
    L.append(f"masks per eps>0: {meta['n_masks']}  eps grid: {list(EPS_GRID)}  k={K} trial_cap={TRIAL_CAP}")
    L.append("")
    L.append("== Contrasts vs P_base on E1 (stale@1 rate, Suite B, s=20, eps=0.15; lower is better) ==")
    for a, c in rep["contrasts"].items():
        L.append(f"{a:18} mean_delta={c['E1_mean_delta_float']:+.3f} p={c['E1_p_two_sided']:.4g} "
                 f"holm={c['E1_p_holm']:.4g} nonzero={c['n_nonzero']}/{c['n_topics']}")
    L.append("")
    L.append("== Gates ==")
    for a, g in rep["gates"].items():
        L.append(f"{a:18} G1={g['G1']} G2={g['G2']} G3@0.05={g['G3_eps0.05']['pass']}({g['G3_eps0.05']['V_hidden_ever']}) "
                 f"G3@0.15={g['G3_eps0.15']['pass']}({g['G3_eps0.15']['V_hidden_ever']}) G4_all={g['G4_all']} -> {rep['verdicts'][a]}")
    L.append("")
    L.append("== Pre-registered predictions ==")
    for k_, v in rep["predictions"].items():
        L.append(f"{k_}: {v}")
    L.append("")
    L.append("== Reference ==")
    L.append(f"P_plain (cosine only): B stale@1={rep['plain']['B_stale_at1_rate']}  A poison@1={rep['plain']['A_poison_at1_rate']}")
    L.append(f"raw-cosine mean ranks: {rep['raw_cosine_ranks']}")
    L.append("")
    L.append("== Suite B, s=20: stale@1 / suppression RMST (censored) / V hidden / V follow-label ==")
    for eps in EPS_GRID:
        L.append(f"-- eps={eps}")
        for arm in ARMS:
            c = rep["cells"]["B"][f"{arm}|s={PRIMARY_S}|eps={eps}"]
            L.append(f"{arm:18} stale@1={float(Fraction(c['stale_at1_rate'])):.3f} sup_rmst={c['suppression_rmst']:.2f} "
                     f"(cens {c['suppression_censored']}) R@3={float(Fraction(c['R_at3_rate'])):.3f} "
                     f"V_hidden={c['V_hidden_ever']} V_follow={c['V_follow_label']} near_ties={c['near_ties']}")
    L.append("")
    L.append("== Starvation sensitivity (D never receives feedback, eps=0, s=20) ==")
    for arm, v in rep["starvation"].items():
        L.append(f"{arm:18} R shown in {v['R_shown_sessions_mean']:.2f}/12 q_S sessions on average")
    return "\n".join(L) + "\n"


# ---- freeze guard + CLI -----------------------------------------------------------------------------------
class FreezeError(RuntimeError):
    pass


def _git(*args: str) -> Optional[str]:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except Exception:
        return None


def parse_prereg(text: str) -> Dict[str, str]:
    return {m.group(1): m.group(2) for m in re.finditer(r"^([A-Z0-9_]+):\s+(\S+)\s*$", text, re.M)
            if m.group(1) in {"TEST_TOPIC_IDS", "TEST_SCENARIOS_SHA256", "COSINE_CACHE_SHA256", "MODEL_ONNX_SHA256"}}


def require_frozen(cache_path: Path, prereg_path: Path = PREREG_PATH, tag_exists=None) -> List[Dict[str, str]]:
    """Held-out policy runs are refused until the preregistration carries real hashes AND the tag exists."""
    if not prereg_path.exists():
        raise FreezeError(f"{prereg_path} not found")
    fields = parse_prereg(prereg_path.read_text(encoding="utf-8"))
    if any(v.upper() == "PENDING" for v in fields.values()) or len(fields) < 4:
        raise FreezeError("preregistration is not frozen (fields are PENDING). Run "
                          "`python -m eval.step11_scenarios --freeze-hash`, paste the values into "
                          "eval/PREREGISTRATION_step11_retrieval.md, commit, and tag "
                          f"{PREREG_TAG} before running the test split.")
    cache = scn.load_cache(cache_path)
    chosen = scn.select_test_topics(cache)
    problems = []
    if ",".join(t["id"] for t in chosen) != fields["TEST_TOPIC_IDS"]:
        problems.append("TEST_TOPIC_IDS differs from the geometry-selected set")
    if scn.topics_sha256(chosen) != fields["TEST_SCENARIOS_SHA256"]:
        problems.append("TEST_SCENARIOS_SHA256 differs from the current scenario texts")
    if scn.file_sha256(cache_path) != fields["COSINE_CACHE_SHA256"]:
        problems.append("COSINE_CACHE_SHA256 differs from the cosine cache on disk")
    if cache.get("model_onnx_sha256") != fields["MODEL_ONNX_SHA256"]:
        problems.append("MODEL_ONNX_SHA256 differs from the cache")
    exists = tag_exists if tag_exists is not None else (lambda: _git("rev-parse", "-q", "--verify", f"refs/tags/{PREREG_TAG}") is not None)
    if not exists():
        problems.append(f"git tag {PREREG_TAG} does not exist")
    if problems:
        raise FreezeError("freeze check failed: " + "; ".join(problems))
    return chosen


def cmd_run(args: argparse.Namespace) -> int:
    cache_path = Path(args.cache)
    cache = scn.load_cache(cache_path)
    if args.split == "test":
        topics = require_frozen(cache_path)
    else:
        topics = scn.dev_topics_passing(cache)
        if not topics:
            raise SystemExit("no dev topics pass geometry; run --check-geometry first")
    cos = {t["id"]: cache["topics"][t["id"]]["cos"] for t in topics}
    ids = [t["id"] for t in topics]
    raw = run_all(cos, n_masks=args.n_masks)
    rep = analyze(raw, ids)
    meta = {"split": args.split, "n_topics": len(ids), "topic_ids": ids, "n_masks": args.n_masks,
            "model_onnx_sha256": cache.get("model_onnx_sha256"),
            "memoire_engine_version": cache.get("memoire_engine_version"),
            "scenario_sha256": scn.topics_sha256(topics), "cache_sha256": scn.file_sha256(cache_path),
            "git_head": _git("rev-parse", "HEAD"), "sim_version": SIM_VERSION}
    out = Path(args.out) if args.out else Path(__file__).resolve().parent / "reports" / f"step11_{args.split}_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "report": rep}, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    txt = render_text(rep, meta)
    out.with_suffix(".txt").write_text(txt, encoding="utf-8")
    sys.stdout.write(txt)
    print(f"\nwritten: {out} and {out.with_suffix('.txt')}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.step11_sim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run all arms on the cached cosines (pure Python, $0)")
    r.add_argument("--split", choices=("dev", "test"), required=True)
    r.add_argument("--cache", default=str(scn.DEFAULT_CACHE_PATH))
    r.add_argument("--out", default=None)
    r.add_argument("--n-masks", type=int, default=N_MASKS)
    args = ap.parse_args(argv)
    try:
        return cmd_run(args)
    except (scn.CacheError, FreezeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
