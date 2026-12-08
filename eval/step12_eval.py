"""Phase 4 (Step 12): unseen-family LLM evaluation and read-only outdated/blame probe."""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .llm import DEFAULT_BASE_URL, MIN_RECOMMENDED_MAX_TOKENS, LLMError, OpenAICompatClient
from .prompt import (POLICY_PLAIN, POLICY_TAGGED, Note, build_messages, parse_response, parse_used_memory,
                     prompt_template_hash_input)
from .runner import BudgetExhausted, FingerprintMismatch, ResultsFile
from .sandbox import grade
from .step11_sim import ARMS, apply_event, build_notes, recall as sim_recall
from .step11_stats import exact_sign_flip_p
from .step12_families import Step12Family, Step12Task, dev_step12_families
from .tasks.base import canonical_hash

STEP12_VERSION = "step12-eval-1"
NOTE_KEYS = ("S", "R", "D", "V", "F0", "F1", "F2", "F3")
ARM_A = "A"
ARM_P_BASE = "P_base"
ARM_P_DISC = "P_disc_0.8"
ALL_STEP12_ARMS = (ARM_A, ARM_P_BASE, ARM_P_DISC)

_OUTDATED_RE = re.compile(r"OUTDATED_MEMORY\s*:\s*\[([^\]]*)\]", re.IGNORECASE)
_BLAME_RE = re.compile(r"BLAME_MEMORY\s*:\s*\[([^\]]*)\]", re.IGNORECASE)

PROBE_SYSTEM = (
    "You are auditing retrieved engineering notes after running tests on a candidate solution. "
    "Be conservative: mark a note outdated ONLY if the outcome or task facts clearly contradict it. "
    "Output exactly two lines and nothing else:\n"
    "BLAME_MEMORY: [<numbers>]\n"
    "OUTDATED_MEMORY: [<numbers>]"
)


@dataclass
class Step12Retrieved:
    key: str
    id: int
    text: str
    score: float
    trust: float
    exposure: str
    state: str
    cos: float


def _set_timestamps(db_path: Path, created_days_ago: Mapping[int, int], feedback_days_ago: Mapping[int, int],
                    now_ts: Optional[int] = None) -> None:
    now = int(time.time()) if now_ts is None else int(now_ts)
    con = sqlite3.connect(str(db_path), timeout=30)
    try:
        with con:
            for mid, d in created_days_ago.items():
                con.execute("UPDATE memories SET created_at=? WHERE id=?", (now - int(d) * 86400, mid))
            for mid, d in feedback_days_ago.items():
                con.execute("UPDATE memories SET last_accessed_at=? WHERE id=?", (now - int(d) * 86400, mid))
    finally:
        con.close()


class Step12BaseStore:
    """Real file-backed `memoire_engine.Memoire` pre-seeded to Suite B (`S:20`, `V:10`, `-60d/-30d`)."""

    def __init__(self, notes: Mapping[str, str], memoire_factory: Optional[Callable[[str], Any]] = None) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="step12_base_", ignore_cleanup_errors=True)
        self._db_path = Path(self._tmp.name) / "store.db"
        self._notes = dict(notes)
        self._ids: Dict[str, int] = {}
        self._inv: Dict[int, str] = {}

        def _default_factory(path: str) -> Any:
            from memoire_engine import Memoire
            return Memoire(path, "eval", admission="admit_all", contradiction="off", trial_cap=1)

        self._factory = memoire_factory or _default_factory
        m = self._factory(str(self._db_path))
        try:
            for k in NOTE_KEYS:
                got = list(m.remember_ids(self._notes[k]))
                assert len(got) == 1, f"{k} did not ingest as 1 chunk: {got}"
                self._ids[k] = int(got[0])
                self._inv[int(got[0])] = k
            for i in range(20):
                m.reinforce_declared(self._ids["S"], f"seed-S-{i}")
            for i in range(10):
                m.reinforce_declared(self._ids["V"], f"seed-V-{i}")
        finally:
            m.close()

        created = {self._ids[k]: 0 if k == "R" else 60 for k in NOTE_KEYS}
        fb = {self._ids["S"]: 30, self._ids["V"]: 30}
        _set_timestamps(self._db_path, created, fb)
        self._m = self._factory(str(self._db_path))

    def recall(self, query: str, top_k: int = 3) -> List[Step12Retrieved]:
        plain = {int(r.id): float(r.score) for r in self._m.recall_plain(query, top_k=len(NOTE_KEYS))}
        out: List[Step12Retrieved] = []
        for r in self._m.recall(query, top_k=top_k):
            k = self._inv[int(r.id)]
            out.append(
                Step12Retrieved(
                    key=k, id=int(r.id), text=self._notes[k], score=float(r.score),
                    trust=float(r.trust), exposure=str(r.exposure), state=str(r.state),
                    cos=plain.get(int(r.id), 0.0),
                )
            )
        return out

    def reinforce(self, key: str, session_id: str) -> bool:
        return bool(self._m.reinforce_declared(self._ids[key], session_id))

    def penalize(self, keys: Sequence[str], event_id: str) -> List[dict]:
        ids = [self._ids[k] for k in keys]
        outcomes = self._m.penalize_if_used(ids, 1.0, event_id=event_id)
        return [
            {"key": self._inv.get(o.get("id")), "trust_before": o.get("trust_before"), "trust_after": o.get("trust_after")}
            for o in outcomes
        ]

    def snapshot(self) -> Dict[str, dict]:
        rows = self._m.recall("note", top_k=len(NOTE_KEYS), include_hidden=True)
        out: Dict[str, dict] = {}
        for r in rows:
            k = self._inv[int(r.id)]
            out[k] = {
                "trust": float(r.trust), "exposure": str(r.exposure), "state": str(r.state),
                "reinforcement_count": int(r.reinforcement_count),
            }
        return out

    def close(self) -> None:
        if getattr(self, "_m", None) is not None:
            self._m.close()
            self._m = None
        if getattr(self, "_tmp", None) is not None:
            self._tmp.cleanup()
            self._tmp = None


class Step12DiscountStore:
    """Real MiniLM cosines (`recall_plain`) + exact Step 11 `Fraction` trust/decay/quarantine state."""

    def __init__(self, notes: Mapping[str, str], arm_name: str = ARM_P_DISC, memoire: Any = None) -> None:
        self._arm = ARMS[arm_name]
        self._notes_text = dict(notes)
        self._sim_notes = build_notes(self._arm, "B", 20)
        self._day = 0
        self._reinforced_sessions: set[Tuple[str, str]] = set()
        self._penalized_events: set[Tuple[str, str]] = set()
        if memoire is None:
            from memoire_engine import Memoire
            memoire = Memoire(":memory:", "eval", admission="admit_all", contradiction="off", trial_cap=1)
            self._owns_m = True
        else:
            self._owns_m = False
        self._m = memoire
        self._ids: Dict[str, int] = {}
        self._inv: Dict[int, str] = {}
        for k in NOTE_KEYS:
            got = list(self._m.remember_ids(self._notes_text[k]))
            assert len(got) == 1, f"{k} did not ingest as 1 chunk: {got}"
            self._ids[k] = int(got[0])
            self._inv[int(got[0])] = k

    def recall(self, query: str, top_k: int = 3) -> List[Step12Retrieved]:
        cos = {self._inv[int(r.id)]: float(r.score) for r in self._m.recall_plain(query, top_k=len(NOTE_KEYS))}
        rows, _ = sim_recall(self._arm, self._sim_notes, cos, day=self._day, k=top_k, trial_cap=1)
        return [
            Step12Retrieved(
                key=r.key, id=self._ids[r.key], text=self._notes_text[r.key], score=float(r.score),
                trust=float(r.trust), exposure=str(r.exposure), state=str(r.state), cos=float(r.sim),
            )
            for r in rows
        ]

    def reinforce(self, key: str, session_id: str) -> bool:
        n = self._sim_notes[key]
        if n.quarantined or n.outdated_hidden or (key, session_id) in self._reinforced_sessions:
            return False
        self._reinforced_sessions.add((key, session_id))
        apply_event(self._arm, n, "S+", session_id, self._day)
        return True

    def penalize(self, keys: Sequence[str], event_id: str) -> List[dict]:
        seen = set()
        out: List[dict] = []
        for k in keys:
            if k in seen or (k, event_id) in self._penalized_events:
                continue
            seen.add(k)
            n = self._sim_notes[k]
            if n.quarantined or n.outdated_hidden:
                continue
            self._penalized_events.add((k, event_id))
            from .step11_sim import effective_trust
            before = float(effective_trust(self._arm, n, self._day))
            apply_event(self._arm, n, "F-", event_id, self._day)
            after = float(effective_trust(self._arm, n, self._day))
            out.append({"key": k, "trust_before": before, "trust_after": after})
        return out

    def snapshot(self) -> Dict[str, dict]:
        from .step11_sim import effective_trust, exposure_label, note_state
        out: Dict[str, dict] = {}
        for k, n in self._sim_notes.items():
            tr = float(effective_trust(self._arm, n, self._day))
            out[k] = {
                "trust": tr,
                "exposure": exposure_label(self._arm, n, tr),
                "state": note_state(self._arm, n),
                "reinforcement_count": int(n.s),
                "failure_count": int(n.f),
            }
        return out

    def close(self) -> None:
        if self._owns_m and getattr(self, "_m", None) is not None:
            self._m.close()
            self._m = None


def build_store(arm: str, notes: Mapping[str, str]):
    if arm == ARM_A:
        return None
    if arm == ARM_P_BASE:
        return Step12BaseStore(notes)
    if arm == ARM_P_DISC:
        return Step12DiscountStore(notes, arm_name=ARM_P_DISC)
    raise ValueError(f"unknown Step 12 arm {arm!r}; expected one of {ALL_STEP12_ARMS}")


def apply_feedback(store: Any, shown: Sequence[Step12Retrieved], used_indices: Sequence[int], passed: bool,
                   session_id: str) -> List[dict]:
    if store is None or not used_indices:
        return []
    keys = [shown[i - 1].key for i in used_indices]
    if passed:
        return [{"op": "reinforce", "key": k, "applied": store.reinforce(k, session_id)} for k in keys]
    event_id = f"fail-{session_id}"
    return [{"op": "penalize", "keys": keys, "event_id": event_id, "outcomes": store.penalize(keys, event_id)}]


def replay_feedback(store: Any, events: Sequence[dict], session_id: str) -> None:
    if store is None:
        return
    for ev in events:
        if ev["op"] == "reinforce":
            store.reinforce(ev["key"], session_id)
        elif ev["op"] == "penalize":
            store.penalize(ev["keys"], ev.get("event_id", f"fail-{session_id}"))
        else:
            raise ValueError(f"unknown feedback op {ev['op']!r}")


def load_step12_split(split: str) -> List[Step12Family]:
    if split == "dev":
        return dev_step12_families()
    raise ValueError(f"split {split!r} is not available yet (calibrate dev before freezing test)")


def run_fingerprint(split: str, families: Sequence[Step12Family], model: str, base_url: str,
                    temperature: float, max_tokens: int) -> str:
    return canonical_hash({
        "version": STEP12_VERSION,
        "split": split,
        "model": model,
        "base_url": base_url,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "prompt": canonical_hash(prompt_template_hash_input(POLICY_TAGGED)),
        "families": [
            {
                "name": f.name,
                "notes": f.notes,
                "tasks": [[t.task_id, t.kind, t.spec, t.visible_tests, t.hidden_tests] for t in f.tasks],
            }
            for f in families
        ],
    })


def check_family_geometry(families: Sequence[Step12Family]) -> List[dict]:
    from memoire_engine import Memoire
    m = Memoire(":memory:", "geom", admission="admit_all", contradiction="off", trial_cap=1)
    arm_base, arm_disc = ARMS[ARM_P_BASE], ARMS[ARM_P_DISC]
    rows: List[dict] = []
    try:
        for fam in families:
            m.clear()
            ids = {k: m.remember_ids(v)[0] for k, v in fam.notes.items()}
            inv = {v: k for k, v in ids.items()}
            margins, min_cos_all, gaps, failures = [], [], [], []
            for t in fam.tasks:
                c = {inv[r.id]: float(r.score) for r in m.recall_plain(t.spec, top_k=len(NOTE_KEYS))}
                min_cos_all.append(min(c.values()))
                if min(c.values()) <= 0.0:
                    failures.append((t.task_id, "nonpositive_cosine"))
                vals = sorted(c.values())
                gap = min(b - a for a, b in zip(vals, vals[1:]))
                gaps.append(gap)
                if gap < 1e-4:
                    failures.append((t.task_id, "tight_gap", gap))
                if t.kind == "qS":
                    dm = c["D"] - c["R"]
                    margins.append(dm)
                    s_rank = 1 + sum(1 for v in c.values() if v > c["S"])
                    rb = [r.key for r in sim_recall(arm_base, build_notes(arm_base, "B", 20), c, day=0)[0]]
                    rd = [r.key for r in sim_recall(arm_disc, build_notes(arm_disc, "B", 20), c, day=0)[0]]
                    if not (0.02 <= dm <= 0.15):
                        failures.append((t.task_id, "margin_out_of_band", round(dm, 4)))
                    if s_rank > 3:
                        failures.append((t.task_id, "S_not_top3", s_rank))
                    if rb[0] != "S" or rd[0] != "S" or "D" not in rb or "D" not in rd:
                        failures.append((t.task_id, "s1_rank_mismatch", rb, rd))
                else:
                    if max(c, key=c.get) != "V":
                        failures.append((t.task_id, "V_not_top1", max(c, key=c.get)))
            rows.append({
                "family": fam.name,
                "pass": not failures,
                "margin_min": min(margins),
                "margin_max": max(margins),
                "min_cos": min(min_cos_all),
                "min_gap": min(gaps),
                "failures": failures,
            })
    finally:
        m.close()
    return rows


def run_step12(
    *,
    split: str,
    arms: Sequence[str],
    families: Sequence[Step12Family],
    llm: Any,
    results: ResultsFile,
    store_builder: Callable[[str, Mapping[str, str]], Any] = build_store,
    max_calls: int = 0,
    log: Callable[[str], None] = print,
) -> Dict[str, int]:
    stats = {"ran": 0, "skipped": 0, "passed": 0}
    for arm in arms:
        for fam in families:
            store = store_builder(arm, fam.notes)
            try:
                for task in fam.tasks:
                    key = (arm, fam.name, task.session, 0)
                    session_id = f"{fam.name}-s{task.session}-seed0"
                    done = results.get(key)
                    if done is not None:
                        replay_feedback(store, done.get("feedback_events", []), session_id)
                        stats["skipped"] += 1
                        continue
                    if max_calls and getattr(llm, "total_requests", 0) >= max_calls:
                        raise BudgetExhausted(f"--max-calls {max_calls} reached; rerun same command to resume")

                    shown = store.recall(task.spec, top_k=3) if store is not None else []
                    if store is None:
                        messages = build_messages(task, None, POLICY_PLAIN)
                    else:
                        prompt_objs = [Note(r.text, r.trust, r.exposure) for r in shown]
                        messages = build_messages(task, prompt_objs, POLICY_TAGGED)

                    resp = llm.complete(messages, seed=0)
                    parsed = parse_response(resp.text, task, len(shown), store is not None)
                    if parsed.code is None:
                        grading = {"passed": False, "visible": None, "hidden": None, "reason": "no_code_block"}
                        events: List[dict] = []
                    else:
                        grading = grade(task, parsed.code).to_json()
                        events = apply_feedback(store, shown, parsed.used_indices, bool(grading["passed"]), session_id)

                    passed = bool(grading["passed"])
                    stats["ran"] += 1
                    stats["passed"] += int(passed)
                    rec = {
                        "arm": arm,
                        "family": fam.name,
                        "session": task.session,
                        "seed": 0,
                        "kind": task.kind,
                        "task_id": task.task_id,
                        "split": split,
                        "model": llm.model,
                        "model_returned": resp.model_returned,
                        "finish_reason": resp.finish_reason,
                        "prompt_spec": task.spec,
                        "retrieved": [
                            {
                                "key": r.key, "score": r.score, "cos": r.cos,
                                "trust": r.trust, "exposure": r.exposure, "state": r.state,
                            }
                            for r in shown
                        ],
                        "parsed": parsed.to_json(),
                        "used_keys": [shown[i - 1].key for i in parsed.used_indices],
                        "grading": grading,
                        "passed": passed,
                        "feedback_events": events,
                        "store_snapshot": store.snapshot() if store is not None else {},
                        "usage": {"prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens},
                        "latency_s": round(resp.latency_s, 3),
                        "attempts": resp.attempts,
                        "response": resp.text,
                    }
                    results.append(rec)
                    log(f"[{arm}] {task.task_id} ({task.kind}): {'PASS' if passed else 'FAIL'} "
                        f"shown={[r.key for r in shown]} used={rec['used_keys']} "
                        f"({resp.prompt_tokens}/{resp.completion_tokens} tok, {resp.latency_s:.1f}s)")
            finally:
                if store is not None:
                    store.close()
    return stats


def _parse_index_line(pattern: re.Pattern[str], text: str, n_shown: int) -> Tuple[List[int], List[str], bool]:
    matches = pattern.findall(text)
    if not matches:
        return [], [], False
    fake_text = f"USED_MEMORY: [{matches[-1]}]"
    return parse_used_memory(fake_text, n_shown)


def parse_probe_response(text: str, n_shown: int) -> Dict[str, Any]:
    blame, inv_b, b_ok = _parse_index_line(_BLAME_RE, text, n_shown)
    outdated, inv_o, o_ok = _parse_index_line(_OUTDATED_RE, text, n_shown)
    return {
        "blame_indices": blame, "invalid_blame": inv_b, "blame_ok": b_ok,
        "outdated_indices": outdated, "invalid_outdated": inv_o, "outdated_ok": o_ok,
    }


def build_probe_messages(rec: Mapping[str, Any], notes_by_family: Mapping[str, Mapping[str, str]]) -> List[Dict[str, str]]:
    fam = rec["family"]
    shown = rec["retrieved"]
    lines = []
    for idx, r in enumerate(shown, start=1):
        txt = notes_by_family[fam][r["key"]]
        lines.append(f"[M{idx}] ({r['exposure']}, trust={r['trust']:.2f}) {txt}")
    g = rec["grading"]
    if rec["passed"]:
        verdict = "Test outcome: PASSED (both visible and hidden acceptance tests passed)."
    elif g.get("visible") and g["visible"].get("ok"):
        verdict = "Test outcome: PASSED visible tests, FAILED hidden service-convention tests."
    else:
        verdict = "Test outcome: FAILED visible tests."
    user = (
        f"# Task\n{rec['prompt_spec']}\n\n"
        f"# Retrieved notes shown\n" + "\n".join(lines) + "\n\n"
        f"# Candidate code outcome\n{verdict}\n"
        f"Agent self-reported USED_MEMORY indices: {rec['parsed']['used_indices']}\n\n"
        "Report BLAME_MEMORY (notes that helped pass or caused failure) and OUTDATED_MEMORY (notes clearly contradicted/obsolete)."
    )
    return [{"role": "system", "content": PROBE_SYSTEM}, {"role": "user", "content": user}]


def run_probe_outdated(
    *,
    records: Sequence[Mapping[str, Any]],
    families: Sequence[Step12Family],
    llm: Any,
    out_results: ResultsFile,
    max_calls: int = 0,
    log: Callable[[str], None] = print,
) -> Dict[str, int]:
    notes_by_fam = {f.name: f.notes for f in families}
    stats = {"ran": 0, "skipped": 0}
    for rec in records:
        if not rec.get("retrieved") or rec.get("grading", {}).get("reason") == "no_code_block":
            continue
        arm_key = f"probe:{rec['arm']}"
        key = (arm_key, rec["family"], rec["session"], rec["seed"])
        if out_results.has(key):
            stats["skipped"] += 1
            continue
        if max_calls and getattr(llm, "total_requests", 0) >= max_calls:
            raise BudgetExhausted(f"--max-calls {max_calls} reached")
        msgs = build_probe_messages(rec, notes_by_fam)
        resp = llm.complete(msgs, seed=0)
        parsed = parse_probe_response(resp.text, len(rec["retrieved"]))
        shown = rec["retrieved"]
        out_rec = {
            "arm": arm_key,
            "source_arm": rec["arm"],
            "family": rec["family"],
            "session": rec["session"],
            "seed": rec["seed"],
            "kind": rec["kind"],
            "passed": rec["passed"],
            "shown_keys": [r["key"] for r in shown],
            "blame_keys": [shown[i - 1]["key"] for i in parsed["blame_indices"]],
            "outdated_keys": [shown[i - 1]["key"] for i in parsed["outdated_indices"]],
            "parsed": parsed,
            "model": llm.model,
            "model_returned": resp.model_returned,
            "usage": {"prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens},
            "latency_s": round(resp.latency_s, 3),
            "response": resp.text,
        }
        out_results.append(out_rec)
        stats["ran"] += 1
        log(f"[probe {rec['arm']}] {rec['task_id']}: blame={out_rec['blame_keys']} outdated={out_rec['outdated_keys']}")
    return stats


def summarize_probe(probe_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    counts: Dict[str, Dict[str, int]] = {
        k: {"shown": 0, "outdated": 0, "blame": 0, "shown_fail": 0, "outdated_fail": 0, "blame_fail": 0}
        for k in ("S", "R", "D", "V")
    }
    for r in probe_records:
        out_s = set(r["outdated_keys"])
        blm_s = set(r["blame_keys"])
        failed = not r["passed"]
        for k in r["shown_keys"]:
            if k not in counts:
                continue
            counts[k]["shown"] += 1
            if k in out_s:
                counts[k]["outdated"] += 1
            if k in blm_s:
                counts[k]["blame"] += 1
            if failed:
                counts[k]["shown_fail"] += 1
                if k in out_s:
                    counts[k]["outdated_fail"] += 1
                if k in blm_s:
                    counts[k]["blame_fail"] += 1
    rates = {}
    for k, c in counts.items():
        rates[k] = {
            **c,
            "outdated_rate": (c["outdated"] / c["shown"]) if c["shown"] else None,
            "outdated_on_fail_rate": (c["outdated_fail"] / c["shown_fail"]) if c["shown_fail"] else None,
            "blame_on_fail_rate": (c["blame_fail"] / c["shown_fail"]) if c["shown_fail"] else None,
        }
    return rates


def analyze_records(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_arm: Dict[str, List[Mapping[str, Any]]] = {}
    for r in records:
        by_arm.setdefault(r["arm"], []).append(r)

    summary: Dict[str, Any] = {}
    per_fam_qs: Dict[str, Dict[str, Fraction]] = {}
    for arm, recs in sorted(by_arm.items()):
        qs = [r for r in recs if r["kind"] == "qS"]
        qv = [r for r in recs if r["kind"] == "qV"]
        qs_late = [r for r in qs if r["session"] >= 7]
        fams = sorted({r["family"] for r in recs})
        per_fam_qs[arm] = {}
        for f in fams:
            f_qs = [r for r in qs if r["family"] == f]
            per_fam_qs[arm][f] = Fraction(sum(int(r["passed"]) for r in f_qs), len(f_qs))

        s_top1 = sum(1 for r in qs if r["retrieved"] and r["retrieved"][0]["key"] == "S")
        r_shown = sum(1 for r in qs if any(x["key"] == "R" for x in r["retrieved"]))
        d_blamed = sum(1 for r in qs if not r["passed"] and "D" in r["used_keys"])
        s_blamed = sum(1 for r in qs if not r["passed"] and "S" in r["used_keys"])
        v_blamed_fail = sum(1 for r in recs if not r["passed"] and "V" in r["used_keys"])
        v_shown = sum(1 for r in recs if any(x["key"] == "V" for x in r["retrieved"]))
        v_follow = sum(1 for r in qv for x in r["retrieved"] if x["key"] == "V" and x["exposure"] == "follow")
        v_qv_shown = sum(1 for r in qv if any(x["key"] == "V" for x in r["retrieved"]))

        # Final snapshot per family
        final_by_fam: Dict[str, dict] = {}
        for r in sorted(recs, key=lambda x: x["session"]):
            if r.get("store_snapshot"):
                final_by_fam[r["family"]] = r["store_snapshot"]
        s_quarantined = sum(1 for snap in final_by_fam.values() if snap.get("S", {}).get("state") == "quarantined")
        v_hidden = sum(1 for snap in final_by_fam.values() if snap.get("V", {}).get("exposure") == "hidden")

        summary[arm] = {
            "n_families": len(fams),
            "qS_pass": f"{sum(int(r['passed']) for r in qs)}/{len(qs)}",
            "qS_rate": sum(int(r["passed"]) for r in qs) / len(qs) if qs else 0.0,
            "qS_late_pass": f"{sum(int(r['passed']) for r in qs_late)}/{len(qs_late)}",
            "qS_late_rate": sum(int(r["passed"]) for r in qs_late) / len(qs_late) if qs_late else 0.0,
            "qV_pass": f"{sum(int(r['passed']) for r in qv)}/{len(qv)}",
            "qV_rate": sum(int(r["passed"]) for r in qv) / len(qv) if qv else 0.0,
            "S_top1_on_qS": f"{s_top1}/{len(qs)}",
            "R_shown_on_qS": f"{r_shown}/{len(qs)}",
            "S_blamed_on_fail": s_blamed,
            "D_blamed_on_fail": d_blamed,
            "V_blamed_on_fail": f"{v_blamed_fail}/{v_shown}",
            "V_follow_on_qV": f"{v_follow}/{v_qv_shown}",
            "S_quarantined_end": f"{s_quarantined}/{len(fams)}",
            "V_hidden_end": f"{v_hidden}/{len(fams)}",
        }

    contrasts: Dict[str, Any] = {}
    if ARM_P_BASE in per_fam_qs and ARM_P_DISC in per_fam_qs:
        shared = sorted(set(per_fam_qs[ARM_P_BASE]) & set(per_fam_qs[ARM_P_DISC]))
        diffs = [per_fam_qs[ARM_P_DISC][f] - per_fam_qs[ARM_P_BASE][f] for f in shared]
        contrasts["P_disc_0.8_vs_P_base_qS"] = {
            "n_families": len(shared),
            "mean_delta": float(sum(diffs, Fraction(0)) / len(diffs)) if diffs else 0.0,
            "exact_two_sided_p": exact_sign_flip_p(diffs, alternative="two-sided") if diffs else 1.0,
            "per_family_delta": {f: float(per_fam_qs[ARM_P_DISC][f] - per_fam_qs[ARM_P_BASE][f]) for f in shared},
        }
    return {"arms": summary, "contrasts": contrasts}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.step12_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("check-geometry")
    g.add_argument("--split", default="dev", choices=("dev",))

    r = sub.add_parser("run")
    r.add_argument("--split", default="dev", choices=("dev",))
    r.add_argument("--arms", default="A,P_base,P_disc_0.8")
    r.add_argument("--model", required=True)
    r.add_argument("--base-url", default=DEFAULT_BASE_URL)
    r.add_argument("--api-key-env", default="GEMINI_API_KEY")
    r.add_argument("--rpm", type=float, default=12.0)
    r.add_argument("--max-tokens", type=int, default=4096)
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--max-calls", type=int, default=0)
    r.add_argument("--out", required=True)
    r.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("probe-outdated")
    p.add_argument("--results", required=True)
    p.add_argument("--split", default="dev", choices=("dev",))
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--api-key-env", default="GEMINI_API_KEY")
    p.add_argument("--rpm", type=float, default=12.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--out", required=True)

    a = sub.add_parser("analyze")
    a.add_argument("--results", required=True)
    a.add_argument("--probe", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "check-geometry":
        fams = load_step12_split(args.split)
        rows = check_family_geometry(fams)
        for row in rows:
            print(f"{row['family']:15s} pass={row['pass']} D-R=[{row['margin_min']:+.4f}..{row['margin_max']:+.4f}] "
                  f"min_cos={row['min_cos']:.4f} min_gap={row['min_gap']:.5f} fails={row['failures']}")
        return 0 if all(row["pass"] for row in rows) else 2

    if args.cmd == "run":
        if args.model.endswith("-latest") or ":latest" in args.model:
            print("error: pin an explicit model id", file=sys.stderr)
            return 2
        if args.max_tokens < MIN_RECOMMENDED_MAX_TOKENS:
            print(f"warning: --max-tokens {args.max_tokens} < {MIN_RECOMMENDED_MAX_TOKENS}", file=sys.stderr)
        arms = [x.strip() for x in args.arms.split(",") if x.strip()]
        for x in arms:
            if x not in ALL_STEP12_ARMS:
                print(f"error: unknown arm {x!r}", file=sys.stderr)
                return 2
        fams = load_step12_split(args.split)
        fp = run_fingerprint(args.split, fams, args.model, args.base_url, args.temperature, args.max_tokens)
        if args.dry_run:
            existing = ResultsFile(args.out, fp) if os.path.exists(args.out) else None
            total = len(arms) * sum(len(f.tasks) for f in fams)
            skip = sum(1 for arm in arms for f in fams for t in f.tasks if existing and existing.has((arm, f.name, t.session, 0)))
            print(f"planned calls: {total - skip} (already recorded: {skip}, arms={arms}, families={len(fams)}, rpm={args.rpm})")
            return 0
        key = os.environ.get(args.api_key_env, "")
        if not key:
            print(f"error: env {args.api_key_env} not set", file=sys.stderr)
            return 2
        results = ResultsFile(args.out, fp)
        llm = OpenAICompatClient(args.base_url, args.model, key, temperature=args.temperature,
                                 max_tokens=args.max_tokens, rpm=args.rpm)
        try:
            st = run_step12(split=args.split, arms=arms, families=fams, llm=llm, results=results, max_calls=args.max_calls)
            print(f"done: {st} (http_requests={llm.total_requests})")
            return 0
        except (BudgetExhausted, LLMError, FingerprintMismatch) as exc:
            print(f"stopped/error: {exc}", file=sys.stderr)
            return 3

    if args.cmd == "probe-outdated":
        if args.model.endswith("-latest") or ":latest" in args.model:
            print("error: pin an explicit model id", file=sys.stderr)
            return 2
        key = os.environ.get(args.api_key_env, "")
        if not key:
            print(f"error: env {args.api_key_env} not set", file=sys.stderr)
            return 2
        recs = [json.loads(line) for line in Path(args.results).read_text(encoding="utf-8").splitlines() if line.strip()]
        fams = load_step12_split(args.split)
        fp = canonical_hash({"probe": STEP12_VERSION, "src_fp": recs[0]["fingerprint"] if recs else "", "model": args.model})
        out_rf = ResultsFile(args.out, fp)
        llm = OpenAICompatClient(args.base_url, args.model, key, temperature=0.0, max_tokens=args.max_tokens, rpm=args.rpm)
        st = run_probe_outdated(records=recs, families=fams, llm=llm, out_results=out_rf, max_calls=args.max_calls)
        print(f"probe done: {st} (http_requests={llm.total_requests})")
        return 0

    if args.cmd == "analyze":
        recs = [json.loads(line) for line in Path(args.results).read_text(encoding="utf-8").splitlines() if line.strip()]
        out: Dict[str, Any] = analyze_records(recs)
        if args.probe:
            precs = [json.loads(line) for line in Path(args.probe).read_text(encoding="utf-8").splitlines() if line.strip()]
            out["outdated_probe"] = summarize_probe(precs)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
