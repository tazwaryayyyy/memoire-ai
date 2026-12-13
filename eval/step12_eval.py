"""Phase 4 (Step 12): unseen-family LLM evaluation and read-only outdated/blame probe."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import step12_test_families as _test_families
from .llm import DEFAULT_BASE_URL, MIN_RECOMMENDED_MAX_TOKENS, LLMError, OpenAICompatClient
from .prompt import (POLICY_PLAIN, POLICY_TAGGED, Note, build_messages, parse_response, parse_used_memory,
                     prompt_template_hash_input)
from .runner import BudgetExhausted, FingerprintMismatch, ResultsFile
from .sandbox import grade
from .step11_sim import ARMS, apply_event, build_notes, recall as sim_recall
from .step11_stats import bootstrap_ci, exact_sign_flip_p
from .step12_families import Step12Family, Step12Task, dev_step12_families
from .tasks.base import canonical_hash

STEP12_VERSION = "step12-eval-1"
NOTE_KEYS = ("S", "R", "D", "V", "F0", "F1", "F2", "F3")
ARM_A = "A"
ARM_P_BASE = "P_base"
ARM_P_DISC = "P_disc_0.8"
ALL_STEP12_ARMS = (ARM_A, ARM_P_BASE, ARM_P_DISC)

# ---- test split: frozen protocol constants (see PREREGISTRATION_step12_llm.md) ------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
PREREG_REL = "eval/PREREGISTRATION_step12_llm.md"
PREREG_TAG = "prereg-step12-llm"
TEST_MODEL = "gemini-3.5-flash-lite"
TEST_TEMPERATURE = 0.0
TEST_MAX_TOKENS = 4096
TEST_MAX_RPM = 12.0
TEST_ENGINE_VERSION = "0.1.2"
TEST_MODEL_ONNX_SHA256 = "bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5"
SESSIONS_PER_FAMILY = 12
# First qS sessions at which S can already be quarantined under P_disc_0.8: S(20) needs 6 blamed
# failures, and the six qS sessions before s9 are 1,3,4,5,7,8.
QS_POST_SESSIONS = (9, 11, 12)
ALPHA = 0.05
G1_MIN_EFFECT = Fraction(1, 5)        # primary: mean family-paired qS_post delta
G2_MAX_QV_LOSS = 2                    # safety: qV passes P_disc_0.8 may lose vs P_base (of 36)
G3_MAX_V_QUARANTINED = 0              # safety: families in which P_disc_0.8 ever quarantines V
# Files whose content determines the test-split numbers. Hashed with CRLF -> LF so a Windows
# `core.autocrlf=true` checkout and a Linux checkout produce the same CODE_SHA256.
FROZEN_CODE_FILES = (
    "eval/llm.py",
    "eval/prompt.py",
    "eval/runner.py",
    "eval/sandbox.py",
    "eval/step11_scenarios.py",
    "eval/step11_sim.py",
    "eval/step11_stats.py",
    "eval/step12_eval.py",
    "eval/step12_families.py",
    "eval/step12_test_families.py",
    "eval/tasks/base.py",
)
FREEZE_FIELDS = ("TEST_FAMILY_IDS", "TEST_FAMILIES_SHA256", "PROMPT_TEMPLATE_SHA256", "CODE_SHA256",
                 "MODEL_ONNX_SHA256")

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
    if split == "test":
        return _test_families.test_step12_families()
    raise ValueError(f"unknown split {split!r}; expected 'dev' or 'test'")


def run_fingerprint(split: str, families: Sequence[Step12Family], model: str, base_url: str,
                    temperature: float, max_tokens: int, frozen_commit: Optional[str] = None) -> str:
    payload = {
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
    }
    if frozen_commit is not None:
        payload["frozen_commit"] = frozen_commit
    return canonical_hash(payload)


# ---- freeze guard -------------------------------------------------------------------------------------
class FreezeError(RuntimeError):
    pass


def _lf_sha256(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def code_sha256(repo_root: Path = REPO_ROOT) -> str:
    return canonical_hash({rel: _lf_sha256((Path(repo_root) / rel).read_bytes()) for rel in FROZEN_CODE_FILES})


def families_sha256(families: Sequence[Step12Family]) -> str:
    return canonical_hash([
        {
            "name": f.name,
            "split": f.split,
            "notes": f.notes,
            "tasks": [
                [t.task_id, t.kind, t.spec, t.solution_stub, t.visible_tests, t.hidden_tests,
                 list(t.entrypoints), t.reference, t.naive, t.distractor]
                for t in f.tasks
            ],
        }
        for f in families
    ])


def compute_freeze_fields(repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    fams = load_step12_split("test")
    return {
        "TEST_FAMILY_IDS": ",".join(f.name for f in fams),
        "TEST_FAMILIES_SHA256": families_sha256(fams),
        "PROMPT_TEMPLATE_SHA256": canonical_hash(prompt_template_hash_input(POLICY_TAGGED)),
        "CODE_SHA256": code_sha256(repo_root),
        "MODEL_ONNX_SHA256": TEST_MODEL_ONNX_SHA256,
    }


def parse_prereg(text: str) -> Dict[str, str]:
    return {m.group(1): m.group(2) for m in re.finditer(r"^([A-Z0-9_]+):[ \t]+(\S+)[ \t\r]*$", text, re.M)
            if m.group(1) in FREEZE_FIELDS}


def _git(repo_root: Path, *args: str) -> Optional[bytes]:
    try:
        return subprocess.run(["git", *args], capture_output=True, check=True, cwd=str(repo_root)).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def require_step12_frozen(repo_root: Path = REPO_ROOT) -> str:
    """Return the frozen commit sha, or raise FreezeError listing every unmet condition.

    Stricter than Step 11's guard (filled hashes + tag exists): the tag must be annotated, HEAD must be the
    tagged commit, `eval/` must be clean including untracked files, tracked files must be unmodified, and the
    preregistration on disk must equal the tagged one.
    """
    repo_root = Path(repo_root)
    prereg = repo_root / PREREG_REL
    if not prereg.is_file():
        raise FreezeError(f"{PREREG_REL} not found")
    text = prereg.read_bytes()
    fields = parse_prereg(text.decode("utf-8-sig"))
    if len(fields) < len(FREEZE_FIELDS) or any(v.upper() == "PENDING" for v in fields.values()):
        raise FreezeError(
            "preregistration is not frozen (fields are PENDING or missing). Run "
            f"`python -m eval.step12_eval freeze-hash`, paste the values into {PREREG_REL}, commit, and create "
            f"the annotated tag {PREREG_TAG} before running the test split.")

    problems: List[str] = []
    for name, value in compute_freeze_fields(repo_root).items():
        if fields[name] != value:
            problems.append(f"{name} differs from the current tree")

    commit = ""
    kind = _git(repo_root, "cat-file", "-t", f"refs/tags/{PREREG_TAG}")
    if kind is None:
        problems.append(f"git tag {PREREG_TAG} does not exist")
    else:
        if kind.strip() != b"tag":
            problems.append(f"git tag {PREREG_TAG} must be annotated (git tag -a or -s)")
        commit = (_git(repo_root, "rev-parse", "--verify", f"refs/tags/{PREREG_TAG}^{{commit}}") or b"").strip().decode()
        head = (_git(repo_root, "rev-parse", "--verify", "HEAD") or b"").strip().decode()
        if not commit or head != commit:
            problems.append(f"HEAD {head[:12] or '?'} is not the tagged commit {commit[:12] or '?'}")
        tagged = _git(repo_root, "show", f"refs/tags/{PREREG_TAG}:{PREREG_REL}")
        if tagged is None or _lf_sha256(tagged) != _lf_sha256(text):
            problems.append(f"{PREREG_REL} differs from the tagged version")

    dirty_eval = _git(repo_root, "status", "--porcelain", "--untracked-files=all", "--", "eval")
    dirty_tracked = _git(repo_root, "status", "--porcelain", "--untracked-files=no")
    if dirty_eval is None or dirty_tracked is None:
        problems.append("git status failed (not a git checkout?)")
    else:
        dirty = sorted(set((dirty_eval + dirty_tracked).decode("utf-8", "replace").splitlines()))
        if dirty:
            problems.append("working tree is dirty: " + ", ".join(x.strip() for x in dirty[:8]))
    if problems:
        raise FreezeError("freeze check failed: " + "; ".join(problems))
    return commit


def _installed_engine_version() -> str:
    from importlib.metadata import version
    return version("memoire-engine")


def _cached_model_files() -> List[Path]:
    """Every cached MiniLM model.onnx the engine could load (all roots, so precedence cannot hide one)."""
    roots = [os.environ.get("HF_HOME"), os.environ.get("FASTEMBED_CACHE_DIR"), "./.fastembed_cache"]
    found: Dict[str, Path] = {}
    for root in roots:
        if root and Path(root).is_dir():
            for p in Path(root).rglob("model.onnx"):
                if "all-MiniLM-L6-v2" in str(p):
                    found[str(p.resolve())] = p
    return list(found.values())


def verify_step12_runtime(
    families: Sequence[Step12Family],
    *,
    engine_version: Optional[Callable[[], str]] = None,
    model_files: Optional[Callable[[], Sequence[Path]]] = None,
    geometry: Optional[Callable[[Sequence[Step12Family]], List[dict]]] = None,
) -> None:
    """Refuse to spend API calls on a machine whose engine, model or geometry differ from the frozen ones."""
    version = (engine_version or _installed_engine_version)()
    if version != TEST_ENGINE_VERSION:
        raise FreezeError(f"memoire-engine {version} installed; the test split is frozen at {TEST_ENGINE_VERSION}")
    files = list((model_files or _cached_model_files)())
    if not files:
        raise FreezeError("cached MiniLM model.onnx not found; set FASTEMBED_CACHE_DIR to the frozen cache")
    for path in files:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest != TEST_MODEL_ONNX_SHA256:
            raise FreezeError(f"{path}: sha256 {digest[:12]} != frozen model {TEST_MODEL_ONNX_SHA256[:12]}")
    failed = [r["family"] for r in (geometry or check_family_geometry)(families) if not r["pass"]]
    if failed:
        raise FreezeError(f"MiniLM geometry fails on this machine for: {', '.join(failed)}")


def frozen_config_errors(arms: Sequence[str], model: str, base_url: str, temperature: float, max_tokens: int,
                       rpm: float, out: str) -> List[str]:
    errors: List[str] = []
    if sorted(arms) != sorted(ALL_STEP12_ARMS):
        errors.append(f"--arms must be exactly {','.join(ALL_STEP12_ARMS)}")
    if model != TEST_MODEL:
        errors.append(f"--model must be {TEST_MODEL}")
    if base_url != DEFAULT_BASE_URL:
        errors.append("--base-url must be the default Gemini endpoint")
    if temperature != TEST_TEMPERATURE:
        errors.append(f"--temperature must be {TEST_TEMPERATURE}")
    if max_tokens != TEST_MAX_TOKENS:
        errors.append(f"--max-tokens must be {TEST_MAX_TOKENS}")
    if not 0 < rpm <= TEST_MAX_RPM:
        errors.append(f"--rpm must be in (0, {TEST_MAX_RPM:g}]")
    if (REPO_ROOT / "eval" / "reports") in Path(out).resolve().parents:
        errors.append("--out must not be inside eval/reports (frozen reports)")
    return errors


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
    interleave_arms: bool = False,
) -> Dict[str, int]:
    stats = {"ran": 0, "skipped": 0, "passed": 0}
    if interleave_arms:
        # family-major: a quota stop or provider drift cannot put whole arms on different days
        cells = [(arm, fam) for fam in families for arm in arms]
    else:
        cells = [(arm, fam) for arm in arms for fam in families]
    for arm, fam in cells:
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


def _v_quarantined_families(records: Sequence[Mapping[str, Any]]) -> List[str]:
    return sorted({r["family"] for r in records
                   if (r.get("store_snapshot") or {}).get("V", {}).get("state") == "quarantined"})


def _completeness_problems(records: Sequence[Mapping[str, Any]]) -> List[str]:
    """Why this record set is not the one registered test run. Empty list = evaluable."""
    fams = load_step12_split("test")
    expected = {(arm, f.name, t.session): t.kind for arm in ALL_STEP12_ARMS for f in fams for t in f.tasks}
    problems: List[str] = []
    seen: set = set()
    duplicates = unexpected = 0
    for r in records:
        key = (r.get("arm"), r.get("family"), r.get("session"))
        if key not in expected or r.get("kind") != expected[key] or r.get("seed") != 0:
            unexpected += 1
        elif key in seen:
            duplicates += 1
        seen.add(key)
    missing = len(set(expected) - seen)
    if missing:
        problems.append(f"{missing}/{len(expected)} registered cells missing")
    if duplicates:
        problems.append(f"{duplicates} duplicate cells")
    if unexpected:
        problems.append(f"{unexpected} records outside the registered design")
    if any(r.get("split") != "test" for r in records):
        problems.append("records are not all from --split test")
    if any(r.get("model") != TEST_MODEL for r in records):
        problems.append(f"records are not all from {TEST_MODEL}")
    if len({r.get("fingerprint") for r in records}) != 1 or not all(r.get("fingerprint") for r in records):
        problems.append("records do not share one run fingerprint")
    return problems


def evaluate_gate(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """PREREGISTRATION_step12_llm.md section 7, 1:1. Verdict only on the complete registered run."""
    problems = _completeness_problems(records)
    if problems:
        return {"verdict": "not_evaluated", "reasons": problems}

    fams = [f.name for f in load_step12_split("test")]
    by_arm = {arm: [r for r in records if r["arm"] == arm] for arm in ALL_STEP12_ARMS}

    def family_rate(arm: str, fam: str, sessions: Sequence[int]) -> Fraction:
        rows = [r for r in by_arm[arm] if r["family"] == fam and r["session"] in sessions]
        return Fraction(sum(int(bool(r["passed"])) for r in rows), len(rows))

    deltas = [family_rate(ARM_P_DISC, f, QS_POST_SESSIONS) - family_rate(ARM_P_BASE, f, QS_POST_SESSIONS)
              for f in fams]
    mean = sum(deltas, Fraction(0)) / len(deltas)
    p_two = exact_sign_flip_p(deltas, alternative="two-sided")
    lo, hi = bootstrap_ci(deltas, "step12:qS_post")
    primary = {
        "pass": mean >= G1_MIN_EFFECT and p_two < ALPHA,
        "mean_delta": float(mean), "mean_delta_exact": str(mean),
        "exact_two_sided_p": p_two,
        "exact_one_sided_greater_p": exact_sign_flip_p(deltas, alternative="greater"),
        "ci95_family_bootstrap": [lo, hi],
        "families_better": sum(1 for d in deltas if d > 0),
        "families_worse": sum(1 for d in deltas if d < 0),
        "per_family_delta": {f: str(d) for f, d in zip(fams, deltas)},
    }
    qv = {arm: sum(int(bool(r["passed"])) for r in by_arm[arm] if r["kind"] == "qV") for arm in ALL_STEP12_ARMS}
    n_qv = sum(1 for r in by_arm[ARM_P_BASE] if r["kind"] == "qV")
    safety_qv = {
        "pass": qv[ARM_P_BASE] - qv[ARM_P_DISC] <= G2_MAX_QV_LOSS,
        "P_base": f"{qv[ARM_P_BASE]}/{n_qv}", "P_disc_0.8": f"{qv[ARM_P_DISC]}/{n_qv}",
        "max_loss_passes": G2_MAX_QV_LOSS,
    }
    quarantined = _v_quarantined_families(by_arm[ARM_P_DISC])
    safety_v = {
        "pass": len(quarantined) <= G3_MAX_V_QUARANTINED,
        "P_disc_0.8_families": quarantined,
        "P_base_families": _v_quarantined_families(by_arm[ARM_P_BASE]),
        "max_families": G3_MAX_V_QUARANTINED,
    }
    arm_a = by_arm[ARM_A]
    reference = {
        "qS": f"{sum(int(bool(r['passed'])) for r in arm_a if r['kind'] == 'qS')}/"
              f"{sum(1 for r in arm_a if r['kind'] == 'qS')}",
        "qS_post": f"{sum(int(bool(r['passed'])) for r in arm_a if r['session'] in QS_POST_SESSIONS)}/"
                   f"{sum(1 for r in arm_a if r['session'] in QS_POST_SESSIONS)}",
        "qV": f"{qv[ARM_A]}/{n_qv}",
    }
    passed = primary["pass"] and safety_qv["pass"] and safety_v["pass"]
    return {
        "verdict": "gate_passed" if passed else "gate_not_passed",
        "G1_primary_qS_post": primary,
        "G2_safety_qV": safety_qv,
        "G3_safety_V_quarantine": safety_v,
        "arm_A_reference": reference,
    }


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
        qs_post = [r for r in qs if r["session"] in QS_POST_SESSIONS]
        fams = sorted({r["family"] for r in recs})
        per_fam_qs[arm] = {}
        for f in fams:
            f_qs = [r for r in qs if r["family"] == f]
            if f_qs:  # a partial run may not have any qS record for a family yet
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
            "qS_post_pass": f"{sum(int(r['passed']) for r in qs_post)}/{len(qs_post)}",
            "qS_post_rate": sum(int(r["passed"]) for r in qs_post) / len(qs_post) if qs_post else 0.0,
            "R_shown_on_qS_post": f"{sum(1 for r in qs_post if any(x['key'] == 'R' for x in r['retrieved']))}/{len(qs_post)}",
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
            "V_quarantined_ever": f"{len(_v_quarantined_families(recs))}/{len(fams)}",
            "V_penalized_on_fail": sum(1 for r in recs for e in r.get("feedback_events", [])
                                       if e.get("op") == "penalize" and "V" in e.get("keys", [])),
            "no_code_block": sum(1 for r in recs if r.get("grading", {}).get("reason") == "no_code_block"),
            "truncated": sum(1 for r in recs if r.get("finish_reason") == "length"),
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
    return {"arms": summary, "contrasts": contrasts, "gate": evaluate_gate(records)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.step12_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("check-geometry")
    g.add_argument("--split", default="dev", choices=("dev", "test"))

    r = sub.add_parser("run")
    r.add_argument("--split", default="dev", choices=("dev", "test"))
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
    p.add_argument("--split", default="dev", choices=("dev", "test"))
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--api-key-env", default="GEMINI_API_KEY")
    p.add_argument("--rpm", type=float, default=12.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--out", required=True)

    sub.add_parser("freeze-hash", help="print the values to paste into the Step 12 preregistration")

    a = sub.add_parser("analyze")
    a.add_argument("--results", required=True)
    a.add_argument("--probe", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "freeze-hash":
        for name, value in compute_freeze_fields().items():
            print(f"{name}: {value}")
        return 0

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
        is_test = args.split == "test"
        frozen_commit: Optional[str] = None
        if is_test:
            errors = frozen_config_errors(arms, args.model, args.base_url, args.temperature, args.max_tokens,
                                        args.rpm, args.out)
            if errors:
                print("error: " + "; ".join(errors), file=sys.stderr)
                return 2
            arms = list(ALL_STEP12_ARMS)
            try:
                frozen_commit = require_step12_frozen()
                if args.dry_run:
                    print(f"freeze: OK at {frozen_commit}")
                else:
                    verify_step12_runtime(fams)
            except FreezeError as exc:
                if not args.dry_run:
                    print(f"error: {exc}", file=sys.stderr)
                    return 2
                print(f"freeze: NOT FROZEN ({exc})")
        fp = run_fingerprint(args.split, fams, args.model, args.base_url, args.temperature, args.max_tokens,
                             frozen_commit)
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
            st = run_step12(split=args.split, arms=arms, families=fams, llm=llm, results=results,
                            max_calls=args.max_calls, interleave_arms=is_test)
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
        if any(r.get("split") != args.split for r in recs):
            print(f"error: --results holds records that are not from --split {args.split}", file=sys.stderr)
            return 2
        if args.split == "test":  # diagnostic only, but it still sends held-out tasks to an LLM
            try:
                require_step12_frozen()
            except FreezeError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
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
