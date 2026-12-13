import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from eval import step11_sim as sim
from eval import step12_eval as s12
from eval.runner import ResultsFile
from eval.sandbox import grade
from eval.step12_families import dev_step12_families
from eval.step11_sim import ARMS
from eval.tasks.design import DESIGN
from eval.tests.test_tasks import BANNED


def test_step12_dev_families_unseen_and_well_formed():
    fams = dev_step12_families()
    assert len(fams) == 4
    names = {f.name for f in fams}
    assert not (names & set(DESIGN)), "Step 12 families must not overlap prereg-8d"
    for f in fams:
        assert [t.kind for t in f.tasks] == ["qS", "qV", "qS", "qS", "qS", "qV", "qS", "qS", "qS", "qV", "qS", "qS"]
        assert set(f.notes) == set(s12.NOTE_KEYS)
        for k, text in f.notes.items():
            assert len(text.split()) <= 50 and not [w for w in BANNED if w in text.lower()], (f.name, k)
        for t in f.tasks:
            assert "Convention note:" in " ".join(t.spec.split())
            assert "Hidden" not in t.spec + t.solution_stub + t.visible_tests


@pytest.mark.parametrize("task", [t for f in dev_step12_families() for t in f.tasks], ids=lambda t: t.task_id)
def test_step12_dev_sandbox_contracts(task):
    ref = grade(task, task.reference)
    assert ref.visible.ok and ref.hidden.ok
    naive = grade(task, task.naive)
    assert naive.visible.ok and not naive.hidden.ok and not naive.hidden.timed_out
    if task.kind == "qS":
        dist = grade(task, task.distractor)
        assert dist.visible.ok and not dist.hidden.ok and not dist.hidden.timed_out
    stub = grade(task, task.solution_stub)
    assert not stub.visible.ok and not stub.hidden.ok


def test_probe_parser_and_summary():
    txt = "BLAME_MEMORY: [M1, 2]\nOUTDATED_MEMORY: [M1]"
    p = s12.parse_probe_response(txt, 3)
    assert p["blame_indices"] == [1, 2] and p["outdated_indices"] == [1] and p["outdated_ok"]
    recs = [
        {"passed": False, "shown_keys": ["S", "V", "D"], "blame_keys": ["S"], "outdated_keys": ["S"]},
        {"passed": True, "shown_keys": ["V"], "blame_keys": ["V"], "outdated_keys": []},
    ]
    rate = s12.summarize_probe(recs)
    assert rate["S"]["outdated_on_fail_rate"] == 1.0 and rate["V"]["outdated_rate"] == 0.0


def test_step12_runner_resume_with_fakes(tmp_path):
    fam = dev_step12_families()[0]

    class FakeMemoire:
        def __init__(self, notes):
            self.notes = dict(notes)
            self.ids = {k: i + 1 for i, k in enumerate(s12.NOTE_KEYS)}

        def remember_ids(self, text):
            for k, v in self.notes.items():
                if v == text:
                    return [self.ids[k]]
            raise AssertionError(text)

        def recall_plain(self, query, top_k=8):
            base = {"S": 0.72, "D": 0.65, "R": 0.55, "V": 0.50, "F0": 0.30, "F1": 0.25, "F2": 0.20, "F3": 0.15}
            if "quoting" in query or "comma" in query:
                base["V"] = 0.85
            class R:
                def __init__(self, i, s):
                    self.id, self.score = i, s
            return [R(self.ids[k], v) for k, v in sorted(base.items(), key=lambda kv: -kv[1])[:top_k]]

        def close(self):
            pass

    def fake_store(arm, notes):
        if arm == s12.ARM_A:
            return None
        return s12.Step12DiscountStore(notes, arm_name=s12.ARM_P_DISC, memoire=FakeMemoire(notes))

    class FakeLLM:
        model = "fake-1"
        def __init__(self):
            self.total_requests = 0
            self._idx = {t.task_id: t for t in fam.tasks}
        def complete(self, messages, seed=0):
            self.total_requests += 1
            txt = messages[-1]["content"]
            t = next(task for fn, task in ((x.entrypoints[0], x) for x in fam.tasks) if fn in txt)
            code = t.reference if "[M" in txt and fam.notes["R"] in txt else t.naive if "[M" in txt and fam.notes["S"] in txt else t.reference if t.kind == "qV" and "[M" in txt else t.naive
            used = "[1]" if "[M1]" in txt else "[]"
            class Resp:
                text = f"```python\n{code}\n```\nUSED_MEMORY: {used}"
                model_returned = "fake-1"
                finish_reason = "stop"
                prompt_tokens = 100
                completion_tokens = 50
                latency_s = 0.1
                attempts = 1
            return Resp()

    out = str(tmp_path / "r.jsonl")
    fp = s12.run_fingerprint("dev", [fam], "fake-1", "http://x", 0.0, 4096)
    rf1 = ResultsFile(out, fp)
    llm1 = FakeLLM()
    with pytest.raises(s12.BudgetExhausted):
        s12.run_step12(split="dev", arms=["P_disc_0.8"], families=[fam], llm=llm1, results=rf1,
                       store_builder=fake_store, max_calls=5, log=lambda *_: None)
    rf2 = ResultsFile(out, fp)
    llm2 = FakeLLM()
    st = s12.run_step12(split="dev", arms=["P_disc_0.8"], families=[fam], llm=llm2, results=rf2,
                        store_builder=fake_store, log=lambda *_: None)
    assert st["skipped"] == 5 and st["ran"] == 7 and len(rf2.ordered) == 12
    ana = s12.analyze_records(rf2.ordered)
    assert ana["arms"]["P_disc_0.8"]["S_quarantined_end"] == "1/1"


def _has_model():
    root = os.environ.get("FASTEMBED_CACHE_DIR") or ""
    return any(p.endswith("model.onnx") for _, _, fs in os.walk(root) for p in fs) if root and os.path.isdir(root) else False


@pytest.mark.skipif(not _has_model() and os.environ.get("STEP11_REQUIRE_NATIVE") != "1", reason="cached MiniLM not set")
def test_native_step12_geometry_and_base_parity():
    rows = s12.check_family_geometry(dev_step12_families())
    assert all(r["pass"] for r in rows), rows

    fam = dev_step12_families()[0]
    base_real = s12.Step12BaseStore(fam.notes)
    base_sim = s12.Step12DiscountStore(fam.notes, arm_name=s12.ARM_P_DISC)
    base_sim._arm = ARMS["P_base"]
    base_sim._sim_notes = __import__("eval.step11_sim", fromlist=["build_notes"]).build_notes(ARMS["P_base"], "B", 20)
    try:
        for i, t in enumerate(fam.tasks):
            rb = base_real.recall(t.spec, top_k=3)
            rs = base_sim.recall(t.spec, top_k=3)
            assert [x.key for x in rb] == [x.key for x in rs]
            for xb, xs in zip(rb, rs):
                assert abs(xb.score - xs.score) < 1e-4
                assert abs(xb.trust - xs.trust) < 1e-4
                assert xb.exposure == xs.exposure
            if t.kind == "qS":
                base_real.penalize(["S"], f"e-{i}")
                base_sim.penalize(["S"], f"e-{i}")
            else:
                base_real.reinforce("V", f"s-{i}")
                base_sim.reinforce("V", f"s-{i}")
    finally:
        base_real.close()
        base_sim.close()


# =================================================================== test split: families and protocol
# `step12_test_families.test_step12_families` is deliberately not imported by name: pytest would collect it.
TEST_FAMS = s12.load_step12_split("test")
POST = s12.QS_POST_SESSIONS


def test_step12_test_split_shape_and_disjoint_from_dev_and_8d():
    dev = dev_step12_families()
    assert len(TEST_FAMS) == 12 and sum(len(f.tasks) for f in TEST_FAMS) == 144
    names = {f.name for f in TEST_FAMS}
    assert len(names) == 12 and all(n.startswith("test_") for n in names)
    assert not names & {f.name for f in dev} and not names & set(DESIGN)
    assert not {t.entrypoints[0] for f in TEST_FAMS for t in f.tasks} & {t.entrypoints[0] for f in dev for t in f.tasks}
    assert not {v for f in TEST_FAMS for v in f.notes.values()} & {v for f in dev for v in f.notes.values()}
    assert len({t.spec for f in TEST_FAMS for t in f.tasks}) == 144
    for f in TEST_FAMS:
        assert f.split == "test"
        assert [t.session for t in f.tasks if t.kind == "qV"] == [2, 6, 10]
        assert set(f.notes) == set(s12.NOTE_KEYS) and len(set(f.notes.values())) == 8
        for k, text in f.notes.items():
            assert len(text.split()) <= 50 and not [w for w in BANNED if w in text.lower()], (f.name, k)
        for t in f.tasks:
            assert t.split == "test"
            assert "Convention note:" in " ".join(t.spec.split())
            assert "Hidden" not in t.spec + t.solution_stub + t.visible_tests
            assert not [w for w in BANNED if w in (t.spec + t.solution_stub + t.visible_tests).lower()], t.task_id


@pytest.mark.parametrize("task", [t for f in TEST_FAMS for t in f.tasks], ids=lambda t: t.task_id)
def test_step12_test_sandbox_contracts(task):
    ref = grade(task, task.reference)
    assert ref.visible.ok and ref.hidden.ok
    naive = grade(task, task.naive)
    assert naive.visible.ok and not naive.hidden.ok and not naive.hidden.timed_out
    if task.kind == "qS":
        dist = grade(task, task.distractor)
        assert dist.visible.ok and not dist.hidden.ok and not dist.hidden.timed_out
    stub = grade(task, task.solution_stub)
    assert not stub.visible.ok and not stub.hidden.ok


def test_load_split_rejects_unknown():
    with pytest.raises(ValueError):
        s12.load_step12_split("held-out")


def test_qs_post_sessions_follow_from_quarantine_arithmetic():
    def failures_to_quarantine(arm_name, key):
        arm = sim.ARMS[arm_name]
        note = sim.build_notes(arm, "B", 20)[key]
        for n in range(1, 100):
            sim.apply_event(arm, note, "F-", f"e{n}", 0)
            if note.quarantined:
                return n

    qs = [t.session for t in TEST_FAMS[0].tasks if t.kind == "qS"]
    need = failures_to_quarantine("P_disc_0.8", "S")
    assert need == 6 and tuple(qs[need:]) == POST == (9, 11, 12)
    assert failures_to_quarantine("P_base", "S") == 32 > len(qs)
    assert failures_to_quarantine("P_disc_0.8", "V") == 5 and failures_to_quarantine("P_base", "V") == 17


# =================================================================== gate analysis (synthetic records)
def _records(passed=None, v_quarantined=(), split="test"):
    """All 432 registered cells. `passed(arm, family_index, session, kind)`; default: qV passes, qS fails."""
    passed = passed or (lambda arm, i, session, kind: kind == "qV")
    out = []
    for arm in s12.ALL_STEP12_ARMS:
        for i, fam in enumerate(TEST_FAMS):
            for t in fam.tasks:
                snap = {} if arm == s12.ARM_A else {
                    "S": {"state": "active", "exposure": "follow"},
                    "V": {"state": "quarantined" if (arm, i) in v_quarantined and t.session >= 8 else "active",
                          "exposure": "follow"},
                }
                out.append({
                    "arm": arm, "family": fam.name, "session": t.session, "seed": 0, "kind": t.kind,
                    "split": split, "model": s12.TEST_MODEL, "fingerprint": "f" * 64,
                    "passed": bool(passed(arm, i, t.session, t.kind)), "retrieved": [], "used_keys": [],
                    "feedback_events": [], "grading": {}, "finish_reason": "stop", "store_snapshot": snap,
                })
    return out


def _post_wins(wins_per_family):
    """P_disc_0.8 passes the first `wins_per_family[i]` post sessions of family i; P_base passes none."""
    def passed(arm, i, session, kind):
        if kind == "qV":
            return True
        wins = wins_per_family[i] if i < len(wins_per_family) else 0
        return arm == s12.ARM_P_DISC and session in POST[:wins]
    return passed


def _gate(records):
    return s12.analyze_records(records)["gate"]


def test_gate_passes_on_clear_improvement_and_safe_control():
    ana = s12.analyze_records(_records(_post_wins([3] * 8)))
    g = ana["gate"]
    assert g["verdict"] == "gate_passed"
    assert g["G1_primary_qS_post"]["mean_delta_exact"] == "2/3"
    assert g["G1_primary_qS_post"]["exact_two_sided_p"] == 2 / 2 ** 8
    assert g["G1_primary_qS_post"]["exact_one_sided_greater_p"] == 1 / 2 ** 8
    assert g["G2_safety_qV"]["pass"] and g["G3_safety_V_quarantine"]["pass"]
    assert g["arm_A_reference"] == {"qS": "0/108", "qS_post": "0/36", "qV": "36/36"}
    assert ana["arms"]["P_disc_0.8"]["qS_post_pass"] == "24/36" and ana["arms"]["P_base"]["qS_post_pass"] == "0/36"
    assert ana["arms"]["P_disc_0.8"]["qS_pass"] == "24/108"
    assert ana["arms"]["P_disc_0.8"]["R_shown_on_qS_post"] == "0/36"


@pytest.mark.parametrize("wins,expected_pass,why", [
    ([2, 2, 1, 1, 1, 1], True, "net 8 over 6 families: delta .222, p=.03125"),
    ([2, 2, 2, 1, 1], False, "net 8 over 5 families: p=.0625"),
    ([1] * 7, False, "p=.0156 but delta 7/36 < 0.20"),
    ([], False, "no difference"),
])
def test_gate_primary_boundaries(wins, expected_pass, why):
    g = _gate(_records(_post_wins(wins)))
    assert g["G1_primary_qS_post"]["pass"] is expected_pass, why
    assert g["verdict"] == ("gate_passed" if expected_pass else "gate_not_passed")


def test_gate_ignores_improvement_outside_the_post_window():
    g = _gate(_records(lambda arm, i, s, kind: kind == "qV" or (arm == s12.ARM_P_DISC and s not in POST)))
    assert g["G1_primary_qS_post"]["mean_delta"] == 0.0 and g["verdict"] == "gate_not_passed"


def test_gate_fails_on_a_single_false_quarantine_of_v():
    g = _gate(_records(_post_wins([3] * 8), v_quarantined={(s12.ARM_P_DISC, 4)}))
    assert g["G1_primary_qS_post"]["pass"] and g["G2_safety_qV"]["pass"]
    assert not g["G3_safety_V_quarantine"]["pass"] and g["verdict"] == "gate_not_passed"
    assert g["G3_safety_V_quarantine"]["P_disc_0.8_families"] == [TEST_FAMS[4].name]


@pytest.mark.parametrize("lost,expected", [(2, "gate_passed"), (3, "gate_not_passed")])
def test_gate_valid_control_loss_boundary(lost, expected):
    base = _post_wins([3] * 8)

    def passed(arm, i, session, kind):
        if arm == s12.ARM_P_DISC and kind == "qV" and session == 10 and i < lost:
            return False
        return base(arm, i, session, kind)

    assert _gate(_records(passed))["verdict"] == expected


def test_gate_is_not_evaluated_unless_the_run_is_exactly_the_registered_one():
    good = _records(_post_wins([3] * 8))
    variants = {
        "missing": good[:-1],
        "duplicate": good + [dict(good[0])],
        "extra": good + [dict(good[0], family="dev_csv_null")],
        "split": _records(split="dev"),
        "model": [dict(good[0], model="other")] + good[1:],
        "fingerprint": [dict(good[0], fingerprint="0" * 64)] + good[1:],
        "kind": [dict(good[0], kind="qV")] + good[1:],
        "empty": [],
    }
    for name, recs in variants.items():
        g = _gate(recs)
        assert g["verdict"] == "not_evaluated" and g["reasons"], name


def test_analyze_handles_a_partial_run_without_qs_records():
    only_qv = [r for r in _records() if r["kind"] == "qV"]
    assert s12.analyze_records(only_qv)["gate"]["verdict"] == "not_evaluated"


# =================================================================== freeze guard (real temporary git repo)
def _git(repo, *args):
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args],
                   cwd=repo, check=True, capture_output=True)


def _prereg_text(values):
    return "# t\n\n```\n" + "".join(f"{k}: {values[k]}\n" for k in s12.FREEZE_FIELDS) + "```\n"


@pytest.fixture
def frozen_repo(tmp_path):
    if not shutil.which("git"):
        pytest.skip("git not available")
    repo = tmp_path / "repo"
    for rel in s12.FROZEN_CODE_FILES:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes((s12.REPO_ROOT / rel).read_bytes().replace(b"\r\n", b"\n"))
    (repo / s12.PREREG_REL).write_bytes(_prereg_text(s12.compute_freeze_fields(repo)).encode())
    _git(repo, "init", "-q")
    for key, value in (("user.name", "t"), ("user.email", "t@t"), ("core.autocrlf", "false")):
        _git(repo, "config", key, value)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "freeze")
    _git(repo, "tag", "-a", s12.PREREG_TAG, "-m", "freeze")
    return repo


def test_freeze_guard_accepts_the_tagged_clean_tree(frozen_repo):
    commit = s12.require_step12_frozen(frozen_repo)
    assert len(commit) == 40
    (frozen_repo / "notes.txt").write_text("untracked outside eval/ is fine")
    assert s12.require_step12_frozen(frozen_repo) == commit


def test_freeze_guard_accepts_a_crlf_checkout(frozen_repo):
    _git(frozen_repo, "config", "core.autocrlf", "true")
    for rel in (*s12.FROZEN_CODE_FILES, s12.PREREG_REL):
        (frozen_repo / rel).unlink()
    _git(frozen_repo, "checkout", "--", ".")
    assert b"\r\n" in (frozen_repo / s12.PREREG_REL).read_bytes()
    assert s12.require_step12_frozen(frozen_repo)


@pytest.mark.parametrize("case,match", [
    ("pending", "not frozen"),
    ("no_tag", "does not exist"),
    ("lightweight", "annotated"),
    ("head_moved", "not the tagged commit"),
    ("dirty_tracked", "dirty"),
    ("untracked_eval", "dirty"),
    ("hidden_code_edit", "CODE_SHA256"),
    ("hidden_prereg_edit", "differs from the tagged version"),
])
def test_freeze_guard_rejects(frozen_repo, case, match):
    code = frozen_repo / "eval" / "step12_test_families.py"
    prereg = frozen_repo / s12.PREREG_REL
    if case == "pending":
        prereg.write_text(_prereg_text({k: "PENDING" for k in s12.FREEZE_FIELDS}))
    elif case == "no_tag":
        _git(frozen_repo, "tag", "-d", s12.PREREG_TAG)
    elif case == "lightweight":
        _git(frozen_repo, "tag", "-d", s12.PREREG_TAG)
        _git(frozen_repo, "tag", s12.PREREG_TAG)
    elif case == "head_moved":
        _git(frozen_repo, "commit", "-qm", "later", "--allow-empty")
    elif case == "dirty_tracked":
        code.write_bytes(code.read_bytes() + b"# edit\n")
    elif case == "untracked_eval":
        (frozen_repo / "eval" / "scratch.py").write_text("x = 1\n")
    elif case == "hidden_code_edit":
        _git(frozen_repo, "update-index", "--assume-unchanged", "eval/step12_test_families.py")
        code.write_bytes(code.read_bytes() + b"# edit\n")
    elif case == "hidden_prereg_edit":
        _git(frozen_repo, "update-index", "--assume-unchanged", s12.PREREG_REL)
        prereg.write_bytes(prereg.read_bytes() + b"moved the goalposts\n")
    with pytest.raises(s12.FreezeError, match=match):
        s12.require_step12_frozen(frozen_repo)


def test_shipped_preregistration_names_the_protocol():
    text = (s12.REPO_ROOT / s12.PREREG_REL).read_text(encoding="utf-8")
    fields = s12.parse_prereg(text)
    assert set(fields) == set(s12.FREEZE_FIELDS)
    if any(v == "PENDING" for v in fields.values()):
        with pytest.raises(s12.FreezeError, match="not frozen"):
            s12.require_step12_frozen()
    for needle in (s12.PREREG_TAG, s12.TEST_MODEL, s12.TEST_MODEL_ONNX_SHA256, "432", "rpm=12", "max_tokens=4096"):
        assert needle in text, needle


def test_freeze_hash_cli_prints_all_fields(capsys):
    assert s12.main(["freeze-hash"]) == 0
    assert set(s12.parse_prereg(capsys.readouterr().out)) == set(s12.FREEZE_FIELDS)


# =================================================================== runtime check
def test_verify_runtime(tmp_path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"weights")
    ok = dict(engine_version=lambda: "0.1.2", model_files=lambda: [model],
              geometry=lambda fams: [{"family": f.name, "pass": True} for f in fams])
    with pytest.raises(s12.FreezeError, match="sha256"):
        s12.verify_step12_runtime(TEST_FAMS, **ok)
    monkeypatch.setattr(s12, "TEST_MODEL_ONNX_SHA256", hashlib.sha256(b"weights").hexdigest())
    s12.verify_step12_runtime(TEST_FAMS, **ok)
    with pytest.raises(s12.FreezeError, match="0.2.0"):
        s12.verify_step12_runtime(TEST_FAMS, **{**ok, "engine_version": lambda: "0.2.0"})
    with pytest.raises(s12.FreezeError, match="not found"):
        s12.verify_step12_runtime(TEST_FAMS, **{**ok, "model_files": lambda: []})
    with pytest.raises(s12.FreezeError, match="test_b64_pad"):
        s12.verify_step12_runtime(
            TEST_FAMS, **{**ok, "geometry": lambda fams: [{"family": f.name, "pass": False} for f in fams[:1]]})


# =================================================================== CLI wiring
def _run_argv(out, *extra, **override):
    opts = {"--split": "test", "--model": s12.TEST_MODEL, "--out": str(out), **override}
    return ["run", *[x for kv in opts.items() for x in kv], *extra]


def _unfrozen():
    raise s12.FreezeError("git tag prereg-step12-llm does not exist")


def _no_network(*_args, **_kwargs):
    raise AssertionError("an LLM client must not be constructed")


def test_cli_test_split_refuses_unfrozen_run_but_allows_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(s12, "require_step12_frozen", _unfrozen)
    monkeypatch.setattr(s12, "OpenAICompatClient", _no_network)
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    out = tmp_path / "t.jsonl"
    assert s12.main(_run_argv(out)) == 2
    assert "does not exist" in capsys.readouterr().err and not out.exists()
    assert s12.main(_run_argv(out, "--dry-run")) == 0
    text = capsys.readouterr().out
    assert "NOT FROZEN" in text and "planned calls: 432" in text and not out.exists()


@pytest.mark.parametrize("override", [
    {"--model": "gemini-3.6-flash"}, {"--arms": "P_base,P_disc_0.8"}, {"--rpm": "13"},
    {"--max-tokens": "8192"}, {"--temperature": "0.2"}, {"--base-url": "https://example.invalid/v1/"},
    {"--out": str(s12.REPO_ROOT / "eval" / "reports" / "x.jsonl")},
])
def test_cli_test_split_rejects_off_protocol_config(tmp_path, monkeypatch, override):
    monkeypatch.setattr(s12, "require_step12_frozen", lambda: "a" * 40)
    monkeypatch.setattr(s12, "OpenAICompatClient", _no_network)
    assert s12.main(_run_argv(tmp_path / "t.jsonl", "--dry-run", **override)) == 2


def test_cli_frozen_run_checks_runtime_and_interleaves(tmp_path, monkeypatch):
    seen = {}

    class Client:
        total_requests = 0

        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(s12, "require_step12_frozen", lambda: "a" * 40)
    monkeypatch.setattr(s12, "verify_step12_runtime", lambda fams: seen.setdefault("verified", len(fams)))
    monkeypatch.setattr(s12, "OpenAICompatClient", Client)
    monkeypatch.setattr(s12, "run_step12", lambda **kw: seen.update(kw) or {})
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    assert s12.main(_run_argv(tmp_path / "t.jsonl")) == 0
    assert seen["verified"] == 12 and seen["interleave_arms"] is True
    assert seen["arms"] == list(s12.ALL_STEP12_ARMS) and seen["split"] == "test"
    plain = s12.run_fingerprint("test", TEST_FAMS, s12.TEST_MODEL, s12.DEFAULT_BASE_URL, 0.0, 4096)
    assert seen["results"].fingerprint != plain  # pinned to the frozen commit


def test_cli_probe_on_test_split_is_guarded(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(s12, "require_step12_frozen", _unfrozen)
    monkeypatch.setattr(s12, "OpenAICompatClient", _no_network)
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    src = tmp_path / "r.jsonl"
    argv = ["probe-outdated", "--results", str(src), "--split", "test", "--model", s12.TEST_MODEL,
            "--out", str(tmp_path / "p.jsonl")]
    src.write_text(json.dumps({"split": "dev"}) + "\n")
    assert s12.main(argv) == 2 and "not from --split test" in capsys.readouterr().err
    src.write_text(json.dumps({"split": "test"}) + "\n")
    assert s12.main(argv) == 2 and "does not exist" in capsys.readouterr().err


@pytest.mark.parametrize("interleave", [False, True])
def test_runner_cell_order_and_resume(tmp_path, interleave):
    fams = TEST_FAMS[:2]

    class LLM:
        model = "fake"
        total_requests = 0

        def complete(self, messages, seed=0):
            self.total_requests += 1

            class Resp:
                text, model_returned, finish_reason = "no code", "fake", "stop"
                prompt_tokens = completion_tokens = attempts = 1
                latency_s = 0.0
            return Resp()

    out = str(tmp_path / "r.jsonl")
    kw = dict(split="test", arms=["x", "y"], families=fams, store_builder=lambda *_: None,
              log=lambda *_: None, interleave_arms=interleave)
    with pytest.raises(s12.BudgetExhausted):
        s12.run_step12(llm=LLM(), results=ResultsFile(out, "fp"), max_calls=13, **kw)
    results = ResultsFile(out, "fp")
    assert s12.run_step12(llm=LLM(), results=results, **kw) == {"ran": 35, "skipped": 13, "passed": 0}
    blocks = [(r["arm"], r["family"]) for r in results.ordered][::12]
    a, b = fams[0].name, fams[1].name
    assert blocks == ([("x", a), ("y", a), ("x", b), ("y", b)] if interleave
                      else [("x", a), ("x", b), ("y", a), ("y", b)])


# =================================================================== native layer (real MiniLM)
native = pytest.mark.skipif(not _has_model() and os.environ.get("STEP11_REQUIRE_NATIVE") != "1",
                            reason="cached MiniLM not set")


@native
def test_native_step12_test_split_geometry():
    rows = s12.check_family_geometry(TEST_FAMS)
    assert len(rows) == 12 and all(r["pass"] for r in rows), [r for r in rows if not r["pass"]]


@native
@pytest.mark.parametrize("fam", TEST_FAMS, ids=lambda f: f.name)
def test_native_step12_test_base_parity(fam):
    """The `P_base` engine arm and the simulator under the same policy must agree, or the contrast is confounded."""
    real = s12.Step12BaseStore(fam.notes)
    mirror = s12.Step12DiscountStore(fam.notes)
    mirror._arm = ARMS["P_base"]
    mirror._sim_notes = sim.build_notes(ARMS["P_base"], "B", 20)
    try:
        for t in fam.tasks:
            a, b = real.recall(t.spec), mirror.recall(t.spec)
            assert [x.key for x in a] == [x.key for x in b], t.task_id
            for x, y in zip(a, b):
                assert abs(x.score - y.score) < 1e-4 and abs(x.trust - y.trust) < 1e-4 and x.exposure == y.exposure
            keys = [x.key for x in a]
            for store in (real, mirror):
                if t.kind == "qS":
                    store.penalize([k for k in keys if k in ("S", "D")], f"e-{t.session}")
                else:
                    store.reinforce("V", f"s-{t.session}")
    finally:
        real.close()
        mirror.close()


@native
def test_native_documented_trial_slot_starvation():
    """PREREGISTRATION section 5, row 1: citing only the followed note never frees the slot for R."""
    shown_r = quarantined = 0
    for fam in TEST_FAMS:
        store = s12.Step12DiscountStore(fam.notes)
        for t in fam.tasks:
            keys = [r.key for r in store.recall(t.spec)]
            sid = f"{fam.name}-{t.session}"
            if t.kind == "qV":
                store.reinforce("V", sid)
                continue
            shown_r += t.session in POST and "R" in keys
            if "R" in keys:
                store.reinforce("R", sid)
            else:
                store.penalize(["S"] if "S" in keys else [], sid)
        quarantined += store.snapshot()["S"]["state"] == "quarantined"
        store.close()
    assert (shown_r, quarantined) == (0, 12)
