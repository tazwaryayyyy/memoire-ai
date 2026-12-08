import os
import pytest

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
