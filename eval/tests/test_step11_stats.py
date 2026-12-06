"""step11_stats vs eval.analysis.exact_sign_flip_p (n <= 20) and brute force (n <= 12)."""
import itertools
import random
import time
from fractions import Fraction

import pytest

from eval import analysis
from eval import step11_stats as st


def _brute(deltas, alternative="two-sided"):
    nz = [Fraction(d) for d in deltas if d != 0]
    if not nz:
        return Fraction(1)
    obs = sum(nz)
    hit = 0
    for signs in itertools.product((1, -1), repeat=len(nz)):
        total = sum(s * d for s, d in zip(signs, nz))
        if alternative == "two-sided":
            hit += abs(total) >= abs(obs)
        elif alternative == "greater":
            hit += total >= obs
        else:
            hit += total <= obs
    return Fraction(hit, 2 ** len(nz))


def _random_deltas(rng, n, denom):
    return [Fraction(rng.randint(-denom, denom), denom) for _ in range(n)]


def test_matches_analysis_exact_sign_flip_p_for_n_up_to_20_bitwise():
    rng = random.Random(11)
    for _ in range(300):
        n = rng.randint(0, 20)
        denom = rng.choice([1, 2, 5, 20, 24, 240])
        ds = _random_deltas(rng, n, denom)
        if len([d for d in ds if d != 0]) > analysis.MAX_FAMILIES_EXACT:
            continue
        assert st.exact_sign_flip_p(ds) == analysis.exact_sign_flip_p(ds)


def test_matches_brute_force_for_n_up_to_12_all_alternatives():
    rng = random.Random(12)
    for _ in range(150):
        n = rng.randint(0, 12)
        ds = _random_deltas(rng, n, rng.choice([1, 3, 20, 240]))
        for alt in st.ALTERNATIVES:
            assert Fraction(st.exact_sign_flip_p(ds, alt)) == _brute(ds, alt), (ds, alt)


def test_analysis_cap_is_a_guard_and_step11_goes_past_it():
    ds = [Fraction(1)] * 21
    with pytest.raises(analysis.AnalysisError):
        analysis.exact_sign_flip_p(ds)
    assert st.exact_sign_flip_p(ds) == 2 / 2 ** 21


def test_large_n_is_fast_and_sane():
    rng = random.Random(13)
    ds = _random_deltas(rng, 200, 240)
    t0 = time.time()
    p = st.exact_sign_flip_p(ds)
    assert 0.0 < p <= 1.0 and time.time() - t0 < 5.0


def test_two_sided_equals_twice_the_matching_one_sided_tail():
    rng = random.Random(14)
    for _ in range(100):
        ds = _random_deltas(rng, rng.randint(1, 14), 20)
        obs = sum(ds)
        two = st.exact_sign_flip_p(ds)
        if obs >= 0:
            assert two == min(1.0, 2 * st.exact_sign_flip_p(ds, "greater"))
        else:
            assert two == min(1.0, 2 * st.exact_sign_flip_p(ds, "less"))


def test_all_zero_and_empty_are_p_one():
    assert st.exact_sign_flip_p([]) == 1.0
    assert st.exact_sign_flip_p([Fraction(0)] * 5, "greater") == 1.0


def test_known_minimum_p_values_used_in_the_gate_arithmetic():
    assert st.exact_sign_flip_p([Fraction(1)] * 8) == pytest.approx(2 / 2 ** 8)
    assert st.exact_sign_flip_p([Fraction(1)] * 9) == pytest.approx(2 / 2 ** 9)


def test_guards():
    with pytest.raises(st.StatsError):
        st.exact_sign_flip_p([Fraction(1)], "sideways")
    with pytest.raises(st.StatsError):
        st.exact_sign_flip_p([Fraction(1, 10 ** 7), Fraction(1, 3)])
    with pytest.raises(st.StatsError):
        st.exact_sign_flip_p([Fraction(1)] * (st.MAX_NONZERO + 1))


def test_holm_is_monotone_capped_and_order_independent():
    p = {"a": 0.001, "b": 0.04, "c": 0.03, "d": 0.5}
    adj = st.holm_adjust(p)
    assert adj["a"] == pytest.approx(0.004)
    assert adj["c"] == pytest.approx(0.09) and adj["b"] == pytest.approx(0.09)
    assert adj["d"] == pytest.approx(0.5)
    assert all(adj[k] >= p[k] for k in p) and max(adj.values()) <= 1.0
    assert st.holm_adjust(dict(reversed(list(p.items())))) == adj


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean_for_constant_input():
    ds = [Fraction(1, 4)] * 10
    lo, hi = st.bootstrap_ci(ds, "x", resamples=500)
    assert lo == hi == 0.25
    assert st.bootstrap_ci(ds, "x", resamples=500) == (lo, hi)
