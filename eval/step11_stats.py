"""Step 11 statistics: exact paired sign-flip test without the 20-family cap, plus Holm.

`eval/analysis.py::exact_sign_flip_p` is already a dynamic program over partial sums (not a 2^n
enumeration); its `MAX_FAMILIES_EXACT = 20` is a guard, not an algorithmic limit. This module is the same
arithmetic (exact `Fraction`s scaled to integers, `extreme / 2**n`) with a larger guard and an optional
one-sided alternative. `eval/tests/test_step11_stats.py` pins it to `analysis.exact_sign_flip_p` for
n <= 20 and to brute-force 2^n enumeration for n <= 12. `eval/analysis.py` is imported by the tests only;
it is never modified.
"""
from __future__ import annotations

import random
from collections import defaultdict
from fractions import Fraction
from math import lcm
from typing import Dict, Mapping, Sequence, Tuple

MAX_NONZERO = 500            # guard: DP state count grows ~ n * sum(magnitudes)
MAX_SCALED_MAGNITUDE = 10 ** 6
BOOTSTRAP_SEED = 20261205
BOOTSTRAP_RESAMPLES = 10_000

ALTERNATIVES = ("two-sided", "greater", "less")


class StatsError(ValueError):
    pass


def exact_sign_flip_p(deltas: Sequence[Fraction], alternative: str = "two-sided") -> float:
    """Exact paired sign-flip p-value on the SUM of per-unit differences.

    Under H0 each non-zero difference is equally likely to carry either sign; zero differences carry no
    information and are dropped. `two-sided`: share of the 2^n sign patterns with |sum| >= |observed|.
    `greater`: share with sum >= observed. `less`: share with sum <= observed.
    """
    if alternative not in ALTERNATIVES:
        raise StatsError(f"alternative must be one of {ALTERNATIVES}, got {alternative!r}")
    nonzero = [Fraction(d) for d in deltas if d != 0]
    if not nonzero:
        return 1.0
    if len(nonzero) > MAX_NONZERO:
        raise StatsError(f"{len(nonzero)} non-zero units exceeds the guard of {MAX_NONZERO}")
    scale = lcm(*(d.denominator for d in nonzero))
    scaled = [d * scale for d in nonzero]
    if any(x.denominator != 1 for x in scaled):  # pragma: no cover - lcm makes this impossible
        raise StatsError("internal: scaling failed to produce integers")
    signed = [int(x) for x in scaled]
    mags = [abs(x) for x in signed]
    if max(mags) > MAX_SCALED_MAGNITUDE:
        raise StatsError(f"scaled magnitude {max(mags)} exceeds the guard of {MAX_SCALED_MAGNITUDE}")
    observed = sum(signed)
    dist: Dict[int, int] = {0: 1}
    for m in mags:
        nxt: Dict[int, int] = defaultdict(int)
        for total, count in dist.items():
            nxt[total + m] += count
            nxt[total - m] += count
        dist = nxt
    if alternative == "two-sided":
        extreme = sum(c for t, c in dist.items() if abs(t) >= abs(observed))
    elif alternative == "greater":
        extreme = sum(c for t, c in dist.items() if t >= observed)
    else:
        extreme = sum(c for t, c in dist.items() if t <= observed)
    return extreme / 2 ** len(nonzero)


def holm_adjust(pvalues: Mapping[str, float]) -> Dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    items = sorted(pvalues.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: Dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out


def bootstrap_ci(deltas: Sequence[Fraction], stream: str,
                 resamples: int = BOOTSTRAP_RESAMPLES) -> Tuple[float, float]:
    """Percentile bootstrap over UNITS (topics). Descriptive only; never the decision test."""
    values = [float(d) for d in deltas]
    n = len(values)
    if n == 0:
        raise StatsError("bootstrap_ci needs at least one unit")
    rng = random.Random(f"{BOOTSTRAP_SEED}:{stream}")
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def mean_fraction(values: Sequence[Fraction]) -> Fraction:
    if not values:
        raise StatsError("mean of no values")
    return sum(values, Fraction(0)) / len(values)
