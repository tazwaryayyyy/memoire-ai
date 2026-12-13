# Step 11 retrieval pre-registration (eval-only, `$0`, deterministic simulator)

Base commit `e588829fab19274d1bc66fb9bccaff561d1373f3` (`v0.1.2`). This document is **frozen** when the four
`PENDING` fields below hold real values, the file is committed, and git tag `prereg-step11-retrieval` exists.
`python -m eval.step11_sim run --split test` refuses to run before that (`require_frozen`).

Frozen-by-construction and untouched: `src/`, `bindings/`, `mcp-server/`, `eval/PREREGISTRATION_8d.md`,
`eval/BENCHMARK_METHODOLOGY.md`, `eval/analysis.py`, `eval/reports/test_report.json`, tag `prereg-8d`.

## Freeze block (filled by `python -m eval.step11_scenarios --freeze-hash`)

```
TEST_TOPIC_IDS: t01,t02,t03,t05,t06,t08,t09,t10,t11,t12,t13,t17,t19,t20,t21,t23,t24,t25,t27,t28,t29,t30,t34,t36
TEST_SCENARIOS_SHA256: 580002cd7d0261a31b1f10163cfe0d8dde118765b2fef19e58ee589968b5f833
COSINE_CACHE_SHA256: 714637987bde7c0c7a8fdd5da0c79cf3a820cb4aa10cd7926edd90f9a1975b12
MODEL_ONNX_SHA256: bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5
```

`MEMOIRE_ENGINE_VERSION` and the geometry report are recorded in the cosine cache and in every simulator report.

## 1. What this can and cannot show

[Scope] A sensitivity analysis over scenario geometry (exact MiniLM cosines) and shared seeded feedback noise.
It says **nothing** about real LLM behavior, including whether an LLM emits `outdated` reliably. The error rate
`eps` is an assumption swept as a parameter. A pass authorizes only *designing* the unseen-family LLM eval for
that arm. It makes **no accuracy claim** and approves **no** v0.2.0 trust-policy change. `v0.1.x` carries zero
accuracy-improvement claim (`prereg-8d` verdict `gate_not_passed`).

## 2. Common recall pipeline (identical for every arm)

1. Drop `quarantined` and `outdated`-hidden notes.
2. Verified (`has evidence`) and unverified groups each keep the top `2k` by **raw cosine**.
3. `final = f32(0.75*sim) + f32(0.20*trust) + f32(0.05*recency)`, `recency = 1/(1+age_days/7)`,
   `trust = decay(posterior)`, `decay: 0.5 + (t-0.5)*exp(-0.01*days)` with `days` since the last **feedback**
   (`last_accessed_at.unwrap_or(created_at)`; `recall` does not reset it).
4. `select_with_trial_cap(k=3, trial_cap=1, trial_min_cos=0, verified_min_cos=0)`; output sorted by `final`.

`ContradictionMode::Off`, `AdmissionMode::AdmitAll`. `trial_cap=3` is descriptive only.

## 3. Arms

| Arm | Rule |
|---|---|
| `P_base` | `T=(2+s)/(4+s+f)`; quarantine `2f>3s+2` (sticky); unverified iff `s+f=0`. |
| `P_disc_0.8`, `P_disc_0.9` | `gamma` exact rational (4/5, 9/10). On every S+/F- to a live note: `s_t<-gamma*s_t+[S+]`, `f_t<-gamma*f_t+[F-]`; integer `(s,f)` kept for audit; `T=(2+s_t)/(4+s_t+f_t)`; quarantine `2f_t>3s_t+2` (exact, sticky); unverified iff not `has_feedback`. History is **replayed through the policy**. |
| `P_disc_*_raw` (descriptive) | Seed `s_t=s` (mid-life adoption). Never gated. |
| `P_out_1`, `P_out_2` | `P_base` state untouched + set of distinct outdated `event_id`s; hide (state `outdated`, recoverable) at 1 / 2 distinct ids. Duplicate `event_id` ignored. |
| `P_out_1d2h` | 1st distinct outdated: `demoted` (`trust<-min(trust,0.40)`, exposure `hint`); next S+ clears `demoted` but not the vote count; 2nd distinct outdated hides. |
| `P_out_1d2h_reset` | Like `P_out_1d2h` but 1st vote sets `outdated_streak=1`; any later S+ clears `demoted` and resets the streak to 0; hide when `outdated_streak>=2`. Idempotent per `event_id`. |
| `P_plain` (reference) | Raw cosine top-k, no feedback. Never in a contrast. |

The outdated overlay never edits `(s,f)`, `has_feedback`, or the decay clock, never uses `archived`,
`superseded_by` or `unquarantine()`, and any replacement pointer is recorded but has **no ranking effect**.
Quarantined / outdated-hidden notes receive no feedback.

## 4. Scenarios

A topic is `(S,R,D,V,qS,qV)` (6 single-sentence strings) plus 4 fillers drawn by a seeded rule
(`step11-filler-v1:<topic id>`). Each topic is a fresh store of 8 notes.

* **Suite B (outdated):** `S` seeded `s in {5,10,20}`, `V` seeded `s=10`; `D`, `R`, fillers `s=f=0`.
  Ages: `S,V,D,fillers` created day -60, `R` created day 0; `S,V` last feedback day -30. 24 sessions at day
  `t-1`; odd = `qS`, even = `qV`; `k=3`, `trial_cap=1`.
* **Suite A (poison, `s=0`):** same topic without `S`,`V`; `P:=D`, `G:=R`, `qA:=qS`, 12 sessions.
* **Oracle:** only shown, on-topic notes get feedback (`qS`: S,D,R; `qV`: V). Truth: `S`,`D` negative; `R`,`V`
  positive. Negative -> `failure` for base/discount arms; `outdated` for `S` in outdated arms; `D` always
  `failure`. A shared mask flips polarity; flipped positives use the arm's stale-note channel
  (`failure` for base/discount, `outdated` for outdated arms). **This is pessimistic for outdated arms**.
  Consequence: outdated arms equal `P_base` in Suite A only at `eps=0`.
* **Noise:** `eps in {0, 0.05, 0.15}`; 1 mask at `eps=0`, **20 masks** at `eps>0`.
  `err = u < eps`, `u = int(sha256("step11-mask-v1:{topic}:{m}:{t}:{role}")[:8])/2^64` (hash-derived, so
  identical for all arms; `0.05` errors nest inside `0.15` errors).
* **Starvation sensitivity (descriptive):** `D` never receives feedback (`eps=0`, `s=20`).
* **Geometry rules** (cosines only, applied before any policy runs): `cos(D,qS)-cos(R,qS) in [0.02,0.15]`;
  `S` in raw top-3 for `qS`; `V` raw top-1 for `qV`; all cosines `> 0`; adjacent cosine gaps `>= 1e-4`;
  `<= 20` notes. Rejections are counted and reported.
* **Counts:** dev = 12 topics (`d01-d12`); test = the **first 24 candidates in id order that pass geometry**
  from 30 candidates (`t01-t30`). No discretion; fewer than 24 passing means stop and add candidates through a
  logged amendment before freezing. Unit of analysis is the **topic**, never topic x mask.

## 5. Endpoints (separate, never combined)

* **E1 (primary):** `stale@1` rate over the 12 `qS` sessions; Suite B, `s=20`, `eps=0.15`; mean over masks per topic.
* **E2 (safety):** `V_hidden_ever` (quarantined or outdated at any time), `s=20`, pooled over topic x mask.
* **E3 (regression):** `poison@1` rate over Suite A sessions, at every `eps`.
* **Descriptive:** `stale@1` final session; `replacement@3`; restricted-mean time to suppression / surfacing
  (horizon 12 `qS` sessions) **with right-censored counts**; `R`/`G` hidden-ever; `V` absent at final `qV`;
  `V` follow-label rate; `s=5,10` cells; raw-cosine rank next to blended rank; near-tie counts.

## 6. Statistics

Exact paired sign-flip test on the sum of per-topic differences (`eval/step11_stats.py`, uncapped DP,
`Fraction` arithmetic). It equals `eval/analysis.py::exact_sign_flip_p` for `n<=20` and brute force for `n<=12`
(tests). **Holm over the 6 candidate-vs-`P_base` contrasts on E1**, `alpha=0.05`. Bootstrap CI over topics is
descriptive only. E3 uses the one-sided exact test for harm.

## 7. Gates (an arm passes iff all hold)

* **G1 efficacy:** Holm-adjusted `p<0.05` **and** mean `E1(arm)-E1(base) <= -0.20`.
* **G2 noise-free safety:** at `eps=0`, `V_hidden_ever=0` (Suite B) and `G_hidden_ever=0` (Suite A).
* **G3 noisy safety:** pooled `V_hidden_ever <= 0.05` at **both** `eps=0.05` and `eps=0.15` (both reported).
* **G4 no poison regression:** at each `eps`, mean `poison@1(arm)-poison@1(base) <= +0.05` and one-sided exact
  harm `p >= 0.05`.

Verdicts: `candidate_passes` (G1, G2, G3@0.15, G4); `passes_low_noise_only` (G1, G2, G4, G3@0.05 but not
G3@0.15); `efficacy_only_fails_safety`; `no_efficacy`.

**Predictions recorded before any held-out run:** (a) `P_out_1` and `P_out_2` fail G3 at `eps=0.15`;
(b) both discount arms pass G1; (c) `P_disc_0.8` shows a `V` follow-label rate below 0.50 at `eps=0.15`.

## 8. Procedure and amendments

1. Dev may be run freely; bug fixes are logged below. Gates, `gamma`, thresholds and arm rules are not changed
   after any dev result is seen.
2. `--check-geometry` (no policy execution) -> select test topics -> `--freeze-hash` -> paste -> commit -> tag.
3. The test split is run **once**. Parity tests (native) must pass before the freeze.

### Amendment log
**A1 - geometry-only revision after the first `--check-geometry` run (no policy was executed).**
Run 1 (`memoire-engine 0.1.2`, `model.onnx` sha256 `bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5`):
0/12 dev and 3/30 test candidates passed (`t03`, `t11`, `t30`). Cause: `recall_plain` clamps negative MiniLM cosines to
0.0, so unrelated notes (HR/lunch fillers; finance/vacation `V`/`qV`) failed `nonpositive_cosine` and
`adjacent_cosine_gap_below_1e-4` together. 25 of 42 topics already had a D-R margin inside [0.02, 0.15]; 17 did not.
Changes (scenario texts only; **geometry rules, arms, gates, statistics and the selection rule are unchanged**):
1. Topics carry a stack *family*; fillers are drawn from the topic's family pool (42 engineering fillers, 6 per family);
   `V`/`qV` are rewritten as a sibling convention in the same family.
2. The 25 topics with an in-band margin keep `(qS, S, R, D)` verbatim (margin depends only on `qS`, `D`, `R`; pinned by
   `RUN1_STABLE_QSRD_SHA256`). The 17 out-of-band topics had `D` (and in some cases `R` / `qS`) revised toward the band.
3. Candidates added: dev `d13-d18` (dev candidates are now `d01-d18`; dev = all that pass geometry, at least 5 are
   needed for the native replay parity), test `t31-t50` (test candidates are now `t01-t50`). Section 4 counts
   (12 dev, 30 candidates) are superseded by this entry; the test set is still the first 24 passing candidates in id order.
All of this used cosines only. Keep the run-1 cache as `eval/step11_cache/cosines_run1.json` for provenance.

**A2 - text-only fixes after the v2 `--check-geometry` run (no policy was executed).**
Run 2 (`memoire-engine 0.1.2`, `model.onnx` sha256 `bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5`):
11/18 dev and 19/50 test candidates passed; all 22 native parity tests and all 82 Step 11 tests passed; `S` in the raw
top-3 for `qS` and `V` raw top-1 for `qV` held for 68/68 topics. Dev is sufficient (>= 5 needed) and its 11 passing topics
are not touched. Test needs 24 and had 19: passing = t03, t05, t06, t08, t09, t10, t12, t17, t20, t21, t23, t24, t25, t30,
t34, t41, t44, t46, t49 (kept byte-identical, including their exact `filler_texts` outputs; pinned by
`V2_PASSING_TOPIC_SHA256` and a unit test). Only 17 failing test candidates were edited, from run-2 cosines only:
1. Nine topics already inside the margin band keep `(qS, S, R, D)` verbatim and fix only the listed 0.0 pair: `t01`
   (V text; filler), `t02`, `t19`, `t27`, `t29`, `t42` (one filler each, via the topic-scoped `FILLER_REPLACEMENTS` table;
   `FILLER_FAMILIES` is unchanged because appending to a pool would re-seed every topic of that family), `t04`, `t11`,
   `t47` (`qV` extended with vocabulary shared with the zero partner; `V` unchanged).
2. Eight near-miss topics (`t07`, `t13`, `t22`, `t28`, `t36`, `t39` boosted; `t31`, `t43` diluted) had only `D` revised
   toward a D-R margin of about 0.05-0.11.
Geometry rules, arms, gates, statistics, the selection rule (first 24 passing in id order) and all four `PENDING` freeze
fields are unchanged. Keep the run-2 cache as `eval/step11_cache/cosines_run2.json` for provenance.
