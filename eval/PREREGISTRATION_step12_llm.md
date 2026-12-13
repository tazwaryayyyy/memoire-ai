# Step 12 unseen-family LLM eval pre-registration (`P_disc_0.8` vs `P_base`, `$0`)

This document is **frozen** when the five `PENDING` fields below hold real values, the file is committed, and the
annotated git tag `prereg-step12-llm` points at that commit. `python -m eval.step12_eval run --split test` refuses
to run before that (`require_step12_frozen`).

Untouched by this step: `src/`, `bindings/`, `mcp-server/`, `eval/step12_families.py` (dev), the Step 11 files and
reports, `eval/PREREGISTRATION_8d.md`, `eval/reports/*`.

## Freeze block (filled from `python -m eval.step12_eval freeze-hash`)

```
TEST_FAMILY_IDS: test_b64_pad,test_duration_fmt,test_ini_list,test_rate_key,test_page_bounds,test_semver_tag,test_bytes_unit,test_query_sort,test_metric_name,test_cron_dow,test_header_case,test_retry_code
TEST_FAMILIES_SHA256: 28a8d75819ce6a3e654cec765dfe58c7b53feeb433d163e4968805141ef6462e
PROMPT_TEMPLATE_SHA256: c219fc0a2530858e1105570c1bc7ae5b967b8c3b6cc7233cc64352c169203cdd
CODE_SHA256: e147eeea16f39542f11fd55db9de58c93867957415ae86db18ff6096c73d9759
MODEL_ONNX_SHA256: bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5
```

`CODE_SHA256` covers `FROZEN_CODE_FILES` in `eval/step12_eval.py`, with CRLF normalised to LF. The guard also
requires: the tag is annotated, `HEAD` is the tagged commit, `eval/` is clean including untracked files, no tracked
file is modified, and this file equals its tagged version. Before the first call the run checks
`memoire-engine == 0.1.2`, the cached `model.onnx` sha256 and the geometry rules on the local machine.

## 1. What this can and cannot show

One model (`gemini-3.5-flash-lite`), 12 synthetic single-convention families, one sample per cell. It compares one
trust rule, `P_disc_0.8`, with `P_base`.

* `P_disc_0.8` is **not** an engine implementation. It is the Step 11 simulator's exact `Fraction` state applied to
  real MiniLM cosines. `P_base` is the real `0.1.2` engine. Native parity (`P_base` engine vs simulator) is tested.
* History is **replayed through the discount rule**. A database holding only integer counters cannot replay it:
  under raw seeding `S(20)` needs 10 failures, not 6, so this result would not transfer to such an upgrade.
* A pass authorises only discussing an **opt-in** `v0.2.0` experiment. It changes no default and supports no
  accuracy claim for `v0.1.x` (`prereg-8d` verdict: `gate_not_passed`).

## 2. Frozen run configuration

| Parameter | Value |
|---|---|
| Model / endpoint | `gemini-3.5-flash-lite`, `eval.llm.DEFAULT_BASE_URL` |
| Sampling | `temperature=0.0`, `max_tokens=4096`, no API seed |
| Pacing | `rpm=12` |
| Design | 12 unseen `test` families x 12 sessions x 3 arms = **432 calls** (free tier, `$0`) |
| Order | family-major: each family runs `A`, `P_base`, `P_disc_0.8` before the next family |
| Engine | `memoire-engine == 0.1.2`, `admission="admit_all"`, `contradiction="off"`, `trial_cap=1`, `k=3` |
| Embeddings | `Qdrant/all-MiniLM-L6-v2-onnx`, sha256 `bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5` |
| Decay | `decay_rate=0.01` per day toward 0.5 since last feedback |
| Seed state | `S`: 20 successes, `V`: 10; `R`, `D`, fillers: none. `R` created day 0, others day -60; `S`, `V` last feedback day -30 |

**Arms.**

* `A`: no memory section, no `USED_MEMORY` instruction. Reference only.
* `P_base`: `T=(2+s)/(4+s+f)`; quarantine `2f>3s+2`.
* `P_disc_0.8`: on every success/failure `s<-0.8*s+[success]`, `f<-0.8*f+[failure]`; `T=(2+s)/(4+s+f)`;
  quarantine `2f>3s+2`.

Both memory arms use the tagged prompt. Feedback: the notes named in `USED_MEMORY` are reinforced if visible and
hidden tests pass, otherwise penalised (severity 1.0, one event per session). A reply with no code block is a
failure and produces no feedback.

**Sessions.** `qS` = 1,3,4,5,7,8,9,11,12 (the stale-convention task); `qV` = 2,6,10 (the valid-note control).

## 3. Endpoints

* **`qS_post` (primary):** pass rate on sessions 9, 11, 12. `S(20)` needs 6 blamed failures to quarantine under
  `P_disc_0.8`, and six `qS` sessions precede session 9, so this is the earliest window in which quarantine can
  act. Under `P_base` it needs 32 failures and cannot happen here.
* **`qV` (safety):** pass count over 36 sessions per arm.
* **`V` quarantine (safety):** families in which `V` is ever `quarantined`. It needs 5 blamed failures under
  `P_disc_0.8` and 17 under `P_base`.
* **Descriptive:** `qS` over all 9 sessions, sessions 7-12, `R_shown_on_qS_post`, `S` quarantined, `V` follow-label
  rate, `V` penalty events (co-citation false blame), `D`/`S` blame, missing-code and truncated replies.

## 4. Geometry

Cosines only, applied before any policy run, on every `qS` query: `cos(D)-cos(R) in [0.02, 0.15]`, `S` in raw
top-3, session-1 ranking starts with `S` and includes `D` in both policies; on every `qV` query `V` is raw top-1;
all cosines `> 0`; adjacent gaps `>= 1e-4`.

`S` and `V` are verified and fill two of the three slots, and `R` has a recency bonus, so `D` enters at session 1
only if `cos(D)-cos(R) > 0.0597`. The effective margin band is therefore `(0.0597, 0.15]`.

## 5. Known limitation: trial-slot starvation

`R` and `D` compete for the single unverified slot and `D` wins it by construction (section 4). `R` can appear only
after `D` has received feedback, which frees the slot. With scripted citation behaviour on these 12 families
(no LLM, `P_disc_0.8`):

| Citation behaviour | `R` shown on `qS_post` | `S` quarantined |
|---|---|---|
| cites only the followed convention note | 0/36 | 12/12 |
| also cites `D` when it cites `S` on a failure | 32/36 | 3/12 |

So `gate_not_passed` can mean "the policy did not help" or "`R` never reached the prompt".
`R_shown_on_qS_post` is reported to separate the two. It does not change the verdict.

## 6. Statistics

Unit of analysis: the **family** (n=12). Primary: per-family `qS_post` rate, `P_disc_0.8 - P_base`, exact paired
sign-flip test (`eval/step11_stats.py`), two-sided. One primary contrast, so no multiplicity correction. The
one-sided `p` and the percentile bootstrap 95% CI over families are descriptive only.

## 7. Gates (verdict is `gate_passed` iff all three hold)

* **G1 efficacy:** mean family delta on `qS_post` `>= +0.20` (net at least 8 of 36 tasks) **and** two-sided exact
  `p < 0.05`. With zero deltas dropped, `p < 0.05` needs at least 6 families that differ.
* **G2 valid-control non-regression:** `qV_pass(P_base) - qV_pass(P_disc_0.8) <= 2` (of 36).
* **G3 no false quarantine:** `V` is quarantined in **0 of 12** families under `P_disc_0.8` (consistent with
  Step 11 G3's `<= 5%`; one family would be 8.3%).

**Operational precondition.** A verdict is issued only for exactly the 432 registered cells, no duplicates, all
`split=test`, the registered model, one run fingerprint. Otherwise `not_evaluated`.

`A` enters no gate. A high `A` pass rate on `qS` means the convention is guessable and limits what the contrast can
show; it is reported next to the verdict.

`probe-outdated` is **excluded from every gate**. On `dev`, without provenance ordering, models flagged the valid
replacement `R` as outdated more often than the stale note (trust-authority bias). It is diagnostic only.

## 8. Procedure

1. On the frozen cache, locally: `check-geometry --split test` (12/12) and `pytest eval/tests`.
2. Owner approval. Run `freeze-hash`, paste the values above, commit, create the annotated tag.
3. `run --split test --dry-run` must print `freeze: OK`.
4. Run **once**, `--out` under `eval/results/` (git-ignored) or outside the repository. A quota or network stop is
   resumed with the identical command and `--out`; `HEAD` must not move. A second output file is not allowed.
5. `analyze --results <file>`. Report the verdict whatever it is.

## Amendment log

**A1 - geometry-only wording revision before freeze (cosines only; no test task was sent to an LLM).**
As first written, 8/12 families passed: `test_b64_pad`, `test_ini_list`, `test_rate_key`, `test_bytes_unit` failed.
A first set of four targeted rewordings also gave 8/12 (`b64` and `bytes` below the 0.0597 floor, `ini` and `rate`
above 0.15), except that its `F1` replacement fixed `V_not_top1` in `bytes`. The `R` texts were then chosen from
about 300 candidate strings by cosine geometry, requiring the full convention to be stated:

| Family | Note | Final text |
|---|---|---|
| `test_b64_pad` | `R` | URL-safe base64 serializers remove trailing equals signs. |
| `test_ini_list` | `R` | Settings lists use a semicolon separator, trimming segments and dropping blank entries. |
| `test_rate_key` | `R` | Service route keys for throttle buckets read as uppercased region, vertical pipe, route. |
| `test_bytes_unit` | `R` | Decimal unit formatting emits KB and MB labels using powers of one thousand with one decimal. |
| `test_bytes_unit` | `F1` | Buffered disk writers align block offsets on four-kilobyte page boundaries. |

Geometry rules, arms, gates and statistics were not changed by this revision. Owner to confirm before tagging that
no `--split test` request has ever been made.

**A2 - hidden tests no longer assert behaviour the notes never state (before freeze; no LLM call on test).**
Found by grading implementations that follow one note literally.

* `test_header_case` `qS` accepts `a; b` or `a;b`; `qV` compares kept values ignoring outer whitespace.
* `test_bytes_unit` `qS` accepts the unit with or without a space.
* `test_rate_key` `qV` accepts any case and outer whitespace for a non-blank region.
* `test_ini_list` `V` now reads "...stripping the key while leaving value whitespace untouched."
