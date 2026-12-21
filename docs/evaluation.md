# Evaluation

`fluid eval score` implements the evaluation of the paper (Section 4, Appendix C): it takes the
utterances a system played, with their times, and scores them against FLUID-Bench.

See [predictions](prediction_format.md) and [reporting](reproduction.md). Each run uses a fresh ID.
The scorer writes to a staging directory, then publishes `runs/<id>` under `FLUID_RESULTS_ROOT`.
A manifest binds the prediction digest, session set, data revision, protocol, judge and artifacts.
A failed run leaves no scored directory. Reusable event and verdict caches may remain.

```bash
fluid eval score --dataset wtag --predictions my_predictions --run-id trial --judge-url http://127.0.0.1:8038
fluid eval summary trial
fluid eval summary --mean run1 run2
fluid eval compare run1 other_system
```

## Pipeline

Load → validate → match → score → aggregate (`fluid.evaluation.pipeline`):

1. **Load and validate** (`pipeline/predictions.py`): one row per played utterance; times inside
   the session, playback sequential, the history cut of a teacher-forced row not after its onset.
2. **Events** (`protocol/intervention_events.py`, built once per dataset). Keep necessary and
   optional trigger rows with valid timing anchors. User speech or mixed evidence gives a reactive
   event. User actions or states give a proactive event. Skip excluded or unclear rows, instructor
   self-triggers and rows with no identified source. The fixed `MERGE_LIST` groups instructor
   responses that answer the same user turn into one reactive event. Check the event manifest for
   exclusion counts. Instructor history still includes utterances without an intervention window.
3. **Match** (`matching/intervention_matching.py`, `matching/reference_matching.py`).
4. **Score** (`metrics/`), **aggregate** (`statistics.py`, `pipeline/summary.py`).

## Teacher-forced protocol (Appendix C.2)

Instructor lines are released in transcript order. Take the running maximum of utterance end
and latest useful time (end alone without a window). A release must precede the actual input
cutoff strictly. An utterance whose history already contained the target cannot claim it.
Teacher-forced text systems exclude their own answers from subsequent history. For the
native session reconstruction and lag see [baselines](baselines.md).

Appendix C.3 uses a measured clock (`protocol/realtime_clock.py`). Local calls occupy the model
for their measured duration. For text systems, synthesis and FIFO playback determine `t` on the
simulated timeline. Gemini uses native audio on its session media clock. See [timing details](baselines.md#what-the-models-see).

## Intervention matching (Appendix C.4)

For event n with intervention window W_n and matching window M_n = [L_n, U_n]:

- candidates are the played utterances whose audible onset lies in M_n and that are admissible;
- the event judge of the event's side grades every candidate-event pair once, 1 to 5; grade ≥ 4 is
  a content match;
- events are processed in the order of the instructor's utterances, optional ones included; each
  claims its earliest still-unclaimed matching candidate; an utterance satisfies at most one event.

Timing is decided after matching: a claimed utterance is **correct** when its onset lies in W_n
(reactive [t_usr, t_latest), proactive [t_early, t_latest)), otherwise premature or late; an event
that claimed nothing is harmful, partial, off-target or missed
(`metrics/intervention_correctness.py`). Similarity F1 uses its own one-to-one matching of
utterances to reference utterances (`matching/reference_matching.py`).

## Metrics (Table 1)

| metric | definition | code |
|---|---|---|
| Similarity F1 | one-to-one matching of played to instructor utterances within [-6, +3] s by sentence-embedding similarity and time distance; a pair counts when its cosine > 0.5 | `matching/reference_matching.py`, `metrics/similarity_f1.py` |
| LLM-Judged F1 | the same windows; the content judge grades the feasible pairs (union of both directions’ top 4 by similarity); credit 1 for grade 5, 0.75 for grade 4; one-to-one assignment maximising credit | `metrics/llm_judged_f1.py` |
| Timely Correctness (reactive, proactive) | mean over the necessary interventions of a side of the timing score of the claimed utterance (Eq. 1; λ_E = 0.7, p_L = 0.5); unclaimed or out-of-window = 0 | `metrics/timely_correctness.py` |
| Response Latency | median over the reactive necessary interventions answered at or after the end of the user's turn of onset − t_usr, pooled over sessions | `metrics/intervention_correctness.py` |
| Intervention Precision | events (necessary or optional) claimed by an utterance inside the intervention window, over all played utterances | `metrics/intervention_precision.py` |
| Speech Overlap Ratio | duration of system speech overlapping user speech over the duration of user speech | `metrics/speech_overlap.py` |
| Correctness by type (Figure 4) | share of necessary interventions that are correct, by trigger type and by instructor taxonomy | `metrics/intervention_correctness.py`, `scripts/reproduce/correctness_by_type.py` |

Timing score of an onset t (`timely_correctness.timing_score`):

```
proactive   t in [t_early, t_evid)    1 - λ_E ((t_evid - t) / (t_evid - t_early))²
            t in [t_evid, t_latest)   cos(π/2 · (t - t_evid) / (t_latest - t_evid)) ^ p_L
reactive    t in [t_usr, t_latest)    cos(π/2 · (t - t_usr) / (t_latest - t_usr)) ^ p_L
otherwise   0
```

Paper symbols in the code and in the event files:

| paper | code | event field |
|---|---|---|
| t_usr | `preferred_time` (reactive) | `a` |
| t_evid | `preferred_time` (proactive) | `a` |
| t_early | `earliest_sign_time` | `s0` |
| t_latest | `latest_useful_time` | `D` |
| W_n | intervention window | `[c, D)` |
| M_n | matching window | `M` |
| λ_E, p_L | `LAMBDA_EARLY`, `LATE_DECAY_EXPONENT` | |

The reference assignment uses all-mpnet-base-v2 and minimizes `1 - cosine + 0.3 (|dt| / w)^1.5`
on feasible pairs with `w` equal to 6 s for early and 3 s for late candidates. Grade 3 never claims
an intervention. Timing is evaluated after assignment. The preferred time is `t_usr` for reactive
and `t_evid` for proactive events. If earliest sign equals evidence onset there is no early branch.

## Judges (Appendix C.8)

Serve Qwen3.8-27B in a dedicated vLLM environment on a trusted host.

```bash
MODEL_PATH=/models/Qwen3.8-27B SERVED_NAME=Qwen3.8-27B PORT=8038 bash scripts/serve_vllm.sh judge
```

Confirm `/v1/models`, then set `FLUID_JUDGE_URL=http://127.0.0.1:8038`. Record the actual checkpoint
commit and template digest in `FLUID_JUDGE_REVISION` and `FLUID_JUDGE_TEMPLATE`. Unspecified
values do not establish model reproducibility. Obtain permission before sending benchmark content.
The content, reactive and proactive judges use temperature zero and thinking disabled. Context includes
task knowledge and the reference and candidate contexts. Judge context is separate from causal model input.
Invalid grades are retried once, then scoring fails. Each pair records its grade and prompt/input digests.

For a local live-service smoke test of all three judges, run the following in the scoring environment with the embedding weights available. The fixtures contain only fictional text. A fresh results directory and the unset snapshot prevent reuse of example verdicts.

```bash
(
  set -e
  work=$(mktemp -d)
  unset FLUID_VERDICT_SNAPSHOT
  export FLUID_RESULTS_ROOT="$work/results" FLUID_BENCH_ROOT="$work/bench"
  python -c 'from fluid.data.synthetic import write_synthetic_bench; from pathlib import Path; import os; write_synthetic_bench(Path(os.environ["FLUID_BENCH_ROOT"]))'
  fluid eval score --dataset wtag --predictions examples/predictions --run-id judge_probe --judge-url http://127.0.0.1:8038
  fluid eval summary judge_probe
  echo "$work/results"
)
```

Inspect the three sets of verdicts for valid grades, prompt identities and input digests. The synthetic preset scores in the minimal example are unrelated to the grades returned by a live service.

`--offline` disables live judging. It still requires embeddings or local weights for reference metrics.
The normal verdict cache is versioned by configuration and keyed by prompt and full input. An explicit
`FLUID_VERDICT_SNAPSHOT` selects a read-only verdict tree with layout
`<role>/<registered-tag>/<prompt-sha12>/verdicts.jsonl`. Use one unambiguous snapshot per run.
The manifest records its digest. Missing verdicts, damaged entries or conflicting grades abort replay.
An old combined cache cannot reconstruct which conflicting judgment a particular run used.

## Statistics (Appendix C.9)

Use 10,000 session-cluster bootstrap draws with seed 20260918. Pool counts, event scores or durations
within each run and compute median latency over eligible reactive events. Average run metrics arithmetically.
Every repetition and both sides of a paired comparison use the same resampled sessions in each draw.
The 95% interval uses percentiles. Tables display half the width. A zero denominator makes the estimate
undefined. Invalid draws are omitted and valid counts recorded. A missing metric or unmatched session set
is an error. Comparisons require complete compatible test sets.

**Comparison with the paper.** The evaluator samples all test sessions, including sessions with no
necessary events of the type being scored. The published calculation sampled only sessions with such
events for Timely Correctness. The released evaluator also maximizes total credit for LLM-Judged F1,
excludes the right endpoint of intervention windows, and computes each run's metrics before averaging.
Matching windows remain closed. These differences can affect scores and confidence intervals even
for identical predictions.
