"""Aggregation and uncertainty (paper Appendix C.9).

  * every reported value is pooled over the test sessions of a dataset: event metrics over
    events, Intervention Precision over played utterances, the Speech Overlap Ratio over summed
    user speaking time, the F1 scores from pooled precision and recall, Response Latency as the
    pooled median;
  * interval = session-cluster bootstrap: sessions are resampled with replacement (10,000 draws,
    fixed seed), the pooled metric is recomputed on each draw, and the 2.5 / 97.5 percentiles are
    reported; events inside a session are never treated as independent draws;
  * a difference between two systems is computed on identical session sets as the pooled
    difference with a paired session-cluster bootstrap interval (sessions resampled jointly);
    per-session signs are reported separately.

Input: per-session sufficient statistics, `{"sessions": {"<task>_<session_id>": {metric: stats}}}`,
written by every scorer as `session_stats.json`.
"""
from __future__ import annotations

import math
import random

N_BOOT = 10_000
SEED = 20260918

# metric id -> statistic kind
#   rate     {"num", "den"}                pooled = sum num / sum den
#   median   {"values": [...]}             pooled = median of the concatenated values
#   f1       {"tp", "n_cand", "n_ref"}     pooled P = sum tp / sum n_cand, R = sum tp / sum n_ref (tp may be credit)
KIND = {
    "similarity_f1": "f1", "llm_judged_f1": "f1",
    "reactive_timely_correctness": "rate", "proactive_timely_correctness": "rate",
    "response_latency": "median",
    "intervention_precision": "rate",
    "speech_overlap_ratio": "rate",
    "reactive_correct": "rate", "proactive_correct": "rate",
}
LOWER_IS_BETTER = {"response_latency", "speech_overlap_ratio"}


# ------------------------------------------------------------------ statistics
def _median(v):
    v = sorted(v)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def _f1(p, r):
    return 0.0 if (p is None or r is None or p + r == 0) else 2 * p * r / (p + r)


def pooled(kind: str, recs: list[dict]) -> float | None:
    if recs and isinstance(recs[0], tuple):
        # Each row is one cluster, with aligned observations from every repetition.
        values = [pooled(kind, list(rep)) for rep in zip(*recs, strict=True)]
        return None if None in values else math.fsum(values) / len(values)
    recs = [r for r in recs if r is not None]
    if not recs:
        return None
    if kind == "rate":
        den = sum(r["den"] for r in recs)
        return None if den == 0 else sum(r["num"] for r in recs) / den
    if kind == "median":
        return _median([x for r in recs for x in r["values"]])
    if kind == "f1":
        nc, nr = sum(r["n_cand"] for r in recs), sum(r["n_ref"] for r in recs)
        tp = sum(r["tp"] for r in recs)
        if nc == 0 and nr == 0:
            return None
        p = tp / nc if nc else 0.0
        rr = tp / nr if nr else 0.0
        return _f1(p, rr)
    raise ValueError(kind)


def session_stat(kind: str, rec: dict | None) -> float | None:
    """Per-session statistic used by the paired sign test."""
    if rec is None:
        return None
    if isinstance(rec, tuple):
        return pooled(kind, [rec])
    if kind == "rate":
        return None if rec["den"] == 0 else rec["num"] / rec["den"]
    if kind == "median":
        return _median(rec["values"])
    if kind == "f1":
        return pooled("f1", [rec])
    raise ValueError(kind)


def _pct(vals, p):
    vals = sorted(vals)
    if not vals:
        return None
    return vals[min(len(vals) - 1, max(0, int(round(p * (len(vals) - 1)))))]


def cluster_bootstrap_ci(kind: str, by_session: dict[str, dict], n_boot: int = N_BOOT, seed: int = SEED):
    keys = sorted(by_session)
    point = pooled(kind, [by_session[k] for k in keys])
    if point is None or not keys:
        return {"point": None, "ci95": None, "n_sessions": len(keys), "n_valid_draws": 0}
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        samp = [by_session[rng.choice(keys)] for _ in keys]
        v = pooled(kind, samp)
        if v is not None:
            draws.append(v)
    return {"point": round(point, 4), "ci95": [_pct(draws, .025), _pct(draws, .975)] if draws else None,
            "exact": point, "n_sessions": len(keys), "n_boot": n_boot, "n_valid_draws": len(draws)}


def sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(kind: str, a: dict[str, dict], b: dict[str, dict], n_boot: int = N_BOOT, seed: int = SEED):
    """A - B on the shared sessions. Effect = pooled(A) - pooled(B) with a paired
    session-cluster bootstrap CI; per-session readout per the frozen spec."""
    if a.keys() != b.keys():
        raise ValueError("paired samples must cover identical sessions")
    keys = sorted(a)
    if not keys:
        return {"n_sessions": 0}
    pa, pb = pooled(kind, [a[k] for k in keys]), pooled(kind, [b[k] for k in keys])
    delta = None if pa is None or pb is None else pa - pb
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        samp = [rng.choice(keys) for _ in keys]
        va, vb = pooled(kind, [a[k] for k in samp]), pooled(kind, [b[k] for k in samp])
        if va is not None and vb is not None:
            draws.append(va - vb)
    per = []
    for k in keys:
        sa, sb = session_stat(kind, a[k]), session_stat(kind, b[k])
        if sa is not None and sb is not None:
            per.append(sa - sb)
    wins = sum(1 for d in per if d > 1e-12)
    losses = sum(1 for d in per if d < -1e-12)
    ties = len(per) - wins - losses
    rng2 = random.Random(seed + 1)
    med_draws = []
    if per:
        for _ in range(n_boot):
            med_draws.append(_median([rng2.choice(per) for _ in per]))
    return {"n_sessions": len(keys), "n_valid_draws": len(draws), "pooled_a": None if pa is None else round(pa, 4),
            "pooled_b": None if pb is None else round(pb, 4),
            "delta_pooled": None if delta is None else round(delta, 4),
            "delta_pooled_ci95": None if not draws else [round(_pct(draws, .025), 4), round(_pct(draws, .975), 4)],
            "per_session": {"n": len(per), "wins": wins, "losses": losses, "ties": ties,
                            "median_delta": None if not per else round(_median(per), 4),
                            "median_delta_ci95": None if not med_draws else [round(_pct(med_draws, .025), 4), round(_pct(med_draws, .975), 4)],
                            "sign_test_p_two_sided": round(sign_test_p(wins, losses), 4)},
            "n_boot": n_boot, "seed": seed}


# ------------------------------------------------------------------ run-level API
def mean_of_runs(runs: list[dict]) -> dict:
    """Keep repetitions aligned until pooling, including inside each bootstrap draw (C.9)."""
    if not runs or not runs[0]:
        raise ValueError("expected at least one non-empty run")
    first = runs[0]
    if any(run.keys() != first.keys() for run in runs):
        raise ValueError("repetitions must cover identical sessions")
    metrics = next(iter(first.values())).keys()
    if not metrics or any(row.keys() != metrics or None in row.values() for run in runs for row in run.values()):
        raise ValueError("missing metric: represent zero support with zero counts or empty values")
    if len(runs) == 1:
        return first
    return {k: {m: tuple(run[k][m] for run in runs) for m in metrics} for k in first}


def ci_table(stats: dict, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    out = {"run_id": stats.get("run_id"), "system_id": stats.get("system_id"), "protocol": stats.get("protocol"),
           "metrics": {}}
    sess = stats["sessions"]
    for m, kind in KIND.items():
        by = {k: v[m] for k, v in sess.items() if m in v and v[m] is not None}
        if not by:
            out["metrics"][m] = {"point": None, "ci95": None, "n_sessions": 0, "status": "missing"}
            continue
        out["metrics"][m] = cluster_bootstrap_ci(kind, by, n_boot, seed)
        out["metrics"][m]["direction"] = "lower" if m in LOWER_IS_BETTER else "higher"
    return out


def paired_table(sa: dict, sb: dict, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    out = {"a": {"run_id": sa.get("run_id"), "system_id": sa.get("system_id")},
           "b": {"run_id": sb.get("run_id"), "system_id": sb.get("system_id")}, "metrics": {}}
    if sa.get("protocol") != sb.get("protocol"):
        out["warning"] = f"protocol mismatch: {sa.get('protocol')} vs {sb.get('protocol')} (never a ranking)"
    for m, kind in KIND.items():
        a = {k: v[m] for k, v in sa["sessions"].items() if v.get(m) is not None}
        b = {k: v[m] for k, v in sb["sessions"].items() if v.get(m) is not None}
        if not a or not b:
            continue
        out["metrics"][m] = paired(kind, a, b, n_boot, seed)
        out["metrics"][m]["direction"] = "lower" if m in LOWER_IS_BETTER else "higher"
    return out


