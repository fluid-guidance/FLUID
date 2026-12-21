"""Speech Overlap Ratio (paper Section 4.3, Appendix C.7).

    U_bar = the union of the session's user speech intervals [t0, t1) (the same for every system)
    S     = the union of [t(p), e(p)) over the played utterances p of the run

    Speech Overlap Ratio = |S ∩ U_bar| / |U_bar|

The user audio is replayed and does not react to the system, so every overlap is attributed to
the system. Pooled over sessions as summed overlap over summed user speaking time. Every played
utterance must carry its playback end.
"""
from __future__ import annotations

import json
import os

from fluid.evaluation.protocol.intervention_events import events_key
from fluid.data.loader import load_utterances, test_sessions
from fluid.evaluation import paths
from fluid.evaluation.protocol.intervention_events import USER_DIRNAME, user_timeline
from fluid.utils.io import write_json_atomic

TOL = 1e-6


def union_intervals(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge half-open intervals (touching intervals merge; empty ones dropped)."""
    out: list[list[float]] = []
    for a, b in sorted((float(a), float(b)) for a, b in ivs if b > a + TOL):
        if out and a <= out[-1][1] + TOL:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def total_duration(ivs: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in ivs)


def intersect_duration(A: list[tuple[float, float]], B: list[tuple[float, float]]) -> float:
    """|A ∩ B| for two lists of disjoint sorted intervals."""
    i = j = 0
    tot = 0.0
    while i < len(A) and j < len(B):
        lo, hi = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        if hi > lo:
            tot += hi - lo
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return tot


def score_session(user_rows: list[dict], cands: list[dict]) -> dict:
    missing = [i for i, c in enumerate(cands) if c["t_end"] is None or c["t_end"] < c["t"] - TOL]
    if missing:
        raise ValueError(f"{len(missing)} played utterance(s) without a playback end (rows {missing[:3]})")
    S = union_intervals([(c["t"], c["t_end"]) for c in cands])
    U = union_intervals([(u["t0"], u["t1"]) for u in user_rows])
    overlap = intersect_duration(S, U)
    return {"n_user": len(user_rows), "user_dur": round(total_duration(U), 3), "sys_dur": round(total_duration(S), 3),
            "overlap_dur": round(overlap, 3), "n_played": len(cands),
            "speech_overlap_ratio": (round(overlap / total_duration(U), 4) if U else None)}


def load_user_timeline(root: str | None, sid: str, sess: dict) -> list[dict]:
    """The session's user speech intervals: the stored copy next to the events, else built from the transcript."""
    p = os.path.join(root, f"{sid}.json") if root else None
    if p and os.path.exists(p):
        return json.load(open(p))["rows"]
    return user_timeline(load_utterances(sess))["rows"]


def score(predictions, dataset, out):
    timeline_root = paths.events_dir(events_key(dataset), USER_DIRNAME)
    sessions = {}
    for sess in test_sessions(dataset=dataset):
        key = f"{sess['task']}_{sess['sid']}"
        if key in predictions:
            sessions[key] = score_session(load_user_timeline(timeline_root, sess["sid"], sess), predictions[key])
    write_json_atomic(os.path.join(out, "session_stats.json"), {"sessions": {
        k: {"speech_overlap_ratio": {"num": s["overlap_dur"], "den": s["user_dur"]}} for k, s in sessions.items()}})
