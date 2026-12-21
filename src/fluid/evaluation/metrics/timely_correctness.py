"""Timely Correctness (paper Section 4.2, Eq. 1; Appendix C.6, Eqs. 6-9).

Every necessary intervention gets a timing score from the audible onset t of the utterance
its event claimed; an intervention with no claimed utterance, or whose utterance starts
outside its window, scores 0. Timely Correctness is the mean over all necessary interventions
of a side; optional interventions are not in the denominator.

  proactive   t in [t_early, t_evid)    1 - lambda_E * ((t_evid - t) / (t_evid - t_early))^2
              t in [t_evid, t_latest)   cos(pi/2 * (t - t_evid) / (t_latest - t_evid))^p_L
  reactive    t in [t_usr, t_latest)    cos(pi/2 * (t - t_usr) / (t_latest - t_usr))^p_L
  otherwise   0

The preferred time is t_usr (reactive) or t_evid (proactive). (lambda_E, p_L) = (0.7, 0.5),
selected against human timing ratings (paper Appendix G). The proactive score is 0.3 at the
earliest sign, 1 at the evidence onset and 0 at the latest useful time; when t_early = t_evid
the early branch is empty.
"""
from __future__ import annotations

import math

LAMBDA_EARLY = 0.7            # lambda_E: weight of the quadratic early penalty
LATE_DECAY_EXPONENT = 0.5     # p_L: exponent of the cosine decay after the preferred time


def timing_score(side: str, speech_start: float, preferred_time: float, earliest_sign_time, latest_useful_time: float):
    """(score in [0, 1], branch) of an audible onset. `preferred_time` is t_usr for a reactive and
    t_evid for a proactive intervention; `earliest_sign_time` (t_early) is used on the proactive side
    only and may be None (then t_early = t_evid)."""
    t = speech_start
    if side == "proactive":
        early = float(preferred_time) if earliest_sign_time is None else float(earliest_sign_time)
        evid, latest = float(preferred_time), float(latest_useful_time)
        if t < early:
            return 0.0, "before_earliest_sign"
        if t < evid:                                 # [t_early, t_evid); empty when t_early == t_evid
            x = min(1.0, max(0.0, (evid - t) / (evid - early)))
            return 1.0 - LAMBDA_EARLY * x ** 2, "early"
        if t < latest:                               # [t_evid, t_latest)
            x = min(1.0, max(0.0, (t - evid) / (latest - evid)))
            return math.cos(math.pi / 2 * x) ** LATE_DECAY_EXPONENT, "in_window"
        return 0.0, "at_or_after_latest_useful"
    usr, latest = float(preferred_time), float(latest_useful_time)
    if t < usr:
        return 0.0, "before_user_turn_end"
    if t < latest:
        x = min(1.0, max(0.0, (t - usr) / (latest - usr)))
        return math.cos(math.pi / 2 * x) ** LATE_DECAY_EXPONENT, "in_window"
    return 0.0, "at_or_after_latest_useful"


def event_timing_score(event_row: dict) -> tuple[float, str]:
    """The timing score of one scored event row (`intervention_correctness.event_outcomes`): 0 when the
    event claimed no utterance."""
    if event_row["matched_p_idx"] is None:
        return 0.0, "unclaimed"
    return timing_score(event_row["side"], float(event_row["matched_t"]), event_row["a"], event_row.get("s0"),
                        event_row["D"])


def timely_correctness(event_rows: list[dict], side: str) -> dict:
    """{"num": sum of timing scores, "den": number of necessary interventions} of one side."""
    rows = [r for r in event_rows if r["side"] == side and r.get("policy", "NECESSARY") == "NECESSARY"]
    return {"num": sum(r["timing_score"] for r in rows), "den": len(rows)}
