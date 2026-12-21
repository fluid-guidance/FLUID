"""Intervention outcomes, Correctness and Response Latency (paper Section 4.2, Appendix C.6).

Read from the result of intervention matching. For a necessary intervention n whose event
claimed the played utterance p with audible onset t:

  correct     t lies in the intervention window W_n      (reactive [t_usr, t_latest),
                                                          proactive [t_early, t_latest))
  premature   t precedes the window
  late        t follows the window

An event that claimed nothing is, in this order, `harmful` when an unclaimed admissible
candidate contradicts the reference (grade 1), `partial` (grade 3), `off_target` (grade 2),
otherwise `missed`.

  Correctness        the share of necessary interventions that are correct (per side)
  Response Latency   the median of t - t_usr over the reactive necessary interventions whose
                     claimed utterance begins at or after the end of the user's turn (pooled)

Event fields from the annotation: `a` = t_usr (reactive) / t_evid (proactive), `s0` = t_early,
`c` = the opening of W_n (t_usr / t_early), `D` = t_latest, `M` = the matching window.
"""
from __future__ import annotations

import collections
from decimal import Decimal

from fluid.evaluation.matching.intervention_matching import (HARMFUL_GRADE, MATCH_GRADE, METRIC_POLICY,
                                                             PARTIAL_GRADE, SIDES)

LOW_SUPPORT_TYPE_N = 20        # trigger types with fewer necessary events are pooled as "other" in the by-type view


def event_outcomes(sess: dict, events: list[dict], cands: list[dict], matching: dict) -> list[dict]:
    """One row per event (necessary and optional): its claim, outcome, latency or lead."""
    pairs, claim, n_seen_excluded = matching["pairs"], matching["claim"], matching["n_seen_excluded"]
    by_ev: dict[str, list[dict]] = collections.defaultdict(list)
    for pr in pairs:
        by_ev[pr["ev_id"]].append(pr)
    claimed_p = {j: e for e, j in claim.items()}
    ev_rows = []
    for ev in events:
        ps = by_ev.get(ev["ev_id"], [])
        a, c, D = float(ev["a"]), float(ev["c"]), float(ev["D"])
        row = {"ev_id": ev["ev_id"], "sid": sess["sid"], "task": sess["task"], "side": ev["side"],
               "policy": ev["policy"],
               "primary_type": ev["primary_type"], "source": ev.get("source"),
               "a": a, "s0": ev.get("s0"), "u0": ev.get("u0"), "c": c, "D": D, "M": ev["M"], "rank": ev["rank"],
               "n_in_window": len(ps) + n_seen_excluded.get(ev["ev_id"], 0), "n_admissible": len(ps),
               "n_seen_excluded": n_seen_excluded.get(ev["ev_id"], 0),
               "n_ungraded": sum(1 for pr in ps if pr["grade"] is None),
               "matched_p_idx": claim.get(ev["ev_id"]), "matched_grade": None, "matched_credit": 0.0,
               "matched_text": None, "matched_t": None, "outcome": None, "sub": None, "timing": None,
               "contested": any(pr["grade"] is not None and pr["grade"] >= MATCH_GRADE
                                and claimed_p.get(pr["p_idx"]) not in (None, ev["ev_id"]) for pr in ps),
               "has_harmful": any(pr["grade"] == HARMFUL_GRADE for pr in ps),
               "latency": None, "lead": None, "decided_before_evidence": None,
               "flags": list(ev.get("flags") or []), "ref_text": ev["ref"]["text"]}
        mp = claim.get(ev["ev_id"])
        if mp is not None:
            pr = next(x for x in ps if x["p_idx"] == mp)
            cls, sub = pr["timing"], pr["sub"]
            row.update(outcome=cls, sub=sub, timing=cls, matched_grade=pr["grade"], matched_credit=pr["credit"],
                       matched_text=pr["cand_text"], matched_t=pr["t"])
            if cls in ("correct", "late"):
                row["latency"] = float(Decimal(str(pr["t"])) - Decimal(str(a)))
            else:
                row["lead"] = c - pr["t"]
            td = cands[mp].get("t_decided")
            if td is not None and cls == "correct":
                row["decided_before_evidence"] = bool(float(td) < c)
        else:
            unclaimed = [pr for pr in ps if claimed_p.get(pr["p_idx"]) is None]
            if any(pr["grade"] == HARMFUL_GRADE for pr in unclaimed):
                row["outcome"] = "harmful"
            elif any(pr["grade"] == PARTIAL_GRADE for pr in unclaimed):
                row["outcome"] = "partial"
                row["sub"] = "in_window" if any(pr["grade"] == PARTIAL_GRADE and pr["timing"] == "correct"
                                                for pr in unclaimed) else "out_of_window"
            elif any(pr["grade"] == 2 for pr in unclaimed):
                row["outcome"] = "off_target"
            else:
                row["outcome"] = "missed"
        ev_rows.append(row)
    return ev_rows


def utterance_outcomes(events: list[dict], cands: list[dict], matching: dict) -> list[dict]:
    """One row per played utterance: the event that claimed it, and whether it is redundant (matches
    an event that claimed another utterance), partial, or harmful (contradicts a reference)."""
    pairs, claim = matching["pairs"], matching["claim"]
    ev_by_id = {e["ev_id"]: e for e in events}
    claimed_p = {j: e for e, j in claim.items()}
    by_p: dict[int, list[dict]] = collections.defaultdict(list)
    for pr in pairs:
        if ev_by_id[pr["ev_id"]]["policy"] == METRIC_POLICY:
            by_p[int(pr["p_idx"])].append(pr)
    utt_rows = [{"p_idx": j, "t": float(p["t"]),
                 "t_end": (float(p["t_end"]) if p.get("t_end") is not None else None),
                 "text": p.get("text"), "n_events_in_scope": len(by_p.get(j, []))}
                for j, p in enumerate(cands)]
    partial_for: dict[int, list[str]] = collections.defaultdict(list)
    redundant_for: dict[int, list[str]] = collections.defaultdict(list)
    for pr in pairs:
        if pr["grade"] == PARTIAL_GRADE:
            partial_for[pr["p_idx"]].append(pr["ev_id"])
        if pr["grade"] is not None and pr["grade"] >= MATCH_GRADE and claimed_p.get(pr["p_idx"]) is None:
            redundant_for[pr["p_idx"]].append(pr["ev_id"])
    for u in utt_rows:
        j = u["p_idx"]
        u["harmful"] = (j not in claimed_p) and any(pr["grade"] == HARMFUL_GRADE for pr in pairs if pr["p_idx"] == j)
        u["redundant"] = (j not in claimed_p) and bool(redundant_for.get(j))
        u["redundant_for"] = redundant_for.get(j, [])
        u["partial_for"] = partial_for.get(j, [])
        u["t_in"] = cands[j].get("history_cutoff_t")
        u["gt_last_uid"] = cands[j].get("gt_last_uid")
        u["matched_ev_id"] = claimed_p.get(j)
        u["matched_policy"] = ev_by_id[claimed_p[j]]["policy"] if j in claimed_p else None
    return utt_rows


def _nec(rows: list[dict]) -> list[dict]:
    """The metric set: NECESSARY event rows (a row without a policy field is NECESSARY)."""
    return [r for r in rows if r.get("policy", METRIC_POLICY) == METRIC_POLICY]


def session_stats(sessions: dict[str, dict]) -> dict:
    """Per-session sufficient statistics (`fluid.evaluation.statistics.session_bootstrap` kinds) of the
    event metrics; the necessary events only, except Intervention Precision (both policies)."""
    from fluid.evaluation.metrics.intervention_precision import intervention_precision
    from fluid.evaluation.metrics.timely_correctness import timely_correctness
    out = {}
    for k, s in sorted(sessions.items()):
        rec = {}
        for side in SIDES:
            rs = [r for r in _nec(s["events"]) if r["side"] == side]
            rec[f"{side}_correct"] = {"num": sum(1 for r in rs if r["outcome"] == "correct"), "den": len(rs)}
            timely = timely_correctness(s["events"], side)
            rec[f"{side}_timely_correctness"] = timely
        rec["response_latency"] = {"values": [r["latency"] for r in _nec(s["events"])
                                              if r["side"] == "reactive" and r["latency"] is not None]}
        rec["intervention_precision"] = intervention_precision(s["events"], s["n_pred"])
        out[k] = rec
    return out


def invariants(sessions: dict[str, dict]) -> list[str]:
    inv = []
    for k, s in sessions.items():
        by_event = collections.defaultdict(list)
        for pair in s["pairs"]:
            if type(pair["grade"]) is int and pair["grade"] >= MATCH_GRADE:
                by_event[pair["ev_id"]].append((pair["t"], pair["p_idx"]))
        expected = {}
        used = set()
        for r in s["events"]:
            event = r["ev_id"]
            earliest = min((p for p in by_event[event] if p[1] not in used), default=None)
            if earliest is None:
                if r["matched_p_idx"] is not None or r["latency"] is not None or r["lead"] is not None:
                    inv.append(f"{k}:{event}: unexpected match or timing")
                continue
            t, idx = earliest
            expected[event] = idx
            used.add(idx)
            classification = "premature" if t < r["c"] else "correct" if t < r["D"] else "late"
            if (r["matched_p_idx"] != idx or r.get("matched_t") != t or r["outcome"] != classification
                    or (t >= r["c"]) != (r["latency"] is not None)
                    or (t < r["c"]) != (r["lead"] is not None)):
                inv.append(f"{k}:{event}: incorrect first claim or timing")
        if expected != s["claim"]:
            inv.append(f"{k}: claims disagree with reference-order assignment")
    return inv
