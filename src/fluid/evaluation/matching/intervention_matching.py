"""Evidence-grounded intervention matching (paper Section 4.1, Appendix C.4).

An intervention event is an instructor utterance whose status is necessary or optional
(`fluid.evaluation.protocol.intervention_events` builds the events with their windows).
For event n:

  candidates    the played system utterances whose audible onset lies in the matching
                window M_n = [L_n, U_n]
  admissible    a candidate decided before the reference entered the system's history:
                the last instructor utterance in its history precedes utterance n
  grading       every admissible candidate-event pair is graded once, 1 to 5, by the event
                judge of the event's side (`fluid.evaluation.judges.event`); grade >= 4 is a
                content match, grade 3 neither matches nor blocks
  claiming      events are processed in the order of the instructor utterances, optional
                events included; each claims the earliest still-unclaimed matching candidate
                by audible onset, regardless of timing; an utterance satisfies at most one event

Timing is not part of matching: whether the claimed utterance fell inside the intervention
window W_n is decided afterwards (`fluid.evaluation.metrics.intervention_correctness`).
"""
from __future__ import annotations

import collections
import json
import os

from fluid.evaluation import paths
from fluid.evaluation.judges import context as C
from fluid.evaluation.judges import event as EJ
from fluid.evaluation.judges import prompts as JP
from fluid.evaluation.judges.client import verdict_trace, VerdictCache, judge_many
from fluid.evaluation.judges.content import CREDIT
from fluid.evaluation.protocol.history_release import build_release_table

MATCH_GRADE = EJ.MATCH_GRADE          # 4: grade >= 4 is a content match
PARTIAL_GRADE = EJ.PARTIAL_GRADE      # 3
HARMFUL_GRADE = EJ.HARMFUL_GRADE      # 1

SIDES = ("reactive", "proactive")
MATCH_POLICIES = ("NECESSARY", "OPTIONAL")   # the events that take part in matching
METRIC_POLICY = "NECESSARY"                  # the events the metrics are read from
MAX_PAIRS_DEFAULT = 200                      # guard against a runaway candidate count per event
GEOMETRY_KEYS = ("rank", "M", "c", "lo")


def load_events(events_root: str, sid: str) -> list[dict]:
    out = []
    for side in ("proactive", "reactive"):
        p = os.path.join(events_root, side, f"{sid}.jsonl")
        if os.path.exists(p):
            out += [json.loads(l) for l in open(p) if l.strip()]
    for e in out:
        missing = [k for k in GEOMETRY_KEYS if k not in e]
        if missing:
            raise SystemExit(f"{sid} {e.get('ev_id')}: event lacks {missing} — rebuild the events "
                             "(fluid.evaluation.protocol.intervention_events) under this protocol")
    out.sort(key=lambda e: (float(e["ref"]["t0"]), e["ev_id"]))      # reference order, both sides
    return out


def load_release_table(release_root: str | None, sid: str, sess: dict) -> tuple[dict, str]:
    """The session's GT release table: the stored copy next to the events when present, else built from the bench."""
    p = os.path.join(release_root, f"{sid}.json") if release_root else None
    if p and os.path.exists(p):
        return json.load(open(p)), "events"
    return build_release_table(sess), "built_in_memory"


def within_matching_window(ev: dict, t: float) -> bool:
    L, U = float(ev["M"][0]), float(ev["M"][1])
    return L <= t <= U


def within_intervention_window(ev: dict, t: float) -> bool:
    return float(ev["c"]) <= t < float(ev["D"])


def timing_class(ev: dict, t: float) -> tuple[str, str | None]:
    """(premature | correct | late, sub) of an audible time on this event's windows."""
    c, a = float(ev["c"]), float(ev["a"])
    if t < c:
        if ev["side"] == "proactive":
            return "premature", "pre_sign"
        return "premature", "overlap"
    if within_intervention_window(ev, t):
        if ev["side"] == "proactive" and t < a:
            return "correct", "early"
        return "correct", "in_window"
    return "late", None


class Judge:
    """Two verdict caches (one per side / prompt); grades through the side's prompt."""

    def __init__(self, client, tag: str):
        self.client = client
        self.tag = tag
        self.cache_path = {s: paths.judge_cache_path(EJ.ROLE_BY_SIDE[s], tag, JP.cache_tag(EJ.PROMPT_NAME_BY_SIDE[s]))
                           for s in SIDES}
        self.cache = {s: VerdictCache(p) for s, p in self.cache_path.items()}
        self.stats = {"new": 0, "cached": 0, "ungraded": 0}

    def grade(self, side: str, user_text: str, ref: str, cand: str):
        g, reason, hit = EJ.judge_one(self.client, self.cache[side], side, user_text, ref=ref, cand=cand)
        self.stats["cached" if hit else "new"] += 1
        if g == "ungraded":
            self.stats["ungraded"] += 1
        return g, reason


def first_claim(events: list[dict], pairs_by_ev: dict[str, list[dict]]) -> dict[str, int]:
    """Reference-order first-qualifying claim: {ev_id: p_idx}."""
    claimed_p: set[int] = set()
    claim: dict[str, int] = {}
    for ev in events:                                    # already in (ref t0, ev_id) order
        ok = sorted((pr for pr in pairs_by_ev.get(ev["ev_id"], [])
                     if isinstance(pr["grade"], int) and pr["grade"] >= MATCH_GRADE
                     and pr["p_idx"] not in claimed_p),
                    key=lambda pr: (pr["t"], pr["p_idx"]))
        if ok:
            claim[ev["ev_id"]] = ok[0]["p_idx"]
            claimed_p.add(ok[0]["p_idx"])
    return claim


def match_session(sess: dict, events: list[dict], cands: list[dict],
                  utts: list[dict], actions: list[dict], table: dict, knowledge_text: str,
                  judge, max_pairs: int = MAX_PAIRS_DEFAULT) -> dict:
    """Grade every admissible candidate-event pair of one session and let the events claim.

    `events` are the session's necessary and optional intervention events in instructor-utterance
    order; `cands` the played system utterances by audible onset. Returns the graded pairs, the
    claim {ev_id: candidate index}, and the per-event count of candidates that fell in the
    matching window but had already seen the reference (not admissible)."""
    rows = C.dialogue_rows(utts)
    obs = C.observed_rows(actions)
    rel = C.ReleaseIndex(table)
    bad_pol = [(e["ev_id"], e.get("policy")) for e in events if e.get("policy") not in MATCH_POLICIES]
    if bad_pol:
        raise SystemExit(f"{sess['task']}/{sess['sid']}: events outside the matching policies {MATCH_POLICIES}: "
                         f"{bad_pol[:3]} (EXCLUDED / UNCLEAR rows never enter the judge or the claim pool)")

    # 1. admissible pairs + judge inputs
    jobs, pairs, n_seen_excluded, t_in_src = [], [], collections.Counter(), collections.Counter()
    for ev in events:
        ref_uids = {int(m["uid"]) for m in ev["ref"]["members"]}
        ev_uids = {int(u["uid"]) for u in (ev.get("user_utt") or [])}
        ev_ctx = C.reference_context(rows, float(ev["ref"]["t0"]), exclude_uids=ref_uids,
                                     event_uids=ev_uids, event_obs=ev.get("evidence") or [])
        scope = []
        for j, p in enumerate(cands):
            if not within_matching_window(ev, p["t"]):
                continue
            if rel.seen(p.get("gt_last_uid"), int(ev["rank"])):
                n_seen_excluded[ev["ev_id"]] += 1
                continue
            scope.append(j)
        if len(scope) > max_pairs:
            raise SystemExit(f"{sess['task']}/{sess['sid']} {ev['ev_id']}: {len(scope)} candidates in M_n > "
                             f"--max-pairs-per-event {max_pairs} (protocol has no cap; raise the guard)")
        for j in scope:
            p = cands[j]
            cc = C.candidate_context(rows, obs, p, rel, event_uids=ev_uids,
                                     event_obs=ev.get("evidence") or [], ref_uids=ref_uids)
            t_in_src[cc["t_in_source"]] += 1
            user_text = C.build_event_input(knowledge_text, ev_ctx, ev, cc["lines"], p["text"])
            jobs.append((ev, j, user_text, cc))
    # identical judge inputs (same side + same text) are graded once per batch and share the verdict
    verdicts = judge_many(lambda job: judge.grade(job[0]["side"], job[2], job[0]["ref"]["text"], cands[job[1]]["text"]), jobs,
                          key=lambda job: (job[0]["side"], job[2]))
    for (ev, j, user_text, cc), (g, reason) in zip(jobs, verdicts):
        p = cands[j]
        cls, sub = timing_class(ev, p["t"])
        gi = g if isinstance(g, int) else None
        pairs.append({**verdict_trace(EJ.PROMPT_NAME_BY_SIDE[ev["side"]], user_text),
                      "ev_id": ev["ev_id"], "side": ev["side"], "policy": ev["policy"], "p_idx": j,
                      "t": p["t"], "t_in": cc["t_in"], "t_in_source": cc["t_in_source"],
                      "gt_last_uid": p.get("gt_last_uid"), "timing": cls, "sub": sub,
                      "legal": within_intervention_window(ev, p["t"]),
                      "event_in_candidate_context": any(s.startswith("[EVENT]") for s in cc["lines"]),
                      "grade": gi, "credit": (CREDIT[gi] if gi is not None else 0.0), "reason": reason,
                      "cand_text": p["text"]})
    by_ev: dict[str, list[dict]] = collections.defaultdict(list)
    for pr in pairs:
        by_ev[pr["ev_id"]].append(pr)

    # 2. reference-order first claim (both sides, one candidate at most one event)
    claim = first_claim(events, by_ev)
    return {"pairs": pairs, "claim": claim, "n_seen_excluded": dict(n_seen_excluded),
            "t_in_source": dict(t_in_src), "release_table_sha256": table.get("sha256")}
