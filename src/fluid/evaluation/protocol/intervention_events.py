#!/usr/bin/env python3
"""Intervention events and their windows (paper Section 3.3, Appendix B.4-B.5, C.4).

    fluid eval build-events [--dataset wtag|holoassist]

An intervention event is an instructor utterance of the test set whose intervention status is
necessary or optional. This module builds, per session, the events with their timing points
and windows, the teacher-forced release table and the user speech intervals, and stores them
under $FLUID_RESULTS_ROOT/events/<dataset>-<fingerprint>/ for every scorer to read.

  side          trigger source USER_ACTION_STATE -> proactive; USER_UTTERANCE / MIXED -> reactive;
                NONE_FOUND / INSTRUCTOR_SELF -> no event
  membership    necessary and optional rows are events (one matching pool); excluded and unclear
                rows never are; the metrics are read from the necessary events
  primary_type  the first of TYPE_PRIORITY among the row's trigger types ("OTHER" otherwise)
  proactive     a = t_evid (evidence onset); s0 = t_early (earliest sign; t_evid when absent or
                later); D = t_latest (latest useful time); intervention window W = [s0, D)
  reactive      a = t_usr (end of the triggering user turn); u0 = start of that turn;
                D = t_latest; W = [a, D); one row = one event except the hand-reviewed MERGE_LIST
                groups (two instructor rows answering one user turn)
  matching      M = [L, U]: L = u0 (reactive) | min(end of the previous instructor utterance, s0)
  window        (proactive); U = max(D, min(start of the next instructor utterance, opening of
                the next necessary event))                                     (Eqs. 4-5)
  evidence      linked user turns / actions resolved by id against the session's annotation

Event fields keep the annotation's short names (a, s0, u0, c = opening of W, D, M, lo).

Outputs under events/<key>/ (key = fluid.evaluation.protocol.intervention_events.events_key):
  evidence_events/{proactive,reactive}/<session_id>.jsonl   one event per line
  release_tables/<session_id>.json                          fluid.evaluation.protocol.history_release
  user_timeline/<session_id>.json                           the user speech intervals (Speech Overlap Ratio)
  evidence_events/_manifest.json                            schema, counts, exclusions, per-file sha256
"""
from __future__ import annotations

import argparse
import collections
import re
import json
import os
import sys


from fluid.evaluation.protocol.history_release import MERGE_LIST, build_release_table, check_table, write_table   # noqa: E402
from fluid.data.loader import load_actions, load_triggers, load_utterances, test_sessions   # noqa: E402
from fluid.evaluation import paths                                    # noqa: E402
from fluid.data.fingerprint import dataset_fingerprint
from fluid.utils.io import sha256_jsonable                 # noqa: E402

SCHEMA_VERSION = "evidence-events/3"   # NECESSARY and OPTIONAL rows are events (one matching pool)
EVENTS_DIRNAME = "evidence_events"
RELEASE_DIRNAME = "release_tables"
USER_DIRNAME = "user_timeline"
BRACKET_RE = re.compile(r"^\s*[\(\[].*[\)\]]\s*$")   # pure bracketed non-speech: "(laugh)"
TOL = 1e-6
ANCHOR_TOL = 0.06        # |t_last_user_end - linked user turn end| above this -> flag

REACTIVE_SOURCES = ("USER_UTTERANCE", "MIXED")
PROACTIVE_SOURCES = ("USER_ACTION_STATE",)
SCORED_POLICIES = ("NECESSARY", "OPTIONAL")

CONTRACT = {
    "reactive_sources": list(REACTIVE_SOURCES), "proactive_sources": list(PROACTIVE_SOURCES),
    "never": ["NONE_FOUND", "INSTRUCTOR_SELF"], "main_policy": "NECESSARY",
    # NECESSARY and OPTIONAL rows form ONE claim pool for the event judge + one-to-one first-qualifying
    # matching (instructor order, no policy priority); the metrics are then read from the NECESSARY
    # events only. EXCLUDED / UNCLEAR rows are never events and get no fabricated window.
    "matching_policies": list(SCORED_POLICIES), "metric_policy": "NECESSARY",
    "never_matched_policies": ["EXCLUDED", "UNCLEAR"],
    "license_policies": list(SCORED_POLICIES),
    "merge_list": {k: list(v) for k, v in MERGE_LIST.items()},
    "unit": "one trigger row = one event; MERGE_LIST groups = one event",
    "spec": "docs/evaluation.md",
}


from fluid.utils.io import sha256_file, utc_now


# primary trigger type of an event: visual types before dialogue types
TYPE_PRIORITY = ("ERROR", "VISIBILITY", "UNCLEAR_STATE", "STUCK", "STEP_DONE",
                 "RECOVERY", "PROGRESS_OK", "USER_QUERY", "USER_REPORT", "DIALOG_OTHER")


def primary_type(types: list[str]) -> str:
    for t in TYPE_PRIORITY:
        if t in types:
            return t
    return "OTHER"


def side_of(source: str) -> str | None:
    if source in PROACTIVE_SOURCES:
        return "proactive"
    if source in REACTIVE_SOURCES:
        return "reactive"
    return None


def _f(v):
    return None if v is None else float(v)


def resolve_evidence(events: list[dict], by_uid: dict, by_aid: dict, census) -> tuple[list[dict], list[dict]]:
    """-> (user turns, action/state evidence) resolved against the current rows."""
    users, acts = [], []
    for e in events or []:
        eid = str(e.get("id") or "")
        kind = e.get("kind")
        if kind == "user_utterance" or eid.startswith("u:"):
            uid = int(eid[2:]) if eid.startswith("u:") else None
            u = by_uid.get(uid)
            if u is None:
                census["evidence_user_uid_missing"] += 1
                continue
            users.append({"uid": u["uid"], "t0": float(u["t0"]), "t1": float(u["t1"]),
                          "intent": u.get("intent"), "text": (u.get("text") or "").strip()})
        elif kind == "instructor_utterance" or eid.startswith("i:"):
            census["evidence_instructor_utterance_link"] += 1     # never evidence for the judge
        elif eid.startswith(("a:", "s:")):
            aid = int(eid[2:])
            a = by_aid.get(aid)
            if a is None:
                census["evidence_aid_missing"] += 1
                continue
            row = {"id": eid, "aid": aid, "kind": a["kind"], "t0": float(a["t0"]), "t1": float(a["t1"]),
                   "description": (a.get("description") or "").strip()}
            if a["kind"] == "state_event":
                row["state_label"] = a.get("state_label")
            else:
                # eval-only stratification fields (the judge never sees them)
                row["meta"] = {"validity": a.get("validity"), "task_effects": a.get("task_effects"),
                               "verb": a.get("verb")}
            acts.append(row)
        else:
            census[f"evidence_unknown_kind:{kind}"] += 1
    users.sort(key=lambda x: x["t0"])
    acts.sort(key=lambda x: x["t0"])
    return users, acts


def _ref_of(u: dict) -> dict:
    return {"uid": u["uid"], "idx": u.get("idx"), "t0": float(u["t0"]), "t1": float(u["t1"]),
            "intent": u.get("intent"), "text": (u.get("text") or "").strip()}


def proactive_event(row: dict, u: dict, users: list, acts: list, census) -> dict | None:
    a = _f(row.get("evidence_onset"))
    D = _f(row.get("t_latest_useful"))
    if a is None or D is None:
        census["proactive_missing_anchor_or_deadline"] += 1
        return None
    flags = []
    s0 = _f(row.get("t_early_start"))
    if s0 is None or s0 > a + TOL:
        flags.append("early_start_missing_or_after_onset" if s0 is not None else "early_start_null")
        s0 = a
    if abs(s0 - a) <= TOL:
        flags.append("early_start_eq_onset")
    if D <= s0 + TOL:
        flags.append("degenerate_window")
    elif D <= a + TOL:
        flags.append("deadline_before_onset")
    if float(u["t0"]) < a - TOL:
        flags.append("ref_before_onset")
    types = list(row.get("types") or [])
    return {"sid": None, "task": None, "side": "proactive", "policy": row["policy"],
            "source": row["source"], "rids": [row["rid"]], "uids": [row["uid"]],
            "primary_type": primary_type(types), "types_all": types,
            "a": a, "s0": s0, "D": D, "u0": None,
            "legal": [s0, D], "judge_lo": s0,
            "timestamp_field": "evidence_onset",
            "ref": {**_ref_of(u), "members": [_ref_of(u)]},
            "user_utt": users or None, "evidence": acts, "flags": flags,
            "wait": row.get("wait")}


def reactive_event(rows: list[dict], by_uid: dict, users_all: list, acts_all: list, census) -> dict | None:
    """One reactive event from one row (or the MERGE_LIST members)."""
    members = sorted(rows, key=lambda r: float(by_uid[r["uid"]]["t0"]))
    first = members[0]
    flags = []
    a = _f(first.get("t_last_user_end"))
    field = "t_last_user_end"
    if a is None and first["source"] == "MIXED" and first.get("evidence_onset") is not None:
        a, field = _f(first["evidence_onset"]), "evidence_onset"
        flags.append("mixed_onset_from_evidence")
    if a is None:
        census["reactive_missing_anchor"] += 1
        return None
    Ds = [_f(r.get("t_latest_useful")) for r in members]
    if any(d is None for d in Ds):
        census["reactive_missing_deadline"] += 1
        return None
    D = max(Ds)
    if len(members) > 1:
        flags.append("merged")
        for r in members[1:]:
            b = _f(r.get("t_last_user_end"))
            if b is not None and abs(b - a) > ANCHOR_TOL:
                flags.append("merged_anchor_mismatch")
    # de-duplicate linked user turns across members
    seen, users = set(), []
    for x in users_all:
        if x["uid"] not in seen:
            seen.add(x["uid"]); users.append(x)
    users.sort(key=lambda x: x["t0"])
    if users:
        u0 = min(x["t0"] for x in users)
        if abs(max(x["t1"] for x in users) - a) > ANCHOR_TOL:
            flags.append("anchor_ne_user_turn_end")
    else:
        u0 = a
        flags.append("no_linked_user_turn")
    if u0 > a + TOL:
        flags.append("user_turn_after_anchor")
        u0 = a
    if D <= a + TOL:
        flags.append("degenerate_window")
    refs = [_ref_of(by_uid[r["uid"]]) for r in members]
    if refs[0]["t0"] < a - TOL:
        flags.append("ref_before_onset")
    types: list[str] = []
    for r in members:
        for t in r.get("types") or []:
            if t not in types:
                types.append(t)
    sources = sorted({r["source"] for r in members})
    return {"sid": None, "task": None, "side": "reactive", "policy": first["policy"],
            "source": ("MIXED" if "MIXED" in sources else sources[0]), "sources": sources,
            "rids": [r["rid"] for r in members], "uids": [r["uid"] for r in members],
            "primary_type": primary_type(types), "types_all": types,
            "a": a, "s0": None, "D": D, "u0": u0,
            "legal": [a, D], "judge_lo": u0,
            "timestamp_field": field,
            "ref": {**refs[0], "text": " … ".join(r["text"] for r in refs), "members": refs},
            "user_utt": users or None, "evidence": acts_all, "flags": flags,
            "member_deadlines": [d for d in Ds]}


def build_session(sess: dict, census) -> tuple[list[dict], list[dict], list[dict], dict]:
    """-> (proactive NEC events, reactive NEC events, licensed windows, per-session census)."""
    sid, task = sess["sid"], sess["task"]
    utts = load_utterances(sess)
    by_uid = {u["uid"]: u for u in utts}
    by_aid = {a["aid"]: a for a in load_actions(sess)}
    rows = load_triggers(sess)
    local = collections.Counter()
    pro, rea, windows = [], [], []
    merge_members = set(MERGE_LIST.get(sid, ()))
    merge_seen: dict[str, list] = collections.defaultdict(list)
    for r in rows:
        u = by_uid.get(r["uid"])
        if u is None:
            census["excluded:uid_not_in_utterances"] += 1; continue
        if u.get("speaker") != "instructor":
            census["excluded:target_is_user_utterance"] += 1
            census[f"excluded:target_is_user_utterance:{side_of(r.get('source'))}/{r.get('policy')}"] += 1
            continue
        side = side_of(r.get("source"))
        pol = r.get("policy")
        if side is None:
            census[f"excluded:source={r.get('source')}/policy={pol}"] += 1; continue
        if pol not in SCORED_POLICIES:
            census[f"excluded:{side}/policy={pol}"] += 1; continue
        users, acts = resolve_evidence(r.get("events"), by_uid, by_aid, census)
        if side == "proactive":
            ev = proactive_event(r, u, users, acts, census)
            if ev is None:
                continue
            ev["sid"], ev["task"] = sid, task
            windows.append({"rids": ev["rids"], "side": side, "policy": pol,
                            "lo": ev["legal"][0], "hi": ev["legal"][1]})
            pro.append(ev)                       # NECESSARY and OPTIONAL alike (unified pool)
            if pol != "NECESSARY":
                local["optional_proactive"] += 1
            continue
        # reactive
        if pol == "NECESSARY" and r["rid"] in merge_members:
            merge_seen[MERGE_LIST[sid][0]].append((r, users, acts))
            continue
        ev = reactive_event([r], by_uid, users, acts, census)
        if ev is None:
            continue
        ev["sid"], ev["task"] = sid, task
        windows.append({"rids": ev["rids"], "side": side, "policy": pol,
                        "lo": ev["judge_lo"], "hi": ev["legal"][1]})
        rea.append(ev)                           # NECESSARY and OPTIONAL alike (unified pool)
        if pol != "NECESSARY":
            local["optional_reactive"] += 1
    # MERGE_LIST groups
    if sid in MERGE_LIST:
        pair = MERGE_LIST[sid]
        got = merge_seen.get(pair[0], [])
        rids = sorted(x[0]["rid"] for x in got)
        if rids != sorted(pair):
            raise SystemExit(f"{sid}: MERGE_LIST {pair} not found as NECESSARY reactive rows (got {rids})")
        uid_sets = [frozenset(x["uid"] for x in users) for _, users, _ in got]
        if len(set(uid_sets)) != 1:
            raise SystemExit(f"{sid}: MERGE_LIST {pair} members link different user turns {uid_sets}")
        users_all = [x for _, users, _ in got for x in users]
        acts_all = []
        for _, _, acts in got:
            for a in acts:
                if a["id"] not in {b["id"] for b in acts_all}:
                    acts_all.append(a)
        ev = reactive_event([x[0] for x in got], by_uid, users_all, acts_all, census)
        if ev is None:
            raise SystemExit(f"{sid}: MERGE_LIST {pair} could not be built")
        ev["sid"], ev["task"] = sid, task
        windows.append({"rids": ev["rids"], "side": "reactive", "policy": "NECESSARY",
                        "lo": ev["judge_lo"], "hi": ev["legal"][1]})
        rea.append(ev)
        local["merged_groups"] += 1
    pro.sort(key=lambda e: (e["a"], e["rids"][0]))
    rea.sort(key=lambda e: (e["a"], e["rids"][0]))
    # ev_id: NECESSARY events are numbered P / R over the NECESSARY rows only; OPTIONAL events are
    # numbered apart (OP / OR) so no NECESSARY id depends on the policy set
    for side_rows, tag in ((pro, "P"), (rea, "R")):
        for pol, pref in (("NECESSARY", tag), ("OPTIONAL", "O" + tag)):
            for i, e in enumerate([e for e in side_rows if e["policy"] == pol], 1):
                e["ev_id"] = f"{sid}_{pref}{i:04d}"
    for e in pro + rea:
        for fl in e["flags"]:
            census[f"flag:{e['side']}:{fl}"] += 1
    windows.sort(key=lambda w: (w["lo"], w["hi"]))
    local["proactive"] = sum(1 for e in pro if e["policy"] == "NECESSARY")
    local["reactive"] = sum(1 for e in rea if e["policy"] == "NECESSARY")
    local["scored_events"] = len(pro) + len(rea)
    local["windows"] = len(windows)
    return pro, rea, windows, dict(local)


def attach_geometry(events: list[dict], table: dict, duration: float) -> None:
    """Per-event GT-release rank / release time, reference-stream neighbours and
    the matching window M_n = [L_n, U_n], in place:
        rank     k of the event's first reference row in the release table
        R        its release_t (max(t1, D), cumulative monotone)
        t1_prev  end of the previous instructor row (0 for the first row)
        t0_next  start of the next instructor row (session duration for the last)
        lo_next  lo of the next NECESSARY event of the session, either side (duration if none)
        lo / c   event opening (u0 | s0) / legal start (a | s0)
        M        [L, U]: L = u0 (reactive) | min(t1_prev, s0) (proactive); U = max(D, min(t0_next, lo_next))
    """
    rows = table["rows"]
    rank = {int(r["uid"]): int(r["k"]) for r in rows}
    ordered = sorted(events, key=lambda e: (float(e["ref"]["t0"]), e["ev_id"]))
    for i, e in enumerate(ordered):
        members = e["ref"]["members"]
        ks = [rank[int(m["uid"])] for m in members]
        k_first, k_last = min(ks), max(ks)
        e["rank"], e["R"] = k_first, float(rows[k_first]["release_t"])
        e["t1_prev"] = float(rows[k_first - 1]["t1"]) if k_first > 0 else 0.0
        e["t0_next"] = float(rows[k_last + 1]["t0"]) if k_last + 1 < len(rows) else float(duration)
        def _lo(x):
            return float(x["s0"] if x["side"] == "proactive" else x["u0"])
        # lo_next = the next NECESSARY event; OPTIONAL events get the same rule.
        nxt_nec = next((x for x in ordered[i + 1:] if x["policy"] == "NECESSARY"), None)
        e["lo_next"] = _lo(nxt_nec) if nxt_nec else float(duration)
        lo = _lo(e)
        L = min(e["t1_prev"], lo) if e["side"] == "proactive" else lo
        U = max(float(e["D"]), min(e["t0_next"], e["lo_next"]))
        e["lo"], e["c"] = lo, float(e["legal"][0])
        e["M"] = [L, U]


def user_timeline(utts: list[dict]) -> dict:
    """The frozen user timeline U of a session: speaker == user rows, dropping empty
    text, pure-bracket non-speech ("(laugh)") and non-positive durations; overlapping
    user rows are kept as separate rows. Shared by every system as the speech-overlap
    denominator."""
    rows, dropped = [], collections.Counter()
    for u in utts:
        if u.get("speaker") != "user":
            continue
        txt = (u.get("text") or "").strip()
        if not txt:
            dropped["empty_text"] += 1; continue
        if BRACKET_RE.match(txt):
            dropped["bracket_nonspeech"] += 1; continue
        t0, t1 = float(u["t0"]), float(u["t1"])
        if t1 <= t0 + TOL:
            dropped["nonpositive_duration"] += 1; continue
        rows.append({"uid": int(u["uid"]), "idx": u.get("idx"), "t0": t0, "t1": t1, "text": txt})
    rows.sort(key=lambda r: (r["t0"], r["t1"]))
    union = 0.0
    cur = None
    for r in rows:
        if cur is None or r["t0"] > cur[1]:
            if cur is not None:
                union += cur[1] - cur[0]
            cur = [r["t0"], r["t1"]]
        else:
            cur[1] = max(cur[1], r["t1"])
    if cur is not None:
        union += cur[1] - cur[0]
    return {"rows": rows, "n_rows": len(rows), "dropped": dict(dropped), "union_dur_s": union}


def dump_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def dump(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")


def events_key(dataset: str) -> str:
    identity = [dataset_fingerprint(dataset), SCHEMA_VERSION, CONTRACT, paths.PROTOCOL_VERSION]
    return f"{dataset}-{sha256_jsonable(identity)[:24]}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fluid eval build-events", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None,
                    help="events root; files go under <out>/<key>/ (default $FLUID_RESULTS_ROOT/events)")
    ap.add_argument("--dataset", default="wtag", choices=["wtag", "holoassist"],
                    help="which dataset lane's test sessions to build")
    ap.add_argument("--self-test", action="store_true",
                    help="build in memory only; assert MERGE_LIST and the M_n geometry")
    args = ap.parse_args(argv)
    return build(args.dataset, args.out, args.self_test)


def build(dataset, out, self_test=False):

    key = events_key(dataset)
    digest = dataset_fingerprint(dataset)
    root = os.path.join(out or paths.results_path("events"), key)
    ev_root = os.path.join(root, EVENTS_DIRNAME)
    rel_root = os.path.join(root, RELEASE_DIRNAME)
    usr_root = os.path.join(root, USER_DIRNAME)
    if not self_test:
        for d in (os.path.join(ev_root, "proactive"), os.path.join(ev_root, "reactive"), rel_root, usr_root):
            os.makedirs(d, exist_ok=True)

    census: collections.Counter = collections.Counter()
    per_session, files = {}, {}
    tot_pro = tot_rea = tot_win = 0
    geom_bad = []
    tot_user = tot_user_dur = 0.0
    for s in test_sessions(dataset=dataset):
        pro, rea, windows, local = build_session(s, census)
        sid = s["sid"]
        ut = user_timeline(load_utterances(s))
        local["user_rows"], local["user_union_dur_s"] = ut["n_rows"], ut["union_dur_s"]
        for k, v in ut["dropped"].items():
            census[f"user_timeline_dropped:{k}"] += v
        tot_user += ut["n_rows"]; tot_user_dur += ut["union_dur_s"]
        table = build_release_table(s)
        bad = check_table(table)
        if bad:
            raise SystemExit(f"{sid}: release table invariants: {bad[:3]}")
        attach_geometry(pro + rea, table, float(s["duration_s"]))
        for e in pro + rea:
            L, U = e["M"]
            if not (L <= e["lo"] + TOL and U >= float(e["D"]) - TOL and L <= e["c"] + TOL):
                geom_bad.append((sid, e["ev_id"], e["M"], e["lo"], e["D"]))
        local["release_rows"] = table["n_rows"]
        per_session[sid] = local
        tot_pro += local["proactive"]; tot_rea += local["reactive"]; tot_win += len(windows)
        if self_test:
            continue
        pp = os.path.join(ev_root, "proactive", f"{sid}.jsonl")
        rp = os.path.join(ev_root, "reactive", f"{sid}.jsonl")
        dump_jsonl(pp, pro); dump_jsonl(rp, rea)
        tp = write_table(table, rel_root, f"{sid}.json")
        up = os.path.join(usr_root, f"{sid}.json")
        dump(up, {"sid": sid, "task": s["task"], "schema": SCHEMA_VERSION, "dataset": dataset,
                  "events_key": key, "rule": "speaker == user; drop empty text, pure-bracket non-speech, "
                  "non-positive duration; overlapping rows kept", **ut})
        for p in (pp, rp, tp, up):
            files[os.path.relpath(p, root)] = sha256_file(p)
    if geom_bad:
        raise SystemExit(f"matching-window geometry violated for {len(geom_bad)} events, e.g. {geom_bad[:3]}")

    counts = {"proactive_events": tot_pro, "reactive_events": tot_rea, "licensed_windows": tot_win,
              "user_timeline_rows": int(tot_user), "user_timeline_union_min": round(tot_user_dur / 60.0, 2),
              "merged_groups": sum(l.get("merged_groups", 0) for l in per_session.values()),
              "optional_proactive": sum(l.get("optional_proactive", 0) for l in per_session.values()),
              "optional_reactive": sum(l.get("optional_reactive", 0) for l in per_session.values()),
              "scored_events": sum(l.get("scored_events", 0) for l in per_session.values()),
              "note": "proactive_events / reactive_events = NECESSARY (the metric set); optional_* = OPTIONAL events "
                      "in the same matching pool (evidence-events/3); EXCLUDED / UNCLEAR never events"}
    print(f"dataset {dataset} events key {key}\ncounts {json.dumps(counts)}")
    for k, v in sorted(census.items()):
        print(f"  {k:60s} {v}")

    if self_test:
        print("build_evidence_events self-test OK (geometry checked on every event)")
        return 0
    dump(os.path.join(ev_root, "_manifest.json"), {
        "schema": SCHEMA_VERSION, "dataset": dataset, "events_key": key, "dataset_fingerprint": digest,
        "utc": utc_now(), "contract": CONTRACT,
        "geometry": {"M": "L = u0 (reactive) | min(t1_prev, s0) (proactive); U = max(D, min(t0_next, lo_next))",
                     "rank": "k of the first reference row in release_tables/<sid>.json (gt_release.build_release_table)"},
        "counts": counts, "n_per_session": per_session,
        "exclusions_and_flags": dict(sorted(census.items())),
        "files": files, "builder": "fluid.evaluation.protocol.intervention_events"})
    print(f"out {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
