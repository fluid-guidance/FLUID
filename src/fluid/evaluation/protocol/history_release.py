"""GT instructor-history release table (the deadline law).

One rule, shared by every teacher-forced system (ProAssist, JoyAI, VideoLLM-online,
Gemini Live):

    release_t(n) = max( t1_n , D_n )        D_n = t_latest_useful of the intervention
                                            opportunity the instructor's n-th utterance answers

The instructor's n-th utterance enters the model's history once it has been spoken (t1_n)
and the intervention opportunity it answers has closed (its annotated deadline D_n). Rows
without a scored window (EXCLUDED / NONE_FOUND / INSTRUCTOR_SELF trigger rows) release at
t1. Hand-merged events (MERGE_LIST: two rows = one answer to one
user turn) release together at max(t1 of the last member, merged D). Release times are
non-decreasing in transcript order (cumulative max), so the history order always equals
the transcript order. Every row gets a release time: a row whose release falls after the
session ends is simply never seen by any later decision.

A decision can see an instructor row only after release. At t = D the intervention
window is already closed and a row released at D is still unavailable.
Frame sampling, queueing and session reconstruction may delay visibility. Every
voiced output records the last instructor row actually present in the input
when it was decided (`gt_last_uid`, `gt_last_release_t`) and the run records
`release_table_sha256`.
"""
from __future__ import annotations

import hashlib
import json
import os

RELEASE_LAW = "deadline"
PROTOCOL_VERSION = "gt-release/2"
SCORED_POLICIES = ("NECESSARY", "OPTIONAL")
WINDOW_SOURCES = ("USER_UTTERANCE", "USER_ACTION_STATE", "MIXED")
EPS = 1e-9


# Hand-reviewed merges: two instructor rows that are ONE
# answer to the same user turn. Nothing else is ever merged.
MERGE_LIST: dict[str, tuple[str, str]] = {
    "T35": ("T35_R0011", "T35_R0012"),
    "T55b": ("T55b_R0031", "T55b_RH0000"),
    "T40": ("T40_R0026", "T40_R0027"),
}


def instructor_rows(sess: dict) -> list[dict]:
    """Instructor utterances with text, in transcript order (t0, t1, uid)."""
    from fluid.data.loader import load_utterances
    rows = [u for u in load_utterances(sess)
            if u.get("speaker") == "instructor" and (u.get("text") or "").strip()]
    rows.sort(key=lambda u: (float(u["t0"]), float(u["t1"]), int(u["uid"])))
    return rows


def deadlines(sess: dict, rows: list[dict]) -> tuple[dict[int, float], list[dict]]:
    """{uid: D} for instructor rows that own a scored window (max over their
    NECESSARY / OPTIONAL trigger rows); MERGE_LIST members share
    max(t1 of the last member, max member D). Returns (D by uid, merge groups)."""
    from fluid.data.loader import load_triggers
    t1_by_uid = {int(u["uid"]): float(u["t1"]) for u in rows}
    D: dict[int, float] = {}
    uid_by_rid: dict[str, int] = {}
    for r in load_triggers(sess):
        if (r.get("policy") in SCORED_POLICIES and r.get("source") in WINDOW_SOURCES
                and r.get("t_latest_useful") is not None and int(r["uid"]) in t1_by_uid):
            uid = int(r["uid"])
            D[uid] = max(D.get(uid, float("-inf")), float(r["t_latest_useful"]))
            if r.get("rid"):
                uid_by_rid[str(r["rid"])] = uid
    groups = []
    ml = MERGE_LIST
    sid = sess["sid"]
    for rids in ([ml[sid]] if sid in ml else []):
        uids = [uid_by_rid[x] for x in rids if x in uid_by_rid]
        if len(uids) < 2:
            continue
        d_event = max(D[u] for u in uids)
        t1_last = max(t1_by_uid[u] for u in uids)
        shared = max(t1_last, d_event)
        for u in uids:
            D[u] = shared
        groups.append({"rids": list(rids), "uids": uids, "D_event": d_event,
                       "t1_last": t1_last, "release_t": shared})
    return D, groups


def build_release_table(sess: dict) -> dict:
    rows = instructor_rows(sess)
    D, groups = deadlines(sess, rows)
    merged_uids = {u for g in groups for u in g["uids"]}
    out = []
    prev = float("-inf")
    n_monotone = n_no_window = n_deadline_bound = n_t1_bound = 0
    for i, u in enumerate(rows):
        uid, t0, t1 = int(u["uid"]), float(u["t0"]), float(u["t1"])
        d = D.get(uid)
        if d is None:
            own = t1
            n_no_window += 1
        else:
            own = max(t1, d)
            if d > t1:
                n_deadline_bound += 1
            else:
                n_t1_bound += 1
        rel = own
        if rel < prev:                 # history order == transcript order
            rel = prev
            n_monotone += 1
        prev = rel
        out.append({"k": i, "uid": uid, "idx": u.get("idx"), "t0": t0,
                    "t1": t1, "D": (d if d is not None else None),
                    "own_release_t": own, "release_t": rel,
                    "merged": uid in merged_uids, "text": (u.get("text") or "").strip()})
    utt_p = sess["files"]["utterances"]
    trg_p = sess["files"].get("triggers")
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if p and os.path.exists(p) else None  # noqa: E731
    table = {"law": RELEASE_LAW, "version": PROTOCOL_VERSION,
             "rule": "release_t = max(t1, D); rows without a scored window = t1; MERGE_LIST "
                     "members share max(t1_last, D_event); cumulative max; every row released",
             "boundary": "a decision at t sees a row iff release_t < t (strict)",
             "gt_source_path": utt_p, "gt_source_sha256": sha(utt_p),
             "gt_triggers_path": trg_p, "gt_triggers_sha256": sha(trg_p),
             "n_rows": len(out), "n_no_window": n_no_window, "n_deadline_bound": n_deadline_bound,
             "n_t1_bound": n_t1_bound, "n_monotone_guard": n_monotone,
             "merge_groups": groups, "rows": out}
    table["sha256"] = table_sha256(table)
    return table


def table_sha256(table: dict) -> str:
    key = [(r["uid"], r["t0"], r["t1"], r["D"], r["release_t"]) for r in table["rows"]]
    return hashlib.sha256(json.dumps([table["law"], table["version"], key]).encode()).hexdigest()


def released_rows(table: dict, t: float) -> list[dict]:
    """Rows in the history of a decision made at time t: release_t < t (strict)."""
    return [r for r in table["rows"] if r["release_t"] < t]


def last_released(table: dict, t: float) -> dict | None:
    rel = released_rows(table, t)
    return rel[-1] if rel else None


def provenance(row: dict | None) -> dict:
    """The two output-side fields every driver records at decision time."""
    if row is None:
        return {"gt_last_uid": None, "gt_last_release_t": None}
    return {"gt_last_uid": row["uid"], "gt_last_release_t": row["release_t"]}


def history_meta(table: dict) -> dict:
    """run_params / run_config block (identical wording for every system)."""
    return {"release_law": RELEASE_LAW, "release_protocol_version": PROTOCOL_VERSION,
            "release_rule": "instructor utterance n enters the history at release_t(n) = max(t1_n, D_n), "
                            "D_n = t_latest_useful of the intervention it answers (rows without a scored "
                            "window: t1; MERGE_LIST members: max(t1_last, D_event)); non-decreasing in "
                            "transcript order; every row is released (no last-row exception); a decision "
                            "at t sees a row iff release_t < t (strict: a candidate decided exactly at D "
                            "has not seen a row released at D); the model may see a row later (frame / "
                            "tick quantisation), never earlier",
            "release_table_sha256": table["sha256"], "release_table_n_rows": table["n_rows"],
            "release_no_window_rows": table["n_no_window"], "release_deadline_bound": table["n_deadline_bound"],
            "release_t1_bound": table["n_t1_bound"], "release_monotone_guard": table["n_monotone_guard"],
            "release_merge_groups": len(table["merge_groups"]),
            "gt_source_sha256": table["gt_source_sha256"], "gt_source_path": table["gt_source_path"],
            "gt_triggers_sha256": table["gt_triggers_sha256"], "gt_triggers_path": table["gt_triggers_path"],
            "user_side": "the system's own observed input (ASR partials / finals); the bench user "
                         "transcript is never read by any runtime module"}


def check_table(table: dict) -> list[str]:
    """Invariants every consumer may assert: release >= max(t1, D), monotone, no None."""
    bad = []
    prev = float("-inf")
    for r in table["rows"]:
        if r["release_t"] is None:
            bad.append(f"row {r['uid']}: release_t is None")
            continue
        if r["release_t"] + EPS < r["t1"]:
            bad.append(f"row {r['uid']}: release {r['release_t']} < t1 {r['t1']}")
        if r["D"] is not None and r["release_t"] + EPS < r["D"]:
            bad.append(f"row {r['uid']}: release {r['release_t']} < D {r['D']}")
        if r["release_t"] + EPS < prev:
            bad.append(f"row {r['uid']}: release {r['release_t']} < previous {prev} (order)")
        prev = r["release_t"]
    return bad


def write_table(table: dict, out_dir: str, name: str = "gt_release_table.json") -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(table, f, ensure_ascii=False, indent=1)
    return p


if __name__ == "__main__":
    import sys
    from fluid.data.loader import require_session
    t = build_release_table(require_session(sys.argv[1], sys.argv[2]))
    print(json.dumps({k: v for k, v in t.items() if k != "rows"}, indent=1))
    print("invariants:", check_table(t) or "OK")
    for r in t["rows"][:12]:
        print(r["k"], r["uid"], r["t0"], r["t1"], "D", r["D"], "->", r["release_t"], r["text"][:50])


class ContextError(ValueError):
    """A judge input could not be built from the bench / frozen data."""


class ReleaseIndex:
    """uid -> rank in the session's GT release table (history_release.build_release_table)."""

    def __init__(self, table: dict | None):
        self.table = table
        self.rank = {int(r["uid"]): int(r["k"]) for r in (table or {}).get("rows", [])}
        self.sha256 = (table or {}).get("sha256")

    def rank_of(self, uid) -> int:
        if uid is None:
            return -1
        try:
            return self.rank[int(uid)]
        except (KeyError, ValueError, TypeError):
            raise ContextError(f"gt_last_uid {uid!r} is not a row of the release table") from None

    def seen(self, gt_last_uid, ev_rank: int) -> bool:
        return gt_last_uid is not None and self.rank_of(gt_last_uid) >= ev_rank
