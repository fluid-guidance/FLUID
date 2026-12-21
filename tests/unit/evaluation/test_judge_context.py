"""Judge input construction on a synthetic session (judges/context.py):
causal isolation of the CANDIDATE CONTEXT (t_in cut, released GT lines only,
reference never inside, observed actions before t_in only), the [EVENT]
markers, the caps, the absence of timestamps, and the TASK KNOWLEDGE block
(render_text of the session's bench knowledge file, keyed per task / per session)."""
from __future__ import annotations

import json
import os
import re
import tempfile

from fluid.evaluation.judges import context as C
from fluid.data import knowledge_canonical as KC
from fluid.data import loader

UTTS = [
    {"uid": 1, "idx": 0, "t0": 0.0, "t1": 1.0, "speaker": "instructor", "text": "ok you can start"},
    {"uid": 2, "idx": 1, "t0": 5.0, "t1": 6.0, "speaker": "user", "text": "is this the liner?"},
    {"uid": 3, "idx": 2, "t0": 6.2, "t1": 6.6, "speaker": "instructor", "text": "yep"},
    {"uid": 4, "idx": 3, "t0": 10.0, "t1": 11.0, "speaker": "user", "text": "in the mug?"},          # EVENT turn
    {"uid": 5, "idx": 4, "t0": 11.2, "t1": 11.6, "speaker": "instructor", "text": "mm-hmm"},           # REFERENCE
    {"uid": 6, "idx": 5, "t0": 14.0, "t1": 16.0, "speaker": "user", "text": "your voice is quiet"},
    {"uid": 7, "idx": 6, "t0": 16.5, "t1": 17.0, "speaker": "instructor", "text": "can you hear me now?"},
    {"uid": 8, "idx": 7, "t0": 20.0, "t1": 21.0, "speaker": "user", "text": "yes"},
]
ACTIONS = [
    {"aid": 100, "kind": "action", "t0": 3.0, "t1": 4.5, "description": "picks up a cake liner"},
    {"aid": 101, "kind": "action", "t0": 9.0, "t1": 12.0, "description": "holds the liner over the mug"},
    {"aid": 102, "kind": "action", "t0": 13.0, "t1": 13.5, "description": "puts the liner in the mug"},
    {"aid": 103, "kind": "state_event", "t0": 18.0, "t1": 25.0, "description": "the user waits"},
]
# release table: k order = transcript order; release_t = max(t1, D)
TABLE = {"sha256": "x", "rows": [{"k": 0, "uid": 1, "t0": 0.0, "t1": 1.0, "release_t": 1.0},
                                 {"k": 1, "uid": 3, "t0": 6.2, "t1": 6.6, "release_t": 6.6},
                                 {"k": 2, "uid": 5, "t0": 11.2, "t1": 11.6, "release_t": 13.0},
                                 {"k": 3, "uid": 7, "t0": 16.5, "t1": 17.0, "release_t": 17.0}]}
EV = {"side": "reactive", "user_utt": [{"uid": 4, "t0": 10.0, "t1": 11.0, "text": "in the mug?"}],
      "evidence": [{"aid": 101, "t0": 9.0, "t1": 12.0, "description": "holds the liner over the mug"}],
      "ref": {"uid": 5, "t0": 11.2, "t1": 11.6, "text": "mm-hmm", "members": [{"uid": 5}]}}


def test_judge_context():
    rows, obs, rel = C.dialogue_rows(UTTS), C.observed_rows(ACTIONS), C.ReleaseIndex(TABLE)
    failures = []

    def check(cond, msg):
        if not cond:
            failures.append(msg)

    # 1. reference context: before the reference, [EVENT] marked, observation at its onset, no later lines
    rc = C.reference_context(rows, 11.2, exclude_uids={5}, event_uids={4}, event_obs=EV["evidence"])
    check(rc[-1] == "[EVENT] User: in the mug?" and "[EVENT] (observed) holds the liner over the mug" in rc, "reference context ends with the [EVENT] turn and carries the event observation")
    check(not any("voice" in s or "mm-hmm" in s for s in rc), "reference context has nothing from the reference onwards")
    # 2. candidate produced BEFORE the event turn (t_in 8.0): event absent, released GT = rows k<=1 only
    cand = {"t": 10.5, "history_cutoff_t": 8.0, "t_decided": 8.3, "gt_last_uid": 3, "text": "yes"}
    cc = C.candidate_context(rows, obs, cand, rel, event_uids={4}, event_obs=EV["evidence"], ref_uids={5})
    check(cc["t_in"] == 8.0 and cc["t_in_source"] == "history_cutoff_t", "t_in = history_cutoff_t")
    check(not any("[EVENT]" in s for s in cc["lines"]), "event turn absent from the candidate context when t0 >= t_in")
    check("Instructor: yep" in cc["lines"] and "Instructor: ok you can start" in cc["lines"], "released instructor lines present")
    check(not any("mm-hmm" in s or "hear me" in s for s in cc["lines"]), "unreleased instructor lines absent")
    check("(observed) picks up a cake liner" in cc["lines"] and not any("holds the liner" in s for s in cc["lines"]),
          "last completed action shown; the event action (starts 9.0 >= t_in) absent")
    # 3. candidate produced after the event and after the reference was RELEASED -> ContextError (not admissible)
    cand2 = {"t": 14.5, "history_cutoff_t": 13.5, "gt_last_uid": 5, "text": "yes"}
    try:
        C.candidate_context(rows, obs, cand2, rel, event_uids={4}, event_obs=EV["evidence"], ref_uids={5})
        check(False, "reference inside candidate context must raise")
    except C.ContextError:
        check(True, "reference inside candidate context raises ContextError")
    # 4. late candidate, reference not yet released (gt_last_uid 3): later USER lines included, event marked, in-progress action shown
    cand3 = {"t": 15.0, "history_cutoff_t": 14.5, "gt_last_uid": 3, "text": "yes that's right"}
    cc3 = C.candidate_context(rows, obs, cand3, rel, event_uids={4}, event_obs=EV["evidence"], ref_uids={5})
    check("[EVENT] User: in the mug?" in cc3["lines"] and "User: your voice is quiet" in cc3["lines"], "event turn and later user turn present for a late candidate")
    check("[EVENT] (observed) holds the liner over the mug" in cc3["lines"] and "(observed) puts the liner in the mug" in cc3["lines"],
          "event observation (started before t_in) + last completed action present")
    check(not any("mm-hmm" in s for s in cc3["lines"]), "unreleased reference absent even after it was spoken")
    check(cc3["lines"].index("[EVENT] User: in the mug?") < cc3["lines"].index("User: your voice is quiet"), "order preserved")
    # 5. state event in progress at t_in
    cand4 = {"t": 20.5, "history_cutoff_t": 19.0, "gt_last_uid": 7, "text": "okay"}
    cc4 = C.candidate_context(rows, obs, cand4, rel, event_uids={4}, event_obs=EV["evidence"], ref_uids=set())
    check("(observed) the user waits" in cc4["lines"], "in-progress state event at t_in shown")
    # 6. no gt_last_uid -> no instructor lines at all; unknown uid -> error
    cand5 = {"t": 12.0, "history_cutoff_t": 11.9, "gt_last_uid": None, "text": "..."}
    cc5 = C.candidate_context(rows, obs, cand5, rel, event_uids={4}, ref_uids={5})
    check(not any(s.startswith("Instructor:") for s in cc5["lines"]) and "[EVENT] User: in the mug?" in cc5["lines"],
          "no gt_last_uid -> no instructor lines (no teacher-forced history)")
    try:
        C.candidate_context(rows, obs, {"t": 12.0, "gt_last_uid": 999}, rel, ref_uids={5})
        check(False, "unknown gt_last_uid must raise")
    except C.ContextError:
        check(True, "unknown gt_last_uid raises ContextError")
    # 7. caps and window
    many = [{"uid": 1000 + i, "idx": 100 + i, "t0": 200.0 + i, "t1": 200.5 + i, "speaker": "user", "text": f"line {i}"} for i in range(40)]
    rr = C.dialogue_rows(many)
    rc2 = C.reference_context(rr, 300.0, max_lines=16)
    check(len(rc2) == 16 and rc2[-1] == "User: line 39", "reference context capped at 16 most recent lines")
    ccw = C.candidate_context(rr, [], {"t": 245.0, "history_cutoff_t": 245.0, "gt_last_uid": None}, None, window_s=120)
    check(len(ccw["lines"]) == 16 and ccw["lines"][0] == "User: line 24" and ccw["lines"][-1] == "User: line 39",
          "candidate context = last 16 lines inside the 120 s window")
    # 8. rendering: no timestamps anywhere, block order
    txt = C.build_event_input("TASK KNOWLEDGE | test", rc, EV, cc3["lines"], cand3["text"])
    check(not re.search(r"\d+\.\d+ ?s\b", txt) and "t=" not in txt, "no timestamps in the rendered input")
    order = [txt.index(k) for k in ("TASK KNOWLEDGE", "EVENT CONTEXT", "\nEVENT\n", "REFERENCE:", "CANDIDATE CONTEXT", "CANDIDATE:", "Grade now.")]
    check(order == sorted(order), "block order TASK KNOWLEDGE -> EVENT CONTEXT -> EVENT -> REFERENCE -> CANDIDATE CONTEXT -> CANDIDATE")
    check('The user said: "in the mug?"' in txt and "While doing: holds the liner over the mug" in txt, "EVENT block lists the user turn and the linked observation")
    ov = C.build_overall_input("K", rc, "mm-hmm", [], "yes")
    check("REFERENCE CONTEXT" in ov and C.EMPTY_CANDIDATE_CONTEXT in ov, "overall input renders the empty candidate context")
    # 9. task knowledge: render_text of the session's knowledge file; key = task (per-task K) or task/sid (per-session K)
    with tempfile.TemporaryDirectory() as bench:
        manifest = {"datasets": {"wtag": {"knowledge": "per_task", "tasks": {"coffee": {}}},
                                 "holoassist": {"knowledge": "per_session", "tasks": {"setup_gopro": {}}}},
                    "sessions": []}
        json.dump(manifest, open(os.path.join(bench, "manifest.json"), "w"))
        K1 = {"schema": KC.SCHEMA, "task": "coffee", "objects": ["kettle", "mug"],
              "steps": [{"n": 1, "name": "Boil water", "instruction": "Boil water in the kettle.",
                         "done_when": "the kettle has boiled", "prerequisites": []}]}
        K2 = {"schema": KC.SCHEMA_RECIPE, "task": "setup_gopro", "session": "R1", "task_type": "setup gopro",
              "steps": [{"n": 1, "instruction": "Open the battery door.", "prerequisites": []}]}
        paths = {}
        for name, K in (("k1.json", K1), ("k2.json", K2)):
            paths[name] = os.path.join(bench, name)
            json.dump(K, open(paths[name], "w"))
        s1 = {"task": "coffee", "sid": "T1", "bench": bench, "knowledge_store": paths["k1.json"]}
        s2 = {"task": "setup_gopro", "sid": "R1", "bench": bench, "knowledge_store": paths["k2.json"]}
        tk1, tk2 = C.task_knowledge(s1), C.task_knowledge(s2)
        check(tk1["key"] == "coffee" and tk2["key"] == "setup_gopro/R1", "knowledge key = task (per-task K) / task/sid (per-session K)")
        check(tk1["key"] == loader.knowledge_key(s1) and tk2["key"] == loader.knowledge_key(s2), "knowledge key equals loader.knowledge_key")
        check(tk1["text"] == KC.render_text(K1) and tk1["text_sha256"] == KC.text_sha256(K1), "text = render_text(K), sha256 of the text")
        check(tk1["schema"] == KC.SCHEMA and tk2["schema"] == KC.SCHEMA_RECIPE and tk2["path"] == paths["k2.json"], "schema and path recorded")
        check("TASK KNOWLEDGE" in C.build_overall_input(tk1["text"], [], "r", [], "c"), "the knowledge text heads the judge input")
        json.dump(dict(K1, steps=[]), open(paths["k1.json"], "w"))
        try:
            C.task_knowledge(s1)
            check(False, "an invalid knowledge file must raise ContextError")
        except C.ContextError:
            check(True, "an invalid knowledge file raises ContextError")
    assert not failures, failures
