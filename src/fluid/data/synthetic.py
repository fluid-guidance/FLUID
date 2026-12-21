"""A small fictional benchmark in the FLUID-Bench layout: two sessions of a picture-framing
task, with every annotation layer, task knowledge and audio preparation record. It needs no
download, no media and no model; the offline tests and `examples/minimal_example.py` run the
pipeline on it. Nothing in it comes from WTaG or HoloAssist."""
from __future__ import annotations

import json
from pathlib import Path

TASK, SIDS, DUR = "framing", ("S1", "S2"), 60.0


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def session_rows():
    utts = [
        {"uid": 1, "idx": 0, "t0": 5.0, "t1": 6.0, "speaker": "user", "text": "where does the hook go", "intent": "U1", "category": "question"},
        {"uid": 2, "idx": 1, "t0": 7.0, "t1": 9.0, "speaker": "instructor", "text": "screw the hook into the back of the frame", "intent": "I1", "category": "answer"},
        {"uid": 3, "idx": 2, "t0": 20.0, "t1": 22.0, "speaker": "instructor", "text": "now lay the pane into the frame", "intent": "I3", "category": "instruction"},
        {"uid": 4, "idx": 3, "t0": 30.0, "t1": 31.0, "speaker": "user", "text": "okay", "intent": "U5", "category": "ack"},
        {"uid": 5, "idx": 4, "t0": 33.0, "t1": 34.0, "speaker": "instructor", "text": "good", "intent": "I2", "category": "approval"},
        {"uid": 6, "idx": 5, "t0": 40.0, "t1": 41.5, "speaker": "user", "text": "(laugh)", "intent": "U11", "category": "nonspeech"},
        {"uid": 7, "idx": 6, "t0": 50.0, "t1": 52.0, "speaker": "instructor", "text": "that is it, you are done", "intent": "I7", "category": "closure"},
    ]
    triggers = [
        {"rid": "R0001", "uid": 2, "source": "USER_UTTERANCE", "types": ["USER_QUERY"], "policy": "NECESSARY",
         "events": [{"id": "u:1", "kind": "user_utterance"}], "evidence_onset": None, "t_early_start": None,
         "t_latest_useful": 12.0, "t_last_user_end": 6.0, "wait": None},
        {"rid": "P0001", "uid": 3, "source": "USER_ACTION_STATE", "types": ["STEP_DONE"], "policy": "NECESSARY",
         "events": [{"id": "a:1", "kind": "action"}], "evidence_onset": 18.0, "t_early_start": 15.0,
         "t_latest_useful": 25.0, "t_last_user_end": None, "wait": None},
        {"rid": "R0002", "uid": 5, "source": "USER_UTTERANCE", "types": ["DIALOG_OTHER"], "policy": "OPTIONAL",
         "events": [{"id": "u:4", "kind": "user_utterance"}], "evidence_onset": None, "t_early_start": None,
         "t_latest_useful": 36.0, "t_last_user_end": 31.0, "wait": None},
        {"rid": "X0001", "uid": 7, "source": "NONE_FOUND", "types": [], "policy": "EXCLUDED", "events": [],
         "evidence_onset": None, "t_early_start": None, "t_latest_useful": None, "t_last_user_end": None, "wait": None},
    ]
    actions = [
        {"aid": 1, "kind": "action", "actor": "user", "t0": 16.0, "t1": 18.0, "description": "lays the photo onto the pane",
         "task_effects": ["COMPLETION"], "verb": "lay", "validity": "VALID", "label": "lay_photo"},
    ]
    return utts, triggers, actions


KNOWLEDGE = {"schema": "knowledge-canonical/1", "task": TASK, "objects": ["frame", "pane", "hook"],
             "steps": [{"n": 1, "name": "Fit hook", "instruction": "Screw the hook into the back of the frame.",
                        "done_when": "the hook is fixed to the frame.", "prerequisites": []},
                       {"n": 2, "name": "Lay pane", "instruction": "Lay the pane into the frame.",
                        "done_when": "the pane sits in the frame.", "prerequisites": [1]}]}


def AUDIO_PREP(sid):
    """The instructor's speech minus user overlap, on the session's time base."""
    return {"schema": "audio-prep/1", "session_id": sid, "dataset": "wtag", "source": f"{sid}/Video/Video.mpeg",
            "sample_rate": 16000, "offset_s": 0.25, "duration_s": DUR,
            "mute_intervals": [[7.0, 9.0], [20.0, 22.0], [33.0, 34.0], [50.0, 52.0]]}


def write_synthetic_bench(bench) -> Path:
    """Write the fictional benchmark under `bench` (manifest.json, taxonomy.json, data/wtag/<session>/)."""
    bench = Path(bench)
    utts, triggers, actions = session_rows()
    sessions = []
    for sid in SIDS:
        ann = med = bench / "data" / "wtag" / sid          # one folder per session
        ann.mkdir(parents=True)
        (ann / "knowledge_store.json").write_text(json.dumps(KNOWLEDGE))
        write_jsonl(ann / "utterances.jsonl", utts)
        write_jsonl(ann / "triggers.jsonl", triggers)
        write_jsonl(ann / "actions.jsonl", actions)
        (ann / "steps_gt.json").write_text(json.dumps({"session": sid, "task": TASK, "tick_base": 0, "video_duration_s": DUR, "entries": [
            {"step_name": "fit", "kind": "step", "t0": 0.0, "t1": 20.0, "occurrence": 1, "step_ids": [0], "alignment": "exact", "flags": []},
            {"step_name": "lay", "kind": "step", "t0": 20.0, "t1": DUR, "occurrence": 1, "step_ids": [1], "alignment": "exact", "flags": []}]}))
        (med / "audio_prep.json").write_text(json.dumps(AUDIO_PREP(sid)))
        sessions.append({"session_id": sid, "dataset": "wtag", "task": TASK, "split": "test", "duration_s": DUR,
                         "quality_flags": [], "n_utterances": 7, "n_user": 3, "n_instructor": 4, "n_triggers": 4, "n_actions": 1,
                         "files": {"utterances": f"data/wtag/{sid}/utterances.jsonl",
                                   "triggers": f"data/wtag/{sid}/triggers.jsonl",
                                   "actions": f"data/wtag/{sid}/actions.jsonl",
                                   "steps_gt": f"data/wtag/{sid}/steps_gt.json",
                                   "knowledge_store": f"data/wtag/{sid}/knowledge_store.json",
                                   "audio_prep": f"data/wtag/{sid}/audio_prep.json"},
                         "media": {"video": f"data/wtag/{sid}/video.mp4", "audio_user": f"data/wtag/{sid}/audio_user.wav",
                                   "upstream_video": f"{sid}/Video/Video.mpeg", "paper_video_sha256": "0" * 64,
                                   "paper_video_duration_s": DUR, "paper_audio_sha256": "0" * 64}})
    (bench / "manifest.json").write_text(json.dumps({
        "name": "synthetic-bench", "version": "0.0.0", "generated_utc": "2026-01-01T00:00:00+00:00",
        "datasets": {"wtag": {"n_sessions": 2, "splits": {"test": 2}, "knowledge": "per_task",
                              "knowledge_schema": "knowledge-canonical/1",
                              "tasks": {TASK: {"n_sessions": 2, "splits": {"test": 2}, "teacher_session": "S0", "n_steps": 2,
                                               "knowledge_store": f"data/wtag/{SIDS[0]}/knowledge_store.json"}}}},
        "sessions": sessions}, indent=1))
    (bench / "taxonomy.json").write_text("{}")
    return bench
