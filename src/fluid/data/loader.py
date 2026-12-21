"""FLUID-Bench access: the one dataset layer of the evaluation and the baselines.

The bench root is `FLUID_BENCH_ROOT` (`fluid.utils.env`); every function takes an
explicit `bench` override and resolves the root lazily, so importing this module
never needs the data. Discovery is manifest-only: every path comes from
`manifest.json -> sessions[].files` / `sessions[].media`, never from a directory
listing.

A session is a plain dict (the manifest row plus resolved absolute paths):

    sid, session_id, dataset, task, task_type, variant, split, duration_s, quality_flags,
    n_utterances, n_user, n_instructor, n_triggers, n_actions,
    key            "<task>_<sid>" (candidate-stream stem)
    files          {utterances, steps_gt, knowledge_store, audio_prep[, triggers, actions]} absolute
    audio_prep     the audio preparation record (offset, length, mute intervals; distributed)
    audio_user     data/<dataset>/<sid>/audio_user.wav, the audio input (built locally by
                   `fluid data prepare-media`; may be absent)
    video          data/<dataset>/<sid>/video.mp4, the video input (built locally; may be absent)
    knowledge_store the session's task-knowledge file

Step ground truth: `steps_gt.json` segments carry SETS of knowledge step ids (a WTaG
segment may cover several steps); frontier checks are set-based, never one-to-one.
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache

from fluid.utils import env as _env

SESSION_FILES = ("utterances", "triggers", "actions", "steps_gt")
DATASETS = ("wtag", "holoassist")


def bench_root() -> str:
    """The configured bench root (`FLUID_BENCH_ROOT`); raises MissingEnvironment when unset."""
    return _env.bench_root()


def _read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=8)
def _manifest(bench: str, mtime_ns: int) -> dict:
    return _read_json(os.path.join(bench, "manifest.json"))


def load_manifest(bench: str | None = None) -> dict:
    """The release manifest (cached per root and modification time)."""
    bench = os.path.abspath(bench or bench_root())
    p = os.path.join(bench, "manifest.json")
    return _manifest(bench, os.stat(p).st_mtime_ns)


def inference_horizon(session: dict) -> float:
    """End of new inputs, in seconds. Playback may drain after this boundary."""
    inventory = session["duration_s"]
    video = session["media"].get("paper_video_duration_s", inventory)
    for value in (inventory, video):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("expected positive, finite inventory and media durations")
    return float(min(inventory, video))


def _session(row: dict, bench: str) -> dict:
    files = {k: os.path.join(bench, v) for k, v in row["files"].items()}
    s = dict(row)
    s["sid"] = row["session_id"]
    s["key"] = f"{row['task']}_{row['session_id']}"
    s["files"] = files
    s["audio_prep"] = files.get("audio_prep")
    s["audio_user"] = os.path.join(bench, row["media"]["audio_user"])
    s["video"] = os.path.join(bench, row["media"]["video"])
    s["knowledge_store"] = files["knowledge_store"]
    s["bench"] = bench
    return s


def sessions(dataset: str | None = None, split: str | None = "test", task: str | None = None,
             bench: str | None = None) -> list[dict]:
    """Manifest rows as session dicts, filtered by dataset / split / task (split=None: every split)."""
    bench = os.path.abspath(bench or bench_root())
    out = []
    for r in load_manifest(bench)["sessions"]:
        if dataset and r["dataset"] != dataset:
            continue
        if split and r["split"] != split:
            continue
        if task and r["task"] != task:
            continue
        out.append(_session(r, bench))
    return out


def test_sessions(task: str | None = None, dataset: str | None = "wtag", bench: str | None = None) -> list[dict]:
    """Evaluation sessions (split == test). Defaults to the WTaG lane; dataset="holoassist"
    selects the 72 HoloAssist sessions, dataset=None every lane. With `task`, the dataset
    that owns the task wins (task names are unique across the release)."""
    bench = os.path.abspath(bench or bench_root())
    if task and dataset is not None:
        owner = dataset_of_task(task, bench)
        if owner and owner != dataset:
            dataset = owner
    return sessions(dataset=dataset, split="test", task=task, bench=bench)


def session(task: str, sid: str, bench: str | None = None) -> dict | None:
    """ONE session of any split by (task, sid); None when it is not in the inventory."""
    bench = os.path.abspath(bench or bench_root())
    for r in load_manifest(bench)["sessions"]:
        if r["task"] == task and r["session_id"] == sid:
            return _session(r, bench)
    return None


def session_by_id(sid: str, bench: str | None = None) -> dict | None:
    """ONE session of any split by its session id (unique across the release)."""
    bench = os.path.abspath(bench or bench_root())
    for r in load_manifest(bench)["sessions"]:
        if r["session_id"] == sid:
            return _session(r, bench)
    return None


def require_session(task: str, sid: str, bench: str | None = None) -> dict:
    s = session(task, sid, bench)
    if s is None:
        raise KeyError(f"session {task}/{sid} is not in the manifest inventory")
    return s


def dataset_of_task(task: str, bench: str | None = None) -> str | None:
    m = load_manifest(bench or bench_root())
    for ds, block in m["datasets"].items():
        if task in (block.get("tasks") or {}):
            return ds
    return None


def knowledge_is_per_session(task: str, bench: str | None = None) -> bool:
    """True when the dataset owning `task` keeps one knowledge file per session
    (HoloAssist, `knowledge-recipe/1`); False for task-level knowledge (WTaG)."""
    m = load_manifest(bench or bench_root())
    for block in m["datasets"].values():
        if task in (block.get("tasks") or {}):
            return block.get("knowledge") == "per_session"
    return False


def teacher_session(task: str, bench: str | None = None) -> str:
    """The teacher_source session id of a WTaG task (manifest `teacher_session`)."""
    m = load_manifest(bench or bench_root())
    for block in m["datasets"].values():
        t = (block.get("tasks") or {}).get(task)
        if t and t.get("teacher_session"):
            return str(t["teacher_session"])
    raise KeyError(f"{task}: no teacher_session in the manifest")


# ---------------------------------------------------------------------------
# annotation layers
# ---------------------------------------------------------------------------

def load_utterances(sess: dict) -> list[dict]:
    return _read_jsonl(sess["files"]["utterances"])


def load_triggers(sess: dict) -> list[dict]:
    """triggers.jsonl rows (one per instructor utterance); [] for sessions without
    trigger annotation (the WTaG teacher_source sessions)."""
    p = sess["files"].get("triggers")
    return _read_jsonl(p) if p else []


def load_actions(sess: dict) -> list[dict]:
    p = sess["files"].get("actions")
    return _read_jsonl(p) if p else []


def load_audio_prep(sess: dict) -> dict:
    """The session's audio preparation record (`audio-prep/1`): `offset_s`, `duration_s`,
    `sample_rate` and the `mute_intervals` ([start, end) in seconds from video frame 0)
    with which `audio_user.wav` is built from the upstream recording."""
    return _read_json(sess["files"]["audio_prep"])


def user_turns(sess: dict) -> list[dict]:
    """The user rows of utterances.jsonl as [{"video_time_s", "text"}]."""
    return [{"video_time_s": u["t0"], "text": u["text"]} for u in load_utterances(sess) if u["speaker"] == "user"]


# ---------------------------------------------------------------------------
# task knowledge
# ---------------------------------------------------------------------------


def knowledge(sess: dict) -> dict:
    """The session's task knowledge K (`knowledge-canonical/1` per WTaG task,
    `knowledge-recipe/1` per HoloAssist session)."""
    return _read_json(sess["knowledge_store"])


def task_knowledge_path(task: str, bench: str | None = None) -> str:
    """The task-level knowledge file of a WTaG task."""
    bench = os.path.abspath(bench or bench_root())
    m = load_manifest(bench)
    for block in m["datasets"].values():
        t = (block.get("tasks") or {}).get(task)
        if t and t.get("knowledge_store"):
            return os.path.join(bench, t["knowledge_store"])
    raise KeyError(f"{task}: no task-level knowledge file (per-session knowledge: use the session's)")


def knowledge_key(sess: dict) -> str:
    """Identity key of the knowledge a session consumes: `<task>` for task-level
    knowledge, `<task>/<sid>` for per-session knowledge."""
    return f"{sess['task']}/{sess['sid']}" if knowledge_is_per_session(sess["task"], sess["bench"]) else sess["task"]


# ---------------------------------------------------------------------------
# step ground truth helpers
# ---------------------------------------------------------------------------


