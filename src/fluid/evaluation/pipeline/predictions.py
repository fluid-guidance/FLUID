"""Load, normalise and validate predictions (docs/prediction_format.md).

A prediction directory holds one JSON Lines file per session, `<session_id>.jsonl` or
`<task>_<session_id>.jsonl`, one row per played utterance. `prepare` checks the files
against the benchmark and returns the normalised rows shared by all scorers:

  runs/<run_id>/predictions/<task>_<session_id>.jsonl    rows {t, t_end, text, ...} by audible onset
  runs/<run_id>/manifest.json                   run id, system, dataset, protocol

Rows are never re-timed: `t` and `t_end` are copied as given.
"""
from __future__ import annotations

import glob
import math
import os

from fluid.data import loader
from fluid.evaluation import paths
from fluid.evaluation.protocol.history_release import build_release_table
from fluid.utils.io import read_jsonl

PLAYBACK_DRAIN_S = 3600.0  # pending speech can play beyond the recording

# fields a teacher-forced run records per row, copied through to the scorers
PROVENANCE_FIELDS = ("history_cutoff_t", "t_decided", "gt_last_uid", "gt_last_release_t", "gt_hist_t1_max")


def normalise_row(row: dict) -> dict | None:
    """The scorer's view of one prediction row, or None for an utterance that was never played.

    `t` / `t_end` are the audible onset and the end of playback. Rows written by the baseline
    exporter carry them as `audio_start_s` / `audio_end_s` next to the decision time; a row whose
    played interval is empty produced no audible sample and is not a prediction."""
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    start, end = row.get("audio_start_s"), row.get("audio_end_s")
    if start is not None:
        if _finite(start) and _finite(end) and end == start:
            return None
    else:
        start, end = row.get("t"), row.get("t_end")
    out = {"t": start, "t_end": end, "text": row.get("text"), "kind": row.get("kind", "unknown")}
    if isinstance(out["text"], str):
        out["text"] = out["text"].strip()
    for k in PROVENANCE_FIELDS:
        if row.get(k) is not None or (k in row and k != "history_cutoff_t"):
            out[k] = row[k]
    if row.get("src_kind") is not None:
        out["src_kind"] = row["src_kind"]
    return out


def _finite(t) -> bool:
    return type(t) in (float, int) and -math.inf < t < math.inf


def validate_session(rows: list[dict], duration_s: float | None, teacher_forced: bool,
                     table: dict | None = None) -> tuple[list[str], list[str]]:
    """Check one playback channel in input order. A lagging prefix is legal."""
    errors, warnings = [], []
    releases = {r["uid"]: r for r in (table or {}).get("rows", [])}
    previous = 0
    for i, r in enumerate(rows):
        prefix = f"row {i}: "
        t, end = r.get("t"), r.get("t_end")
        if not isinstance(r.get("text"), str) or not r["text"].strip():
            errors.append(prefix + "expected non-empty text")
        fields = ("t", "t_end", "history_cutoff_t", "t_decided", "gt_last_release_t", "gt_hist_t1_max")
        bad = [k for k in fields if (k == "t" or r.get(k) is not None) and not _finite(r.get(k))]
        if bad:
            errors.append(prefix + f"expected finite seconds for {bad}")
            continue
        if t < 0 or (duration_s is not None and t > duration_s + (PLAYBACK_DRAIN_S if end is not None else 5)):
            errors.append(prefix + "onset outside the session or playback drain")
        if t < previous:
            errors.append(prefix + "overlap or out-of-order playback")
        if end is None:
            warnings.append(prefix + "no playback end (required for Speech Overlap Ratio)")
        elif end <= t:
            errors.append(prefix + "t_end must follow onset")
        previous = max(previous, end if end is not None else t)
        cut, decision = r.get("history_cutoff_t"), r.get("t_decided")
        if cut is not None and cut > t:
            errors.append(prefix + "history_cutoff_t is after the audible onset")
        if decision is not None and (decision < 0 or decision > t or (cut is not None and cut > decision)):
            errors.append(prefix + "expected history_cutoff_t <= t_decided <= t")
        if cut is not None and cut < 0:
            errors.append(prefix + "negative history_cutoff_t")
        if teacher_forced or "gt_last_uid" in r or "gt_last_release_t" in r:
            if cut is None or decision is None or "gt_last_uid" not in r or "gt_last_release_t" not in r:
                errors.append(prefix + "history_cutoff_t, t_decided, gt_last_uid and gt_last_release_t required")
                continue
            uid, release = r["gt_last_uid"], r["gt_last_release_t"]
            if uid is None:
                if release is not None or r.get("gt_hist_t1_max") is not None:
                    errors.append(prefix + "null UID requires an empty history")
            elif type(uid) is not int or uid not in releases:
                errors.append(prefix + f"unknown instructor UID {uid!r}")
            elif release != releases[uid]["release_t"] or release >= cut:
                errors.append(prefix + "expected recorded release strictly before history_cutoff_t")
    return errors, warnings


def played_predictions(responses, session):
    """Convert measured baseline playback to the validated teacher-forced schema."""
    rows = []
    for response in responses:
        if response.get("audio_start_s") is None or response.get("audio_end_s") is None:
            raise ValueError("missing measured playback interval")
        row = normalise_row(response)
        if row is not None:
            rows.append(row)
    errors, _ = validate_session(rows, session["duration_s"], True, build_release_table(session))
    if errors:
        raise ValueError(f"{session['key']}: {errors[:5]}")
    return rows


def read_prediction_dir(pred_dir: str, dataset: str) -> dict[tuple[str, str], list[dict]]:
    """{(task, session_id): raw rows} of a prediction directory; unknown file names raise."""
    sessions = {s["sid"]: s for s in loader.sessions(dataset=dataset, split="test", bench=paths.bench_root())}
    by_stem = {f"{s['task']}_{sid}": sid for sid, s in sessions.items()}
    out = {}
    for f in sorted(glob.glob(os.path.join(pred_dir, "*.jsonl"))):
        stem = os.path.basename(f)[:-len(".jsonl")]
        sid = stem if stem in sessions else by_stem.get(stem)
        if sid is None:
            raise ValueError(f"{os.path.basename(f)}: not a test session of {dataset} "
                             "(name the file <session_id>.jsonl)")
        key = sessions[sid]["task"], sid
        if key in out:
            raise ValueError(f"duplicate prediction files for {sid}")
        out[key] = read_jsonl(f)
    if not out:
        raise FileNotFoundError(f"no *.jsonl prediction file in {pred_dir}")
    return out


def instructor_reference(dataset: str) -> dict[tuple[str, str], list[dict]]:
    """The human instructor's own utterances as a prediction set: the reference row of the paper's
    tables. Rows carry no history provenance (nothing is ever `seen`)."""
    out = {}
    for s in loader.sessions(dataset=dataset, split="test", bench=paths.bench_root()):
        rows = [{"t": float(u["t0"]), "t_end": float(u["t1"]),
                 "text": (u.get("text") or "").strip(), "kind": "unknown"}
                for u in loader.load_utterances(s)
                if u.get("speaker") == "instructor" and (u.get("text") or "").strip()]
        out[(s["task"], s["sid"])] = sorted(rows, key=lambda r: r["t"])
    return out


def prepare(dataset: str, pred_dir: str | None, teacher_forced: bool, instructor: bool):
    """Validate all files before writing any run product."""
    raw = instructor_reference(dataset) if instructor else read_prediction_dir(pred_dir, dataset)
    sessions = {s["sid"]: s for s in loader.test_sessions(dataset=dataset)}
    normalized, warnings = {}, {}
    for (task, sid), rows in sorted(raw.items()):
        norm = [r for r in map(normalise_row, rows) if r is not None]
        if not instructor:
            session = sessions[sid]
            errors, notes = validate_session(norm, float(session["duration_s"]), teacher_forced, build_release_table(session))
            if errors:
                raise ValueError(f"{sid}: {errors[:5]}")
            if notes:
                warnings[sid] = notes
        normalized[f"{task}_{sid}"] = norm
    return normalized, warnings
