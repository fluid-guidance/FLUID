"""Speech timeline instrumentation: the event log every speech metric is
derived from. One jsonl row per event:

    {"t": <timeline seconds>, "wall": <time.time()>, "ev": <name>,
     "utt": <id|null>, "seg": <id|null>, ...extras}

`t` is the driving clock: video time in replay, wall time in live mode.
`wall` is always real wall-clock so replay computation cost stays auditable.
Event names are a fixed vocabulary (single source);
unknown names are rejected so metrics code can trust the log.
"""
from __future__ import annotations

import json
import time

EVENTS = ("decision_ready", "content_ready", "tts_synth_done", "playback_start", "playback_end")


class TimelineLog:
    """Append-only speech event log (in-memory + optional jsonl mirror)."""

    def __init__(self, path: str | None = None):
        self.rows: list[dict] = []
        # "w", not "a": a blind append would let a double-launched session
        # interleave two runs into one file. One TimelineLog = one run = one file.
        self._fh = open(path, "w") if path else None

    def log(self, ev: str, t: float, utt: str | None = None,
            seg: str | None = None, **x) -> dict:
        if ev not in EVENTS:
            raise ValueError(f"unknown speech event: {ev}")
        row = {"t": round(float(t), 3), "wall": round(time.time(), 3),
               "ev": ev, "utt": utt, "seg": seg}
        if x:
            row.update(x)
        self.rows.append(row)
        if self._fh:
            self._fh.write(json.dumps(row) + "\n")
            self._fh.flush()
        return row

    def close(self):
        if self._fh:
            self._fh.close()
            self._fh = None
