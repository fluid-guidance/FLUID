"""Causal frame caches: original decoded PTS, never ordinal / average FPS.

`for_session` returns the sealed `FrameManifest` of the input contract. Under explicit
unsealed diagnostics (`FLUID_DIAGNOSTIC_INPUTS=1`) and only when the contract seals no
cache for the session, it returns the cache under `FLUID_FRAMES_ROOT/<task>/<sid>/`
(the same `causal-frames/1` format, prepared with `fluid data prepare-inputs
--frames --no-contract`) stamped `UNSEALED_DIAGNOSTIC`, so that a run can never present
it as sealed input.
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

from fluid.utils import env as _env
from fluid.data.input_contract import SEALED, UNSEALED, diagnostic_inputs, frame_record, sha_file


class FrameManifest:
    sealed = True
    input_mode = SEALED

    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "frame_manifest.json"
        self.doc = json.loads(self.path.read_text())
        if self.doc["schema"] != "causal-frames/1":
            raise ValueError("unsupported frame manifest")
        self.rows = self.doc["frames"]
        self._checked = {}
        last = -float("inf")
        for i, r in enumerate(self.rows):
            pts, available = r["source_pts"], r["available_t"]
            if (r["index"] != i or not math.isfinite(pts) or not math.isfinite(available)
                    or available != max(i / 8, pts) or available < last):
                raise ValueError("noncausal frame manifest")
            last = r["available_t"]

    def check_coverage(self, horizon):
        if (self.doc["duration_s"] != horizon or self.doc.get("fps") != 8
                or len(self.rows) != math.ceil(8 * horizon)
                or not horizon - 0.125 - 1e-9 <= self.doc["last_pts"] < horizon
                or self.rows[-1]["available_t"] >= horizon):
            raise ValueError("incomplete or mismatched video coverage")


    def get(self, index: int, width: int = 384) -> tuple[Path, dict]:
        row = self.rows[index]
        rec = row["images"][str(width)]
        path = self.root / rec["path"]
        stat = path.stat()
        fingerprint = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if self._checked.get(path) != fingerprint:
            if sha_file(path) != rec["sha256"]:
                raise ValueError(f"frame content differs from the manifest: {path}")
            self._checked[path] = fingerprint
        return path, row

    def identity(self) -> dict:
        return {"input_mode": self.input_mode, "root": str(self.root), "manifest_sha256": sha_file(self.path),
                "source_ticks_2hz": self.doc.get("source_ticks_2hz"), "n_frames": len(self.rows), "duration_s": self.doc.get("duration_s")}


class UnsealedFrameManifest(FrameManifest):
    """A prepared cache that no contract seals: diagnostics only."""
    sealed = False
    input_mode = UNSEALED


def for_session(task: str, sid: str):
    path = os.environ.get("FLUID_INPUT_CONTRACT")
    key = (str(Path(path).resolve()), os.stat(path).st_mtime_ns, os.stat(path).st_ino) if path else None
    return _load(task, sid, key, diagnostic_inputs(), os.environ.get(_env.FRAMES_ROOT))


@lru_cache(maxsize=64)
def _load(task, sid, contract_identity, diagnostic, frame_root):
    rec = frame_record(task, sid)
    if rec is None:
        if not diagnostic_inputs():
            raise KeyError(f"no sealed frame cache for {task}/{sid}")
        root = _env.require(_env.FRAMES_ROOT, "the prepared (unsealed) frame caches, <root>/<task>/<sid>/frame_manifest.json")
        cache = Path(root) / task / sid
        if not (cache / "frame_manifest.json").is_file():
            raise FileNotFoundError(f"no frame cache for {task}/{sid} under {root} "
                                    f"(fluid data prepare-inputs --frames {task}/{sid} --no-contract)")
        return UnsealedFrameManifest(cache)
    root = Path(rec["root"])
    if sha_file(root / "frame_manifest.json") != rec["sha256"]:
        raise ValueError("frame manifest changed after input freeze")
    manifest = FrameManifest(root)
    if sha_file(manifest.doc["source_video"]) != manifest.doc["source_sha256"]:
        raise ValueError("source video changed after frame preparation")
    return manifest


def decode_pts(video):
    """Native presentation-order decoder; each returned frame carries its PTS."""
    import av
    previous = -float("inf")
    with av.open(str(video)) as container:
        for frame in container.decode(video=0):
            if frame.pts is None:
                raise ValueError("video frame has no PTS")
            pts = float(frame.pts * frame.time_base)
            if pts < previous:
                raise ValueError("decoder returned nonmonotonic presentation times")
            previous = pts
            yield pts, frame.to_image()
