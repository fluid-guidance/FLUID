"""Causal media schedule for one FLUID-Bench session (Gemini Live driver).

One time-ordered list of send actions in **session media time** (seconds
from session start — the candidate-stream timebase):

    MediaItem(t=<send time>, kind="audio", payload=pcm16, t0, t1)
        the separated user audio (`audio_user.wav`, 16 kHz mono s16le — the
        file `run_provenance.bind_run` pins for native-audio systems; the
        instructor track is never an input), one chunk per CHUNK_MS, sent at
        the chunk's END t1: a chunk exists only once it has fully happened;
    MediaItem(t=<send time>, kind="frame", payload=jpeg, t0=t1=available_t)
        one frame per second from the SEALED causal PTS frame cache of the
        input contract (fluid.data.frame_provenance.for_session):
        the mid-second frame index 8*s+4 at width 768 — the same rule the
        1 Hz JoyAI driver uses — sent at max(s + 0.5, its manifest
        available_t), i.e. never before the frame exists. Under explicit
        unsealed diagnostics the prepared cache under FLUID_FRAMES_ROOT is
        used instead and the freeze stamps the run UNSEALED_DIAGNOSTIC.

Frames are the sealed 768x432 JPEG bytes as-is (no re-encode; ~40 KB, inside
the Live API's per-message limits); `max_edge` re-encodes smaller frames for
diagnostics only. Session discovery is manifest-only: `build_schedule` takes
the bench session dict of `fluid.data.loader` (its `audio_user` path).
"""
from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FRAME_SRC_FPS = 8
FRAME_WIDTH = 768
JPEG_QUALITY = 80
AUDIO_RATE = 16000           # bench track == the Live API input rate
CHUNK_MS = 100


@dataclass
class MediaItem:
    t: float          # send time on the session timeline
    kind: str         # "audio" | "frame"
    payload: bytes
    t0: float         # content span start (frame: availability)
    t1: float         # content span end (frame: availability)
    idx: int          # audio chunk index / frame manifest index
    t_nominal: float | None = None   # frames: the 1 Hz grid instant s + 0.5


def _maybe_downscale(jpeg: bytes, max_edge: int | None) -> bytes:
    if not max_edge:
        return jpeg
    from PIL import Image
    im = Image.open(io.BytesIO(jpeg)).convert("RGB")
    if max(im.size) <= max_edge:
        return jpeg
    r = max_edge / max(im.size)
    im = im.resize((round(im.width * r), round(im.height * r)), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def load_frames(task: str, sid: str, duration_s: float, fps: float = 1.0,
                max_edge: int | None = None, until: float | None = None,
                width: int = FRAME_WIDTH) -> tuple[list[MediaItem], dict]:
    """One frame per 1/fps s at the middle of its period from the sealed
    manifest (fps=1 -> index 8s+4). Send time = max(grid instant, manifest
    available_t). Stops at the manifest's last frame."""
    from fluid.data.frame_provenance import for_session
    manifest = for_session(task, sid)
    n = len(manifest.rows)
    horizon = duration_s if until is None else min(until, duration_s)
    period = 1.0 / fps
    out: list[MediaItem] = []
    n_late = 0
    max_late = 0.0
    k = 0
    while True:
        t_nom = (k + 0.5) * period
        if t_nom >= horizon:
            break
        idx = int(round(t_nom * FRAME_SRC_FPS))
        if idx >= n:
            break
        path, row = manifest.get(idx, width)
        t_av = float(row["available_t"])
        t_send = max(t_nom, t_av)
        if t_send >= horizon:
            break
        if t_av > t_nom + 1e-9:
            n_late += 1
            max_late = max(max_late, t_av - t_nom)
        # availability times are kept EXACTLY as the manifest states them (the audit
        # re-derives every frame time from the sealed manifest)
        out.append(MediaItem(t=t_send, kind="frame", payload=_maybe_downscale(path.read_bytes(), max_edge),
                             t0=t_av, t1=t_av, idx=idx, t_nominal=round(t_nom, 4)))
        k += 1
    info = {"manifest": manifest.identity(), "width": width, "n_frames": len(out),
            "frames_after_grid": n_late, "max_availability_lag_s": round(max_late, 4),
            "frame_pick": f"sealed manifest index {FRAME_SRC_FPS}s+{FRAME_SRC_FPS // 2} (mid-second), "
                          "sent at max(s + 0.5, manifest available_t)"}
    return out, info


def audio_path(src: dict | str | Path) -> Path:
    """The session's `audio_user.wav`: `src` is the bench session dict
    (fluid.data.loader, key `audio_user`) or the wav path itself."""
    return Path(src["audio_user"]) if isinstance(src, dict) else Path(src)


def read_user_audio(src: dict | str | Path) -> tuple[np.ndarray, dict]:
    """PCM16 samples + format info of the session's `audio_user.wav` (`src` as in
    `audio_path`)."""
    p = audio_path(src)
    with wave.open(str(p)) as w:
        info = {"path": str(p), "channels": w.getnchannels(), "rate": w.getframerate(),
                "sampwidth": w.getsampwidth(), "frames": w.getnframes(),
                "duration_s": round(w.getnframes() / w.getframerate(), 3)}
        raw = w.readframes(w.getnframes())
    if not raw or len(raw) != info["frames"] * info["channels"] * info["sampwidth"]:
        raise ValueError("empty or truncated PCM input")
    if info["rate"] != AUDIO_RATE or info["channels"] != 1 or info["sampwidth"] != 2:
        raise RuntimeError(f"unexpected bench audio format {info} (expected "
                           f"{AUDIO_RATE} Hz mono s16le)")
    return np.frombuffer(raw, dtype=np.int16), info


def load_audio_chunks(src: dict | str | Path, chunk_ms: int = CHUNK_MS,
                      until: float | None = None) -> tuple[list[MediaItem], dict]:
    x, info = read_user_audio(src)
    step = int(AUDIO_RATE * chunk_ms / 1000)
    if until is not None:
        x = x[:int(until * AUDIO_RATE)]
    out: list[MediaItem] = []
    for i, off in enumerate(range(0, len(x), step)):
        seg = x[off:off + step]
        t0 = off / AUDIO_RATE
        t1 = (off + len(seg)) / AUDIO_RATE
        out.append(MediaItem(t=t1, kind="audio", payload=seg.tobytes(),
                             t0=t0, t1=t1, idx=i))
    info["chunk_ms"] = chunk_ms
    return out, info


def build_schedule(task: str, sid: str, session: dict | str | Path, duration_s: float, *,
                   fps: float = 1.0, chunk_ms: int = CHUNK_MS, max_edge: int | None = None,
                   until: float | None = None, with_frames: bool = True) -> tuple[list[MediaItem], dict]:
    """The time-ordered send schedule of one session: `session` is the bench session
    dict (fluid.data.loader; its `audio_user` wav is chunked) or the wav path; the
    frames come from the sealed cache of (task, sid)."""
    horizon = duration_s if until is None else min(until, duration_s)
    audio, ainfo = load_audio_chunks(session, chunk_ms, horizon)
    frames, finfo = load_frames(task, sid, duration_s, fps, max_edge, until) if with_frames else ([], {})
    sched = sorted(audio + frames, key=lambda m: (m.t, 0 if m.kind == "audio" else 1))
    stats = {
        "n_audio_chunks": len(audio), "audio_bytes": sum(len(m.payload) for m in audio),
        "audio_info": ainfo, "n_frames": len(frames),
        "frame_bytes": sum(len(m.payload) for m in frames),
        "frame_bytes_mean": (round(sum(len(m.payload) for m in frames) / len(frames)) if frames else 0),
        "frames": finfo, "fps": fps,
        "frame_size": (f"{FRAME_WIDTH}-px sealed JPEG as-is" if not max_edge
                       else f"max edge {max_edge} (re-encoded q{JPEG_QUALITY}; diagnostic)"),
        "media_horizon_s": max((m.t for m in sched), default=0.0),
        "send_rule": "audio chunk at its END t1; frame at max(s + 0.5, manifest available_t) — "
                     "nothing is sent before it exists",
    }
    return sched, stats


def pcm_energy_dbfs(pcm: bytes) -> float:
    """RMS level of an s16le chunk in dBFS (-inf for digital silence)."""
    if not pcm:
        return float("-inf")
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
    return 20.0 * np.log10(rms) if rms > 0 else float("-inf")
