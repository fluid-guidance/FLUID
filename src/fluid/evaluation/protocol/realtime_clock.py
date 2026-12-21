"""Strict measured real-time clock: ONE time model for every system
(ProAssist, VideoLLM-online, JoyAI; text-to-speech as transport only).

Principle: everything that really computes advances the same session clock.

  * a system owns ONE sequential compute resource (one model process,
    batch size 1): an inference issued for an input available at t_in starts at
    t_start = max(t_in, free_at) and keeps the resource busy until t_start + Δ
    (Δ = measured wall-clock of that call); the next call can start no earlier;
  * inputs are consumed in ARRIVAL order (frames at their capture time, ASR
    events at t_avail = audio end + recognition compute, GT rows at their release
    time); nothing is processed at a timestamp earlier than its availability;
  * a spoken line is timed per sentence: t_text_ready = the arrival of the token
    that completed the sentence; the TTS server is a second sequential resource:
    t_tts_start = max(t_text_ready, tts_free), t_audio_ready = t_tts_start + TTFA;
  * playback is sequential per system: t_audible = max(t_audio_ready, previous
    playback end) = the first sample the user can hear = the evaluation `t`.

Every voiced output carries the full trace (TRACE_FIELDS) for audit; the scorer
uses `t_audible` for timing and the actual instructor prefix at decision for admissibility.
"""
from __future__ import annotations

from pathlib import Path
import subprocess

TIME_MODEL = "measured-rt/1"

TRACE_FIELDS = ("t_asr_avail", "t_input_avail", "t_infer_start", "t_perception_done",
                "t_gen_start", "t_decision", "t_first_token", "t_text_ready",
                "t_tts_start", "t_audio_ready", "t_audible", "t_end")


class ServerClock:
    """One sequential compute resource. `start` = earliest possible start of a
    call whose input is available at t_avail; `occupy` books the call."""

    def __init__(self, name: str = "gpu"):
        self.name = name
        self.free_at = 0.0
        self.n_calls = 0
        self.busy_s = 0.0
        self.wait_s = 0.0          # total time inputs waited for the resource

    def start(self, t_avail: float) -> float:
        return max(float(t_avail), self.free_at)

    def occupy(self, t_start: float, wall_ms: float) -> float:
        d = max(0.0, float(wall_ms or 0.0)) / 1000.0
        end = float(t_start) + d
        self.free_at = max(self.free_at, end)
        self.n_calls += 1
        self.busy_s += d
        return end

    def call(self, t_avail: float, wall_ms: float) -> tuple[float, float]:
        s = self.start(t_avail)
        self.wait_s += s - float(t_avail)
        return s, self.occupy(s, wall_ms)

    def state(self) -> dict:
        return {"name": self.name, "free_at": round(self.free_at, 3), "n_calls": self.n_calls,
                "busy_s": round(self.busy_s, 3), "wait_s": round(self.wait_s, 3)}


class TtsClock(ServerClock):
    """The TTS server as a sequential resource of this session. Returns
    (t_tts_start, t_audio_ready): first audio exists TTFA after synthesis starts;
    the server stays busy for the whole synthesis."""

    def schedule(self, t_text_ready: float, ttfa_ms: float, synth_ms: float) -> tuple[float, float]:
        s = self.start(t_text_ready)
        self.wait_s += s - float(t_text_ready)
        ttfa = max(0.0, float(ttfa_ms or 0.0))
        self.occupy(s, max(float(synth_ms or 0.0), ttfa))
        return s, s + ttfa / 1000.0


from fluid.evaluation.protocol.stream_timing import sentence_times  # noqa: E402,F401  (re-exported: the one observed-boundary implementation)


def check_trace(tr: dict, tol: float = 1e-6) -> list[str]:
    """Monotone chain: every present timestamp >= the previous present one."""
    bad, prev, prev_k = [], None, None
    for k in TRACE_FIELDS:
        v = tr.get(k)
        if v is None:
            continue
        v = float(v)
        if prev is not None and v + tol < prev:
            bad.append(f"{k}={v:.3f} < {prev_k}={prev:.3f}")
        prev, prev_k = v, k
    return bad


def hardware_info() -> dict:
    """GPU name / driver / compute mode of the running process's node (nvidia-smi)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_mode",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10, check=True).stdout
        rows = [r.strip() for r in out.splitlines() if r.strip()]
        return {"gpus": rows, "n_gpus": len(rows)}
    except Exception as e:  # noqa: BLE001
        return {"gpus": [], "n_gpus": 0, "error": str(e)[:80]}


def hardware_from_file(path: str | None) -> dict:
    """A remote model's inventory is never inferred from the client host."""
    if not path:
        return {"source": "unknown"}
    rows = [r.strip() for r in Path(path).read_text().splitlines() if r.strip()]
    if not rows:
        raise ValueError(f"empty server hardware record: {path}")
    return {"gpus": rows, "n_gpus": len(rows), "source": path}


def time_model_block(system: str, backend: str, precision: str, batch_size: int,
                     max_model_len, generation_limit, kv_cache: str, concurrency: str,
                     hardware: dict, extra: dict | None = None) -> dict:
    """Record the measured clock and the model host supplied by the driver."""
    return {"time_model": TIME_MODEL,
            "rule": "one sequential compute resource per system (batch 1): a call for an input "
                    "available at t_in starts at max(t_in, free_at) and blocks the resource for "
                    "its measured wall-clock; inputs consumed in arrival order; per-sentence "
                    "t_text_ready = arrival of the sentence-completing token; TTS = second "
                    "sequential resource (t_audio_ready = max(t_text_ready, tts_free) + TTFA); "
                    "t_audible = max(t_audio_ready, previous playback end) = the scored time",
            "system": system, "backend": backend, "precision": precision, "batch_size": batch_size,
            "max_model_len": max_model_len, "generation_limit": generation_limit,
            "kv_cache": kv_cache, "concurrency": concurrency,
            "hardware": hardware, **(extra or {})}
