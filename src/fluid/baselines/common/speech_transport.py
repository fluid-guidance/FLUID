"""Measure per-sentence synthesis, then record actual FIFO playback intervals."""
from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path

from fluid.speech.tts.channel import SpeechChannel
from fluid.speech.tts.timeline import TimelineLog
from fluid.speech.tts.tts_client import TtsClient, endpoint_candidates
from fluid.evaluation.protocol.realtime_clock import TIME_MODEL, TtsClock

TRANSPORT_VERSION = "measured-rt/1"   # measured real-time clock: TTFA + TTS queue on the timeline
VOICE = None           # None = the server's pinned voice (one engine+voice per run)
SPEED = 1.0


class SpeechTransport:
    def __init__(self, out_dir: str | Path, endpoint_file: str | None = None,
                 voice: str | None = VOICE, speed: float = SPEED):
        out_dir = Path(out_dir)
        freeze = json.loads((out_dir / "freeze_manifest.json").read_text())
        self.namespace = freeze["sha256"]
        self.formal = freeze["run"]["run_purpose"] == "formal"
        out_dir.mkdir(parents=True, exist_ok=True)
        self._endpoint_file = endpoint_file
        self.voice, self.speed = voice, speed
        self.tts = None
        self.engine_info: dict = {}
        for f in self._endpoint_candidates():
            try:
                cli = TtsClient(endpoint_file=f, timeout_s=120.0, namespace=self.namespace, fresh=self.formal)
            except Exception:  # noqa: BLE001
                continue
            h = cli.health()
            if h:
                self.tts, self.engine_info = cli, h
                break
        self.n_utts = 0
        self.synth_errors = 0
        self.synth_ms_total = 0.0
        self._finalized = False
        # measured-rt/1: the TTS server is a sequential resource of this session
        self.tts_clock = TtsClock("tts")
        if self.tts is None:
            raise RuntimeError(
                "no live TTS server on any known endpoint "
                f"({self._endpoint_candidates()}) — start one "
                "(fluid speech tts-server --engine kokoro --device cuda)")

        if not self.engine_info.get("device") or not self.engine_info.get("server_identity"):
            raise RuntimeError("TTS device or server identity missing")
        self.tl = TimelineLog(str(out_dir / "speech_timeline.jsonl"))
        self.ch = SpeechChannel(self.tl)

    def _endpoint_candidates(self) -> list[str | None]:
        """Endpoint files to try, in order: the explicit one, else $FLUID_TTS_ENDPOINT_FILE
        (fluid.speech.tts.tts_client.endpoint_candidates) or FLUID_TTS_URL."""
        return endpoint_candidates(self._endpoint_file) or [None]

    def _synth_failover(self, text: str) -> dict:
        """One synth with a bounded retry against the SAME server. A session is
        bound to one TTS server identity (measured-rt/1: one sequential resource
        whose latency the run measures); after a transient failure we re-read
        the endpoint file and retry only if the server there reports the same
        `server_identity`. A restarted or different server fails the session
        (resumable) instead of silently changing the measured resource."""
        try:
            return self.tts.synth(text, voice=self.voice, speed=self.speed)
        except Exception as first_exc:  # noqa: BLE001
            import time as _time
            _time.sleep(3.0)
            expected = (self.engine_info or {}).get("server_identity")
            for f in self._endpoint_candidates():
                try:
                    cli = TtsClient(endpoint_file=f, timeout_s=120.0, namespace=self.namespace, fresh=self.formal)
                except Exception:  # noqa: BLE001
                    continue
                h = cli.health()
                if not h:
                    continue
                if expected is not None and h.get("server_identity") != expected:
                    raise RuntimeError(
                        "TTS server identity changed mid-session (restart or different server): "
                        "the session is bound to one measured TTS resource") from first_exc
                self.tts = cli
                self.engine_info = h
                return self.tts.synth(text, voice=self.voice, speed=self.speed)
            raise first_exc

    def speak_rt(self, utt_id: str, t_decision: float, sentences: list[dict],
                 kind: str = "announce") -> dict | None:
        """measured-rt/1 emission. `sentences` = [{"text", "t_text_ready"}] in
        order (t_text_ready = the arrival of the token that completed the
        sentence, on the session clock). Each sentence is synthesized live on
        the TTS server; its audio exists at max(t_text_ready, tts_free) +
        measured TTFA and is queued for sequential playback (t_audible = the
        channel's playback_start). Returns per-sentence timing. A failed synthesis aborts the session."""
        self.ch.advance(t_decision)
        self.tl.log("decision_ready", t_decision, utt=utt_id, kind=kind)
        timing = []
        for s in sentences:
            text = (s.get("text") or "").strip()
            if not text:
                continue
            i = len(timing)
            segment_id = f"{utt_id}.{i}"
            try:
                r = self._synth_failover(text)
            except Exception as exc:  # noqa: BLE001
                self.synth_errors += 1
                self.tl.log("tts_synth_done", float(s["t_text_ready"]), utt=utt_id, seg=segment_id, error=str(exc)[:200])
                raise
            if (any(type(r.get(k)) not in (float, int) or not math.isfinite(r[k]) or r[k] < 0
                    for k in ("ttfa_ms", "synth_ms", "duration_s"))
                    or not r["duration_s"] or r["ttfa_ms"] > r["synth_ms"]):
                raise RuntimeError("invalid playback timing from TTS server")
            if self.formal and r["cached"]:
                raise RuntimeError("formal TTS synthesis was replayed")
            t_tts_start, t_audio_ready = self.tts_clock.schedule(
                float(s["t_text_ready"]), float(r["ttfa_ms"]), float(r["synth_ms"]))
            self.tl.log("tts_synth_done", self.tts_clock.free_at, utt=utt_id, seg=segment_id, ms=r["synth_ms"],
                        cached=r["cached"], ttfa_ms=r.get("ttfa_ms"), engine=r.get("engine"),
                        text_ready=round(float(s["t_text_ready"]), 3),
                        audio_ready=round(t_audio_ready, 3))
            self.synth_ms_total += float(r["synth_ms"] or 0.0)
            self.ch.emit(t_audio_ready, utt_id, segment_id, r["duration_s"], kind)
            timing.append({"seg": i, "t_text_ready": round(float(s["t_text_ready"]), 3),
                           "t_tts_start": round(t_tts_start, 3), "t_audio_ready": round(t_audio_ready, 3),
                           "ttfa_ms": r.get("ttfa_ms"), "synth_ms": r.get("synth_ms"),
                           "dur_s": r["duration_s"], "tts_free_at": round(self.tts_clock.free_at, 3)})
        if not timing:
            raise ValueError("speech response contains no speakable text")
        self.n_utts += 1
        return {"utt_id": utt_id, "n_seg": len(timing), "segments": timing,
                "t_audio_ready": timing[0]["t_audio_ready"],
                "dur_s": round(sum(float(x["dur_s"]) for x in timing), 3)}

    def advance(self, t: float) -> None:
        self.ch.advance(t)

    def finalize(self) -> dict[str, dict]:
        """Drain playback, close the timeline, and return per-utterance
        played intervals {utt_id: {audio_start_s, audio_end_s, n_seg,
        played_s}} derived from the instrumented playback events (never from
        text length)."""
        if self._finalized:
            raise RuntimeError("finalize() called twice")
        self._finalized = True
        self.ch.advance(1e12)
        out: dict[str, dict] = {}
        for r in self.tl.rows:
            u = r.get("utt")
            if not u:
                continue
            if r["ev"] == "playback_start":
                out.setdefault(u, {"audio_start_s": r["t"], "audio_end_s": None,
                                   "n_seg": 0, "played_s": 0.0})
                out[u]["n_seg"] += 1
            elif r["ev"] == "playback_end" and u in out:
                out[u]["audio_end_s"] = r["t"]
                out[u]["played_s"] = round(
                    out[u]["played_s"] + float(r.get("played_s") or 0.0), 3)
        self.tl.close()
        return out

    def meta(self) -> dict:
        """Provenance block for run_params.json."""
        return {
            "adapter": f"transport-only ({TRANSPORT_VERSION})",
            "engine": self.engine_info.get("engine", "unknown"),
            "voice": self.engine_info.get("voice", self.voice),
            "sample_rate": self.engine_info.get("sample_rate"),
            "engine_streaming_output": self.engine_info.get("streaming_output"),
            "speed": self.speed, "seed": self.engine_info.get("seed", 0),
            "endpoint": self.tts.base,
            # the ONE TTS server this session was bound to; a change
            # mid-session fails the session (_synth_failover)
            "server_identity": self.engine_info.get("server_identity"),
            "run_namespace": getattr(self.tts, "run_namespace", None),
            "fresh_synthesis": self.formal,
            "segmenter": "protocol.stream_timing ((?<=[.!?])\\s+)",
            "time_model": TIME_MODEL,
            "engine_device": self.engine_info.get("device"),
            "timestamp_semantics": (
                "measured-rt/1: per sentence t_tts_start = max(t_text_ready, tts_free), "
                "t_audio_ready = t_tts_start + measured TTFA, TTS busy for the "
                "synthesis; playback sequential (t_audible = playback_start = first audible "
                "sample, queues behind the system's own previous utterance)"),
            "tts_clock": self.tts_clock.state(),
            "stop_policy": "FIFO, no interruption",
            "stats": {"utts": self.n_utts, "synth_errors": self.synth_errors,
                      "synth_ms_total": round(self.synth_ms_total, 1)},
        }


@contextmanager
def session_speech(out_dir, args):
    """On failure close the trace without simulating successful queue drain."""
    speech = SpeechTransport(out_dir, endpoint_file=args.tts_endpoint_file) if args.speech else None
    try:
        yield speech
    finally:
        if speech is not None:
            speech.tl.close()
