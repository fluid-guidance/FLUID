"""Session recorder of the Gemini Live driver: raw event log, recorded
input-release log, usage log, the speech-timeline schema, the
played-audio model and the per-response measured-rt/1 trace.

Playback model (what a real client does with a realtime API's audio): output
PCM arrives in deltas faster than realtime and is played back sequentially at
1x from the moment the first delta arrives (utterance onset = first audible
sample = arrival of the first audio delta, or the end of the previous
utterance if the lane is still busy). An interruption signalled by the API's
own machinery (`server_content.interrupted`) stops playback NOW: what was
heard is the prefix up to that instant, the rest of the buffered audio is
discarded — the vendor reference clients' behaviour, i.e. layer-1 native
interruption, never an added policy. Played audio is irrevocable.

measured-rt/1 trace of a native-audio system (no text stage, no TTS):
    t_input_avail   the last realtime input the model could have used (the
                    send time of the last media chunk / check-in before the
                    response's first server event)
    t_infer_start   = t_input_avail, DECLARED: the server-side start is not
                    observable; the earliest possible start is the last input
    t_decision      arrival of the response's first server event (the API
                    announces the response only by starting it)
    t_first_token   arrival of the first delta (audio or transcript)
    t_text_ready    = t_audio_ready = arrival of the first AUDIO delta (audible
                    content exists; there is no separate text stage)
    t_audible       playback start (max(first audio delta, previous playback end))
    t_end           playback end (or the interruption instant)
    sentences       per-sentence arrival of the OUTPUT TRANSCRIPTION delta that
                    completed the sentence (observed-deltas/1; diagnostic: the
                    transcript trails the audio it describes)
Every timestamp is the paced session clock at a real wall-clock event; nothing
is estimated or back-filled.

Products per session (session media time):
  events.jsonl          every API event (payload elided), both timebases
  feed_log.jsonl        RECORDED input release: one row per audio chunk / frame
                        actually sent, with the content span and the send time
  usage.jsonl           per-response usage as reported by the API (+ epoch/phase)
  speech_timeline.jsonl TimelineLog vocabulary (playback_start/end/
                        stopped, abort_request, user_onset/offset, decision_ready)
  responses.jsonl       one row per AUDIBLE utterance (driver format + played
                        interval + interrupted flag + trace + GT provenance)
  decisions.jsonl       every response incl. silent/empty/discarded ones and
                        every check-in decision (diagnostics, never scored)
  output.wav            session-aligned 24 kHz track of what was played
  utts/<rid>.wav        played prefix of each utterance; <rid>.full.wav = the
                        full received audio when the utterance was interrupted
"""
from __future__ import annotations

import json
import math
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fluid.speech.tts.timeline import TimelineLog
from fluid.evaluation.protocol.stream_timing import record_snapshot, sentence_times

UNDERRUN_TOL_S = 0.05


@dataclass
class ResponseState:
    rid: str
    trigger: str                 # vad_turn | seed_violation | seed_leak
    t_decision: float            # media time of the response's first server event
    query: str | None = None
    t_input_avail: float | None = None
    received: bytearray = field(default_factory=bytearray)
    played: bytearray = field(default_factory=bytearray)
    audio_start: float | None = None
    cursor: float | None = None  # playback end position of what has been scheduled
    audio_end: float | None = None
    interrupted: bool = False
    stop_reason: str | None = None
    t_stop: float | None = None  # the interruption instant (playback stopped there)
    discarded: str | None = None # reason the response never reached playback
    drop_tail: bool = False      # ignore late audio deltas after an interruption
    transcript: str = ""
    tr_trace: list = field(default_factory=list)   # observed transcript snapshots
    status: str | None = None
    done_t: float | None = None
    first_audio_t: float | None = None
    first_text_t: float | None = None
    n_audio_deltas: int = 0
    underrun_s: float = 0.0
    usage: dict | None = None
    extra: dict = field(default_factory=dict)

    @property
    def played_s(self) -> float:
        return 0.0 if self.audio_start is None or self.audio_end is None \
            else max(0.0, self.audio_end - self.audio_start)


class SessionRecorder:
    def __init__(self, out_dir: str | Path, clock, *, session_duration_s: float,
                 output_rate: int = 24000, system: str = "gemini_live",
                 keep_raw_events: bool = True):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "utts").mkdir(exist_ok=True)
        self.clock = clock
        self.rate = output_rate
        self.bps = output_rate * 2
        self.duration = float(session_duration_s)
        self.system = system
        self.epoch = 1
        self._ev = (self.out_dir / "events.jsonl").open("w") if keep_raw_events else None
        self._feed = (self.out_dir / "feed_log.jsonl").open("w")
        self._usage = (self.out_dir / "usage.jsonl").open("w")
        self._tl_rows: list[dict] = []
        self.responses: dict[str, ResponseState] = {}
        self.order: list[str] = []
        self.decisions: list[dict] = []
        self.playing: ResponseState | None = None
        self.lane_end = 0.0
        self.last_assistant_end: float | None = None
        self.user_active = False
        self.n_user_turns = 0
        self.usage_totals: dict[str, float] = {}
        self.feed_stats = {"audio_chunks": 0, "audio_bytes": 0, "frames": 0, "frame_bytes": 0,
                           "first_audio_t": None, "last_audio_t1": None, "last_frame_t": None,
                           "frames_delayed": 0, "max_frame_delay_s": 0.0}
        self.counters: dict[str, int] = {}
        self._finalized = False

    # ------------------------------------------------------------ basics
    def now(self) -> float:
        return round(self.clock.media(), 4)

    def count(self, key: str, n: int = 1) -> None:
        self.counters[key] = self.counters.get(key, 0) + n

    def log(self, ev: str, **kw) -> dict:
        row = {"ev": ev, "t_media": self.now(), "t_wall": round(self.clock.wall(), 4),
               "epoch": self.epoch, "t_unix": round(time.time(), 3), **kw}
        if self._ev:
            self._ev.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            self._n_ev = getattr(self, "_n_ev", 0) + 1
            if self._n_ev % 20 == 0 or ev in ("response_created", "response_done", "interrupted", "reseed_done",
                                             "seed_output_violation", "seed_leak", "go_away", "conn_error",
                                             "session_error", "connect_error", "budget_exceeded"):
                self._ev.flush()          # live progress / crash forensics on NFS
        return row

    def _tl(self, ev: str, t: float, utt: str | None = None, seg: str | None = None, **x):
        self._tl_rows.append({"ev": ev, "t": round(float(t), 3), "utt": utt, "seg": seg, **x})

    # ------------------------------------------------------------ input side
    def feed_audio(self, t0: float, t1: float, n_bytes: int, t_send: float | None = None,
                   phase: str = "live") -> None:
        t_send = self.now() if t_send is None else t_send
        self._feed.write(json.dumps({"ev": "audio", "t_send": round(t_send, 4),
                                     "t0": t0, "t1": t1, "bytes": n_bytes, "phase": phase,
                                     "epoch": self.epoch}) + "\n")
        fs = self.feed_stats
        fs["audio_chunks"] += 1
        fs["audio_bytes"] += n_bytes
        fs["first_audio_t"] = t0 if fs["first_audio_t"] is None else fs["first_audio_t"]
        fs["last_audio_t1"] = t1
        if fs["audio_chunks"] % 100 == 0:
            self._feed.flush()

    def feed_frame(self, t_frame: float, idx: int, n_bytes: int, t_send: float | None = None,
                   t_nominal: float | None = None, delayed: bool = False, phase: str = "live") -> None:
        t_send = self.now() if t_send is None else t_send
        self._feed.write(json.dumps({"ev": "frame", "t_send": round(t_send, 4),
                                     "t_frame": t_frame, "t_nominal": t_nominal, "idx": idx,
                                     "bytes": n_bytes, "delayed": delayed, "phase": phase,
                                     "epoch": self.epoch}) + "\n")
        fs = self.feed_stats
        fs["frames"] += 1
        fs["frame_bytes"] += n_bytes
        fs["last_frame_t"] = t_frame
        if delayed:
            fs["frames_delayed"] += 1
            fs["max_frame_delay_s"] = max(fs["max_frame_delay_s"], round(t_send - t_frame, 3))

    def begin_response(self, rid: str, trigger: str, *, query: str | None = None,
                       t_input_avail: float | None = None, t_decision: float | None = None,
                       **extra) -> ResponseState:
        """`t_decision` defaults to now: the response's first server event."""
        if rid in self.responses:
            return self.responses[rid]
        t = self.now()
        if t_decision is not None:
            extra = {"t_first_event": t, **extra}
            t = round(float(t_decision), 4)
        r = ResponseState(rid=rid, trigger=trigger, t_decision=t, query=query,
                          t_input_avail=t_input_avail, extra=dict(extra))
        self.responses[rid] = r
        self.order.append(rid)
        self._tl("decision_ready", t, utt=rid, kind=trigger)
        self.log("response_created", rid=rid, trigger=trigger, t_input_avail=t_input_avail)
        return r

    def _schedule(self, r: ResponseState, pcm: bytes, t_arr: float) -> None:
        if r.audio_start is None:
            start = max(t_arr, self.lane_end)
            r.audio_start, r.cursor = start, start
            self.playing = r
            self._tl("playback_start", start, utt=r.rid, seg=f"{r.rid}:0", kind=r.trigger,
                     arrival_t=round(t_arr, 3))
        elif t_arr > r.cursor + UNDERRUN_TOL_S:
            # the buffer ran dry before this delta arrived: the listener hears a
            # gap; keep the waveform honest with silence of that length
            gap = t_arr - r.cursor
            r.played += bytes(2 * int(gap * self.rate))
            r.underrun_s += gap
            r.cursor = t_arr
        r.played += pcm
        r.cursor += len(pcm) / self.bps
        self.lane_end = r.cursor

    def audio_delta(self, rid: str, pcm: bytes) -> None:
        r = self.responses.get(rid)
        if r is None or not pcm:
            return
        t = self.now()
        r.n_audio_deltas += 1
        if r.first_audio_t is None:
            r.first_audio_t = t
        if r.discarded or r.drop_tail:
            self.count("audio_deltas_dropped")
            return
        r.received += pcm
        self._schedule(r, pcm, t)

    def transcript_delta(self, rid: str, text: str) -> None:
        r = self.responses.get(rid)
        if r is None or not text:
            return
        t = self.now()
        if r.first_text_t is None:
            r.first_text_t = t
        r.transcript += text
        record_snapshot(r.tr_trace, r.transcript, t * 1000.0)

    def discard(self, rid: str, reason: str) -> None:
        r = self.responses.get(rid)
        if r is None:
            return
        if r.audio_start is not None and r.played:
            return                     # already audible: cannot be un-said
        r.discarded = reason
        self.log("response_discarded", rid=rid, reason=reason)

    def end_response(self, rid: str, status: str | None = None, usage: dict | None = None,
                     **extra) -> ResponseState | None:
        r = self.responses.get(rid)
        if r is None:
            return None
        r.done_t = self.now()
        r.status = status
        r.extra.update(extra)
        if usage:
            self.add_usage(rid, usage)
        if r.audio_start is not None and not r.interrupted and r.audio_end is None:
            r.audio_end = r.cursor
            self.last_assistant_end = max(self.last_assistant_end or 0.0, r.audio_end)
            self._tl("playback_end", r.cursor, utt=rid, seg=f"{rid}:0",
                     played_s=round(r.audio_end - r.audio_start, 3))
        self.log("response_done", rid=rid, status=status, trigger=r.trigger,
                 audio_s=round(len(r.received) / self.bps, 3), text=r.transcript[:200])
        return r

    def interrupt(self, reason: str, *, rid: str | None = None) -> dict | None:
        """The API's own interruption signal arrived NOW: stop playback of
        whatever is audible, drop what was buffered but not yet heard."""
        t = self.now()
        self.log("interrupt", reason=reason, rid=rid)
        stopped = None
        acted = False
        for r in list(self.responses.values()):
            if r.discarded or r.audio_start is None:
                continue
            if r.audio_end is not None and r.audio_end <= t:
                continue                                   # already finished playing
            if r.cursor is None or r.cursor <= t + 1e-6:
                continue
            if t <= r.audio_start + 1e-6:
                # queued behind the lane, nothing audible yet -> never heard
                self._tl_rows = [row for row in self._tl_rows
                                 if not (row["ev"] == "playback_start" and row["utt"] == r.rid)]
                self._tl("queue_cancelled", t, utt=r.rid, reason=reason)
                r.audio_start, r.cursor = None, None
                r.played = bytearray()
                r.discarded = "cancelled_before_onset"
                r.drop_tail = True
                self.count("cancelled_before_onset")
                acted = True
                continue
            played_s = t - r.audio_start
            keep = 2 * int(played_s * self.rate)
            r.played = r.played[:keep]
            r.cursor = t
            r.audio_end = t
            r.interrupted = True
            r.stop_reason = reason
            r.t_stop = t
            r.drop_tail = True
            self._tl("playback_stopped", t, utt=r.rid, seg=f"{r.rid}:0", reason=reason,
                     played_s=round(played_s, 3))
            self.count("interrupted")
            acted = True
            stopped = {"rid": r.rid, "played_ms": int(played_s * 1000)}
        if acted:
            # the API's interruption signal acted on our playback: the stop
            # request the turn-taking reader pairs with playback_stopped
            self._tl("abort_request", t, reason=reason)
        self.lane_end = min(self.lane_end, t)
        if self.playing is not None and (self.playing.cursor is None or self.playing.cursor <= t + 1e-6):
            self.playing = None
        if stopped:
            self.last_assistant_end = max(self.last_assistant_end or 0.0, t)
        return stopped

    def add_usage(self, rid: str | None, usage: dict, **meta) -> None:
        """One usage.jsonl row per API usage report. `meta` (epoch / phase) is
        written next to the usage block so a reviewer can attribute every
        token count to a session restart."""
        self._usage.write(json.dumps({"t_media": self.now(), "rid": rid, **meta, "usage": usage},
                                     default=str) + "\n")
        self._usage.flush()
        if rid and rid in self.responses and self.responses[rid].usage is None:
            self.responses[rid].usage = usage

        def walk(prefix: str, d):
            for k, v in (d or {}).items():
                if isinstance(v, dict):
                    walk(f"{prefix}{k}.", v)
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    self.usage_totals[f"{prefix}{k}"] = self.usage_totals.get(f"{prefix}{k}", 0) + v
        walk("", usage)

    # ------------------------------------------------------------ trace
    def _timing(self, r: ResponseState) -> dict:
        firsts = [x for x in (r.first_audio_t, r.first_text_t) if x is not None]
        t_first_token = min(firsts) if firsts else r.t_decision
        t_in = r.t_input_avail if r.t_input_avail is not None else r.t_decision
        sentences: list[dict] = []
        sent_note = None
        if r.transcript.strip() and r.tr_trace:
            try:
                for s_ in sentence_times(r.transcript, r.tr_trace):
                    sentences.append({"text": s_["text"], "t_text_ready": round(float(s_["t_ms"]) / 1000.0, 3),
                                      "source_end_char": s_["source_end_char"],
                                      "timing_source": s_["timing_source"],
                                      "note": "arrival of the output-transcription delta completing the "
                                              "sentence (trails the audio it transcribes)"})
            except ValueError as ex:
                sent_note = f"transcript sentence timing unavailable: {ex}"
        last_tr = round(float(r.tr_trace[-1]["t_ms"]) / 1000.0, 3) if r.tr_trace else None
        return {
            "raw_text": r.transcript,
            "deltas": [[int(row["cumulative_chars"]), round(float(row["t_ms"]), 3)] for row in r.tr_trace],
            "t_input_avail": round(t_in, 3), "t_asr_avail": None,
            "t_infer_start": round(t_in, 3), "t_perception_done": None, "t_gen_start": None,
            "t_decision": round(r.t_decision, 3), "t_first_token": round(t_first_token, 3),
            "t_text_ready": (round(r.first_audio_t, 3) if r.first_audio_t is not None else None),
            "t_tts_start": None,
            "t_audio_ready": (round(r.first_audio_t, 3) if r.first_audio_t is not None else None),
            "t_audible": (round(r.audio_start, 3) if r.audio_start is not None else None),
            "t_end": (round(r.audio_end, 3) if r.audio_end is not None else None),
            "t_gen_done": (round(r.done_t, 3) if r.done_t is not None else None),
            "wall_ms": {"input_to_first_event": round((r.t_decision - t_in) * 1000.0, 1),
                        "first_event_to_first_audio": (round((r.first_audio_t - r.t_decision) * 1000.0, 1)
                                                       if r.first_audio_t is not None else None),
                        "playback_queue": (round((r.audio_start - r.first_audio_t) * 1000.0, 1)
                                           if r.audio_start is not None and r.first_audio_t is not None else None)},
            "sentences": sentences, "sentence_note": sent_note,
            "transcript": {"t_first": (round(r.first_text_t, 3) if r.first_text_t is not None else None),
                           "t_last": last_tr, "n_deltas": len(r.tr_trace)},
            "server_free_at": None, "native_audio_output": True,
            "note": ("native-audio API: t_infer_start = t_input_avail (declared, server start unobservable); "
                     "t_decision = first server event of the response; t_text_ready = t_audio_ready = first "
                     "audio delta (no text / TTS stage); t_audible = playback start; every value is the paced "
                     "session clock at a real wall-clock event"),
        }

    # ------------------------------------------------------------ finalize
    def _write_wav(self, path: Path, pcm: bytes) -> None:
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.rate)
            w.writeframes(pcm)

    def close(self):
        for stream in (self._ev, self._feed, self._usage):
            if stream:
                stream.close()

    def finalize(self) -> dict:
        if self._finalized:
            raise RuntimeError("finalize() called twice")
        self._finalized = True
        t_end = self.now()
        for r in self.responses.values():
            if r.done_t is None and r.discarded is None:
                self.end_response(r.rid, status="unfinished_at_session_end")
        track_len = int(math.ceil(max(self.duration, self.lane_end, 0.0) * self.rate))
        track = np.zeros(track_len, dtype=np.int16)
        rows, n_spoken, n_untranscribed, talk = [], 0, 0, 0.0
        for rid in self.order:
            r = self.responses[rid]
            audible = r.audio_start is not None and len(r.played) > 0 and r.audio_end is not None \
                and r.audio_end > r.audio_start + 1e-6
            outcome = "spoken" if audible else (r.discarded or "empty")
            self.decisions.append({
                "t": r.t_decision, "kind": "response", "rid": rid, "trigger": r.trigger,
                "outcome": outcome, "status": r.status, "text": r.transcript.strip()[:300],
                "audio_start_s": r.audio_start, "audio_end_s": r.audio_end,
                "interrupted": r.interrupted, "received_s": round(len(r.received) / self.bps, 3),
                "gt_last_uid": r.extra.get("gt_last_uid"), "epoch": r.extra.get("epoch"),
                "phase": r.extra.get("phase")})
            if not audible:
                continue
            n_spoken += 1
            pos = int(round(r.audio_start * self.rate))
            seg = np.frombuffer(bytes(r.played), dtype=np.int16)
            end = min(pos + len(seg), track_len)
            if end > pos:
                track[pos:end] = seg[:end - pos]
            self._write_wav(self.out_dir / "utts" / f"{rid}.wav", bytes(r.played))
            if r.interrupted:
                self._write_wav(self.out_dir / "utts" / f"{rid}.full.wav", bytes(r.received))
            text_full = r.transcript.strip()
            text = text_full
            if r.interrupted and r.t_stop is not None and r.tr_trace:
                # arrival-prefix rule (DIAGNOSTIC; the driver replaces `text` of interrupted rows
                # by the transcription of the played prefix, played_text.py): the transcript
                # received before the interruption instant — transcript deltas run ahead of the
                # 1x playback, so this still over-includes unplayed words
                pre = [row for row in r.tr_trace if float(row["t_ms"]) <= r.t_stop * 1000.0 + 1e-6]
                text = (pre[-1]["text"] if pre else "").strip()
            if not text:
                n_untranscribed += 1
            talk += r.audio_end - r.audio_start
            timing = self._timing(r)
            row = {
                "response_id": rid, "utt_id": rid,
                "triggered_at_second": round(r.t_decision, 3),
                "done_at_second": round(r.done_t, 3) if r.done_t is not None else None,
                "text": text, "text_full": text_full, "transcript_missing": not text,
                "text_truncated_at_stop": bool(r.interrupted and text != text_full),
                "t_stop": (round(r.t_stop, 3) if r.t_stop is not None else None),
                "audio_start_s": round(r.audio_start, 3), "audio_end_s": round(r.audio_end, 3),
                "audio_duration_sec": round(r.audio_end - r.audio_start, 3),
                "received_audio_sec": round(len(r.received) / self.bps, 3),
                "first_audio_arrival_s": (round(r.first_audio_t, 3)
                                          if r.first_audio_t is not None else None),
                "interrupted": r.interrupted, "stop_reason": r.stop_reason,
                "underrun_s": round(r.underrun_s, 3),
                "src_trigger": r.trigger, "query": r.query, "status": r.status,
                "output_modality": "native_audio", "native_audio": True,
                "usage": r.usage,
                # measured-rt/1 trace + decision provenance (normalize / candidate stream read
                # them at the top level)
                "timing": timing, "t_text_ready": timing["t_text_ready"],
                "t_decided": round(r.t_decision, 3),
                "t_input_avail": timing["t_input_avail"],
                "gt_last_uid": r.extra.get("gt_last_uid"),
                "gt_last_release_t": r.extra.get("gt_last_release_t"),
            }
            if r.extra.get("history_cutoff_t") is not None:
                row["history_cutoff_t"] = round(float(r.extra["history_cutoff_t"]), 3)
            keep = {k: v for k, v in r.extra.items()
                    if k not in ("gt_last_uid", "gt_last_release_t", "history_cutoff_t")}
            if keep:
                row["extra"] = keep
            rows.append(row)
        rows.sort(key=lambda x: x["audio_start_s"])
        (self.out_dir / "responses.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in rows))
        self.decisions.sort(key=lambda d: d["t"])
        (self.out_dir / "decisions.jsonl").write_text(
            "".join(json.dumps(d, ensure_ascii=False, default=str) + "\n" for d in self.decisions))
        self._write_wav(self.out_dir / "output.wav", track.tobytes())
        tl = TimelineLog(str(self.out_dir / "speech_timeline.jsonl"))
        for row in sorted(self._tl_rows, key=lambda x: x["t"]):
            x = {k: v for k, v in row.items() if k not in ("ev", "t", "utt", "seg")}
            try:
                tl.log(row["ev"], row["t"], utt=row["utt"], seg=row["seg"], **x)
            except ValueError:
                self.log("timeline_extra", **row)
        tl.close()
        self.close()
        minutes = self.duration / 60.0 if self.duration else 0.0
        return {
            "responses_total": len(self.responses), "spoken": n_spoken,
            "interrupted": self.counters.get("interrupted", 0),
            "cancelled_before_onset": self.counters.get("cancelled_before_onset", 0),
            "empty": sum(1 for d in self.decisions if d.get("outcome") == "empty"),
            "discarded": sum(1 for r in self.responses.values() if r.discarded),
            "untranscribed_spoken": n_untranscribed,
            "talk_time_s": round(talk, 2),
            "voice_rate_per_min": round(n_spoken / minutes, 3) if minutes else None,
            "user_vad_turns": self.n_user_turns,
            "underrun_s": round(sum(r.underrun_s for r in self.responses.values()), 3),
            "playback_drain_past_end_s": round(max(0.0, self.lane_end - self.duration), 2),
            "media_end_t": round(t_end, 2), "wall_s": round(self.clock.wall(), 1),
            "paused_total_s": round(self.clock.paused_total_s, 2),
            "feed": self.feed_stats, "usage_totals": self.usage_totals,
            "counters": self.counters,
        }
