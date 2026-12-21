"""Offline scripted Live API for the Gemini driver (no network, no key, no cost).

Reproduces the API SURFACE the backend calls (`client.aio.live.connect`,
`send_realtime_input`, `send_client_content`, `receive`) and the EVENT SHAPES
it parses, driven by a scripted server: an energy VAD over the audio the
driver sends (real bench speech produces realistic turn events), audio +
transcript responses delivered progressively (faster than realtime, as the
real service does), native interruption on speech onset while a response is
in flight, proactive-audio declines of check-ins, periodic session-resumption
updates, a GoAway, usage rows, and the Gemini 3.8 Live client-content
contract: `send_client_content` is accepted throughout the session;
`turn_complete=False` appends without generating (a mid-session GT row as a
model turn), `turn_complete=True` on a user text is a check-in; ANY client
content interrupts a generation in flight (API reference: "a message here
will interrupt any current model generation") — the driver must defer GT
rows past a running response; `proactive_audio: false` is rejected (3.8:
permanently enabled); a handle resumes the same session (live pointer);
`HistoryConfig.initial_history_in_client_content`: client content is initial
history (no model call) until the first `turn_complete=True`. Scripted
misbehaviour for the rebuild guards: FLUID_MOCK_GEMINI_SEED_VIOLATION=<n>
seed messages are "answered" during delivery, FLUID_MOCK_GEMINI_LEAK=<n>
seeds are "answered" as soon as realtime input resumes.

The mock encodes the DOCUMENTED contract, never a measurement: it exercises
the driver's causal feed, GT injection / deferral, playback / truncation
model, products, normalization, publication and pipeline ingest — not model
quality.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import uuid
from pathlib import Path

import numpy as np

from fluid.baselines.gemini_live.media import pcm_energy_dbfs

OUT_RATE = 24000
SPEECH_DBFS = -30.0
START_CHUNKS = 2
STOP_CHUNKS = 7


def _tone(seconds: float, freq: float = 440.0, rate: int = OUT_RATE) -> bytes:
    n = int(seconds * rate)
    t = np.arange(n) / rate
    x = (0.3 * np.sin(2 * math.pi * freq * t) * 32767).astype(np.int16)
    return x.tobytes()


class _Vad:
    def __init__(self, rate: int):
        self.rate = rate
        self.active = False
        self.n_speech = 0
        self.n_sil = 0

    def feed(self, pcm: bytes) -> str | None:
        loud = pcm_energy_dbfs(pcm) > SPEECH_DBFS
        if loud:
            self.n_speech += 1
            self.n_sil = 0
        else:
            self.n_sil += 1
            self.n_speech = 0
        if not self.active and self.n_speech >= START_CHUNKS:
            self.active = True
            return "start"
        if self.active and self.n_sil >= STOP_CHUNKS:
            self.active = False
            return "stop"
        return None


class _ScriptedResponse:
    """A response whose deltas are released progressively by `pump()`."""

    def __init__(self, rid: str, text: str, audio: bytes, deltas_per_pump: int = 3, delta_ms: int = 200):
        self.rid, self.text = rid, text
        step = 2 * int(OUT_RATE * delta_ms / 1000)
        self.audio_deltas = [audio[i:i + step] for i in range(0, len(audio), step)]
        self.words = text.split(" ")
        self.per_pump = deltas_per_pump
        self.i_audio = 0
        self.i_word = 0
        self.done = False

    def next_deltas(self) -> list[tuple[str, str | bytes]]:
        out: list[tuple[str, str | bytes]] = []
        for _ in range(self.per_pump):
            if self.i_audio < len(self.audio_deltas):
                out.append(("audio", self.audio_deltas[self.i_audio]))
                self.i_audio += 1
            if self.i_word < len(self.words):
                out.append(("text", self.words[self.i_word] + (" " if self.i_word + 1 < len(self.words) else "")))
                self.i_word += 1
        if self.i_audio >= len(self.audio_deltas) and self.i_word >= len(self.words):
            self.done = True
        return out


class MockGeminiSession:
    def __init__(self, server: "MockGeminiServer", handle: str | None, config=None):
        from google.genai import types
        self.T = types
        self.server = server
        self.q: asyncio.Queue = asyncio.Queue()
        self.vad = _Vad(16000)
        self.inflight: _ScriptedResponse | None = None
        self.n_turn = 0
        self.dead = False
        self.resumed_from = handle
        self.n_resume_updates = 0
        sr = getattr(config, "session_resumption", None)
        self.resumption_enabled = sr is not None
        self.n_client_msgs = 0
        # HistoryConfig.initial_history_in_client_content: client_content is initial history until
        # the first turn_complete=True (no model call); realtime input follows
        hc = getattr(config, "history_config", None)
        self.history_mode = bool(getattr(hc, "initial_history_in_client_content", False))
        self.seeding = self.history_mode
        self.leak_armed = False
        if handle:
            server.resumes.append(handle)

    async def __aenter__(self):
        self._emit(self.T.LiveServerMessage(setup_complete=self.T.LiveServerSetupComplete()))
        if self.resumption_enabled:
            self._new_handle()
        return self

    async def __aexit__(self, *exc):
        self._emit(None)
        p = os.environ.get("FLUID_MOCK_GEMINI_STATS")     # test hook: the server-side counters
        if p:
            srv = self.server
            Path(p).write_text(json.dumps({"connects": len(srv.connects), "resumes": len(srv.resumes),
                                           "model_turns_injected": srv.model_turns_injected,
                                           "open_client_content": srv.open_client_content,
                                           "client_content_interrupts": srv.client_content_interrupts,
                                           "goaway_sent": srv.goaway_sent,
                                           "seeded_sessions": srv.seeded_sessions, "seed_closed": srv.seed_closed,
                                           "seed_msgs": srv.seed_msgs, "seed_tally": srv.seed_tally,
                                           "history_config_connects": sum(1 for c in srv.connects if c.get("history_config"))}))

    def _emit(self, m):
        self.q.put_nowait(m)

    def _new_handle(self):
        self.n_resume_updates += 1
        h = f"handle_{uuid.uuid4().hex[:8]}"
        self.server.handles.append(h)
        self._emit(self.T.LiveServerMessage(session_resumption_update=self.T.LiveServerSessionResumptionUpdate(
            new_handle=h, resumable=True)))

    async def receive(self):
        while True:
            m = await self.q.get()
            if m is None:
                return
            if m == "goaway":
                yield self.T.LiveServerMessage(go_away=self.T.LiveServerGoAway(time_left="50s"))
                return
            yield m
            sc = m.server_content
            if sc is not None and sc.turn_complete:
                return

    async def send_realtime_input(self, *, audio=None, video=None, audio_stream_end=None, **kw):
        if self.dead:
            raise ConnectionError("mock gemini connection closed after GoAway")
        self.n_client_msgs += 1
        if audio is not None and self.leak_armed:
            # scripted misbehaviour: the seeded state "answers" as soon as realtime input resumes
            self.leak_armed = False
            self._start("Mock leak: this reply was generated from the seed.", 0.6)
            self._pump()
        if audio is not None:
            self.server.n_audio += 1
            if (self.server.handle_every_chunks and self.resumption_enabled
                    and self.server.n_audio % self.server.handle_every_chunks == 0
                    and self.inflight is None):
                self._new_handle()
            ev = self.vad.feed(audio.data)
            if ev == "start":
                if self.inflight and not self.inflight.done:
                    self.inflight = None
                    self._emit(self._sc(interrupted=True))
                    self._emit(self._sc(turn_complete=True))
            elif ev == "stop":
                self.server.n_vad += 1
                self._emit(self._sc(input_transcription=self.T.Transcription(
                    text=f"mock user utterance {self.server.n_vad}")))
                self._start(f"Mock reply {self.server.n_vad}: go ahead with the next step.", 1.6)
            self._pump()
            if not self.server.goaway_sent and self.server.n_audio >= self.server.goaway_after_chunks:
                self.server.goaway_sent = True
                if self.resumption_enabled:
                    self._new_handle()
                self._emit("goaway")
                self.dead = True
        if video is not None:
            self.server.n_video += 1

    def _count_turns(self, turns) -> dict:
        if turns is None:
            items = []
        elif isinstance(turns, (list, tuple)):
            items = list(turns)
        else:
            items = [turns]
        c = {"turns": len(items), "model_turns": 0, "audio": 0, "frames": 0, "text": 0, "bytes": 0,
             "user_text": 0}
        for t in items:
            role = getattr(t, "role", None) or (t.get("role") if isinstance(t, dict) else None)
            if role == "model":
                c["model_turns"] += 1
            for p in (getattr(t, "parts", None) or []):
                txt = getattr(p, "text", None)
                blob = getattr(p, "inline_data", None)
                if txt:
                    c["text"] += 1
                    c["bytes"] += len(txt)
                    if role == "user":
                        c["user_text"] += 1
                elif blob is not None and getattr(blob, "data", None):
                    mime = getattr(blob, "mime_type", "") or ""
                    c["audio" if mime.startswith("audio/") else "frames"] += 1
                    c["bytes"] += len(blob.data)
        return c

    async def send_client_content(self, *, turns=None, turn_complete=True):
        if self.dead:
            raise ConnectionError("mock gemini connection closed after GoAway")
        srv = self.server
        self.n_client_msgs += 1
        c = self._count_turns(turns)
        if self.seeding:
            # initial history: appended, no model call, until turn_complete=True closes it
            srv.seed_msgs += 1
            for k in ("turns", "model_turns", "audio", "frames", "text", "bytes"):
                srv.seed_tally[k] = srv.seed_tally.get(k, 0) + c[k]
            if srv.violations_left > 0 and (c["audio"] or c["frames"]):
                # scripted misbehaviour: the model answers an inline seed message (deltas +
                # generation_complete, no turn_complete)
                srv.violations_left -= 1
                r = _ScriptedResponse("viol", "Mock seed violation: answering the seeded utterance.", _tone(0.6))
                while not r.done:
                    for kind, d in r.next_deltas():
                        if kind == "text":
                            self._emit(self._sc(output_transcription=self.T.Transcription(text=d)))
                        else:
                            self._emit(self._sc(model_turn=self.T.Content(parts=[self.T.Part(
                                inline_data=self.T.Blob(data=d, mime_type=f"audio/pcm;rate={OUT_RATE}"))])))
                self._emit(self._sc(generation_complete=True))
            if turn_complete:
                self.seeding = False
                srv.seed_closed += 1
                srv.seeded_sessions += 1
                if srv.leaks_left > 0:
                    srv.leaks_left -= 1
                    self.leak_armed = True
            return
        # API reference: "A message here will interrupt any current model generation"
        if self.inflight and not self.inflight.done:
            self.inflight = None
            srv.client_content_interrupts += 1
            self._emit(self._sc(interrupted=True))
        # Gemini 3.8 Live: client content accepted throughout the session
        if not turn_complete:
            if c["model_turns"]:
                srv.model_turns_injected += c["model_turns"]   # in-place GT injection
            else:
                srv.open_client_content += 1                   # appended, no generation
            return
        self._emit(self._sc(turn_complete=True))

    def _sc(self, **kw):
        return self.T.LiveServerMessage(server_content=self.T.LiveServerContent(**kw))

    def _start(self, text: str, audio_s: float):
        self.n_turn += 1
        self.inflight = _ScriptedResponse(f"m{self.n_turn}", text, _tone(audio_s))

    def _pump(self):
        r = self.inflight
        if r is None:
            return
        for kind, d in r.next_deltas():
            if kind == "text":
                self._emit(self._sc(output_transcription=self.T.Transcription(text=d)))
            else:
                self._emit(self._sc(model_turn=self.T.Content(parts=[self.T.Part(
                    inline_data=self.T.Blob(data=d, mime_type=f"audio/pcm;rate={OUT_RATE}"))])))
        if r.done:
            self.inflight = None
            self._emit(self._sc(generation_complete=True))
            self._emit(self.T.LiveServerMessage(usage_metadata=self.T.UsageMetadata(
                prompt_token_count=5000, response_token_count=60, total_token_count=5060)))
            self._emit(self._sc(turn_complete=True))


class MockGeminiServer:
    def __init__(self, goaway_after_chunks: int = 400, handle_every_chunks: int = 50):
        self.handles: list[str] = []
        self.goaway_after_chunks = goaway_after_chunks
        self.handle_every_chunks = handle_every_chunks
        self.goaway_sent = False
        self.n_audio = self.n_video = self.n_vad = 0
        self.connects: list[dict] = []
        self.resumes: list[str] = []
        self.model_turns_injected = 0
        self.open_client_content = 0
        self.client_content_interrupts = 0     # generations cut by a client-content message
        self.seed_msgs = 0
        self.seed_closed = 0
        self.seeded_sessions = 0
        self.seed_tally: dict = {}
        # scripted misbehaviour hooks (tests of the driver's guards)
        self.leaks_left = int(os.environ.get("FLUID_MOCK_GEMINI_LEAK", "0") or 0)
        self.violations_left = int(os.environ.get("FLUID_MOCK_GEMINI_SEED_VIOLATION", "0") or 0)


_GEMINI_SERVER: MockGeminiServer | None = None


class _MockLive:
    def __init__(self, api_version: str):
        self.api_version = api_version

    @contextlib.asynccontextmanager
    async def connect(self, *, model: str, config):
        global _GEMINI_SERVER
        if _GEMINI_SERVER is None:
            _GEMINI_SERVER = MockGeminiServer()
        srv = _GEMINI_SERVER
        pro = getattr(config, "proactivity", None)
        if pro is not None and getattr(pro, "proactive_audio", None) is False:
            raise RuntimeError("APIError: 1007 proactive_audio cannot be disabled on gemini-3.8-live")
        sr = getattr(config, "session_resumption", None)
        handle = getattr(sr, "handle", None)
        if handle and os.environ.get("FLUID_MOCK_GEMINI_HANDLE_FAIL"):
            # test hook: the server resumes no handle — every reconnect with one fails the way
            # the real API did after a "1011 Internal error" drop; handle-less (fresh / seeded) connects still work
            srv.handle_refusals = getattr(srv, "handle_refusals", 0) + 1
            raise RuntimeError("APIError: 1011 None. Internal error encountered.")
        hc = getattr(config, "history_config", None)
        srv.connects.append({"api_version": self.api_version, "handle": handle, "model": model,
                             "history_config": bool(getattr(hc, "initial_history_in_client_content", False))})
        sess = MockGeminiSession(srv, handle, config)
        async with sess:
            yield sess


class _MockAio:
    def __init__(self, api_version: str):
        self.live = _MockLive(api_version)


class MockGeminiClient:
    def __init__(self, api_version: str):
        self.aio = _MockAio(api_version)
