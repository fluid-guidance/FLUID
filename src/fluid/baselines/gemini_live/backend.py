"""Gemini Live backend (google-genai Live API, `gemini-3.8-live`).

Native machinery kept as shipped (the system-input protocol of docs/evaluation.md):
  * audio-native speech-to-speech: the separated user audio in
    (`send_realtime_input`, PCM16 16 kHz, 100 ms chunks sent at their END),
    model voice out (24 kHz PCM) with output transcription; automatic activity
    detection (server VAD, vendor defaults unless overridden);
  * native VIDEO input: one sealed 768-px JPEG frame per second through
    `send_realtime_input(video=...)` (the documented maximum rate);
  * native interruption: `server_content.interrupted` — the model stops on
    user speech; the client clears its playback queue at that instant;
  * proactive audio (permanently enabled on gemini-3.8-live): the model may
    DECLINE to respond. It is not spontaneous initiative: a generation starts
    only at an activity boundary of the realtime input (or a client
    turn_complete), never on video alone. The formal setting adds NO application
    trigger;
  * session management: `context_window_compression` (sliding window; the
    only way past the 2-min audio+video limit) + `session_resumption`
    handles across the ~10-min connection lifetime (GoAway / error -> reconnect
    with the handle = the SAME server-side session state; the media clock
    PAUSES during the gap, no media dropped).

Teacher-forced history uses session reconstruction.

  rebuild  strict teacher-forced without any cache: every release of an
    instructor row ends the current session (the CUT, at the first tick after
    release_t; deferred only while a response is still being received,
    bounded by `--cut-max-defer-s`) and a FRESH session is opened whose
    initial history (`HistoryConfig.initial_history_in_client_content`, the
    documented no-model-call seeding path, closed by `turn_complete=True`) is
    rebuilt from the record: the real user audio / frames as inline parts of
    user turns and every released row as a `model` text turn at the position
    the user heard it (gt_history.build_seed). The user's activity that no
    decision of the discarded segment covered yet is NOT inlined: its span
    since the preceding quiet instant is re-streamed as realtime input (the
    tail) so the server's activity detection rebuilds the current turn
    natively; then the feed continues from the cut. The media clock is paused
    from the cut to the end of the tail (a rebuild is this system's GT
    mechanism, like ProAssist's KV drop — free by design; `gap_s` per rebuild
    disclosed). Nothing the model said in an earlier segment is in a later
    segment's history (`history.method = context_reset`,
    `self_outputs_retained = false`); within a segment its outputs stay (the
    segment ends at the next release).

    Guards: an output while the seed is being delivered (`seed_output_
    violation`) or right after the restore without any realtime trigger
    (`seed_leak`) is never played or scored (discarded, counted; the leak
    policy may rebuild once more). A token-rate governor (`--tpm-cap`) holds a
    rebuild, clock paused, until the rolling per-minute token load leaves
    room for its seed; a quota refusal backs off and retries the same plan.

  Provenance per response (recorder): `history_cutoff_t` = the response's
  first server event; `gt_last_uid` / `gt_last_release_t` = the last GT row
  in the seeded history or SENT before that instant (conservative);
  t_decided = first server event. reseeds.jsonl records each rebuild.

"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import time
from dataclasses import dataclass, field


from fluid.evaluation.protocol import history_release as GR  # noqa: E402

from fluid.baselines.gemini_live import media as M  # noqa: E402
from fluid.baselines.gemini_live.clock import MediaClock  # noqa: E402
from fluid.baselines.gemini_live.gt_history import (SEED_MSG_BYTES_DEFAULT, GtRelease, GtRow, RestorePlan,  # noqa: E402
                         frame_tokens, plan_restore, settle_seconds)
from fluid.baselines.gemini_live.energy_gate import EnergyGate  # noqa: E402
from fluid.baselines.gemini_live.prompts import GT_HISTORY_NOTE_REBUILD  # noqa: E402
from fluid.baselines.gemini_live.recorder import SessionRecorder  # noqa: E402

MODEL_DEFAULT = "gemini-3.8-live"
INPUT_RATE = 16000
OUTPUT_RATE = 24000
CONTEXT_TOKENS = 131072                 # documented input token limit of gemini-3.8-live
CWC_TRIGGER_DEFAULT_FRACTION = 0.8      # documented default trigger: 80 % of the context window

# ai.google.dev/gemini-api/docs/pricing (retrieved 2026-09-23), USD / 1M tokens, paid tier
PRICING_PER_1M = {"gemini-3.8-live": {"in_text": 0.75, "in_audio": 3.00, "in_video": 1.00,
                                      "out_text": 4.50, "out_audio": 12.00},
                  "gemini-3.8-live-extended-thinking": {"in_text": 0.75, "in_audio": 3.00, "in_video": 1.00,
                                                        "out_text": 4.50, "out_audio": 12.00}}
TURN_COVERAGE = {"only_activity": "TURN_INCLUDES_ONLY_ACTIVITY",
                 "all_input": "TURN_INCLUDES_ALL_INPUT",
                 "audio_activity_and_all_video": "TURN_INCLUDES_AUDIO_ACTIVITY_AND_ALL_VIDEO"}
API_VERSIONS_AUTO = ("v1beta", "v1alpha")
GT_INJECT_ROLE = "model"
GT_HISTORY_METHOD = {"rebuild": "context_reset"}

@dataclass
class SessionContext:
    task: str
    sid: str
    session: dict | None          # the bench session dict (fluid.data.loader); None in a dry run
    duration_s: float
    schedule: list
    media_stats: dict
    rec: SessionRecorder
    clock: MediaClock
    gate: EnergyGate
    prompt: str
    args: argparse.Namespace
    horizon: float
    mock: bool = False
    gt: GtRelease | None = None


class Feeder:
    """Paces the causal media schedule and records the input release. `run()`
    is resumable (a reconnect / rebuild calls it again from `cursor`).
    `on_tick(now)` runs after every audio chunk: GT injection / cuts and the
    check-in policy live there (no separate timer task, so the virtual clock
    stays consistent)."""

    def __init__(self, ctx: SessionContext):
        self.ctx = ctx
        self.cursor = 0
        self.done = False

    async def run(self, send_audio, send_frame, *, dead: asyncio.Event | None = None, on_tick=None) -> str:
        ctx, sched = self.ctx, self.ctx.schedule
        while self.cursor < len(sched):
            if dead is not None and dead.is_set():
                return "dead"
            item = sched[self.cursor]
            ok = await ctx.clock.sleep_until(item.t, stop=dead)
            if not ok:
                return "dead"
            try:
                if item.kind == "audio":
                    await send_audio(item)
                    ctx.rec.feed_audio(item.t0, item.t1, len(item.payload))
                    ctx.gate.feed(item.payload, item.t1)
                else:
                    await send_frame(item)
                    ctx.rec.feed_frame(item.t0, item.idx, len(item.payload), t_nominal=item.t_nominal,
                                       delayed=bool(item.t_nominal is not None and item.t > item.t_nominal + 1e-9))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                ctx.rec.log("send_error", kind=item.kind, err=f"{type(exc).__name__}: {exc}"[:300])
                if dead is not None:
                    dead.set()
                raise
            self.cursor += 1
            if item.kind == "audio" and on_tick is not None:
                await on_tick(ctx.clock.media())
        self.done = True
        return "complete"


@dataclass
class _State:
    dead: asyncio.Event = field(default_factory=asyncio.Event)
    handle: str | None = None
    handles_seen: int = 0
    epochs: list = field(default_factory=list)
    reconnects: list = field(default_factory=list)
    goaways: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    api_version_used: str | None = None
    cur_rid: str | None = None
    n_rid: int = 0
    last_user_activity_t: float | None = None
    last_user_text: str | None = None
    last_input_t: float | None = None      # send time of the last realtime input
    fatal: str | None = None
    transcripts: list = field(default_factory=list)      # (t_media, text) input transcriptions
    consecutive_errors: int = 0
    quota_hits: int = 0
    quota_wait_s: float = 0.0
    cur_trigger_t: float | None = None
    feed_done: bool = False
    tokens: dict = field(default_factory=dict)           # billed tokens by modality / direction
    # --- GT history (both modes) ---
    gt: GtRelease | None = None
    gt_in_history: list = field(default_factory=list)    # GtRow s carried by the current segment's seed

    n_gt_absorbed: int = 0                               # rows that entered through a rebuild seed
    n_gt_beyond_feed: int = 0                            # rows released after the feed ended (no cut)
    gen_complete: bool = False                           # generation_complete seen for cur_rid
    last_first_event_t: float | None = None              # media time of the last response's first event
    # --- rebuild mode ---
    phase: str = "live"                                  # "seed" | "tail" while a history is being restored
    rebuild_pending: str | None = None                   # reason of the next rebuild (cut requested)
    cut_rows: list = field(default_factory=list)         # rows whose release requested the cut
    cut_requested_t: float | None = None
    cut_defer_logged: bool = False
    reseeds: list = field(default_factory=list)
    plan: RestorePlan | None = None                      # the pending plan (kept across a failed connect)
    segment_start_t: float = 0.0
    handled_until: float | None = None                   # last decision instant of the segment (tail floor)
    in_transcript_ts: list = field(default_factory=list)  # busy marks (input transcription / interruption)
    epoch_restore: dict | None = None
    epoch_loud_ts: list = field(default_factory=list)
    epoch_tail_loud: bool = False
    t_resume: float | None = None
    seed_violations: list = field(default_factory=list)
    seed_totals: dict = field(default_factory=dict)
    violation_rid: str | None = None
    n_leaks: int = 0
    leak_streak: int = 0
    leak_rid: str | None = None
    n_tail_replays: int = 0
    tail_audio_s: float = 0.0
    n_cut_deferred: int = 0
    cut_defer_max_s: float = 0.0
    n_post_feed_outputs: int = 0
    tok_ledger: list = field(default_factory=list)       # (t_wall, tokens, kind): token-rate governor
    governor_waits: int = 0
    governor_wait_s: float = 0.0
    seed_wall_s: float = 0.0


class GeminiBackend:
    name = "gemini_live"

    @staticmethod
    def add_args(ap: argparse.ArgumentParser) -> None:
        g = ap.add_argument_group("gemini-live")
        g.add_argument("--model", default=os.getenv("GEMINI_LIVE_MODEL", MODEL_DEFAULT))
        g.add_argument("--api-version", default="auto", choices=["auto", "v1alpha", "v1beta"],
                       help="auto = try v1beta then v1alpha; the accepted version is recorded")
        g.add_argument("--proactive", default="unset", choices=["unset", "on"],
                       help="proactivity.proactive_audio: unset (default; permanently enabled on "
                            "gemini-3.8-live, setting false is an API error) | on (send the field)")
        g.add_argument("--voice", default=None,
                       help="prebuilt voice name; default None = the vendor's default voice (no speech_config)")
        g.add_argument("--cwc-trigger", type=int, default=None,
                       help="context_window_compression.trigger_tokens; default None = the vendor default "
                            f"(documented: 80%% of the {CONTEXT_TOKENS}-token context window) — the model's "
                            "window law, left at the vendor default like every baseline's context law")
        g.add_argument("--cwc-target", type=int, default=None,
                       help="context_window_compression.sliding_window.target_tokens; default None = the vendor "
                            "default (documented: trigger_tokens / 2)")
        g.add_argument("--vad-start", default="default", choices=["default", "high", "low"])
        g.add_argument("--vad-end", default="default", choices=["default", "high", "low"])
        g.add_argument("--vad-silence-ms", type=int, default=None)
        g.add_argument("--vad-prefix-ms", type=int, default=None)
        g.add_argument("--turn-coverage", default="default", choices=["default"] + sorted(TURN_COVERAGE),
                       help="realtime_input_config.turn_coverage (default = vendor default: 3.8 "
                            "AUDIO_ACTIVITY_AND_ALL_VIDEO)")
        g.add_argument("--reconnect-delay", type=float, default=0.5)
        g.add_argument("--max-epochs", type=int, default=4000)
        g.add_argument("--quota-backoff-s", type=float, default=65.0,
                       help="a quota refusal (1011 'You exceeded your current quota') at connect or mid-session "
                            "waits this long (media clock paused) before the session is resumed / rebuilt")
        g.add_argument("--quota-retries", type=int, default=8, help="quota refusals tolerated per session")
        g.add_argument("--gt-inject-speaking-s", type=float, default=0.3,
                       help="Activity threshold in seconds for deferring a history rebuild")

        g.add_argument("--budget-usd", type=float, default=None,
                       help="per-output-session stop threshold across attempts, estimated from usage_metadata at the pinned price sheet "
                            "(PRICING_PER_1M): the session is aborted (error, never retried into a new charge) "
                            "when the estimate reaches it")
        h = ap.add_argument_group("gemini-live GT mode (module docstring)")
        h.add_argument("--gt-mode", default="rebuild", choices=["rebuild"])

        h.add_argument("--cut-max-defer-s", type=float, default=10.0,
                       help="rebuild: a cut waits for a response still being received (its audio would be lost) "
                            "and, with --cut-hold-post-speech on, for a reply the server may be starting to speech "
                            "that just ended (--gt-inject-speaking-s .. --gt-inject-quiet-s), at most this long")
        h.add_argument("--cut-hold-post-speech", default="on", choices=["on", "off"],
                       help="rebuild: hold a cut while user speech ended between --gt-inject-speaking-s and "
                            "--cut-quiet-s ago with no reply started yet (the reply the discarded segment "
                            "was about to give would otherwise be lost; later never earlier)")
        h.add_argument("--cut-quiet-s", type=float, default=3.0,
                       help="rebuild: the post-speech window of the cut hold (measured: a fresh seeded "
                            "session's first reply follows the speech end by median 1.55 s, p75 2.0 s, max 3.6 s)")
        h.add_argument("--seed-close", default="on", choices=["on", "off"],
                       help="rebuild: close the initial history with turn_complete=True (the documented history "
                            "protocol; off = leave it open, diagnostic)")
        h.add_argument("--seed-gt-placement", default="spoken", choices=["spoken", "release"],
                       help="rebuild: where a released row sits in the rebuilt history: at t1 (the instant the "
                            "user heard it; default) or at release_t")
        h.add_argument("--seed-fps", type=float, default=0.5,
                       help="rebuild: inline frames per second of history OLDER than --seed-fps-full-s "
                            "(1 = every fed frame; 0.5 = every other). Measured: an inline 384-px frame "
                            "costs 271 tokens, so 1 fps history exceeds the 131k context after ~7 min")
        h.add_argument("--seed-fps-full-s", type=float, default=60.0,
                       help="rebuild: history within this many seconds of the cut keeps every fed frame (1 fps)")
        h.add_argument("--seed-frame-max-edge", type=int, default=384,
                       help="rebuild: inline seed frames re-encoded to this max edge (0 = as fed, 768): an inline "
                            "image is tiled at full resolution (~520 tokens / 768-px frame) while the same frame as "
                            "realtime video costs ~162; 384 = one tile (258 tokens)")
        h.add_argument("--seed-frame-res", default="unset", choices=["unset", "low", "medium", "high"],
                       help="rebuild: per-part media_resolution of inline seed frames (unset = vendor default)")
        h.add_argument("--seed-max-tokens", type=int, default=0,
                       help="rebuild: token budget of one seed (audio 32/s + frames + text estimate); the oldest "
                            "media is left out first, instructor text is kept; 0 = the vendor compression trigger")
        h.add_argument("--seed-drop-old-text", action="store_true",
                       help="rebuild: also drop instructor rows older than the media window (default keeps all)")
        h.add_argument("--seed-msg-bytes", type=int, default=SEED_MSG_BYTES_DEFAULT)
        h.add_argument("--seed-settle-s", type=float, default=0.5)
        h.add_argument("--seed-settle-per-mb", type=float, default=0.2)
        h.add_argument("--seed-settle-max-s", type=float, default=5.0)
        h.add_argument("--seed-output-policy", default="discard", choices=["discard", "fail"],
                       help="rebuild: an output while the seed is delivered is never played / scored; discard = "
                            "count and continue, fail = abort the session")
        h.add_argument("--seed-leak-window-s", type=float, default=1.0,
                       help="rebuild: an output whose first event arrives within this many media seconds of the "
                            "restore is a leak unless user speech old enough for an activity end preceded it")
        h.add_argument("--seed-leak-min-silence-s", type=float, default=0.5,
                       help="rebuild: user speech must be at least this old at the output's first event to count "
                            "as its trigger (the server closes a turn ~0.5-1 s after the speech ends)")
        h.add_argument("--seed-leak-policy", default="reseed", choices=["reseed", "ignore", "fail"],
                       help="rebuild: an output right after the restore without any realtime trigger is discarded; "
                            "reseed = rebuild once more (up to --seed-leak-max-streak), ignore = keep going")
        h.add_argument("--seed-leak-max-streak", type=int, default=2)
        h.add_argument("--tail-replay", default="on", choices=["on", "off"])
        h.add_argument("--tail-max-s", type=float, default=30.0,
                       help="rebuild: the tail (media after the last quiet instant before the first user activity "
                            "no decision of the discarded segment covered) is truncated to this length")
        h.add_argument("--quiet-hang-s", type=float, default=0.8)
        h.add_argument("--tpm-cap", type=int, default=160_000,
                       help="rebuild: token-rate governor — a rebuild's connect waits (clock paused, no media "
                            "dropped) until the tokens of the last --tpm-window-s (seeds at their estimate + every "
                            "generation's prompt count) plus the coming seed fit under this cap; 0 = off (a "
                            "key's per-minute quota refuses the session at ~230k tokens / minute without it)")
        h.add_argument("--tpm-window-s", type=float, default=60.0)
        h.add_argument("--gt-max-reseeds", type=int, default=4000)

    def __init__(self, args: argparse.Namespace, mock: bool = False):
        self.args = args
        self.mock = mock
        self.cost_usd = 0.0
        self.unsettled = False
        self.gt = bool(getattr(args, "gt_history", False))
        self.gt_mode = args.gt_mode if self.gt else None

    @property
    def rebuild(self) -> bool:
        return self.gt_mode == "rebuild"

    def effective_cwc(self) -> tuple[int, int, str]:
        """(trigger, target, source): the explicit values, or the documented vendor
        defaults (trigger = 80 % of the context window, target = trigger / 2)."""
        a = self.args
        trig = a.cwc_trigger if a.cwc_trigger is not None else int(CONTEXT_TOKENS * CWC_TRIGGER_DEFAULT_FRACTION)
        targ = a.cwc_target if a.cwc_target is not None else trig // 2
        src = ("explicit" if (a.cwc_trigger is not None or a.cwc_target is not None)
               else "vendor default (fields omitted; documented 80 % of context / half of trigger)")
        return trig, targ, src

    def seed_max_tokens(self) -> int:
        a = self.args
        return int(a.seed_max_tokens) if a.seed_max_tokens else self.effective_cwc()[0]

    def seed_frame_tok(self) -> int:
        a = self.args
        return frame_tokens(a.seed_frame_max_edge or None, a.seed_frame_res)

    # ------------------------------------------------------------ config
    def live_config(self, prompt: str, handle: str | None, with_history: bool = False):
        from google.genai import types
        a = self.args
        cfg = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=types.Content(parts=[types.Part(text=prompt)]),
            # the model's window law: compression on (the only way past the 2-min
            # audio+video limit); numbers omitted = the documented vendor defaults
            context_window_compression=types.ContextWindowCompressionConfig(
                trigger_tokens=a.cwc_trigger,
                sliding_window=types.SlidingWindow(target_tokens=a.cwc_target)),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )
        # a GoAway / error / quota backoff resumes the SAME server-side state through the
        # handle (current segment)
        cfg.session_resumption = types.SessionResumptionConfig(handle=handle)
        if with_history:
            # rebuild: "the server will wait and at first process client_content messages until
            # turn_complete is true. This initial history will not trigger a model call and may
            # end with model content" (SDK 2.25 HistoryConfig docstring)
            cfg.history_config = types.HistoryConfig(initial_history_in_client_content=True)
        if a.voice:
            cfg.speech_config = types.SpeechConfig(voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=a.voice)))
        if a.proactive == "on":
            cfg.proactivity = types.ProactivityConfig(proactive_audio=True)
        aad = {}
        if a.vad_start != "default":
            aad["start_of_speech_sensitivity"] = f"START_SENSITIVITY_{a.vad_start.upper()}"
        if a.vad_end != "default":
            aad["end_of_speech_sensitivity"] = f"END_SENSITIVITY_{a.vad_end.upper()}"
        if a.vad_silence_ms is not None:
            aad["silence_duration_ms"] = a.vad_silence_ms
        if a.vad_prefix_ms is not None:
            aad["prefix_padding_ms"] = a.vad_prefix_ms
        ric = {}
        if aad:
            ric["automatic_activity_detection"] = types.AutomaticActivityDetection(**aad)
        if a.turn_coverage != "default":
            ric["turn_coverage"] = TURN_COVERAGE[a.turn_coverage]
        if ric:
            cfg.realtime_input_config = types.RealtimeInputConfig(**ric)
        return cfg

    def _cfg_json(self, prompt_len: int) -> dict:
        try:
            d = self.live_config("x" * 8, None, with_history=self.rebuild).model_dump(exclude_none=True, mode="json")
            si = d.get("system_instruction")
            if si:
                for p in si.get("parts", []):
                    if "text" in p:
                        p["text"] = f"<system prompt, {prompt_len} chars>"
            return d
        except Exception as exc:  # noqa: BLE001
            return {"error": repr(exc)}

    def sdk_version(self) -> str | None:
        try:
            from google import genai
            return getattr(genai, "__version__", None)
        except Exception:  # noqa: BLE001
            return None

    def params(self) -> dict:
        a = self.args
        trig, targ, src = self.effective_cwc()
        out = {"model": a.model, "api_version": a.api_version, "sdk": self.sdk_version(),
               "transport": "google-genai client.aio.live.connect (websocket), wall-paced 1x",
               "live_connect_config": self._cfg_json(0),
               "generation": "vendor defaults (no generation_config: temperature / top_p / top_k / "
                             "max_output_tokens / media_resolution unset; the Live API exposes no seed)",
               "voice": (a.voice or "vendor default (no speech_config)"),
               "context_window": {"context_tokens": CONTEXT_TOKENS, "compression_trigger": trig,
                                  "compression_target": targ, "source": src,
                                  "note": "sliding-window compression is the model's native window law "
                                          "(system instruction never compressed)"},
               "turn_coverage": a.turn_coverage,
               "video_delivery": "native video frames (send_realtime_input video=JPEG) at 1 fps (documented max)",
               "audio_delivery": "send_realtime_input audio=PCM16 16 kHz, 100 ms chunks at their END",
               "checkin": {"mode": "none (native activity boundaries only)"},
               "pricing_usd_per_1m": PRICING_PER_1M.get(a.model),
               "known_constraints": ["audio+video needs context_window_compression (2-min raw limit)",
                                     "~10-min connection lifetime -> GoAway + resumption; media clock paused",
                                     "no self-initiated speech: proactive audio = selective suppression only; "
                                     "a generation starts only at an activity boundary of the realtime input",
                                     "no explicit VAD events on the wire: user activity = energy gate + "
                                     "input-transcription recency (diagnostic only)",
                                     "a client-content message interrupts a running generation: GT rows due "
                                     "during a response are deferred to its end"]}
        if self.gt:
            out["history_condition"] = "gt_history"
            out["gt_mode"] = self.gt_mode
        return out

    def history_block(self) -> dict | None:
        a = self.args
        if not self.gt:
            return None

        return {
            "method": GT_HISTORY_METHOD["rebuild"],
            "restore": "rebuild",
            "self_outputs_retained": False,
            "implementation": ("every release of an instructor row (deadline law, release_t < now at the "
                               "100-ms feeder tick) ENDS the current Live session and a FRESH session is "
                               "opened with the rebuilt history as its initial history (HistoryConfig."
                               "initial_history_in_client_content, closed by turn_complete=True: no model "
                               "call): user turns carrying the real user audio / frames as inline parts, "
                               f"and every released row as a `{GT_INJECT_ROLE}` text turn at the position the "
                               f"user heard it ({a.seed_gt_placement}); the user's activity not yet covered by "
                               "a decision of the discarded segment is re-streamed as realtime input (tail) "
                               "and the feed continues from the cut; the model's outputs of an earlier "
                               "segment are never in a later segment's history (no resumption handle across "
                               "a cut; a GoAway / error / quota refusal inside a segment resumes that segment "
                               "with its handle)"),
            "cut_rule": (f"cut at the first tick after release_t; deferred while a response is still being "
                         f"received (audio would be lost) and (--cut-hold-post-speech {a.cut_hold_post_speech}) while "
                         f"user speech ended {a.gt_inject_speaking_s}-{a.cut_quiet_s} s ago with no reply started, "
                         f"at most --cut-max-defer-s {a.cut_max_defer_s} s; "
                         "no cut after the feed ended"),

            "seed": {"delivery": f"history_config initial history, closed={a.seed_close == 'on'}",
                     "gt_placement": a.seed_gt_placement, "fps": a.seed_fps, "fps_full_s": a.seed_fps_full_s,
                     "frame_max_edge": a.seed_frame_max_edge, "frame_res": a.seed_frame_res,
                     "max_tokens": self.seed_max_tokens(), "frame_tok_estimate": self.seed_frame_tok(),
                     "keep_old_text": not a.seed_drop_old_text, "msg_bytes": a.seed_msg_bytes,
                     "settle": {"base_s": a.seed_settle_s, "per_mb": a.seed_settle_per_mb,
                                "max_s": a.seed_settle_max_s},
                     "output_policy": a.seed_output_policy,
                     "leak": {"window_s": a.seed_leak_window_s, "min_silence_s": a.seed_leak_min_silence_s,
                              "policy": a.seed_leak_policy, "max_streak": a.seed_leak_max_streak}},
            "tail": {"replay": a.tail_replay == "on", "max_s": a.tail_max_s, "quiet_hang_s": a.quiet_hang_s,
                     "rule": "media after the last quiet instant preceding the first user activity that no "
                             "decision of the discarded segment covered (and after the earliest row of the "
                             "cut, so the seed ends with model content) is re-streamed as realtime input"},
            "governor": {"tpm_cap": a.tpm_cap, "window_s": a.tpm_window_s},


            "gt_history_note": GT_HISTORY_NOTE_REBUILD,
            "provenance": ("history_cutoff_t = the response's first server event; gt_last_uid = last GT row in "
                           "the segment's seed or sent before that instant (conservative); t_decided = first "
                           "server event; reseeds.jsonl = every rebuild (t_cut, cut rows, seed manifest, "
                           "wall / gap)"),
            "disclosure": ("strict teacher-forced by session rebuild: the media clock pauses from the cut to "
                           "the end of the tail (gap_s per rebuild); inline seed frames are re-encoded "
                           f"(max edge {a.seed_frame_max_edge}, media_resolution {a.seed_frame_res}) and the "
                           "seed media part is bounded by a token budget (oldest media left out first); "
                           "outputs during seeding or without a trigger right after a restore are discarded "
                           "(counted, never scored); the model's own outputs of the CURRENT segment stay in "
                           "its history until the next release"),
        }

    def preflight(self) -> list[tuple[str, bool, str]]:
        out = []
        ver = self.sdk_version()
        out.append(("google-genai SDK", ver is not None or self.mock, f"google-genai {ver}"))
        if ver is not None:
            try:
                major, minor = (int(x) for x in ver.split(".")[:2])
                ok = (major, minor) >= (2, 3)
            except ValueError:
                ok = False
            out.append(("SDK >= 2.3.0 (docs baseline for gemini-3.8-live)", ok or self.mock, ver))
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        out.append(("GEMINI_API_KEY/GOOGLE_API_KEY", bool(key) or self.mock,
                    "set" if key else "unset (source ~/.envs/google.sh)"))
        try:
            from google.genai import types
            ok3 = hasattr(types, "SlidingWindow") and hasattr(types, "ContextWindowCompressionConfig")
            out.append(("SDK context window compression types", ok3, "present" if ok3 else "missing"))
            ok4 = "turn_coverage" in getattr(types.RealtimeInputConfig, "model_fields", {})
            out.append(("SDK RealtimeInputConfig.turn_coverage", ok4, "present" if ok4 else "missing"))
            ok5 = hasattr(types, "SessionResumptionConfig")
            out.append(("SDK SessionResumptionConfig", ok5, "present" if ok5 else "missing"))
            if self.rebuild:
                lf = getattr(types.LiveConnectConfig, "model_fields", {})
                ok6 = hasattr(types, "HistoryConfig") and "history_config" in lf
                out.append(("SDK HistoryConfig / LiveConnectConfig.history_config", ok6, "present" if ok6 else "missing"))
                ok7 = "media_resolution" in getattr(types.Part, "model_fields", {})
                out.append(("SDK Part.media_resolution", ok7 or self.args.seed_frame_res == "unset",
                            "present" if ok7 else "missing"))
        except Exception as exc:  # noqa: BLE001
            out.append(("SDK types", self.mock, repr(exc)))
        out.append(("model", str(self.args.model).startswith("gemini-3.8-live"), self.args.model))
        if self.gt:

            a = self.args
            out.append(("GT history", True, f"{GT_HISTORY_METHOD['rebuild']} (rebuild): fresh session + seeded "
                                            f"initial history at every release; seed {a.seed_gt_placement} placement, "
                                            f"fps {a.seed_fps}, frames {a.seed_frame_max_edge}px/{a.seed_frame_res}, "
                                            f"budget {self.seed_max_tokens()} tokens, tail {a.tail_replay}"))

        return out

    def reactive_trigger_desc(self) -> str:
        return "native: automatic activity detection (server VAD) turn end -> response; proactive audio may decline"

    def proactive_trigger_desc(self) -> str:
        return ("none: the API generates only at activity boundaries of the realtime input; video alone never "
                "triggers a generation (native limitation, disclosed)")

    def interruption_desc(self) -> str:
        return ("native: server_content.interrupted (model stops on user speech); client clears its playback "
                "queue at that instant (reference-client behaviour)")

    # ------------------------------------------------------------ session
    def _client(self, api_version: str):
        if self.mock:
            from fluid.baselines.gemini_live.mock import MockGeminiClient
            return MockGeminiClient(api_version)
        from google import genai
        from google.genai import types
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        return genai.Client(api_key=key, http_options=types.HttpOptions(api_version=api_version))

    def _versions(self, st: _State) -> list[str]:
        a = self.args
        if st.api_version_used:
            return [st.api_version_used]
        return list(API_VERSIONS_AUTO) if a.api_version == "auto" else [a.api_version]

    async def run_session(self, ctx: SessionContext) -> dict:
        """One bench session: connections chain through the resumption handle
        (GoAway / error / quota) and, in rebuild mode, through seeded fresh
        sessions at every instructor-row release. The media clock pauses while
        no connection is live and during a rebuild."""
        a, rec, clock = ctx.args, ctx.rec, ctx.clock
        if a.budget_usd is not None and self.cost_usd >= a.budget_usd:
            raise RuntimeError("budget cap reached before connection")
        st = _State()
        st.gt = ctx.gt
        feeder = Feeder(ctx)
        if st.gt is not None:
            rec.log("gt_history", release_table_sha256=st.gt.sha256, n_instructor=len(st.gt.rows),
                    method=GT_HISTORY_METHOD[self.gt_mode], gt_mode=self.gt_mode,
                    inject="seeded instructor turns",
                    self_outputs_retained=not self.rebuild,
                    **({"seed": {"placement": a.seed_gt_placement, "fps": a.seed_fps,
                                 "frame_max_edge": a.seed_frame_max_edge, "frame_res": a.seed_frame_res,
                                 "max_tokens": self.seed_max_tokens(), "close": a.seed_close,
                                 "tail_replay": a.tail_replay}} if self.rebuild else {}))
        epoch = 0
        trailing_left = float(a.trailing)
        feed_reason = None
        while True:
            epoch += 1
            rec.epoch = epoch
            st.dead = asyncio.Event()
            reason = "unknown"
            connected = False
            plan = None
            if st.rebuild_pending is not None:
                if st.plan is None:
                    st.plan = self._make_plan(ctx, st, feeder, st.rebuild_pending)
                plan = st.plan
                await self._governor_wait(ctx, st, plan)
                st.handle = None                      # a fresh session: never the discarded segment's handle
            for ver in self._versions(st):
                cfg = self.live_config(ctx.prompt, st.handle, with_history=plan is not None)
                rec.log("connect_attempt", api_version=ver, with_handle=bool(st.handle), cursor=feeder.cursor,
                        rebuild=(plan.reason if plan else None), t_cut=(round(plan.t_cut, 3) if plan else None))
                t_conn = time.time()
                try:
                    client = self._client(ver)
                    async with client.aio.live.connect(model=a.model, config=cfg) as session:
                        self.unsettled = True
                        connected = True
                        st.api_version_used = ver
                        st.consecutive_errors = 0
                        if plan is None:
                            gap = clock.resume()
                            if epoch > 1 and st.reconnects:
                                st.reconnects[-1]["gap_s"] = round(gap, 3)
                                rec.log("reconnected", gap_s=round(gap, 3), connect_s=round(time.time() - t_conn, 3),
                                        cursor=feeder.cursor)
                            else:
                                rec.log("connected", connect_s=round(time.time() - t_conn, 3))
                        else:
                            rec.log("connected", connect_s=round(time.time() - t_conn, 3), rebuild=plan.reason,
                                    t_cut=round(plan.t_cut, 3))
                        reason, feed_reason, trailing_left = await self._epoch(
                            session, ctx, st, feeder, feed_reason, trailing_left, plan=plan)
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    msg = f"{type(exc).__name__}: {exc}"
                    st.errors.append({"where": "connect" if not connected else "session",
                                      "err": msg[:300], "epoch": epoch, "api_version": ver})
                    rec.log("connect_error" if not connected else "session_error", err=msg[:300], api_version=ver)
                    if connected:
                        reason = "error"
                        break
                    reason = "connect_error"
                    if a.api_version == "auto" and not st.api_version_used and ("Unknown name" in msg or "1007" in msg):
                        continue
                    break
            st.epochs.append({"epoch": epoch, "end_reason": reason, "api_version": st.api_version_used,
                              "t_media_end": round(clock.media(), 3), "cursor": feeder.cursor,
                              "rebuild": (plan.reason if plan else None)})
            if st.fatal:
                break
            if reason == "complete":
                break
            if feeder.done and trailing_left <= 0.05:
                rec.log("run_complete", note="trailing exhausted")
                break
            if epoch >= a.max_epochs:
                st.fatal = f"max_epochs {a.max_epochs} exceeded"
                break
            if not clock.paused:
                clock.pause()
            if reason in ("error", "connect_error"):
                last_err = st.errors[-1]["err"] if st.errors else "?"
                if "quota" in last_err.lower():
                    st.quota_hits += 1
                    if st.quota_hits > a.quota_retries:
                        st.fatal = f"{st.quota_hits} quota refusals (--quota-retries): " + last_err
                        break
                    rec.log("quota_backoff", n=st.quota_hits, wait_s=a.quota_backoff_s, err=last_err[:160])
                    await asyncio.sleep(a.quota_backoff_s)      # wall time; clock paused
                    st.quota_wait_s += a.quota_backoff_s
                    st.consecutive_errors = 0
                else:
                    st.consecutive_errors += 1
                    if (st.handle and self.rebuild and st.gt is not None and reason == "connect_error"
                            and st.consecutive_errors >= 2):
                        # a segment the server dropped with "1011 Internal error" cannot be resumed:
                        # every reconnect with its handle fails the same way while fresh sessions connect. Discard
                        # the handle and rebuild the segment from the record (the handle-less loss path below),
                        # instead of letting the handle retries reach the fatal count.
                        rec.log("handle_dropped", err=last_err[:160], n_failures=st.consecutive_errors,
                                cursor=feeder.cursor, t_media=round(clock.media(), 3))
                        st.handle = None
                        st.plan = None
                        st.rebuild_pending = "connection_lost"
                        st.consecutive_errors = 0
                        await asyncio.sleep(a.reconnect_delay)
                        continue
                    if st.consecutive_errors > a.retries + 1:
                        st.fatal = f"{st.consecutive_errors} consecutive connection failures: " + last_err
                        break
                if plan is not None and reason == "connect_error":
                    # the rebuild connect failed before any seed reached the server: retry the same plan
                    rec.log("rebuild_retry", reason=plan.reason, t_cut=round(plan.t_cut, 3), err=last_err[:160])
                    await asyncio.sleep(a.reconnect_delay)
                    continue
                if plan is not None and reason == "error" and st.handle is None:
                    # the seeded session died before it issued a handle: rebuild again from the record
                    st.plan = None
                    st.rebuild_pending = st.rebuild_pending or plan.reason
                    await asyncio.sleep(a.reconnect_delay)
                    continue
                if not st.handle:
                    if self.rebuild and st.gt is not None:
                        # no session to resume: rebuild the current state from the record instead
                        st.plan = None
                        st.rebuild_pending = "connection_lost"
                        await asyncio.sleep(a.reconnect_delay)
                        continue
                    st.fatal = "cannot connect and no resumption handle: " + last_err
                    break
            else:
                st.consecutive_errors = 0
            if reason == "rebuild":
                last = st.errors[-1] if st.errors and st.errors[-1].get("epoch") == epoch else None
                if last is not None and "quota" in last["err"].lower():
                    # the seed upload of this rebuild was refused by the per-minute quota: count it,
                    # back off (clock paused) and retry the same plan
                    st.quota_hits += 1
                    if st.quota_hits > a.quota_retries:
                        st.fatal = f"{st.quota_hits} quota refusals (--quota-retries): " + last["err"]
                        break
                    rec.log("quota_backoff", n=st.quota_hits, wait_s=a.quota_backoff_s, where="restore",
                            err=last["err"][:160])
                    await asyncio.sleep(a.quota_backoff_s)
                    st.quota_wait_s += a.quota_backoff_s
                    st.tok_ledger.append((time.time(), 0, "quota_refusal"))
                await asyncio.sleep(a.reconnect_delay)
                continue                                  # st.rebuild_pending is set; the plan is built next epoch
            if reason == "goaway" and self.rebuild and st.handle is None:
                st.plan = None
                st.rebuild_pending = "goaway_without_handle"
                await asyncio.sleep(a.reconnect_delay)
                continue
            st.reconnects.append({"n": len(st.reconnects) + 1, "reason": reason,
                                  "t_media": round(clock.media(), 3), "cursor": feeder.cursor,
                                  "with_handle": bool(st.handle), "epoch": epoch})
            rec.log("reconnect_pending", reason=reason, cursor=feeder.cursor, with_handle=bool(st.handle))
            await asyncio.sleep(a.reconnect_delay)


        if st.fatal:
            raise RuntimeError(f"gemini-live: {st.fatal}")
        if not feeder.done:
            raise RuntimeError("gemini-live: session ended before the feed completed")
        out = {"api_version": st.api_version_used,
               "history_condition": "gt_history" if st.gt is not None else "closed_loop",
               "gt_mode": self.gt_mode,
               "epochs": st.epochs, "reconnects": st.reconnects, "goaways": st.goaways,
               "resumption_handles_seen": st.handles_seen, "errors": st.errors,
               "quota": {"refusals": st.quota_hits, "backoff_s": round(st.quota_wait_s, 3)},
               "input_transcriptions": len(st.transcripts),
               "cost_usd_estimate": round(self.cost_usd, 4), "billed_tokens": st.tokens,
               "price_sheet": PRICING_PER_1M.get(a.model)}
        if st.gt is not None:
            out["gt"] = {"method": GT_HISTORY_METHOD[self.gt_mode], "self_outputs_retained": not self.rebuild,
                         "role": GT_INJECT_ROLE, "n_instructor": len(st.gt.rows),
                         "injected_in_place": 0,

                         "absorbed_by_rebuild": st.n_gt_absorbed, "beyond_feed": st.n_gt_beyond_feed,
                         "beyond_stream": st.gt.remaining()}
            if self.rebuild:
                out["rebuild"] = {
                    "n_reseeds": len(st.reseeds), "reasons": _count([r["reason"] for r in st.reseeds]),
                    "seed_totals": st.seed_totals, "seed_wall_s": round(st.seed_wall_s, 3),
                    "seed_violations": len(st.seed_violations), "seed_leaks": st.n_leaks,
                    "tail": {"replays": st.n_tail_replays, "audio_s": round(st.tail_audio_s, 3)},
                    "cut_deferred": st.n_cut_deferred, "cut_defer_max_s": round(st.cut_defer_max_s, 3),
                    "governor": {"cap_tpm": a.tpm_cap, "window_s": a.tpm_window_s,
                                 "waits": st.governor_waits, "wait_s": round(st.governor_wait_s, 3)},
                    "post_feed_outputs": st.n_post_feed_outputs,
                    "paused_total_s": round(clock.paused_total_s, 3)}
        self.unsettled = not rec.usage_totals or any(r.usage is None and not r.discarded for r in rec.responses.values())
        out["usage_incomplete"] = self.unsettled
        return out

    # ------------------------------------------------------------ billing
    def _bill(self, st: _State, row: dict) -> float:
        """Cost estimate of one usage report at the pinned price sheet: prompt tokens by
        modality (text / audio / image+video) + response tokens (audio / text); modality
        breakdowns missing -> the prompt count is billed at the audio rate (upper bound)."""
        price = PRICING_PER_1M.get(self.args.model) or PRICING_PER_1M[MODEL_DEFAULT]
        usd = 0.0

        def rate(mod: str, out: bool) -> float:
            m = mod.upper()
            if out:
                return price["out_text"] if "TEXT" in m else price["out_audio"]
            if "AUDIO" in m:
                return price["in_audio"]
            if "IMAGE" in m or "VIDEO" in m:
                return price["in_video"]
            return price["in_text"]
        pd = [d for d in row.get("prompt_details") or [] if d.get("tokens")]
        if pd:
            for d in pd:
                usd += d["tokens"] * rate(d["modality"], False) / 1e6
                st.tokens[f"in_{d['modality'].split('.')[-1].lower()}"] = \
                    st.tokens.get(f"in_{d['modality'].split('.')[-1].lower()}", 0) + d["tokens"]
        elif row.get("prompt"):
            usd += row["prompt"] * price["in_audio"] / 1e6
            st.tokens["in_unattributed"] = st.tokens.get("in_unattributed", 0) + row["prompt"]
        rd = [d for d in row.get("response_details") or [] if d.get("tokens")]
        if rd:
            for d in rd:
                usd += d["tokens"] * rate(d["modality"], True) / 1e6
                st.tokens[f"out_{d['modality'].split('.')[-1].lower()}"] = \
                    st.tokens.get(f"out_{d['modality'].split('.')[-1].lower()}", 0) + d["tokens"]
        elif row.get("response"):
            usd += row["response"] * price["out_audio"] / 1e6
            st.tokens["out_unattributed"] = st.tokens.get("out_unattributed", 0) + row["response"]
        self.cost_usd += usd
        st.tok_ledger.append((time.time(), int(row.get("prompt") or 0), "gen"))
        return round(usd, 5)

    # calibration from a smoke run (usage_metadata of a completed turn at 122 s of
    # media): 19,734 image tokens / 122 frames, 1,134 audio tokens / 122 s (activity-only
    # turn coverage), 1,643 text tokens (instruction). Used ONLY for turns the API reports
    # no usage for (interrupted turns): a conservative context estimate, never a claim.
    EST_TOKENS_PER_FRAME = 162
    EST_AUDIO_TOKENS_PER_S = 9.3

    def _bill_estimate(self, ctx, st: _State, rid: str, why: str) -> None:
        """Bill a response the API reported no usage for (interrupted turns) from the
        media sent so far, as a local estimate. Late reports are charged conservatively as well."""
        fs = ctx.rec.feed_stats
        text_tok = len(ctx.prompt) / 4.0
        if self.rebuild and st.epoch_restore is not None:
            seed = st.epoch_restore.get("seed") or {}
            prompt = int(text_tok + (seed.get("est_tokens") or 0)
                         + max(0.0, (fs["last_audio_t1"] or 0.0) - st.segment_start_t) * (self.EST_AUDIO_TOKENS_PER_S + self.EST_TOKENS_PER_FRAME))
        else:
            prompt = int(text_tok + fs["frames"] * self.EST_TOKENS_PER_FRAME
                         + (fs["last_audio_t1"] or 0.0) * self.EST_AUDIO_TOKENS_PER_S)
        row = {"prompt": prompt, "response": None, "total": prompt, "thoughts": None, "cached": None,
               "prompt_details": [{"modality": "TEXT", "tokens": int(text_tok)},
                                  {"modality": "IMAGE", "tokens": max(0, prompt - int(text_tok))},
                                  {"modality": "AUDIO", "tokens": 0}],
               "response_details": [], "estimated": True, "why": why}
        row["cost_usd"] = self._bill(st, row)
        row["cost_usd_cum"] = round(self.cost_usd, 4)
        ctx.rec.add_usage(rid, row, epoch=ctx.rec.epoch, phase=st.phase, estimated=True)
        if ctx.args.budget_usd is not None and self.cost_usd >= ctx.args.budget_usd:
            st.fatal = (f"budget cap {ctx.args.budget_usd} USD exceeded (estimate {self.cost_usd:.3f} USD incl. "
                        "estimated interrupted turns); session aborted")
            ctx.rec.log("budget_exceeded", cost_usd=round(self.cost_usd, 4), cap=ctx.args.budget_usd)
            st.dead.set()

    # ------------------------------------------------------------ token-rate governor
    def _ledger_load(self, st: _State, now: float) -> int:
        w = self.args.tpm_window_s
        st.tok_ledger = [x for x in st.tok_ledger if x[0] > now - w]
        return sum(x[1] for x in st.tok_ledger)

    @staticmethod
    def _seed_tokens(ctx, plan: RestorePlan) -> int:
        return int(plan.seed.stats.get("est_tokens") or 0) + len(ctx.prompt) // 4

    async def _governor_wait(self, ctx, st: _State, plan: RestorePlan) -> None:
        """Hold the coming rebuild (clock paused) until the rolling token load leaves
        room for its seed. Wall time only — no media is dropped."""
        a, rec = ctx.args, ctx.rec
        cap = int(a.tpm_cap or 0)
        if cap <= 0 or ctx.clock.virtual:
            return
        need = self._seed_tokens(ctx, plan)
        t0 = time.time()
        load = self._ledger_load(st, t0)
        while st.tok_ledger and load + need > cap:
            oldest = min(x[0] for x in st.tok_ledger)
            await asyncio.sleep(max(0.2, min(5.0, oldest + a.tpm_window_s - time.time() + 0.05)))
            load = self._ledger_load(st, time.time())
        waited = round(time.time() - t0, 3)
        if waited > 0.05:
            st.governor_waits += 1
            st.governor_wait_s += waited
            rec.log("governor_wait", wait_s=waited, load=load, need=need, cap=cap)

    def _cut_hold_post_speech(self, ctx, st: _State, now: float) -> bool:
        """Rebuild: hold a cut while the user's speech ended between --gt-inject-speaking-s
        and --cut-quiet-s ago and no response has started since — the server may be
        about to reply to it. A turn still OPEN (audio above the floor within
        --gt-inject-speaking-s) is no reason to hold: the tail replays the whole
        unhandled activity from its first quiet instant (holding through
        continuous speech defers most cuts to the 10-s cap; a 0.1-s sound right
        after a question is covered by the first-activity tail rule, not by the hold)."""
        a = ctx.args
        thr = ctx.gate.floor()
        loud = [t1 for t1, lv in ctx.gate.levels() if lv > thr]
        if not loud:
            return False
        age = now - loud[-1]
        if age <= float(a.gt_inject_speaking_s) or age > float(a.cut_quiet_s):
            return False
        return st.last_first_event_t is None or st.last_first_event_t < loud[-1]

    async def _gt_tick(self, session, ctx, st: _State, feeder: Feeder, now: float) -> None:
        """Request a rebuild for newly released rows, deferring an active response."""

        a = ctx.args
        due = st.gt.pop_due(now)

        if feeder.done:
            for u in due:
                st.n_gt_beyond_feed += 1
                ctx.rec.log("gt_beyond_feed", uid=u.uid, release_t=u.release_t)
            due = []
        for u in due:

            st.cut_rows.append(u)
            if st.cut_requested_t is None:
                st.cut_requested_t = now
                st.cut_defer_logged = False
                ctx.rec.log("cut_requested", uid=u.uid, k=u.k, release_t=u.release_t)
        if st.cut_rows:
            waited = now - (st.cut_requested_t if st.cut_requested_t is not None else now)
            # a cut kills a response still being received (its audio) and a reply the server
            # is about to start for speech that just ended (the same unobservable window the
            # in-place injection waits through): hold, bounded by --cut-max-defer-s
            hold = None
            if st.cur_rid is not None:
                hold = "response_in_flight"
            elif a.cut_hold_post_speech == "on" and self._cut_hold_post_speech(ctx, st, now):
                hold = "post_speech"
            if hold and waited < a.cut_max_defer_s:
                if not st.cut_defer_logged:
                    st.cut_defer_logged = True
                    ctx.rec.log("cut_defer", reason=hold, rid=st.cur_rid, uids=[u.uid for u in st.cut_rows])
                return
            if waited > 0.05:
                st.n_cut_deferred += 1
                st.cut_defer_max_s = max(st.cut_defer_max_s, waited)
            # the CUT: the discarded segment ends here; the next epoch rebuilds at this instant
            st.rebuild_pending = "gt_release"
            ctx.clock.pause()
            ctx.rec.log("cut", t_cut=round(ctx.clock.media(), 3), uids=[u.uid for u in st.cut_rows],
                        deferred_s=round(waited, 3), cursor=feeder.cursor)

            st.dead.set()
            return

    # ------------------------------------------------------------ rebuild
    def _make_plan(self, ctx: SessionContext, st: _State, feeder: Feeder, reason: str) -> RestorePlan:
        a, clock = ctx.args, ctx.clock
        t_cut = clock.media()
        cut_rows = list(st.cut_rows)


        return plan_restore(
            reason=reason, schedule_sent=ctx.schedule[:feeder.cursor], gt=st.gt, t_cut=t_cut,
            cut_rows=cut_rows, levels=ctx.gate.levels(), floor_dbfs=ctx.gate.floor(),
            hang_s=a.quiet_hang_s, busy_marks=list(st.in_transcript_ts), handled_until=st.handled_until,
            tail_on=a.tail_replay == "on", tail_max_s=a.tail_max_s,
            max_tokens=self.seed_max_tokens(), text_tokens=len(ctx.prompt) // 4,
            keep_old_text=not a.seed_drop_old_text, msg_bytes=a.seed_msg_bytes, audio_rate=INPUT_RATE,
            gt_placement=a.seed_gt_placement, seed_fps=a.seed_fps, full_fps_s=a.seed_fps_full_s,
            seed_frame_max_edge=(a.seed_frame_max_edge or None), frame_tok=self.seed_frame_tok())

    async def _restore(self, session, ctx, st: _State, feeder: Feeder, plan: RestorePlan) -> None:
        """Bring a FRESH session to the clean state at plan.t_cut: initial history
        (phase 'seed', closed by turn_complete=True) -> settle -> realtime tail
        (phase 'tail') -> live. The receiver task is already running: any model
        output during the inline delivery is caught by `_on_message` as a violation."""
        from google.genai import types
        a, rec, clock = ctx.args, ctx.rec, ctx.clock
        t_cut = plan.t_cut
        st.phase = "seed"
        st.epoch_restore = plan.stats()
        n_absorbed = st.gt.advance_to(t_cut) + len(plan.cut_uids)   # rows entering through this seed
        st.n_gt_absorbed += n_absorbed
        st.gt_in_history = list(plan.seed.gt_rows)
        st.cut_rows = []
        st.cut_requested_t = None
        st.segment_start_t = t_cut
        st.handled_until = plan.t_inl               # activity before the tail was inlined (seen, not open)
        st.epoch_loud_ts = []
        st.epoch_tail_loud = False
        st.violation_rid = None
        st.leak_rid = None
        st.last_first_event_t = None
        st.t_resume = t_cut                         # the clock stays at t_cut through seed and tail
        rec.log("seed_start", epoch=rec.epoch, gt_in_history=len(st.gt_in_history), **plan.stats())
        t0 = time.time()
        n_sent = 0
        for contents in plan.seed.to_sdk_messages(types, a.seed_frame_res):
            await session.send_client_content(turns=contents, turn_complete=False)
            n_sent += 1
        closed = False
        if a.seed_close == "on" and n_sent:
            await session.send_client_content(turns=None, turn_complete=True)
            closed = True
        st.last_input_t = plan.t_inl
        settle = settle_seconds(a.seed_settle_s, a.seed_settle_per_mb, plan.seed.stats["bytes"], a.seed_settle_max_s)
        if settle > 0 and not clock.virtual:
            await asyncio.sleep(settle)             # wall time; clock is paused
        else:
            for _ in range(50):
                await asyncio.sleep(0)
        wall_seed = round(time.time() - t0, 3)
        st.tok_ledger.append((time.time(), self._seed_tokens(ctx, plan), "seed"))
        violation = bool(st.seed_violations and st.seed_violations[-1].get("epoch") == rec.epoch)
        if violation and st.violation_rid is not None:
            # the discarded row of the seeding-phase output ends here (it must never swallow
            # the next genuine output)
            rec.end_response(st.violation_rid, status="discarded_seed_violation")
            if st.cur_rid == st.violation_rid:
                st.cur_rid = None
            st.violation_rid = None
        n_tail = 0
        tail_audio_s = 0.0
        thr = ctx.gate.floor()
        if plan.tail:
            st.phase = "tail"
            for it in plan.tail:
                if it.kind == "audio":
                    await session.send_realtime_input(audio=types.Blob(
                        data=it.payload, mime_type=f"audio/pcm;rate={INPUT_RATE}"))
                    tail_audio_s += it.t1 - it.t0
                    if M.pcm_energy_dbfs(it.payload) > thr:
                        st.epoch_tail_loud = True
                        st.epoch_loud_ts.append(it.t1)
                else:
                    await session.send_realtime_input(video=types.Blob(data=it.payload, mime_type="image/jpeg"))
                st.last_input_t = it.t
                n_tail += 1
            st.n_tail_replays += 1
            st.tail_audio_s += tail_audio_s
            rec.log("tail_replay", n_items=n_tail, audio_s=round(tail_audio_s, 3), loud=st.epoch_tail_loud,
                    t_from=round(plan.t_inl, 3), t_to=round(t_cut, 3))
        wall = round(time.time() - t0, 3)
        st.seed_wall_s += wall
        for k, v in plan.seed.stats.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                st.seed_totals[k] = st.seed_totals.get(k, 0) + v
        st.seed_totals["n_restores"] = st.seed_totals.get("n_restores", 0) + 1
        st.seed_totals["wall_s"] = round(st.seed_totals.get("wall_s", 0.0) + wall, 3)
        rec.log("seed_sent", n_messages=n_sent, closed=closed, settle_s=settle, wall_s=wall,
                violations=len(st.seed_violations), violation_this_epoch=violation)
        if violation and a.seed_output_policy == "fail":
            st.fatal = ("model output observed during history seeding (--seed-output-policy fail); see "
                        "events.jsonl seed_output_violation")
            st.dead.set()
            return
        st.phase = "live"
        st.rebuild_pending = None
        st.plan = None
        st.t_resume = t_cut
        gap = clock.resume()
        row = {"n": len(st.reseeds) + 1, "reason": plan.reason, "epoch": rec.epoch, "cursor": feeder.cursor,
               "gt_absorbed": n_absorbed, "gt_cursor": st.gt.cursor, "gt_in_history": len(st.gt_in_history),
               "gt_in_history_max_release_t": (max(r.release_t for r in st.gt_in_history) if st.gt_in_history else None),
               "closed_with_turn_complete": closed, "n_messages_sent": n_sent, "settle_s": settle,
               "wall_seed_s": wall_seed, "wall_s": wall, "gap_s": round(gap, 3), "n_tail_items": n_tail,
               "tail_loud": st.epoch_tail_loud, "violation": violation, **plan.stats()}
        st.reseeds.append(row)
        import json
        with (ctx.rec.out_dir / "reseeds.jsonl").open("a") as log:
            entry = dict(t_unix=round(time.time(), 3), kind="rebuild", **row, turns=plan.seed.manifest())
            log.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        rec.log("reseed_done", gap_s=round(gap, 3), cursor=feeder.cursor, t_media=round(t_cut, 3),
                n=row["n"], seed_tokens_est=plan.seed.stats.get("est_tokens"))

    # ------------------------------------------------------------ one connection
    async def _epoch(self, session, ctx, st: _State, feeder: Feeder, feed_reason, trailing_left: float,
                     plan: RestorePlan | None = None):
        """One websocket connection: (rebuild: restore first) feeder + receiver until
        the feed completes (then trailing), the connection dies (GoAway / error) or a
        cut is taken."""
        from google.genai import types
        rec, clock = ctx.rec, ctx.clock
        dead = st.dead
        gt = st.gt is not None
        rtask = asyncio.create_task(self._receiver(session, ctx, st))
        if plan is not None:
            try:
                await self._restore(session, ctx, st, feeder, plan)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                rec.log("restore_error", err=f"{type(exc).__name__}: {exc}"[:300])
                st.errors.append({"where": "restore", "err": f"{type(exc).__name__}: {exc}"[:300], "epoch": rec.epoch})
                dead.set()
                st.plan = None
                st.rebuild_pending = st.rebuild_pending or plan.reason
            if dead.is_set():
                if not rtask.done():
                    rtask.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await rtask
                if st.cur_rid is not None:
                    rec.end_response(st.cur_rid, status="epoch_ended")
                    st.cur_rid = None
                return ("error" if st.fatal else "rebuild"), feed_reason, trailing_left

        async def send_audio(item):
            st.last_input_t = item.t
            await session.send_realtime_input(
                audio=types.Blob(data=item.payload, mime_type=f"audio/pcm;rate={INPUT_RATE}"))

        async def send_frame(item):
            st.last_input_t = item.t
            await session.send_realtime_input(video=types.Blob(data=item.payload, mime_type="image/jpeg"))

        async def tick(now: float):
            if gt:
                lv = ctx.gate.levels()
                if lv and lv[-1][1] > ctx.gate.floor():
                    st.epoch_loud_ts.append(lv[-1][0])
                await self._gt_tick(session, ctx, st, feeder, now)
                if dead.is_set():
                    return

        if feed_reason != "complete":
            ftask = asyncio.create_task(feeder.run(send_audio, send_frame, dead=dead, on_tick=tick))
            done, _ = await asyncio.wait({rtask, ftask}, return_when=asyncio.FIRST_COMPLETED)
            if ftask in done and not ftask.cancelled() and ftask.exception() is None:
                feed_reason = ftask.result()
            elif ftask in done and ftask.exception() is not None:
                feed_reason = "error"
            else:
                ftask.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await ftask
                feed_reason = "dead"
        reason = "dead"
        if feed_reason == "complete":
            st.feed_done = True
            if not rtask.done():
                with contextlib.suppress(Exception):
                    await session.send_realtime_input(audio_stream_end=True)
                rec.log("feed_done", reason="complete", cursor=feeder.cursor)
                t_trail = clock.media()
                if clock.virtual:
                    for _ in range(200):
                        await asyncio.sleep(0)
                    clock.advance_to(clock.media() + trailing_left)
                    for _ in range(50):
                        await asyncio.sleep(0)
                    trailing_left = 0.0
                else:
                    await clock.sleep_until(clock.media() + trailing_left, stop=dead)
                    trailing_left -= clock.media() - t_trail
                reason = "complete" if trailing_left <= 0.05 or not dead.is_set() else "dead"
            else:
                reason = "dead"
        elif feed_reason == "error":
            reason = "error"
        if rtask.done() and not rtask.cancelled() and rtask.exception() is None:
            rr = rtask.result()
            if rr in ("goaway", "error", "rebuild") and (reason != "complete" or trailing_left > 0.05):
                reason = rr
        if not rtask.done():
            rtask.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await rtask
        if reason == "dead" and st.rebuild_pending is not None:
            reason = "rebuild"
        if st.cur_rid is not None:
            rec.end_response(st.cur_rid, status="epoch_ended")
            st.cur_rid = None
        return reason, feed_reason, trailing_left

    def _gt_provenance(self, st: _State, now: float) -> dict:
        seen = list(st.gt_in_history)
        last: GtRow | None = max(seen, key=lambda r: r.k) if seen else None
        prov = GR.provenance(last.as_row() if last is not None else None)
        prov["gt_k_in_history"] = last.k if last is not None else None
        return prov

    def _ensure_rid(self, ctx, st: _State) -> str:
        if st.cur_rid is None:
            a, rec = ctx.args, ctx.rec
            st.n_rid += 1
            rid = f"g{st.n_rid:04d}"
            now = rec.now()
            st.cur_trigger_t = now
            t_in = st.last_input_t if st.last_input_t is not None else now
            extra = {"epoch": rec.epoch, "trigger_t": st.cur_trigger_t}
            if self.rebuild:
                extra["phase"] = st.phase
                extra["segment_start_t"] = round(st.segment_start_t, 3)

            if st.gt is not None:
                extra.update({"history_cutoff_t": now, **self._gt_provenance(st, now)})
            if self.rebuild and st.phase == "seed":
                # a seeding-phase output: never played, never scored (handled by _on_message)
                rec.begin_response(rid, "seed_violation", query=None, t_input_avail=t_in, **extra)
                rec.discard(rid, "seed_violation")
                rec.responses[rid].drop_tail = True
                st.violation_rid = rid
            elif self.rebuild and st.phase in ("tail", "live") and st.t_resume is not None \
                    and a.seed_leak_policy != "ignore" and now - st.t_resume <= a.seed_leak_window_s \
                    and not any(t <= now - a.seed_leak_min_silence_s + 1e-9 for t in st.epoch_loud_ts):
                # seed leak = an output the restore itself provoked: no user speech (tail or live)
                # old enough to have produced an activity end reached the new session before it

                rec.begin_response(rid, "seed_leak", query=None, t_input_avail=t_in, **extra)
                rec.discard(rid, "seed_leak")
                rec.responses[rid].drop_tail = True
                st.leak_rid = rid
                st.n_leaks += 1
                st.leak_streak += 1
                rec.log("seed_leak", rid=rid, t_since_resume=round(now - st.t_resume, 3), streak=st.leak_streak)
            else:
                rec.begin_response(rid, "vad_turn", query=st.last_user_text, t_input_avail=t_in, **extra)
                if self.rebuild:
                    st.leak_streak = 0
            st.cur_rid = rid
            st.gen_complete = False
            st.last_first_event_t = now
            if st.phase != "seed":
                st.handled_until = now                  # this decision covers the activity before it
        return st.cur_rid

    async def _receiver(self, session, ctx, st: _State) -> str:
        rec, clock = ctx.rec, ctx.clock
        try:
            while True:
                async for m in session.receive():
                    stop = self._on_message(m, ctx, st)
                    if stop:
                        return stop
                if st.dead.is_set():
                    return "dead"
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            st.errors.append({"where": "receiver", "err": f"{type(exc).__name__}: {exc}"[:300],
                              "t_media": round(clock.media(), 3)})
            rec.log("conn_error", where="receiver", err=f"{type(exc).__name__}: {exc}"[:300])
            clock.pause()
            st.dead.set()
            return "error"

    def _after_leak(self, ctx, st: _State, rid: str) -> str | None:
        """A discarded seed-leak output just ended: apply the leak policy."""
        a = ctx.args
        st.leak_rid = None
        if a.seed_leak_policy == "fail":
            st.fatal = f"seed leak (output {rid} right after a rebuild, no trigger)"
            st.dead.set()
            return "error"
        if a.seed_leak_policy == "reseed" and st.leak_streak < a.seed_leak_max_streak and not st.feed_done:
            st.rebuild_pending = "seed_leak"
            st.plan = None
            ctx.clock.pause()
            ctx.rec.log("cut", t_cut=round(ctx.clock.media(), 3), uids=[], reason="seed_leak", streak=st.leak_streak)
            st.dead.set()
            return "rebuild"
        return None

    def _on_message(self, m, ctx, st: _State) -> str | None:
        rec, clock = ctx.rec, ctx.clock
        now = clock.media()
        if getattr(m, "setup_complete", None) is not None:
            rec.log("setup_complete", phase=st.phase)
        sru = getattr(m, "session_resumption_update", None)
        if sru is not None:
            if getattr(sru, "new_handle", None):
                st.handle = sru.new_handle
                st.handles_seen += 1
            rec.log("resumption_update", has_handle=bool(getattr(sru, "new_handle", None)),
                    resumable=getattr(sru, "resumable", None), handles_seen=st.handles_seen)
        um = getattr(m, "usage_metadata", None)
        if um is not None:
            row = {"prompt": getattr(um, "prompt_token_count", None), "response": getattr(um, "response_token_count", None),
                   "total": getattr(um, "total_token_count", None), "thoughts": getattr(um, "thoughts_token_count", None),
                   "cached": getattr(um, "cached_content_token_count", None),
                   "prompt_details": [{"modality": str(getattr(d, "modality", None)), "tokens": getattr(d, "token_count", None)}
                                      for d in (getattr(um, "prompt_tokens_details", None) or [])],
                   "response_details": [{"modality": str(getattr(d, "modality", None)), "tokens": getattr(d, "token_count", None)}
                                        for d in (getattr(um, "response_tokens_details", None) or [])]}
            row["cost_usd"] = self._bill(st, row)
            row["cost_usd_cum"] = round(self.cost_usd, 4)
            rec.add_usage(st.cur_rid, row, epoch=rec.epoch, phase=st.phase)
            if ctx.args.budget_usd is not None and self.cost_usd >= ctx.args.budget_usd:
                st.fatal = (f"budget cap {ctx.args.budget_usd} USD exceeded (estimate {self.cost_usd:.3f} USD at the "
                            "pinned price sheet); session aborted")
                rec.log("budget_exceeded", cost_usd=round(self.cost_usd, 4), cap=ctx.args.budget_usd)
                st.dead.set()
                return "error"
        ga = getattr(m, "go_away", None)
        if ga is not None:
            tl = getattr(ga, "time_left", None)
            tl_s = tl.total_seconds() if hasattr(tl, "total_seconds") else tl
            st.goaways.append({"t_media": round(now, 3), "time_left_s": tl_s})
            rec.log("go_away", time_left_s=tl_s)
            clock.pause()
            st.dead.set()
            return "goaway"
        sc = getattr(m, "server_content", None)
        if sc is None:
            return "dead" if st.dead.is_set() else None
        if self.rebuild and st.phase == "seed":
            # nothing the model emits during the inline delivery is legitimate
            mt0 = getattr(sc, "model_turn", None)
            ot0 = getattr(sc, "output_transcription", None)
            if (mt0 is not None and (mt0.parts or [])) or \
                    (ot0 is not None and getattr(ot0, "text", None)) or getattr(sc, "generation_complete", None):
                if not (st.seed_violations and st.seed_violations[-1].get("epoch") == rec.epoch):
                    v = {"epoch": rec.epoch, "t_media": round(now, 3), "model_turn": mt0 is not None,
                         "transcript": (getattr(ot0, "text", None) or "")[:200],
                         "generation_complete": bool(getattr(sc, "generation_complete", None))}
                    st.seed_violations.append(v)
                    rec.log("seed_output_violation", **v)
                if st.cur_rid is None:
                    self._ensure_rid(ctx, st)               # creates the discarded row
        it = getattr(sc, "input_transcription", None)
        if it is not None and getattr(it, "text", None):
            st.last_user_activity_t = now
            st.last_user_text = it.text
            st.transcripts.append((round(now, 4), it.text))
            if self.rebuild:
                st.in_transcript_ts.append(now)
            rec.log("in_transcript", text=it.text)
        ot = getattr(sc, "output_transcription", None)
        if ot is not None and getattr(ot, "text", None):
            rec.transcript_delta(self._ensure_rid(ctx, st), ot.text)
        mt = getattr(sc, "model_turn", None)
        if mt is not None:
            for p in (mt.parts or []):
                if getattr(p, "text", None):
                    rid = self._ensure_rid(ctx, st)
                    rec.responses[rid].extra.setdefault("model_text", "")
                    rec.responses[rid].extra["model_text"] += p.text
                    rec.log("model_text", rid=rid, text=p.text[:200], thought=bool(getattr(p, "thought", False)))
                idata = getattr(p, "inline_data", None)
                if idata is not None and getattr(idata, "data", None):
                    rec.audio_delta(self._ensure_rid(ctx, st), idata.data)
        if getattr(sc, "interrupted", None):
            rec.interrupt("native_interrupt")
            rec.log("interrupted", rid=st.cur_rid)
            if self.rebuild:
                st.in_transcript_ts.append(now)             # the API's own activity detection fired
                st.epoch_loud_ts.append(now)
            if st.cur_rid is not None:
                rid = st.cur_rid
                rec.end_response(rid, status="interrupted")
                if rec.responses[rid].usage is None and rec.responses[rid].discarded is None:
                    self._bill_estimate(ctx, st, rid, "interrupted_turn_reports_no_usage")
                st.cur_rid = None
                if rid == st.leak_rid:
                    return self._after_leak(ctx, st, rid)
        if getattr(sc, "generation_complete", None):
            rec.log("generation_complete", rid=st.cur_rid)
            if st.cur_rid is not None:
                st.gen_complete = True                   # nothing left to cut: GT rows may go in
        if getattr(sc, "turn_complete", None):
            if st.cur_rid is not None:
                rid = st.cur_rid
                rec.end_response(rid, status="completed",
                                 turn_complete_reason=str(getattr(sc, "turn_complete_reason", None)))
                rec.log("turn_complete", rid=rid)
                st.cur_rid = None
                if st.phase == "seed":
                    st.violation_rid = None
                elif rid == st.leak_rid:
                    return self._after_leak(ctx, st, rid)
                if st.feed_done and self.rebuild:
                    st.n_post_feed_outputs += 1
            else:
                rec.log("turn_complete", rid=None, empty=True, phase=st.phase)
                if st.phase != "seed":
                    st.handled_until = now              # a decline is a decision too
        return "dead" if st.dead.is_set() else None


def _count(xs: list) -> dict:
    out: dict = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out
