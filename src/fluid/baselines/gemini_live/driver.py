"""Session runner of the Gemini Live baseline (system_id gemini38_live).

Every session: sealed inputs (the separated user audio `audio_user.wav`
heard natively — pinned by `run_provenance.bind_run` for native-audio systems —
and the PTS frame manifest of the input contract), the sealed canonical task
knowledge in the system instruction, successive reconstructed Live sessions per
bench session paced at 1x wall clock, teacher-forced under the shared
deadline release law (`--gt-history`, the formal setting), products in the
driver format (responses / run_params / system_prompt / freeze /
completion + the recorder's evidence files), exported with `fluid baseline export`.

    python -m fluid.baselines.gemini_live.driver --task coffee \
        --gt-history --gt-mode rebuild --out-root <new root> --run-purpose formal
    python -m fluid.baselines.gemini_live.driver --task coffee --sessions T11 --gt-history \
        --mock --pace 0 --duration 120 --out-root <tmp dir>      # offline (no API call)

Wall-clock discipline: the real API is paced at 1x (`--pace 1`; a realtime
API processes at wall speed, there is no faster-than-realtime batch path);
`--pace 0` (virtual clock) is only accepted with `--mock`. `--duration`
(media horizon cap) is a smoke-only option: formal runs cover the whole session.
"""
from __future__ import annotations

import argparse
import asyncio
import math
import json
import platform
from fluid.utils.io import write_json_atomic
import time
import traceback
from pathlib import Path


from fluid.data import knowledge_pack
from fluid.baselines.common import dataset  # noqa: E402
from fluid.baselines.common.run_provenance import code_identity  # noqa: E402
from fluid.evaluation.protocol.realtime_clock import TIME_MODEL, time_model_block  # noqa: E402
from fluid.baselines.common.run_provenance import add_args as add_freeze_args, bind_run, seal_completion, session_lock, _clear_partial  # noqa: E402

from fluid.baselines.gemini_live import media as M  # noqa: E402

from fluid.baselines.gemini_live.backend import OUTPUT_RATE, GeminiBackend, SessionContext  # noqa: E402
from fluid.baselines.gemini_live.clock import MediaClock  # noqa: E402
from fluid.baselines.gemini_live.gt_history import GtRelease  # noqa: E402
from fluid.baselines.gemini_live.energy_gate import EnergyGate  # noqa: E402
from fluid.baselines.gemini_live.prompts import (  # noqa: E402
    DELIVERY_RULES_VARIANT, build_prompt, prompt_sha256, prompt_version)
from fluid.baselines.gemini_live.recorder import SessionRecorder  # noqa: E402

SYSTEM = "gemini_live_38"          # driver system name
SYSTEM_ID = "gemini38_live"        # system id in the recorder products
TRAILING_S_DEFAULT = 10.0
TIMESTAMP_SEMANTICS = (
    "measured-rt/1 on the session media clock: t_decided = arrival of the response's first "
    "server event; t_text_ready = t_audio_ready = arrival of the first audio delta (native audio, no "
    "text / TTS stage); audio_start_s = first audible sample (arrival of the first audio delta, queued "
    "behind the system's own previous utterance); audio_end_s = end of sequential playback or the API "
    "interruption instant (played-only); history_cutoff_t = the first server event (latest bound of "
    "the server-side history snapshot). Reconnects (GoAway / error / quota backoff) PAUSE the media "
    "clock (no media dropped; wall > session time disclosed as paused_total_s / per-reconnect gap_s)")

def api_hardware(args) -> dict:
    return {"source": "offline mock" if args.mock else "Gemini Live API",
            "model": args.model, "client_host": platform.node()}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=f"{SYSTEM_ID} on FLUID-Bench")
    ap.add_argument("--task", required=True, help="bench task: coffee|mugcake|pinwheel, or the dataset name holoassist "
                                                    "(every test session; per-session recipe knowledge; NOT yet smoked with this driver)")
    ap.add_argument("--sessions", "--sid", dest="sessions", nargs="+", help="sids, e.g. T11 T15 (default: all test)")
    ap.add_argument("--split", default="auto", choices=["auto", "test", "teacher_source", "any"],
                    help="auto = any split when --sessions is explicit (teacher_source smoke "
                         "set), else the 43-session test split")
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--n-shards", type=int, default=None)
    ap.add_argument("--out-root", required=True, help="a new output directory for this run")
    ap.add_argument("--duration", type=float, default=None,
                    help="SMOKE ONLY: cap the media horizon (s); a formal run covers the whole session")
    ap.add_argument("--pace", type=float, default=1.0,
                    help="media seconds per wall second (1 = realtime; 0 = virtual, --mock only)")
    ap.add_argument("--fps", type=float, default=1.0, help="visual sampling rate (frames/s; documented max 1)")
    ap.add_argument("--max-edge", type=int, default=None, help="DIAGNOSTIC: downscale frames (default sealed 768 px)")
    ap.add_argument("--trailing", type=float, default=TRAILING_S_DEFAULT,
                    help="seconds of session time to keep receiving after the media feed ends")
    ap.add_argument("--retries", type=int, default=1, help="per-session re-runs on failure (+ connection retries)")
    ap.add_argument("--gt-history", action="store_true",
                    help="Rebuild the session with released instructor turns at each history update.")
    ap.add_argument("--played-text", default="asr", choices=["asr", "vendor"],
                    help="text of an INTERRUPTED output: asr = transcription of the played prefix "
                         "(utts/<rid>.wav) with the benchmark's offline ASR (played-only scoring, MiniCPM-o "
                         "precedent; default) | vendor = the vendor transcript received before the stop (diagnostic)")
    ap.add_argument("--mock", action="store_true", help="offline: scripted mock API (no network, no key, no cost)")
    ap.add_argument("--dry-run", action="store_true", help="build pack, prompt and media schedule; contact nothing")
    ap.add_argument("--preflight", action="store_true", help="local checks only, then exit")
    ap.add_argument("--no-raw-events", action="store_true", help="skip events.jsonl")
    GeminiBackend.add_args(ap)
    add_freeze_args(ap, native_audio=True)
    return ap


def _preflight(backend: GeminiBackend, sessions) -> list[tuple[str, bool, str]]:
    from fluid.data import loader
    try:
        root = Path(loader.bench_root())
        checks = [("bench manifest", (root / "manifest.json").exists(), str(root))]
    except Exception as exc:  # noqa: BLE001
        checks = [("bench manifest", False, repr(exc)[:200])]
    for s in sessions:
        checks.append((f"{s.task_id}: audio_user.wav", Path(s.audio_user).exists(), s.audio_user))
        try:
            from fluid.data.frame_provenance import for_session
            fm = for_session(s.task, s.sid)
            checks.append((f"{s.task_id}: frame manifest", True, f"{fm.input_mode} n={len(fm.rows)}"))
        except Exception as exc:  # noqa: BLE001
            checks.append((f"{s.task_id}: frame manifest", False, repr(exc)[:200]))
    checks += backend.preflight()
    return checks


async def _run_one(backend: GeminiBackend, sess: dataset.BenchSession, out_dir: Path, prompt: str,
                   a: argparse.Namespace) -> dict:
    sched, mstats = M.build_schedule(sess.task, sess.sid, sess.session, sess.duration_s, fps=a.fps,
                                     max_edge=a.max_edge, until=a.duration)
    horizon = min(sess.duration_s, a.duration) if a.duration else sess.duration_s
    clock = MediaClock(pace=a.pace)
    rec = SessionRecorder(out_dir, clock, session_duration_s=horizon, output_rate=OUTPUT_RATE,
                          system=SYSTEM_ID, keep_raw_events=not a.no_raw_events)
    gt = GtRelease(sess.session) if a.gt_history else None
    ctx = SessionContext(task=sess.task, sid=sess.sid, session=sess.session, duration_s=sess.duration_s,
                         schedule=sched, media_stats=mstats, rec=rec, clock=clock,
                         gate=EnergyGate(), prompt=prompt, args=a, horizon=horizon, mock=a.mock, gt=gt)
    t0 = time.time()
    rec.log("run_start", system=SYSTEM_ID, task=sess.task, sid=sess.sid, horizon_s=horizon,
            n_schedule=len(sched), pace=a.pace, mock=a.mock, gt_history=a.gt_history)
    try:
        bstats = await backend.run_session(ctx)
        clock.freeze()
        stats = rec.finalize()
    finally:
        rec.close()
    # played-only text of interrupted outputs (transcription of the played prefix), before the seal
    from fluid.baselines.gemini_live.played_audio_transcription import apply as apply_played_text
    stats["played_text"] = apply_played_text(out_dir, mode=a.played_text)
    stats["untranscribed_spoken"] = stats["played_text"]["untranscribed_spoken"]
    stats["backend"] = bstats
    stats["elapsed_wall_s"] = round(time.time() - t0, 1)
    stats["media"] = mstats
    if gt is not None:
        gt.write(out_dir)
    return stats


def run_attempts(backend, s, out_dir, prompt, a, pack, pv):
    """One budget per output session. Unknown paid usage blocks automatic replay."""
    ledger = out_dir / "budget.json"
    if (out_dir / "attempts.jsonl").exists() and not ledger.exists():
        raise ValueError("missing Gemini budget record for earlier attempts")
    previous = json.loads(ledger.read_text()) if ledger.exists() else {}
    backend.cost_usd = previous.get("estimate_usd", 0.0)
    backend.unsettled = previous.get("unsettled", False)
    start = previous.get("attempt", 0)
    if ledger.exists() and (set(previous) != {"attempt", "estimate_usd", "unsettled"}
            or type(start) is not int or start < 1 or type(backend.unsettled) is not bool
            or type(backend.cost_usd) not in (int, float) or not math.isfinite(backend.cost_usd)
            or backend.cost_usd < 0):
        raise ValueError("invalid Gemini budget record")

    def checkpoint(pending):
        write_json_atomic(str(ledger), {"attempt": attempt, "estimate_usd": backend.cost_usd,
                                        "unsettled": pending})

    for attempt in range(start + 1, start + 2 + a.retries):
        if backend.unsettled and not a.mock:
            raise RuntimeError("unconfirmed Gemini charges; reconcile usage before a new run")
        if a.budget_usd is not None and backend.cost_usd >= a.budget_usd:
            raise RuntimeError("session budget cap reached")
        checkpoint(True)
        t0 = time.time()
        try:
            stats = asyncio.run(_run_one(backend, s, out_dir, prompt, a))
        except Exception as exc:
            checkpoint(backend.unsettled)
            (out_dir / "error.log").write_text(traceback.format_exc())
            with (out_dir / "attempts.jsonl").open("a") as fh:
                fh.write(json.dumps({"attempt": attempt, "t": time.time(), "estimate_usd": backend.cost_usd,
                                     "err": f"{type(exc).__name__}: {exc}"[:400]}) + "\n")
            if (attempt > start + a.retries or (backend.unsettled and not a.mock)
                    or a.budget_usd is not None and backend.cost_usd >= a.budget_usd):
                raise
            _clear_partial(out_dir)
            continue
        # A local export failure must never trigger another paid request.
        checkpoint(backend.unsettled)
        _write_products(out_dir, s, a, backend, pack, prompt, pv, stats,
                        round(time.time() - t0, 1), attempt)
        seal_completion(out_dir)
        (out_dir / ".done").touch()
        return stats


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    from fluid.baselines.common.run_provenance import check_settings
    check_settings(ap, a, SYSTEM)
    if a.budget_usd is not None and (not math.isfinite(a.budget_usd) or a.budget_usd <= 0):
        ap.error("budget must be positive and finite")
    if not 0 < a.fps <= 1 or a.retries < 0 or a.duration is not None and not 0 < a.duration < math.inf:
        ap.error("invalid frame rate, duration or retry count")
    if a.trailing < 0 or a.pace < 0 or a.reconnect_delay < 0 or a.quota_retries < 0:
        ap.error("invalid pacing or retry configuration")
    if a.pace != 1 and not a.mock:
        ap.error("the real API requires --pace 1")
    if a.duration is not None and a.run_purpose != "smoke":
        ap.error("--duration caps the media horizon: smoke runs only (a formal run covers whole sessions)")
    backend = GeminiBackend(a, mock=a.mock)
    split = a.split if a.split != "auto" else ("any" if a.sessions else "test")
    sessions = dataset.bench_sessions(a.task, a.sessions, a.shard, a.n_shards, split=split)
    if a.preflight:
        checks = _preflight(backend, sessions)
        ok = all(c[1] for c in checks)
        print(f"[preflight:{SYSTEM_ID}] {'OK' if ok else 'FAILED'}")
        for name, good, detail in checks:
            print(f"  {'ok ' if good else 'ERR'} {name}: {detail}")
        return 0 if ok else 2
    if not sessions:
        ap.error(f"no sessions selected for task={a.task}")
    packs = {s.sid: knowledge_pack.build(s.task, sid=s.sid) for s in sessions}
    prompts = {sid: build_prompt(p.pack_text, gt_history=a.gt_history, gt_mode=a.gt_mode) for sid, p in packs.items()}
    pv = prompt_version(a.gt_history, gt_mode=a.gt_mode)
    out_root = Path(a.out_root)
    print(f"[{SYSTEM_ID}] task={a.task} split={split} sessions={[s.sid for s in sessions]} mock={a.mock} "
          f"pace={a.pace} gt_history={a.gt_history} gt_mode={a.gt_mode if a.gt_history else None}")
    print(f"[{SYSTEM_ID}] model={a.model} sdk={backend.sdk_version()} prompt {pv} "
          f"sha={prompt_sha256(prompts[sessions[0].sid])[:12]}"
          + (f" | per-session packs: {len({p.pack_sha256 for p in packs.values()})} distinct" if len(packs) > 1 else ""))

    ok = err = 0
    for i, s in enumerate(sessions):
        out_dir = out_root / s.task / s.sid
        pack, prompt = packs[s.sid], prompts[s.sid]
        tag = f"[{SYSTEM_ID}] [{i+1}/{len(sessions)}] {s.task}/{s.sid}"
        if a.dry_run:
            sched, mstats = M.build_schedule(s.task, s.sid, s.session, s.duration_s, fps=a.fps,
                                             max_edge=a.max_edge, until=a.duration)
            print(f"{tag} dry-run: {len(sched)} schedule items ({mstats['n_audio_chunks']} audio chunks, "
                  f"{mstats['n_frames']} frames, {mstats['frame_bytes_mean']} B/frame, frames input_mode="
                  f"{(mstats.get('frames') or {}).get('manifest', {}).get('input_mode')}); prompt {len(prompt)} chars"
                  + (f"; GT rows {len(GtRelease(s.session).rows)}" if a.gt_history else ""))
            ok += 1
            continue
        with session_lock(out_dir):
            try:
                bind_run(out_dir, system=SYSTEM, args=a, task=s.task, sid=s.sid, session=s.session, prompt=prompt,
                         pack=pack, hardware=api_hardware(a),
                         extra={"system_id": SYSTEM_ID, "api_model": a.model, "google_genai_sdk": backend.sdk_version(),
                                "native_audio_output": True, "history_condition": ("gt_history" if a.gt_history else "closed_loop"),
                                "gt_mode": (a.gt_mode if a.gt_history else None)})
            except Exception as exc:  # noqa: BLE001
                print(f"{tag} freeze refused: {exc}")
                err += 1
                continue
            if (out_dir / ".done").exists() and (out_dir / "responses.jsonl").exists():
                print(f"{tag} skip (.done)")
                ok += 1
                continue
            try:
                stats = run_attempts(backend, s, out_dir, prompt, a, pack, pv)
            except Exception as exc:
                print(f"{tag} failed: {exc}")
                err += 1
                continue
            ok += 1
            print(f"{tag} done, spoken={stats['spoken']}, session estimate USD {backend.cost_usd:.4f}")
    print(f"[{SYSTEM_ID}] done: {ok} ok, {err} error")
    return 0 if err == 0 else 1


def _write_products(out_dir: Path, s: dataset.BenchSession, a, backend: GeminiBackend, pack, prompt: str,
                    pv: str, stats: dict, elapsed: float, attempt: int) -> None:
    import hashlib
    from fluid.evaluation.protocol import history_release as GR
    utt_p = Path(s.session["files"]["utterances"])
    history = None
    extra_top = {}
    if a.gt_history:
        table = GR.build_release_table(s.session)
        history = {**backend.history_block(), **GR.history_meta(table),
                   "gt_source_sha256": hashlib.sha256(utt_p.read_bytes()).hexdigest(),
                   "gt_source_path": str(utt_p)}
        extra_top = {"gt_source_sha256": history["gt_source_sha256"], "gt_source_path": str(utt_p),
                     "release_table_sha256": table["sha256"]}
    stats["speech"] = {
        "mode": "model_native", "adapter": "none (the model's own speech output)",
        "engine": f"{a.model} native audio ({OUTPUT_RATE} Hz PCM)", "engine_device": "mock" if a.mock else "vendor cloud",
        "server_identity": f"gemini-live:{a.model}:{stats['backend'].get('api_version')}",
        "time_model": TIME_MODEL, "native_audio_output": True,
        "timestamp_semantics": ("audio deltas played sequentially at 1x from the arrival of the first delta "
                                "(queued behind the previous utterance); interruption = the API's own signal"),
        "stats": {"utts": stats["spoken"], "synth_errors": 0, "interrupted": stats["interrupted"],
                  "untranscribed_spoken": stats["untranscribed_spoken"],
                  "played_no_words": stats["played_text"]["played_no_words"]},
        "played_text": stats["played_text"],
        "text_rule": ("completed turn: the vendor output transcription (the whole generated audio was played); "
                      "interrupted turn: transcription of the played prefix utts/<rid>.wav with "
                      f"{stats['played_text']['engine']} (text_full = vendor transcript kept)"),
    }
    stats["user_input"] = {"mode": "native_audio", "source": s.audio_user,
                           "note": "the separated user audio heard natively by the Live API (no ASR tree, no "
                                   "transcript); the bench user transcript never enters the driver"}
    run_params = {
        "system": SYSTEM, "system_id": SYSTEM_ID, "task": s.task, "task_selector": a.task, "sid": s.sid,
        "model": a.model, "mock": a.mock, "pace": a.pace, "duration_cap_s": a.duration,
        "video_source": s.video, "audio_source": s.audio_user,
        "api": backend.params(),
        "media": {"fps": a.fps, "max_edge": a.max_edge, "audio_rate": M.AUDIO_RATE, "chunk_ms": M.CHUNK_MS,
                  "frame_pick": (stats.get("media") or {}).get("frames", {}).get("frame_pick"),
                  "frame_size": (stats.get("media") or {}).get("frame_size"),
                  "send_rule": (stats.get("media") or {}).get("send_rule")},
        "trigger": {"reactive": backend.reactive_trigger_desc(), "proactive": backend.proactive_trigger_desc()},
        "interruption": backend.interruption_desc(),
        "history": history, **extra_top,
        "use_gt_context": bool(a.gt_history),
        "gt_mode": (a.gt_mode if a.gt_history else None),
        "evidence_sentence": True,
        "event_notes": False,
        "knowledge_pack": pack.meta(),
        "knowledge_placement": "system_instruction (the Live API's only instruction slot; verbatim)",
        "delivery_rules_variant": DELIVERY_RULES_VARIANT,
        "played_text": a.played_text,
        "code": code_identity(),
        "prompt_version": pv, "prompt_sha256": prompt_sha256(prompt), "system_prompt_chars": len(prompt),
        "time_model": time_model_block(
            SYSTEM, backend="offline mock" if a.mock else f"Google Gemini Live API ({a.model}); google-genai {backend.sdk_version()} websocket "
                            f"client; api_version {stats['backend'].get('api_version')}",
            precision="vendor serving (undisclosed)", batch_size=1,
            max_model_len=(f"sliding-window compression trigger {backend.effective_cwc()[0]} -> "
                           f"target {backend.effective_cwc()[1]} ({backend.effective_cwc()[2]})"),
            generation_limit="native audio turn; vendor default sampling (no generation_config, no seed)",
            kv_cache="server-side session state; context_window_compression sliding window (the model's window law)",
            concurrency=(f"one Live session at a time, pace={a.pace}; reconnects "
                         "(GoAway / error / quota backoff) and GT rebuilds pause the media clock (disclosed)"),
            extra={"native_audio_output": True, "clock": f"media clock (pace={a.pace}); paused during reconnects "
                                                         "(gap_s / paused_total_s disclosed)",
                   "frame_availability": "1 Hz sealed frames sent at max(s + 0.5, manifest available_t); audio chunks "
                                         "at their end; GT rows enter the configured history at the first tick after "
                                         "release_t (deferred past a response in flight)",
                   "decision": "first server event of the response (t_decision); first audio delta = t_audio_ready; "
                               "playback start = t_audible"},
            hardware=api_hardware(a)),
        "timestamp_semantics": TIMESTAMP_SEMANTICS,
        "user_input_mode": "native_audio",
        "input_release": "recorded (feed_log.jsonl: every audio chunk and frame with its content span and send time)",
        "elapsed_sec": elapsed, "attempt": attempt, "stats": stats,
    }
    (out_dir / "run_params.json").write_text(json.dumps(run_params, indent=1, default=str))
    (out_dir / "system_prompt.txt").write_text(prompt)
