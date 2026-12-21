"""JoyAI-VL-Interaction native-format RECONSTRUCTION wrapper
(system_id joyaivl_interaction_recon): the teacher-forced driver of the paper's JoyAI runs.

The vendor adapter has no machine-only text channel (a per-request system
message is dropped, injected text becomes the standing user query and enters
the Q&A long-term memory), so JoyAI runs through the gate-validated bare-vLLM
native-format reconstruction. The per-tick history is:

    user      user words + "<t.0 seconds>\\n" + mid-second bench frame
    assistant "</response> {the released instructor row}"   (teacher-forced slots)
              "</silence>"                                   (all other ticks)

Same 140-tick native window advancing in 70-tick blocks, older ticks
compressed to their verbatim content-bearing turns. Numbers are only
interpretable INSIDE this wrapper. Decoding = the vendor start script's
official sampling with a fixed per-request seed (`DECODING`). Clock =
measured-rt/1 (fluid.evaluation.protocol.realtime_clock):
tick s reads the frame captured at s + 0.5, its request starts at
max(s + 0.5, gpu_free) and occupies the model server for its measured
wall-clock; the decision time is the arrival of the action marker in the
streamed reply. Run identity and sealed inputs:
fluid.baselines.common.run_provenance (`bind_run`).

Teacher-forced (--gt-history, the formal setting): the assistant slots carry
the human instructor's utterances at their release time (deadline law,
fluid.evaluation.protocol.history_release: release_t = max(t1, D); slot
max(0, floor(release_t - 0.5)), visible from the first decision tick > the slot;
`</silence>` elsewhere), and the model's own outputs are recorded for scoring
only - they never enter any later tick's history (per-tick reconstruction: no
rollback needed). Every response row carries `history_cutoff_t` and the
decision provenance of the scorer (`t_decided`, `gt_last_uid`).

See docs/baselines.md for deployment and CLI examples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path

from fluid.baselines.common import config
from fluid.baselines.common.prompt import prompt_sha256

from fluid.data import knowledge_pack, loader
from fluid.baselines.common.run_provenance import code_identity  # noqa: E402
from fluid.baselines.common.asr_input import AsrFinals, ExposureLog, resolve_asr_root  # noqa: E402
from fluid.baselines.joyai.prompt import (  # noqa: E402
    PROMPT_VERSION, build_joyai_system_prompt)
from fluid.baselines.joyai.stream import (  # noqa: E402
    data_url, frame_path, post_stream, split_decision,
    tick_capture_t, user_text_by_second_asr,
)
from fluid.evaluation.protocol.realtime_clock import (  # noqa: E402
    ServerClock, hardware_from_file, time_model_block)
from fluid.baselines.common.prompt import EVENT_NOTES, EVIDENCE_SENTENCE  # noqa: E402
from fluid.evaluation.protocol import history_release as GR  # noqa: E402

SYSTEM = "joyai_vl_recon"
# Baseline identity: what this driver
# evaluates is the RELEASED JoyAI-VL-Interaction checkpoint served by a bare vLLM
# server plus the real-time reconstruction adapter of this repository (history law, 1 Hz frame
# feed, action-marker decision timing, measured clock). It is NOT the official
# runtime system (live_adapter service, hierarchical visual memory, native query
# handling). Run records carry this string verbatim.
IDENTITY = ("released JoyAI-VL-Interaction checkpoint + FLUID realtime/reconstruction adapter "
            "(bare vLLM, streaming client); not the official JoyAI runtime system")
# Context law (vendor-shaped, disclosed): the adapter natively keeps a 100-tick
# chunk and compresses older chunks into lossy LLM summaries. Here the recent
# WINDOW ticks stay in full native format, advancing in BLOCK-tick blocks (vLLM
# prefix cache stays hot between advances; images <= 140 < the server's
# 160/prompt limit); older ticks are compressed to their content-bearing turns
# VERBATIM (user words as text turns, responses as assistant turns).
WINDOW = 140          # ticks kept in full native format
BLOCK = 70            # window advances in blocks -> stable vLLM prefix between
# Vendor start_adapter.sh sampling with a fixed per-request seed.
DECODING_SEED = 20260918
DECODING = {"temperature": 0.8, "top_p": 0.9, "top_k": 40, "repetition_penalty": 1.05,
            "presence_penalty": 0.4, "max_tokens": 256, "seed": DECODING_SEED,
            # measured-rt/1: the action marker (</response> | </silence>) is a special
            # token; vLLM strips it from the stream by default, which would leave the
            # decision time undetectable (it fell to the end of the text). Keeping
            # special tokens changes detokenization only, never the sampled tokens
            # and makes the action distinguishable from a transport failure.
            "skip_special_tokens": False,
            "note": "official start_adapter.sh sampling (T .8 / top_p .9 / top_k 40 / rep 1.05 / "
                    "presence .4 / 256 tokens) with a fixed per-request seed, applied per request "
                    "(bare endpoint; no adapter env); special tokens kept in the stream so the "
                    "action marker's arrival is the decision time"}


def gt_by_tick(sess: dict, n_ticks: int) -> tuple[dict[int, str], int, list[tuple[int, dict]]]:
    """Place released turns in assistant slots, joining simultaneous lines in order.

    A decision at tick s reads only slots < s. Slot zero follows the first
    user message, even when a line was released before the first frame.
    """
    out: dict[int, list[str]] = {}
    rows_by_tick: list[tuple[int, dict]] = []
    beyond = 0
    for r in GR.build_release_table(sess)["rows"]:
        assert r["release_t"] is not None, "deadline law: every row has a release time"
        s = max(0, int(math.floor(r["release_t"] - 0.5 + 1e-9)))
        if s >= n_ticks:
            beyond += 1
            continue
        out.setdefault(s, []).append(r["text"])
        rows_by_tick.append((s, r))
    return {k: " ".join(v) for k, v in out.items()}, beyond, rows_by_tick


def build_system_prompt(pack_text: str) -> str:
    """The system prompt of the paper's runs: the JoyAI action format and duties, the instruction to
    speak only on concrete evidence, the task knowledge, the delivery rules and the EVENT NOTES
    paragraph (paper Appendix E.2, shared guidance instructions)."""
    base = build_joyai_system_prompt(pack_text)
    marker = "Do NOT narrate; stay silent when things are going fine."
    assert marker in base, "JoyAI DUTIES text changed; update build_system_prompt"
    base = base.replace(marker, marker + " " + EVIDENCE_SENTENCE["joyai"], 1)
    return base + "\n\n" + EVENT_NOTES


def build_messages(system_prompt: str, sess: dict, words: dict[int, str],
                   history: dict[int, str], t: int) -> tuple[list[dict], int]:

    """History strictly before tick t + tick t's user turn (`history` = the assistant slots: the
    released instructor utterances on a teacher-forced run). `sess` = the bench session dict
    (fluid.data.loader) whose sealed frame cache supplies the frames."""
    win_start = max(0, (t // BLOCK + 1) * BLOCK - WINDOW)
    msgs: list[dict] = [{"role": "system", "content": system_prompt}]
    n_img = 0

    def user_text(s: int) -> str:
        return words.get(s) or ""
    for s in range(0, win_start):                   # compressed pre-window
        ut = user_text(s)
        if ut:
            msgs.append({"role": "user", "content": [{"type": "text", "text": ut + "\n"}]})
        if history.get(s):
            msgs.append({"role": "assistant", "content": f"</response> {history[s]}"})
    for s in range(win_start, t + 1):               # full native window
        fp = frame_path(sess, s)
        text = f"<{s}.0 seconds>\n"
        ut = user_text(s)
        if ut:
            text = ut + "\n" + text
        img = {"type": "image_url", "image_url": {"url": data_url(fp)}}
        msgs.append({"role": "user", "content": [{"type": "text", "text": text}, img]})
        n_img += 1
        if s < t:
            msgs.append({"role": "assistant",
                         "content": (f"</response> {history[s]}" if history.get(s) else "</silence>")})
    return msgs, n_img


def run_one(sess: dict, vllm: str, model: str, system_prompt: str,
            out_dir: Path, a, speech) -> dict:
    task, sid = sess["task"], sess["sid"]
    duration = loader.inference_horizon(sess)
    n_ticks = int(min(duration, a.max_seconds or duration))
    if not n_ticks:
        raise ValueError("JoyAI needs at least one full second")
    asr = AsrFinals(resolve_asr_root(a.asr_root), task, sid)
    words, finals_by_sec = user_text_by_second_asr(asr.finals)
    exposure = ExposureLog()
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_slots, gt_beyond, gt_rows_by_tick = gt_by_tick(sess, n_ticks)
    url = vllm.rstrip("/") + "/chat/completions"
    lat: list[float] = []
    n_resp = n_sil = 0
    responses: list[dict] = []
    t_wall0 = time.time()
    clock = ServerClock("gpu")

    with (out_dir / "ticks.jsonl").open("w") as ticks:
        for sec in range(n_ticks):
            t_cap = tick_capture_t(sec)                  # the tick's frame exists at sec + 0.5
            t_infer_start = clock.start(t_cap)           # >= every input queued before this tick
            msgs, n_img = build_messages(system_prompt, sess, words, gt_slots, sec)
            if words.get(sec):
                for f in finals_by_sec.get(sec, []):
                    exposure.add(round(t_infer_start, 3), f,
                                 slot="text part of the tick's user message (read at the tick's inference start)", tick=sec)
            payload = {"model": model, "messages": msgs,
                       **{k: v for k, v in DECODING.items() if k != "note"}}
            t0 = time.perf_counter()
            sresp = post_stream(url, payload, {}, a.timeout)
            dt = (time.perf_counter() - t0) * 1000
            lat.append(dt)
            t_ready = clock.occupy(t_infer_start, dt)    # the GPU is busy for the whole request
            out = sresp["content"]
            from fluid.evaluation.protocol.stream_timing import arrival_at_char, normalized_sentence_times
            raw = out or ""        # offsets must remain in the actual SSE text
            kind, text = split_decision(raw)
            marker = f"</{kind}>"
            marker_end = raw.index(marker) + len(marker)
            decision_ms = arrival_at_char(raw, sresp["delta_trace"], marker_end)
            t_decision = t_infer_start + decision_ms / 1000.0
            speech.advance(t_ready)
            ticks.write(json.dumps(
                {"t": sec, "t_capture": t_cap, "t_infer_start": round(t_infer_start, 3),
                 "t_decision": round(t_decision, 3), "t_ready": round(t_ready, 3),
                 "wait_ms": round((t_infer_start - t_cap) * 1000.0, 1),
                 "user_text": words.get(sec),
                 "decision": kind, "finish_reason": sresp["finish_reason"], "text": text, "n_msgs": len(msgs), "n_img": n_img,
                 "gt_injected": gt_slots.get(sec),
                 "latency_ms": round(dt, 1), "first_token_ms": sresp["first_token_ms"],
                 },
                ensure_ascii=False) + "\n")
            if kind == "response":
                n_resp += 1
                sents = normalized_sentence_times(text, raw, sresp["delta_trace"], marker_end)
                for sentence in sents:
                    sentence["t_ms_abs"] = (max(decision_ms, sentence["t_ms"]) if sentence["t_ms"] is not None
                                            else float(sresp["total_ms"]))
                    sentence["t_ms"] = sentence["t_ms_abs"] - decision_ms
                # ONE arithmetic path for every absolute stamp of a request
                # (t_infer_start + observed ms, rounded once): the marker, the first
                # text token and each sentence end come from the same delta trace,
                # so equal observations give equal stamps (a tie rounded through two
                # different sums can put t_text_ready 1 ms before t_first_token).
                sent_abs = [{"text": s_["text"], "t_text_ready": round(t_infer_start + float(s_["t_ms_abs"]) / 1000.0, 3)}
                            for s_ in sents]
                timing = {"raw_text": raw, "deltas": sresp["delta_trace"], "marker_end_char": marker_end,
                          "t_input_avail": t_cap,
                          "t_asr_avail": (max(f_.t_avail for f_ in finals_by_sec.get(sec, [])) if finals_by_sec.get(sec) else None),
                          "t_infer_start": round(t_infer_start, 3), "t_perception_done": None,
                          "t_decision": round(t_decision, 3), "t_gen_start": round(t_decision, 3),
                          # first token OF THE TEXT (the delta after the action marker)
                          "t_first_token": round(t_infer_start + float(next((ms for cum, ms in sresp["deltas"]
                                                                              if cum > marker_end), decision_ms)) / 1000.0, 3),
                          "t_text_ready": sent_abs[0]["t_text_ready"],
                          "wall_ms": {"request": round(dt, 1), "decision": round(decision_ms, 1),
                                      "wait_for_gpu": round((t_infer_start - t_cap) * 1000.0, 1)},
                          "server_free_at": round(clock.free_at, 3), "sentences": sent_abs}
                row = {
                    "response_id": n_resp, "triggered_at_second": round(t_decision, 3),
                    "done_at_second": sent_abs[0]["t_text_ready"], "text": text,
                    "src_trigger": "user_turn" if words.get(sec) else "frame",
                    "timing": timing, "t_text_ready": sent_abs[0]["t_text_ready"]}
                seen = [r for tk, r in gt_rows_by_tick if tk < sec]
                row["history_cutoff_t"] = round(t_infer_start, 3)
                row["gt_hist_t1_max"] = round(max(r["t1"] for r in seen), 3) if seen else None
                row["t_decided"] = round(t_decision, 3)
                row.update(GR.provenance(seen[-1] if seen else None))
                responses.append(row)
                playback = speech.speak_rt(f"resp_{n_resp:04d}", t_decision, sent_abs,
                                           kind="answer" if words.get(sec) else "announce")
                timing["t_tts_start"] = playback["segments"][0]["t_tts_start"]
                timing["t_audio_ready"] = playback["t_audio_ready"]
                timing["tts"] = playback["segments"]
            else:
                n_sil += 1

    exposure.write(str(out_dir))
    user_input_meta = {**asr.provenance(), "exposure_rows": len(exposure.rows),
                       "slot": "text part of the user message of the first available frame tick"}
    intervals = speech.finalize()
    for i, row in enumerate(responses, start=1):
        interval = intervals[f"resp_{i:04d}"]
        row["audio_start_s"] = round(interval["audio_start_s"], 3)
        row["audio_end_s"] = round(interval["audio_end_s"], 3)
    with (out_dir / "responses.jsonl").open("w") as f:
        for r in responses:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"speech": speech.meta(), "user_input": user_input_meta,
             "ticks_planned": n_ticks, "ticks_ok": len(lat),
             "decisions": {"response": n_resp, "silence": n_sil},
             "voice_rate_per_min": round(n_resp / (n_ticks / 60.0), 3) if n_ticks else 0.0,
             "latency_ms_p50": round(statistics.median(lat), 1) if lat else None,
             "wall_s": round(time.time() - t_wall0, 1),
             "x_faster_than_realtime": (round(n_ticks / (time.time() - t_wall0), 2)
                                        if time.time() > t_wall0 else None),
             "duration_s": duration,
             }
    stats["gt_ticks"] = len(gt_slots)
    stats["gt_beyond_stream"] = gt_beyond
    return stats


def server_metadata(url: str, model: str, *, formal: bool) -> dict:
    """Record only what the serving endpoint reports. An alias does not verify weights."""
    api = url.rstrip("/")
    info = {"served_model": "unknown", "max_model_len": "unknown", "version": "unknown"}
    try:
        with urllib.request.urlopen(api + "/models", timeout=5) as response:
            models = json.load(response)["data"]
    except (OSError, ValueError, KeyError, TypeError):
        if formal:
            raise
    else:
        entry = next((m for m in models if m.get("id") == model), None)
        if entry is None:
            raise ValueError("JoyAI server model does not match the requested checkpoint")
        info["served_model"] = model
        length = entry.get("max_model_len")
        if type(length) is int and length > 0:
            info["max_model_len"] = length
    try:
        with urllib.request.urlopen(api.removesuffix("/v1") + "/version", timeout=5) as response:
            version = json.load(response)["version"]
        if isinstance(version, str) and version.strip():
            info["version"] = version.strip()
    except (OSError, ValueError, KeyError, TypeError):
        pass  # OpenAI-compatible proxies need not expose vLLM's version endpoint.
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=SYSTEM)
    ap.add_argument("--task", required=True)
    ap.add_argument("--sid", nargs="+")
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--n-shards", type=int, default=None)
    ap.add_argument("--vllm", default="http://127.0.0.1:7060/v1")
    ap.add_argument("--model", default="jdopensource/JoyAI-VL-Interaction")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--asr-root", default=None)
    ap.add_argument("--speech", action="store_true", required=True)
    ap.add_argument("--tts-endpoint-file", default=None)
    ap.add_argument("--server-hw-file", default=None,
                    help="optional server GPU inventory, one device description per line")
    ap.add_argument("--out-root", default=str(config.RUN_OUT / "joyai_vl_recon"))
    ap.add_argument("--gt-history", action="store_true", required=True,
                    help="Teacher-forced: assistant slots carry the human instructor's "
                         "utterances at their release time (gt_release deadline law, "
                         "slot max(0, floor(release_t - 0.5))); the model's own outputs are recorded "
                         "only and never enter a later tick's history. Use a dedicated "
                         "--out-root.")
    from fluid.baselines.common.run_provenance import add_args, bind_run, seal_completion, lock_server, session_lock
    add_args(ap)
    a = ap.parse_args()
    from fluid.baselines.common.run_provenance import check_settings
    check_settings(ap, a, SYSTEM)
    if a.timeout <= 0:
        ap.error("--timeout must be positive")
    hw = hardware_from_file(a.server_hw_file)
    server = server_metadata(a.vllm, a.model, formal=a.run_purpose == "formal")
    from fluid.baselines.common import dataset as _ds
    selected = _ds.bench_sessions(a.task, a.sid, a.shard, a.n_shards, split=("any" if a.sid else "test"))
    # task knowledge: ONE sealed pack per wtag task, or one recipe pack per holoassist
    # session; the system prompt is built per session from its pack (identical for
    # every session of a wtag task, so the wtag behaviour is unchanged)
    if not selected:
        ap.error("no sessions selected")
    packs = {s.sid: knowledge_pack.build(s.task, sid=s.sid) for s in selected}
    prompts = {sid: build_system_prompt(p.pack_text) for sid, p in packs.items()}
    if len(packs) > 1:
        print(f"[{SYSTEM}] {len(selected)} sessions, {len({p.pack_sha256 for p in packs.values()})} distinct packs")

    with lock_server(a.vllm):
        for sess in selected:
            task, sid = sess.task, sess.sid
            pack, system_prompt = packs[sid], prompts[sid]
            out_dir = Path(a.out_root) / task / sid
            with session_lock(out_dir):
                bind_run(out_dir, system=SYSTEM, args=a, task=task, sid=sid,
                         session=sess.session, prompt=system_prompt,
                         pack=pack, extra={"decoding": DECODING, "model": server},
                         hardware=hw)
                if (out_dir / ".done").exists() and (out_dir / "responses.jsonl").exists():
                    print(f"[{SYSTEM}] skip {task}/{sid} (.done)")
                    continue
                print(f"[{SYSTEM}] {task}/{sid} start")
                (out_dir / "error.log").unlink(missing_ok=True)
                try:
                    from fluid.baselines.common.speech_transport import session_speech
                    with session_speech(out_dir, a) as speech:
                        stats = run_one(sess.session, a.vllm, a.model, system_prompt, out_dir, a, speech)
                except Exception as exc:  # noqa: BLE001
                    import traceback
                    (out_dir / "error.log").write_text(traceback.format_exc())
                    print(f"[{SYSTEM}] {task}/{sid} ERR: {exc}")
                    raise
                utt_p = Path(sess.session["files"]["utterances"])
                _tab = GR.build_release_table(sess.session)
                GR.write_table(_tab, str(out_dir))
                history = {
                    "method": "context_reset",
                    "implementation": "per-tick native-format reconstruction; assistant slots = the "
                                      "human instructor's utterances at slot max(0, floor(release_t - 0.5)) (gt_release "
                                      "deadline law: release_t = max(t1, D); tick s reads the frame captured "
                                      "at s + 0.5 and starts its inference at max(s + 0.5, gpu_free), so the "
                                      "row is visible on every decision tick > the slot; </silence> elsewhere); "
                                      "the model's own probes never enter any later history",
                    **GR.history_meta(_tab),
                    "context_law": f"full native window {WINDOW} ticks advancing in {BLOCK}-tick "
                                   "blocks; older ticks compressed to verbatim content-bearing turns",
                    "gate": "reconstruction of the official runtime: numbers are interpretable inside this wrapper only",
                    "gt_source_sha256": hashlib.sha256(utt_p.read_bytes()).hexdigest(),
                    "gt_source_path": str(utt_p),
                }
                (out_dir / "run_params.json").write_text(json.dumps({
                    "system": SYSTEM, "task": task, "task_selector": a.task, "sid": sid, "model": a.model,
                    "system_identity": IDENTITY,
                    "serving": server,
                    "mm_transport": "full data URL for every frame of every request",

                    "decoding": DECODING,
                    "decoding_policy": "official start_adapter.sh sampling with fixed per-request seed",
                    "history": history,
                    "knowledge_pack": pack.meta(),
                    "code": code_identity(),
                    "prompt_version": (f"{PROMPT_VERSION}/evidence (action format + duties + evidence sentence + task knowledge + "
                                       "delivery rules + EVENT NOTES)"),
                    "prompt_sha256": prompt_sha256(system_prompt),
                    "frame_policy": ("1 Hz mid-second frame (index 8t+4 of the sealed causal PTS frame cache, 768-px "
                                     "JPEG, exists at max(t, source PTS)), down-scaled to <= 262144 px with the vendor "
                                     "adapter rule (sqrt scale, LANCZOS; live_adapter.max_pixels)"),
                    "image_max_pixels": 262144,
                    "time_model": time_model_block(
                        SYSTEM, backend="OpenAI-compatible streaming chat",
                        precision="unknown", batch_size=1, max_model_len=server["max_model_len"],
                        generation_limit=(f"{DECODING['max_tokens']} tokens (official sampling T {DECODING['temperature']} / "
                                          f"top_p {DECODING['top_p']} / top_k {DECODING['top_k']}, seed {DECODING['seed']})"),
                        kv_cache="unknown",
                        concurrency="one outstanding request per driver; ticks consumed in order at "
                                    "max(sec + 0.5, gpu_free) (backlog, never dropped)",
                        extra={"frame_availability": ("tick s = mid-second bench frame (index 8s+4), exists at s + 0.5; "
                                                      "ASR finals queued on the first tick captured at/after t_avail"
                                                      "; GT rows on the slot max(0, floor(release_t - 0.5))"),
                               "decision": "arrival of the </response> | </silence> marker in the streamed reply; "
                                           "t_text_ready = arrival of the token completing the first sentence; TTS TTFA + "
                                           "queue on the clock (transport measured-rt/1)"},
                        hardware=hw),
                    "timestamp_semantics": ("measured-rt/1: t_decided = tick inference start (max(sec+0.5, gpu_free)) + "
                                            "arrival of the action marker; history_cutoff_t = the tick's inference start "
                                            "(GT rows with max(0, floor(release_t - 0.5)) < tick in history)"),
                    "stats": stats,
                }, indent=1))
                (out_dir / "system_prompt.txt").write_text(system_prompt)
                seal_completion(out_dir)
                (out_dir / ".done").touch()

                print(f"[{SYSTEM}] {task}/{sid} done: {stats['decisions']} "
                      f"{stats['x_faster_than_realtime']}x RT")
    print(f"[{SYSTEM}] chunk finished")


if __name__ == "__main__":
    main()
