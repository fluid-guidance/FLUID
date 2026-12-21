"""ProAssist baseline on FLUID-Bench (system_id proassist8b_stream).

ProAssist (arXiv 2506.05904; Llama-3.1-8B LoRA + SigLIP so400m) is a trained
streaming egocentric assistant with a LEARNED per-frame speak gate: after each
frame's tokens, P(<|eot_id|>) > not_talk_threshold means stay silent, else the
model is forced to speak (`ProActModelMixin.fast_greedy_generate`). The driver runs it in
its native format end to end:

  * frames at its native 2 FPS, pre-processed like the training / official eval
    frames (extract_frames.py --center_crop_and_resize_to 384: cover-resize then
    centre-crop to 384x384, `resize_and_crop` below); the model's VisualEncoder
    then only normalizes;
  * the system prompt is the checkpoint's first TRAINING prompt
    (`mmassist/datasets/prepare/prompts.py`), verbatim, followed in the same
    message by the benchmark's shared delivery rules (+ the evidence sentence
    and the EVENT NOTES paragraph , the setting of the paper);
  * task knowledge goes into the trained `Task knowledge: {...}` slot in the
    FIRST-CLIP form of the training dialogues (`prepare_dialogs.py`): an
    opening user turn (a fixed task-agnostic line, `OPENING_USER_LINE`), then a
    `Task knowledge:` system turn carrying the sealed task knowledge text
    verbatim;
  * user speech = the causal streaming-ASR finals of the separated user audio
    (`asr_input.AsrFinals`), each queued as a user message before the first frame
    captured at/after its availability time (the model answers on that frame's
    forward pass, the trained pattern; the gate still decides);
  * context overflow uses the model's native `summarize_and_drop`: at
    eval_max_seq_len - 128 the model summarizes its own progress and the cache
    is re-seeded with {initial system prompt} {summary} {knowledge turn} —
    replicated from `mmassist/eval/runners/stream_inference.py`;
  * generation = the official greedy loop (100 tokens, stop at <|eot_id|>),
    re-implemented in `decoding.proassist_greedy_generate` only to record
    per-token wall-clock timing.

The streaming loop is reimplemented here (baselines-side) instead of calling
`StreamInferenceRunner.run_inference_on_video` because the upstream runner
materializes every frame tensor up front (tens of GB per session); the logic is
copied from that runner and `inference/run_teacher.py`. The upstream repo is
imported read-only, never edited.

Clock (measured-rt/1, fluid.evaluation.protocol.realtime_clock): frame k exists at its
source PTS; its inference starts at max(capture, gpu_free) and occupies the model
for its measured wall-clock time (vision embedding + gate step + generation +
native summaries); `t_decided` = the gate step, `t_text_ready` = arrival of the
token completing each sentence; the transport adds measured TTS TTFA and the
sequential playback queue. Nothing is estimated or back-filled.

Teacher-forced (`--gt-history`, the formal setting): the model's own tokens never
enter the KV cache (upstream `drop_generated_kv_cache`) and the human instructor's
utterances are injected as native assistant turns at their release time
(fluid.evaluation.protocol.history_release, deadline law). Run identity, sealed inputs and
the formal gate: fluid.baselines.common.run_provenance (`bind_run`).

See docs/baselines.md for deployment and CLI examples.
"""
from __future__ import annotations

import argparse
import os
from contextlib import nullcontext
import json
import math
import re
import time
from pathlib import Path

from fluid.baselines.common import config, dataset
from fluid.baselines.common.prompt import prompt_sha256

from fluid.data import knowledge_pack
from fluid.baselines.common.run_provenance import code_identity  # noqa: E402
from fluid.evaluation.protocol import history_release as GR  # noqa: E402
from fluid.evaluation.protocol.realtime_clock import (  # noqa: E402
    ServerClock, TIME_MODEL, hardware_info, time_model_block)
from fluid.baselines.common.asr_input import AsrFinals, ExposureLog, resolve_asr_root  # noqa: E402
from fluid.baselines.proassist.decoding import proassist_greedy_generate  # noqa: E402
from fluid.baselines.common.prompt import DELIVERY_RULES  # noqa: E402
from fluid.evaluation.protocol.stream_timing import align_normalized_sentence_times as align_official_text  # noqa: E402
from fluid.baselines.common.prompt import EVENT_NOTES, EVIDENCE_SENTENCE  # noqa: E402

SYSTEM = "proassist_8b"
FPS_DEFAULT = 2
# Formal speak threshold theta = `config.PROASSIST_FORMAL_THRESHOLD` (0.2, paper
# Appendix E.2; see the note there). Every run records the value and its source
# (`not_talk_threshold_source` below); `fluid baseline verify` checks the same value.
FORMAL_THRESHOLD = config.PROASSIST_FORMAL_THRESHOLD
FORMAL_THRESHOLD_SOURCE = config.PROASSIST_FORMAL_THRESHOLD_SOURCE
PROMPT_VERSION = "proassist/fluid-paper"   # label of the prompt assembly; `prompt_sha256` identifies the exact text

# The six training system prompts live in mmassist/datasets/prepare/prompts.py and
# are imported verbatim at runtime. The first one (pure-proactive wording) is used;
# the shared delivery rules follow it in the same system message.
SYS_PROMPT_INDEX = 0
# Knowledge placement = the FIRST-clip form of the training dialogues: the dialogue
# opens with the user's goal turn, then the `Task knowledge:` system turn
# (prepare_dialogs.py / conversation.py `is_first_user_turn`); a bench session
# starts at t = 0, i.e. it IS a first clip.
PLACEMENT = "user_open"
# This fixed, task-agnostic line plays the opening user turn without fabricating
# any session content (the goal itself is in the knowledge text).
OPENING_USER_LINE = "I am starting the task now. Please guide me."
# Generation = the official stream runner's: greedy to <|eot_id|>, max_length 100
# (modeling_proact.fast_greedy_generate default).
OFFICIAL_MAX_NEW_TOKENS = 100


def _import_mmassist():
    config.use_checkout("PROASSIST_ROOT", "mmassist")
    from mmassist.datasets.prepare.prompts import (  # type: ignore
        proactive_assistant_system_prompts, summarize_query)
    from mmassist.eval.runners.stream_inference import StreamProcessor  # type: ignore
    from mmassist.model.configuration_proact import ProActLlamaConfig  # type: ignore
    from mmassist.model.modeling_proact import ProActLlamaForCausalLM  # type: ignore
    from mmassist.model.tokenization_proact import (  # type: ignore
        build_tokenizer_and_update_config)
    return {
        "prompts": proactive_assistant_system_prompts,
        "summarize_query": summarize_query,
        "StreamProcessor": StreamProcessor,
        "ProActLlamaConfig": ProActLlamaConfig,
        "ProActLlamaForCausalLM": ProActLlamaForCausalLM,
        "build_tokenizer_and_update_config": build_tokenizer_and_update_config,
    }


def load_model(mm, args, base_family: str):
    """Use the validated Llama family for chat formatting and the resolved snapshot for I/O."""
    import torch
    from peft import PeftModel

    # ProActConfig selects its chat formatter inside __init__, before paths can be
    # assigned. A local path need not contain the upstream "Meta-Llama-3" marker.
    settings = json.loads((Path(args.ckpt) / "config.json").read_text())
    settings["llm_pretrained"] = f"meta-llama/{base_family}"
    cfg = mm["ProActLlamaConfig"].from_dict(settings)
    cfg.attn_implementation = args.attn
    cfg.llm_pretrained = args.llama
    cfg.exceed_context_handling = "summarize_and_drop"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    model = mm["ProActLlamaForCausalLM"].from_pretrained(
        args.llama, config=cfg, torch_dtype=dtype, attn_implementation=args.attn,
        device_map=args.device)
    # Only the language model comes from the base shards. The adapter supplies the projector.
    model.init_multimodal_modules()
    model = PeftModel.from_pretrained(model, args.ckpt)
    model = model.merge_and_unload()
    model.eval()
    model.init_vision_encoder()
    tokenizer = mm["build_tokenizer_and_update_config"](model.config)
    return model, tokenizer


def build_initial_messages(sys_prompt: str, pack_text: str) -> list[dict]:
    """The three opening messages (first-clip training form): system prompt,
    opening user turn, `Task knowledge:` system turn."""
    return [{"role": "system", "content": sys_prompt},
            {"role": "user", "content": OPENING_USER_LINE},
            {"role": "system", "content": f"Task knowledge: {pack_text.strip()}"}]


def asr_finals_by_frame(finals, fps: int) -> dict[int, list]:
    """{frame_idx: [AsrFinal]} — unified audio input under the measured-rt
    clock: inputs are consumed in ARRIVAL order. An
    ASR final that exists at t_avail is queued before the first frame whose
    capture time (>= k/fps) is >= t_avail, i.e. k = ceil(t_avail*fps); that
    frame's inference starts at max(t_capture, gpu_free) >= t_avail, so the
    words are never read before they exist. Finals only, never partials
    (ProAssist is turn-based)."""
    import math
    by: dict[int, list] = {}
    for f in finals:
        by.setdefault(max(0, math.ceil(float(f.t_avail) * fps - 1e-9)), []).append(f)
    return by


def instructor_turns_by_frame(sess: dataset.BenchSession, fps: int) -> dict:
    """Teacher-forced setting only: the human instructor's utterances, released by
    the shared release table (fluid.evaluation.protocol.history_release, deadline law:
    release_t = max(t1_n, D_n); a decision at t sees a row iff release_t < t,
    STRICT) -> the first frame whose capture time (>= k/fps) is > release_t,
    k = floor(release_t*fps) + 1; that frame's inference starts at
    max(t_capture, gpu_free) > release_t (the model may see a row later than
    release_t by the frame quantisation, never earlier or at release_t). They
    are injected as native assistant turns before that frame, so the model
    always sees the GROUND-TRUTH instructor history instead of its own.
    Returns {frame: [release-table row]}."""
    table = GR.build_release_table(sess.session)
    by_frame: dict[int, list[dict]] = {}
    for r in table["rows"]:
        assert r["release_t"] is not None, "deadline law: every row has a release time"
        by_frame.setdefault(int(r["release_t"] * fps) + 1, []).append(r)
    return by_frame


# The checkpoint was trained (and officially evaluated) on
# frames pre-processed by mmassist/datasets/preprocess/extract_frames.py
# `--center_crop_and_resize_to 384` = video_utils.resize_and_crop: scale so the
# SHORT side covers 384, then centre-crop the square. Feeding the raw 16:9 frame
# let the encoder's own bilinear resize squash it to 384x384 (aspect distortion,
# a distribution shift the model never saw).
FRAME_CROP_TO = 384


def resize_and_crop(rgb, expected_size: int):
    """Verbatim semantics of ProAssist mmassist/datasets/utils/video_utils.py::
    resize_and_crop (PIL resize of the cover size, then centre crop); PIL's
    RGB default resample (bicubic) is named explicitly."""
    import numpy as np
    from PIL import Image
    img = Image.fromarray(rgb)
    ratio = max(expected_size / img.size[0], expected_size / img.size[1])
    new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
    img = img.resize(new_size, Image.BICUBIC)
    left = (img.size[0] - expected_size) // 2
    top = (img.size[1] - expected_size) // 2
    img = img.crop((left, top, left + expected_size, top + expected_size))
    return np.asarray(img)


class FrameStream:
    """PyAV-backed 2 FPS frame iterator (one frame in memory at a time). Sampling
    mirrors ProAssist inference/run_teacher.py: first source frame at/after
    k * (src_fps / fps)."""

    def __init__(self, video: str, fps: int, horizon_s: float, crop_to: int | None = FRAME_CROP_TO):
        self.horizon_s = horizon_s
        self.video = video
        self.fps = fps
        self.crop_to = crop_to

    def __iter__(self):
        """Yields (k, frame, t_capture): t_capture = the source frame's video time
        = the moment this frame EXISTS on the measured-rt clock (>= k/fps)."""
        import torch
        import numpy as np
        from fluid.data.frame_provenance import decode_pts
        k = 0
        for pts, image in decode_pts(self.video):
            if pts >= self.horizon_s:
                break
            if pts >= k / self.fps:
                rgb = np.asarray(image.convert("RGB"))
                if self.crop_to:
                    rgb = resize_and_crop(rgb, self.crop_to)
                # capture time = the source PTS rounded UP to the millisecond the traces
                # are written in (never earlier than the frame exists)
                yield k, torch.from_numpy(rgb.copy()).permute(2, 0, 1).float(), math.ceil(pts * 1000.0 - 1e-9) / 1000.0
                k += 1


def run_session(sess: dataset.BenchSession, out_dir: Path, model, tokenizer, sp,
                mm, init_messages: list[dict], a, speech) -> dict:
    import torch
    # the user is heard through the shared causal streaming ASR of the session's user-only audio:
    # final transcripts at their recorded availability time
    asr = AsrFinals(resolve_asr_root(a.asr_root), sess.task, sess.sid)
    finals_by_frame = asr_finals_by_frame(asr.finals, a.fps)
    turns_by_frame = {k: [f.text for f in v] for k, v in finals_by_frame.items()}
    turn_stats = {"turns": len(asr.finals), "asr_finals": len(asr.finals)}
    exposure = ExposureLog()
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx_reduce_at = a.eval_max_seq_len - a.reserved_seq_len

    # Teacher-forced history (--gt-history): the only change from free-running inference is
    # the dialogue history the model carries. (1) its own generated tokens
    # never enter the KV cache (upstream drop_generated_kv_cache — the exact
    # mechanism ProAssist's own use_gt_context eval mode uses), and (2) the
    # human instructor's utterances are injected as native assistant
    # turns at their release frame (gt_release deadline law: utterance n enters
    # at release_t = max(t1_n, D_n) -> frame floor(release_t*fps) + 1, first decision
    # (k+1)/fps > release_t). The per-moment context is therefore identical to a
    # from-scratch rebuild of {system prompt + knowledge + frames + GT rows with
    # release_t < t} — i.e. the
    # validator's context_reset method, implemented incrementally. Own
    # outputs still go to responses.jsonl.
    # Within one 0.5s frame window, instructor rows precede user rows so the
    # user turn stays the last message before the frame (the trained
    # answering pattern; intra-window order is below the stream resolution).
    # summarize_and_drop stays native — its
    # summaries are generated FROM the GT-context cache.
    gt_instr_by_frame = instructor_turns_by_frame(sess, a.fps) \
        if a.gt_history else {}

    # Streaming-TTS-in-the-loop (transport-only adapter).
    # ProAssist has no feedback path from speaking state into its decisions
    # and nothing ever truncates it, so played content == generated content
    # by construction; the transport only adds real playback intervals +
    # the instrumented speech timeline.

    initial_sys_prompt = init_messages[0]["content"]
    separate_knowledge = init_messages[2]["content"]      # the `Task knowledge:` turn (re-seeded after IPS)

    past_key_values = None
    pending_prefix: str | None = None    # IPS re-seed, prepended to the next input
    model.last_not_talk_prob = None
    responses, voiced_log, ips_events, gate_log, gt_inject_log = [], [], [], [], []
    stats = dict(turn_stats, frames=0, voiced=0, silent=0, ips=0, kv_peak=0,
                 user_turn_frames=len(turns_by_frame))
    if a.gt_history:
        stats["gt_instr_turns"] = sum(len(v)
                                      for v in gt_instr_by_frame.values())
    gt_t1_max: float | None = None       # latest GT t1 already in the KV (copy guard)
    gt_last: dict | None = None          # the last release-table row in the KV (provenance)
    t_start = time.time()
    # measured-rt/1: this system's ONE sequential compute resource (the GPU running
    # the 8B model, batch 1). Frame k exists at its capture time; its inference
    # starts at max(t_capture, gpu_free) and blocks the GPU for its wall-clock.
    clock = ServerClock("gpu")
    stats["time_model"] = TIME_MODEL

    for k, frame, t_cap in FrameStream(sess.video, a.fps, min(sess.duration_s, a.max_seconds or sess.duration_s)):
        t_infer_start = clock.start(t_cap)      # >= every input queued before this frame
        msgs = list(init_messages) if k == 0 else []
        query = None
        if k in gt_instr_by_frame:
            # release step FIRST (before this frame's user turn / decision)
            rows = gt_instr_by_frame.pop(k)
            msgs += [{"role": "assistant", "content": r["text"]} for r in rows]
            gt_t1_max = max([gt_t1_max if gt_t1_max is not None else -1.0]
                            + [r["t1"] for r in rows])
            gt_last = rows[-1]
            gt_inject_log.append({"frame": k, "t_capture": t_cap, "t_infer_start": round(t_infer_start, 3),
                                  "t_decision": None,        # filled after this frame's inference
                                  "uids": [r["uid"] for r in rows],
                                  "release_t": [r["release_t"] for r in rows]})
        asr_here = []
        if k in turns_by_frame:
            texts = turns_by_frame.pop(k)
            query = " ".join(texts)
            msgs += [{"role": "user", "content": t} for t in texts]
            asr_here = finals_by_frame.pop(k, [])
            if exposure is not None:        # recorded release (audio-agent evidence)
                for f in asr_here:
                    exposure.add(round(t_infer_start, 3), f,
                                 slot="user message before frame k (read at the frame's inference start)", frame=k)

        input_ids, _ = sp.get_input_sequence(1, msgs, first_turn=(k == 0))
        if pending_prefix is not None:
            prefix_ids = tokenizer(pending_prefix, return_tensors="pt",
                                   add_special_tokens=False)["input_ids"]
            input_ids = torch.cat([prefix_ids, input_ids], dim=-1)
            pending_prefix = None
        input_ids = input_ids.to(model.device)
        if k == 0:
            print(f"[{SYSTEM}] frame tensor {tuple(frame.shape)} (official resize_and_crop {FRAME_CROP_TO})", flush=True)
            stats["frame_shape"] = list(frame.shape)
        images = frame.unsqueeze(0).to(model.device, model.dtype)

        # ---- measured-rt/1: the whole frame step is ONE GPU occupation: vision
        # embedding (perception) + the gate step (decision) + generation (tokens)
        _w0 = time.perf_counter()
        inputs_embeds = model.joint_embed(input_ids, images=images)
        embed_ms = (time.perf_counter() - _w0) * 1000.0
        model._last_gen_timing = None
        # the vendor greedy loop (modeling_proact.fast_greedy_generate) re-implemented
        # in decoding.py with per-token wall-clock timing (measured-rt/1: the gate
        # step = the decision, each sentence's completing token = its text-ready
        # time); the vendor loop token for token (official generation)
        output_ids, past_key_values = proassist_greedy_generate(
            model, inputs_embeds, past_key_values, max_length=a.max_new_tokens,
            not_talk_threshold=a.threshold, tokenizer=tokenizer,
            drop_generated_kv_cache=a.gt_history)
        text = sp.cleanup_text(tokenizer.decode(output_ids[0]))[0].strip()   # official post-processing
        # A degenerate generation made of
        # role-header special tokens only (<|start_header_id|>assistant<|end_header_id|>
        # repeated) carries no words — the official cleanup leaves that markup in
        # `text`, while the observed skip-special-tokens stream contains none of it,
        # so the alignment cannot map. Strip every <|…|> marker; an empty remainder
        # is a silent frame (counted in stats), never a crash and never an invented time.
        if "<|" in text:
            stripped = re.sub(r"<\|[^|>]*\|>", "", text).strip()
            stats["special_tokens_stripped"] = stats.get("special_tokens_stripped", 0) + 1
            if not stripped:
                stats["special_token_only_generations"] = stats.get("special_token_only_generations", 0) + 1
            text = stripped
        total_ms = (time.perf_counter() - _w0) * 1000.0
        gtm = getattr(model, "_last_gen_timing", None) or {"first_step_ms": total_ms - embed_ms,
                                                            "tokens_ms": [], "deltas": [], "raw_text": "",
                                                            "decode_overhead_ms": 0.0,
                                                            "total_ms": total_ms - embed_ms}
        # the snapshot decodes inside the greedy loop are instrumentation;
        # their wall time never counts as GPU occupancy
        decode_overhead_ms = float(gtm.get("decode_overhead_ms") or 0.0)
        total_ms -= decode_overhead_ms
        t_gen_start = t_infer_start + embed_ms / 1000.0                       # perception done
        t_decision = t_gen_start + float(gtm["first_step_ms"]) / 1000.0        # the gate = first step
        t_ready = clock.occupy(t_infer_start, total_ms)                        # GPU free again
        for g in gt_inject_log:
            if g["t_decision"] is None and g["frame"] == k:
                g["t_decision"] = round(t_decision, 3)

        t_stream = round(t_decision, 3)
        stats["frames"] += 1
        kv_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        stats["kv_peak"] = max(stats["kv_peak"], kv_len)
        # per-frame speak-gate log: P(not-talk) at this decision
        p_nt = model.last_not_talk_prob
        gate_log.append({"frame": k, "t": t_stream, "t_capture": t_cap,
                         "t_infer_start": round(t_infer_start, 3), "t_ready": round(t_ready, 3),
                         "embed_ms": round(embed_ms, 1), "gen_ms": round(total_ms - embed_ms, 1),
                         "wait_ms": round((t_infer_start - t_cap) * 1000.0, 1),
                         "p_not_talk": (round(float(p_nt), 5) if p_nt is not None else None),
                         "user_turn": bool(query), "voiced": bool(text), "kv_len": kv_len})
        if speech is not None:
            speech.advance(t_ready)
        if text:
            stats["voiced"] += 1
            resp_id = f"resp_{len(responses):04d}"
            raw_text = gtm["raw_text"]
            # `text` is the official cleanup of the official decode; the
            # timing evidence was recorded on the skip-special-tokens decode of the
            # same ids. The model generates its own role header, so the observed
            # stream starts with the header text ("assistant\n\n") that the official
            # cleanup strips; after that anchor the two may differ only in
            # whitespace (clean_up_tokenization_spaces). Anything else fails loudly
            # instead of inventing a time.
            try:
                sents, text_start = align_official_text(text, raw_text, gtm["deltas"])
            except ValueError as ex:
                raise RuntimeError(f"{sess.task_id} frame {k}: official ProAssist text and the observed "
                                   f"decode stream disagree beyond whitespace ({ex}); official={text!r} "
                                   f"observed={raw_text!r}") from ex
            t_first_token = (t_gen_start + float(gtm["tokens_ms"][0]) / 1000.0) if gtm["tokens_ms"] else t_decision
            sent_abs = [{"text": s_["text"],
                         "t_text_ready": round(t_gen_start + float(s_["t_ms"] if s_["t_ms"] is not None else gtm["total_ms"]) / 1000.0, 3)}
                        for s_ in sents]
            timing = {"raw_text": raw_text, "deltas": gtm["deltas"], "text_start_char": text_start,
                      "t_input_avail": t_cap, "t_asr_avail": (max(f_.t_avail for f_ in asr_here) if asr_here else None),
                      "t_infer_start": round(t_infer_start, 3), "t_perception_done": round(t_gen_start, 3),
                      "t_decision": round(t_decision, 3), "t_gen_start": round(t_gen_start, 3),
                      "t_first_token": round(t_first_token, 3), "t_text_ready": sent_abs[0]["t_text_ready"],
                      "t_gen_done": round(t_ready, 3), "wall_ms": {"embed": round(embed_ms, 1),
                      "first_step": round(float(gtm["first_step_ms"]), 1), "gen": round(total_ms - embed_ms, 1),
                      "total": round(total_ms, 1), "wait_for_gpu": round((t_infer_start - t_cap) * 1000.0, 1),
                      "decode_overhead_excluded": round(decode_overhead_ms, 1)},
                      "server_free_at": round(clock.free_at, 3), "sentences": sent_abs}
            responses.append({
                "response_id": resp_id,
                "triggered_at_second": round(t_decision, 3), "done_at_second": sent_abs[0]["t_text_ready"],
                "text": text, "query": query,
                "src_trigger": "user_turn" if query else "frame",
                "chunks": [{"text": text, "timestamp": [round(t_decision, 3), sent_abs[0]["t_text_ready"]]}],
                "timing": timing,
            })
            if speech is not None:
                sp_t = speech.speak_rt(resp_id, t_decision, sent_abs,
                                       kind="answer" if query else "announce")
                if sp_t is not None:
                    timing["t_tts_start"] = sp_t["segments"][0]["t_tts_start"]
                    timing["t_audio_ready"] = sp_t["t_audio_ready"]
                    timing["tts"] = sp_t["segments"]
            if a.gt_history:
                # the context read by this decision was fixed at
                # its inference start (GT rows queued before the frame)
                responses[-1]["history_cutoff_t"] = round(t_infer_start, 3)
                responses[-1]["gt_hist_t1_max"] = (round(gt_t1_max, 3)
                                                   if gt_t1_max is not None else None)
            # decision provenance (every setting): the real decision time and the last
            # instructor GT row that was in the history at that moment
            responses[-1]["t_decided"] = round(t_decision, 3)
            responses[-1]["t_text_ready"] = sent_abs[0]["t_text_ready"]
            responses[-1].update(GR.provenance(gt_last))
            voiced_log.append({"frame": k, "t": t_stream, "kv_len": kv_len,
                               "query": query, "text": text})
        else:
            stats["silent"] += 1

        # native summarize_and_drop, replicated from StreamInferenceRunner
        if past_key_values is not None and kv_len >= ctx_reduce_at:
            _s0 = time.perf_counter()
            sum_ids, _ = sp.get_input_sequence(1, [mm["summarize_query"]],
                                               first_turn=False)
            sum_embeds = model.joint_embed(sum_ids.to(model.device), images=images)
            sum_out, past_key_values = model.fast_greedy_generate(
                sum_embeds, past_key_values, max_length=512)
            # the native summary generation occupies the same GPU (measured-rt/1)
            clock.occupy(clock.free_at, (time.perf_counter() - _s0) * 1000.0)
            summary = sp.cleanup_text(tokenizer.decode(sum_out[0]))[0]
            seed = f"{initial_sys_prompt} {summary}"
            if separate_knowledge:
                seed = f"{seed} {separate_knowledge}"
            pending_prefix = sp.chat_formatter.apply_chat_template(
                [{"role": "system", "content": seed}])
            past_key_values = None
            stats["ips"] += 1
            ips_events.append({"frame": k, "t": t_stream, "kv_len_before": kv_len,
                               "summary": summary})

    # turns mapped past the last frame (t1 beyond the sampled stream): none may
    # be silently dropped — record them.
    stats["turns_beyond_stream"] = sum(len(v) for v in turns_by_frame.values())
    out_dir.mkdir(parents=True, exist_ok=True)
    exposure.write(str(out_dir))
    stats["user_input"] = {**asr.provenance(), "exposure_rows": len(exposure.rows),
                           "slot": "native user message before the first 2 FPS frame captured "
                                   "at/after t_avail (frame ceil(t_avail*fps))"}
    if a.gt_history:
        stats["gt_instr_beyond_stream"] = sum(
            len(v) for v in gt_instr_by_frame.values())
    stats["elapsed_sec"] = round(time.time() - t_start, 1)
    stats["ms_per_frame"] = (round(stats["elapsed_sec"] * 1000 / stats["frames"], 1)
                             if stats["frames"] else None)

    if speech is not None:
        playback = speech.finalize()
        for r in responses:
            pb = playback.get(r["response_id"])
            if pb:
                r["audio_start_s"] = round(pb["audio_start_s"], 3)
                r["audio_end_s"] = (round(pb["audio_end_s"], 3)
                                    if pb["audio_end_s"] is not None else None)
        stats["speech"] = speech.meta()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "responses.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in responses))
    (out_dir / "frames_voiced.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in voiced_log))
    (out_dir / "ips_events.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ips_events))
    (out_dir / "frames_gate.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in gate_log))
    if a.gt_history:
        (out_dir / "gt_inject.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in gt_inject_log))
        stats["gt_rows_injected"] = sum(len(r["uids"]) for r in gt_inject_log)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="ProAssist on FLUID-Bench")
    ap.add_argument("--task", required=True)
    ap.add_argument("--sessions", nargs="+")
    ap.add_argument("--split", default="test", choices=["test", "teacher_source"])
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--n-shards", type=int, default=None)
    ap.add_argument("--ckpt", default=str(config.PROASSIST_CKPT_DEFAULT) if config.PROASSIST_CKPT_DEFAULT else None)
    ap.add_argument("--device", default=os.getenv("FLUID_MODEL_DEVICE") or "cuda", help="PyTorch device")
    ap.add_argument("--llama", default=str(config.LLAMA31_8B_PATH) if config.LLAMA31_8B_PATH else None)
    ap.add_argument("--threshold", type=float, default=FORMAL_THRESHOLD,
                    help="not_talk_threshold: the model stays silent only when P(not-talk) "
                         f"exceeds it (higher = talks more). Default {FORMAL_THRESHOLD} = the paper's value "
                         "(config.PROASSIST_FORMAL_THRESHOLD); formal runs require it")
    ap.add_argument("--fps", type=int, default=FPS_DEFAULT)
    ap.add_argument("--max-new-tokens", type=int, default=OFFICIAL_MAX_NEW_TOKENS,
                    help=f"official fast_greedy_generate max_length ({OFFICIAL_MAX_NEW_TOKENS})")
    ap.add_argument("--eval-max-seq-len", type=int, default=4096)
    ap.add_argument("--reserved-seq-len", type=int, default=128)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--asr-root", default=None,
                    help="the ASR tree <root>/<task>/<sid>/asr_stream.jsonl "
                         "named by the input contract (no default tree)")
    ap.add_argument("--gt-history", action="store_true",
                    help="Teacher-forced (the formal setting): the model's own outputs "
                         "never enter its context (drop_generated_kv_cache) and the bench "
                         "human instructor's utterances are injected as assistant turns "
                         "before the first frame captured after their release time "
                         "(fluid.evaluation.protocol.history_release).")
    ap.add_argument("--speech", action="store_true",
                    help="streaming-TTS-in-the-loop (transport-only adapter): "
                         "per-sentence Kokoro synthesis + sequential "
                         "playback on the session timeline; writes "
                         "speech_timeline.jsonl and stamps audio_start_s/"
                         "audio_end_s (first-audible-sample provenance) into "
                         "responses/results. No feedback into decisions.")
    ap.add_argument("--tts-endpoint-file", default=None,
                    help="override the Kokoro endpoint file (default: "
                         "$FLUID_TTS_ENDPOINT_FILE)")
    ap.add_argument("--out-root", default=str(config.RUN_OUT / "proassist_8b"))
    ap.add_argument("--dry-run", action="store_true",
                    help="assemble prompts and the step plan, load no model")
    from fluid.baselines.common.run_provenance import add_args, bind_run, seal_completion, session_lock
    add_args(ap)
    a = ap.parse_args()
    from fluid.baselines.common.run_provenance import check_settings
    check_settings(ap, a, SYSTEM)
    if not a.dry_run:
        identity = config.model_identity(a, SYSTEM)

    if a.split != "teacher_source" and (a.threshold != FORMAL_THRESHOLD
                                        or a.max_new_tokens != OFFICIAL_MAX_NEW_TOKENS):
        # the paper's configuration: the pinned threshold and the official generation
        print(f"[{SYSTEM}] NOTE: non-formal configuration on split={a.split} (theta={a.threshold}, "
              f"max_new_tokens={a.max_new_tokens}) — diagnostic only; "
              "`fluid baseline verify` refuses it.")

    sessions = dataset.bench_sessions(a.task, a.sessions, a.shard, a.n_shards,
                                      split=a.split)
    if not sessions:
        ap.error("no sessions selected")

    mm = _import_mmassist()
    # the checkpoint's training prompt + the shared guidance instructions (paper Appendix E.2)
    sys_prompt = (mm["prompts"][SYS_PROMPT_INDEX] + " " + DELIVERY_RULES
                  + " " + EVIDENCE_SENTENCE["proassist"] + " " + EVENT_NOTES)
    # task knowledge: ONE sealed pack per task (wtag) or one per session (holoassist:
    # `--task holoassist` selects every session, each with its own recipe pack); the
    # opening messages are built per session from its pack (identical for every
    # session of a wtag task, so the wtag behaviour is unchanged)
    packs = {s.sid: knowledge_pack.build(s.task, sid=s.sid) for s in sessions}
    init_msgs = {sid: build_initial_messages(sys_prompt, p.pack_text) for sid, p in packs.items()}
    init_texts = {sid: "\n".join(f"[{m['role']}] {m['content']}" for m in msgs) for sid, msgs in init_msgs.items()}
    pack, init_messages, init_text = packs[sessions[0].sid], init_msgs[sessions[0].sid], init_texts[sessions[0].sid]

    print(f"[{SYSTEM}] task={a.task} split={a.split} "
          f"sessions={[s.sid for s in sessions]}")
    print(f"[{SYSTEM}] pack {pack.format} sha={pack.pack_sha256[:12]} | thr={a.threshold} "
          f"max_new_tokens={a.max_new_tokens} "
          f"sha={prompt_sha256(init_text)[:12]}"
          + (f" | per-session packs: {len({p.pack_sha256 for p in packs.values()})} distinct"
             if len(packs) > 1 else ""))

    model = tokenizer = sp = None
    hardware = hardware_info()
    run_config = {
        "system": SYSTEM, "task": a.task, "split": a.split,
        "ckpt": a.ckpt, "llama": a.llama, "device": a.device, "dtype": a.dtype, "attn": a.attn,
        "fps": a.fps, "not_talk_threshold": a.threshold,
        "sys_prompt": sys_prompt,
        "sys_prompt_source": ("checkpoint training prompt #0 (mmassist/datasets/prepare/prompts.py) + "
                              "fluid.baselines.common.prompt.DELIVERY_RULES + EVIDENCE_SENTENCE['proassist'] + EVENT_NOTES"),
        "knowledge_placement": PLACEMENT,
        "opening_user_line": OPENING_USER_LINE,
        "frame_preprocess": (f"official resize_and_crop (cover {FRAME_CROP_TO}, centre-crop square, PIL bicubic) "
                             "= mmassist extract_frames.py --center_crop_and_resize_to 384; then the model's "
                             "VisualEncoder normalisation (mean/std 0.5)"),
        "max_new_tokens": a.max_new_tokens,
        "sentence_stop": None,
        "decoding_source": ("official: greedy to <|eot_id|>, max_length 100, no sentence stop "
                            "(modeling_proact.fast_greedy_generate defaults)" if a.max_new_tokens == 100
                            else "non-official generation setting (diagnostic)"),
        "not_talk_threshold_source": (FORMAL_THRESHOLD_SOURCE if abs(a.threshold - FORMAL_THRESHOLD) < 1e-9
                                      else f"non-formal theta {a.threshold} (the formal value is "
                                           f"{FORMAL_THRESHOLD})"),
        "eval_max_seq_len": a.eval_max_seq_len,
        "reserved_seq_len": a.reserved_seq_len,
        "exceed_context_handling": "summarize_and_drop",
        "use_gt_context": bool(a.gt_history),
        "time_model": time_model_block(
            SYSTEM, hardware=hardware, backend=f"HF transformers in-process greedy (decoding.proassist_greedy_generate), attn={a.attn}",
            precision=a.dtype, batch_size=1, max_model_len=a.eval_max_seq_len,
            generation_limit=f"{a.max_new_tokens} tokens (greedy to <|eot_id|>, official)",
            kv_cache="full KV; native summarize_and_drop at eval_max_seq_len - reserved_seq_len (generation occupies the GPU)",
            concurrency="one process, one session, frames consumed in order at max(capture, gpu_free) (backlog, never dropped)",
            extra={"frame_availability": "frame k exists at its source-video time (>= k/fps); ASR finals queued before the first "
                                         "frame captured at/after t_avail; GT rows before the first frame captured after release_t",
                   "decision": "the gate step (first forward) of the frame's inference; t_text_ready = arrival of the token "
                               "completing the first sentence; TTS TTFA + queue on the clock (transport measured-rt/1)"}),
        "history": ({
            "method": "context_reset",
            "implementation": "drop_generated_kv_cache=True; instructor turns injected before frame "
                              "floor(release_t * fps) + 1, independent of inference backlog",
            "gt_source": "bench data/<dataset>/<sid>/utterances.jsonl "
                         "(instructor speaker only; user side = ASR finals)",
            "release_law": GR.RELEASE_LAW, "release_protocol_version": GR.PROTOCOL_VERSION,
            "ips_note": "summarize_and_drop kept native; "
                        "its summaries are generated from the GT-context cache",
        } if a.gt_history else None),
        "knowledge_pack": pack.meta(),
        "code": code_identity(),
        "prompt_version": (f"{PROMPT_VERSION}/evidence (training prompt #0 + delivery rules + evidence sentence + "
                           "EVENT NOTES; task knowledge in the user_open slot)"),
        "prompt_sha256": prompt_sha256(init_text),
        "timestamp_semantics": ("measured-rt/1: t_decided = the gate step of the frame's inference "
                                "(inference starts at max(frame capture, gpu_free)); t_text_ready = arrival "
                                "of the token completing the sentence; audio times from the transport "
                                "(measured TTS + sequential playback); frame capture = source PTS"),
        "user_input_mode": "asr",
        "asr_streams": resolve_asr_root(a.asr_root),
        "stream_policy": {"user_turn_release": (
                              "ASR final at t_avail (audio end + compute) -> user message before frame "
                              "ceil(t_avail*fps), the first eligible sample on the 2 Hz grid; finals only "
                              "(turn-based model)"),
                          "video_source": "session video.mp4",
                          "audio_source": "audio_user.wav via the ASR precompute tree"},
    }

    ok = 0
    for i, s in enumerate(sessions):
        out_dir = Path(a.out_root) / s.task / s.sid
        pack, init_messages, init_text = packs[s.sid], init_msgs[s.sid], init_texts[s.sid]
        tag = f"[{SYSTEM}] [{i+1}/{len(sessions)}] {s.task}/{s.sid}"
        with nullcontext() if a.dry_run else session_lock(out_dir):
            if not a.dry_run:
                bind_run(out_dir, system=SYSTEM, args=a, task=s.task, sid=s.sid,
                         session=s.session, prompt=init_text, pack=pack, hardware=hardware,
                         extra={"model": identity})
                if (out_dir / ".done").exists():
                    print(f"{tag} already done")
                    continue
            try:
                print(f"{tag} start ({s.duration_s:.1f}s video)")
                if a.dry_run:
                    af = AsrFinals(resolve_asr_root(a.asr_root), s.task, s.sid)
                    tstats = {"asr_finals": len(af.finals), "engine": af.meta.get("model"),
                              "frames_with_text": len(asr_finals_by_frame(af.finals, a.fps))}
                    print(f"{tag} DRY-RUN {json.dumps(tstats)} "
                          f"frames~{int(s.duration_s * a.fps)}")
                    ok += 1
                    continue
                if model is None:
                    t0 = time.time()
                    model, tokenizer = load_model(mm, a, identity["base"])
                    run_config["time_model"]["precision"] = str(model.dtype)
                    sp = mm["StreamProcessor"](tokenizer, tokenizer.chat_formatter, a.fps)
                    print(f"[{SYSTEM}] model loaded in {time.time() - t0:.1f}s")
                from fluid.baselines.common.speech_transport import session_speech
                with session_speech(out_dir, a) as speech:
                    stats = run_session(s, out_dir, model, tokenizer, sp, mm, init_messages, a, speech)
                extra = {}
                if a.gt_history:
                    import hashlib
                    utt_p = Path(s.session["files"]["utterances"])
                    extra["gt_source_sha256"] = hashlib.sha256(
                        utt_p.read_bytes()).hexdigest()
                    extra["gt_source_path"] = str(utt_p)
                    _tab = GR.build_release_table(s.session)
                    GR.write_table(_tab, str(out_dir))
                    extra["history"] = {**run_config["history"], **GR.history_meta(_tab)}
                    extra["release_table_sha256"] = _tab["sha256"]
                (out_dir / "run_params.json").write_text(json.dumps(
                    {**run_config, "task": s.task, "task_selector": a.task, "sid": s.sid, "video_source": s.video,
                     "knowledge_pack": pack.meta(), "prompt_sha256": prompt_sha256(init_text),
                     "stats": stats, **extra},
                    indent=1, default=str))
                (out_dir / "system_prompt.txt").write_text(init_text)
                seal_completion(out_dir)
                (out_dir / ".done").touch()

                print(f"{tag} done in {stats['elapsed_sec']}s: {stats['voiced']} voiced "
                      f"/ {stats['silent']} silent of {stats['frames']} frames, "
                      f"{stats['ips']} IPS, kv_peak={stats['kv_peak']}")
                ok += 1
            except Exception:
                import traceback
                if not a.dry_run:
                    (out_dir / "error.log").write_text(traceback.format_exc())
                raise
    print(f"[{SYSTEM}] done: {ok} ok")


if __name__ == "__main__":
    main()
