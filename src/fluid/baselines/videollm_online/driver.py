"""VideoLLM-online 8B v1+ baseline on FLUID-Bench (system_id videollmonline8b_stream).

VideoLLM-online (Chen et al., CVPR 2024; showlab/videollm-online @ 3da6322, LoRA
adapter chenjoya/videollm-online-8b-v1plus on Meta-Llama-3-8B-Instruct + SigLIP
large/384) is the reference "streaming EOS" model: the stream is one long chat
turn `[<v>x10 , <v>x10 , ...]` and after every frame the LM predicts either the
frame-interval token `,` (keep watching = silence) or anything else (`]\\n
Assistant: ...` = speak). The driver runs the vendor's own streaming inference
(`demo/inference.py::LiveInfer`) re-implemented here step by step — nothing
about the mechanism is changed:

  * frames at the native 2 FPS, bicubic-resized + black-padded to 384x384 (the
    vendor `ffmpeg_once` preprocessing), one `model.visual_embed` per frame;
  * the response/silence decision is the vendor rule: P(`,`) below the LiveInfer
    default `frame_token_interval_threshold` 0.725 is zeroed, then argmax (upstream
    demo default; `--eos-threshold` exists for diagnostics only);
  * greedy decoding to <|eot_id|> (vendor `fast_greedy_generate`, 100-token cap);
  * every text turn is rendered with the vendor chat template's transitions
    (`models/tokenization_live.py::chat_template_transition`): stream->user
    `]\\nUser: `, user->stream `\\n[`, stream->assistant `]\\nAssistant: `,
    assistant->stream `<eos>\\n[`, user->user `\\nUser: `.

Template-marker stop: the role headers `\\nAssistant:` and
`\\nUser:` are the chat template's turn boundaries, never spoken content. When the
model skips <|eot_id|> and continues into one of them, decoding stops there and the
text before the marker is the turn (an empty turn = silence). Nothing else is
truncated (TEMPLATE_MARKER / split_at_template_marker; `stats.marker_stops`,
`timing.stopped_at_marker`).

Two registered interface choices (both are vendor-native formats; recorded in
run_params). The registered cell is
`--instruction-slot user --user-turn answer`; the other cells are diagnostics.

  --user-turn answer   (vendor DEMO rule) every user turn is answered right after the
                       frame whose window contains it: `]\\nUser: {words}\\nAssistant:`
                       -> greedy answer. The user slot then has no silence option.
  --user-turn stream   (vendor TRAINING pattern) the user turn enters the stream
                       unanswered, `]\\nUser: {words}\\n[`, and the streaming-EOS head
                       decides at the following frames whether/when to reply — the
                       narration-stream (`[frame][instruction][stream...]`) and
                       GoalStep live-chat (`user -> stream -> assistant`) format of the
                       training data (data/ego4d/{narration,livechat}.py). Nothing is
                       forced; backchannels can stay unanswered.
  --instruction-slot system   duties + Task Knowledge Pack + delivery rules in the
                       system prompt after the vendor system sentence (verbatim).
  --instruction-slot user     the system prompt is the vendor sentence ONLY (the
                       constant it was trained with); duties + pack + delivery rules
                       form the first user turn right after the first frame — the
                       trained instruction slot (`[<v>]\\nUser: Please ...\\n[`).

Context law (the model has a 1200-frame cap in its training args): when the
frames in context reach --frame-budget the KV is reset to the system prompt and
the last --replay-s seconds are replayed with forced `,` (no decisions): frames,
the instruction turn (user slot), and the text turns of that window (GT
instructor turns, user turns) at their frames; own outputs never.
Counted in stats (`resets`).

Teacher-forced (--gt-history, the formal setting): the model's own
generated tokens never stay in the KV (rolled back to the pre-generation
length; the stream continues as if silent), and the human instructor's
utterances are injected as native assistant turns `]\\nAssistant: {text}<eos>\\n[`
before the first frame captured after their release time (gt_release deadline law,
`frame_for_release`); a user turn's own answer is rolled back too but the user turn
itself stays. Every response row carries `history_cutoff_t` (= the inference start
that read the history), `t_decided` and the last released GT row (provenance).

Clock (measured-rt/1, fluid.evaluation.protocol.realtime_clock): frame k exists at its
capture time and is processed when the GPU is free; the frame forward, every
generation and the context replay occupy the model clock; `t_decision` = the
generation start, `t_text_ready` = arrival of the sentence-completing token, then the
TTS clock and the sequential playback channel give `t_audible`.

See docs/baselines.md for deployment and CLI examples.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path

from fluid.baselines.common import config, dataset
from fluid.baselines.common.prompt import DELIVERY_RULES, prompt_sha256

from fluid.data import knowledge_pack
from fluid.baselines.common.run_provenance import code_identity  # noqa: E402
from fluid.baselines.common.asr_input import AsrFinals, ExposureLog, resolve_asr_root  # noqa: E402
from fluid.baselines.common.prompt import EVENT_NOTES  # noqa: E402
from fluid.evaluation.protocol import history_release as GR  # noqa: E402
from fluid.evaluation.protocol.realtime_clock import (  # noqa: E402
    ServerClock, TIME_MODEL, hardware_info, sentence_times, time_model_block)

SYSTEM = "videollm_online_8b"
FPS = 2                                   # native training/inference fps
EOS_THRESHOLD_UPSTREAM = 0.725            # demo/inference.py LiveInfer default
FRAME_BUDGET_UPSTREAM = 1200              # LiveOnePlusTrainingArguments.max_num_frames
MAX_NEW_TOKENS_UPSTREAM = 100             # LiveInfer.inplace_output_ids size
FRAMES_SRC_FPS = 8                        # the sealed causal frame cache is decoded at 8 fps
PROMPT_VERSION = "videollm_online/fluid-paper"   # label of the prompt assembly; `prompt_sha256` identifies the exact text

# The vendor demo answers a *query*; a bare acknowledgement
# or filler from continuous speech is not one. Such finals enter the stream as
# unanswered user turns (training pattern) instead of forcing a 100-token reply.
BACKCHANNEL_WORDS = frozenset(
    "ok okay kay k yeah yea yes yep yup mm mhm mm-hmm mmhmm uh-huh uhhuh uh um umm hmm hm "
    "alright right sure cool nice great good oh ah thanks wow".split())
BACKCHANNEL_PHRASES = frozenset(
    ["i see", "got it", "thank you", "all right", "okay okay", "oh okay", "okay yeah", "yeah okay",
     "okay good", "okay great", "oh yeah", "oh right"])


# Question intent: a
# short final that ASKS something — a question mark anywhere, or a
# confirmation / deictic query pattern — is a query and takes the demo's
# immediate-answer path even when every word is an acknowledgement word
# ("right?", "good?", "okay?", "like this?", "is this right").
QUESTION_PATTERNS = (
    r"\?",                                              # any question mark in the final
    r"^(is|are|am|do|does|did|can|could|should|would|will|shall|was|were|have|has)\b",
    r"\b(what|which|where|when|how|why|who)\b",
    r"\blike (this|that|so)\b", r"\bthis (one|way)\b", r"\b(this|that) (right|good|ok|okay|correct|fine)\b",
    r"\b(right|correct|good|okay|ok|fine|done|enough) (now|yet|here|there)\b",
)


def has_question_intent(text: str) -> bool:
    t = " ".join((text or "").lower().replace("’", "'").split())
    return any(re.search(p, t) for p in QUESTION_PATTERNS)


def is_backchannel(text: str) -> bool:
    """True for a final made only of acknowledgements / fillers (<= 3 tokens)
    WITHOUT question intent: 'yeah', 'uh-huh', 'okay', 'yeah okay' are
    backchannels; 'right?', 'good?', 'okay?', 'like this?' are questions."""
    if has_question_intent(text):
        return False
    toks = re.sub(r"[^a-z' -]", " ", (text or "").lower().replace("’", "'")).split()
    if not toks or len(toks) > 3:
        return False
    if " ".join(toks) in BACKCHANNEL_PHRASES:
        return True
    return all(w.strip("'-") in BACKCHANNEL_WORDS for w in toks)


# Template-marker stop. The vendor chat template renders
# every turn boundary as a role header (`\nAssistant: `, `\nUser: `, see
# tokenization_live.chat_template_transition). A generation that produces one of
# them has left its own turn: the model emitted `\n` where <|eot_id|> belongs and
# continued with the template's next header (observed at long context:
# "yep\nAssistant: and then ..."). The header is
# structure, not speech, so decoding stops at the first one and the text before it
# is the turn. Only these two exact headers are recognised; a newline inside an
# answer is ordinary content and is never cut.
TEMPLATE_MARKER = re.compile(r"\n(?:Assistant|User):")


def split_at_template_marker(text: str) -> tuple[str, str | None]:
    """(the turn = text before the first self-generated role header, the header)
    or (text, None) when the generation contains no header."""
    m = TEMPLATE_MARKER.search(text or "")
    if m is None:
        return text, None
    return text[:m.start()], m.group(0)

# arguments_live.py LiveTrainingArguments.system_prompt — verbatim.
UPSTREAM_SYSTEM = ("A multimodal AI assistant is helping users with some activities."
                   " Below is their conversation, interleaved with the list of video frames "
                   "received by the assistant.")

# ---- system-slot wording (third person, like the vendor sentence)
ROLE = (
    "The video frames are the user's own first-person view while they carry out a "
    "hands-on task, and the assistant is their real-time task-guidance assistant. It "
    "speaks only when that helps: when the user finishes a step it briefly confirms it "
    "and gives the next step; when it sees a mistake (wrong tool, wrong object, wrong "
    "amount, wrong order) it corrects it right away; when the user seems stuck it "
    "helps them continue; when the user asks a question or reports a problem it "
    "answers immediately, grounded in the current task state and the task knowledge. "
    "Otherwise it stays silent: it never narrates what it sees and never praises an "
    "action that is going wrong. It uses the task knowledge silently to track progress "
    "and never reads it out loud.")
EVIDENCE_SENTENCE = (
    "It speaks only when what it can currently see or hear gives it a concrete reason "
    "(a step just finished, a mistake is visible, the user is stuck, the user asked or "
    "reported something); if it cannot see or hear enough to be sure, it stays silent "
    "rather than guess.")
KNOWLEDGE_HEAD = ("Task knowledge for this task (each step's instruction, when it counts as done, "
                  "and which steps it requires, plus the object names):")
# Vendor demo pattern: LiveInfer.input_query_stream(<query>, video_time=0.0). Fixed,
# task-agnostic (the goal itself is in the knowledge pack). Unanswered (the
# narration-stream pattern `[<v>]\nUser: ...\n[`).
OPENING_USER_LINE = ("I am starting the task now. Watch what I do and speak up only when I "
                     "need guidance.")

# ---- user-slot wording (the trained instruction slot; second person, same duties)
USER_ROLE = (
    "You are my real-time task-guidance assistant: the video frames are my own "
    "first-person view while I carry out a hands-on task, and you also hear what I say. "
    "Guide me as I work, speaking only when that helps: when I finish a step, briefly "
    "confirm it and tell me the next step; when you see me make a mistake (wrong tool, "
    "wrong object, wrong amount, wrong order), correct me right away; when I seem stuck, "
    "help me continue; when I ask a question or report a problem, answer immediately, "
    "grounded in the current task state and the task knowledge below. Otherwise stay "
    "silent: never narrate what you see, and never praise an action that is going wrong. "
    "Use the task knowledge silently to track my progress and never read it out loud.")
USER_EVIDENCE_SENTENCE = (
    "Speak only when what you can currently see or hear gives you a concrete reason "
    "(a step just finished, a mistake is visible, I am stuck, I asked or reported "
    "something); if you cannot see or hear enough to be sure, stay silent rather than "
    "guess.")


def build_prompts(pack_text: str, slot: str) -> tuple[str, str | None]:
    """(system prompt, instruction user turn or None). `slot` = system | user."""
    pack = KNOWLEDGE_HEAD + "\n<<<\n" + pack_text.strip() + "\n>>>"
    if slot == "system":
        parts = [UPSTREAM_SYSTEM, ROLE + " " + EVIDENCE_SENTENCE, pack, DELIVERY_RULES, EVENT_NOTES]
        return "\n\n".join(parts), None
    assert slot == "user", slot
    parts = [USER_ROLE + " " + USER_EVIDENCE_SENTENCE, pack, DELIVERY_RULES, EVENT_NOTES]
    return UPSTREAM_SYSTEM, "\n\n".join(parts)


# ------------------------------------------------------------------ template
# State of the stream after the last fed token (the vendor chat template's
# transition table, models/tokenization_live.py::chat_template_transition):
#   SYS    only the system prompt so far (start ids already end with '\n[')
#   S      inside a frame list (last thing fed = a frame)
#   U      after a user turn
#   A      after a closed assistant turn (eos fed; GT instructor turns)
#   A_OPEN after the model's own generation, eos not fed yet (without --gt-history only)
def transition(state: str, role: str, eos: str) -> str:
    """Text that precedes `role` (user | assistant | stream) from `state`."""
    if role == "stream":
        return {"S": ",", "U": "\n[", "A": "\n[", "A_OPEN": eos + "\n[", "SYS": ""}[state]
    head = "User: " if role == "user" else "Assistant: "
    if state == "SYS":
        raise RuntimeError("text before the first frame is not a template transition")
    return {"S": "]\n", "U": "\n", "A": "\n", "A_OPEN": eos + "\n"}[state] + head


# ------------------------------------------------------------------ model
def load_model(ckpt: str, llama: str, attn: str, device: str, dtype: str):
    """LiveInfer's own construction path: build_model_and_tokenizer(is_training=False,
    set_vision_inside=True, **LiveOnePlusTrainingArguments) — SigLIP is fetched by
    upstream from $HF_HOME under its exact HF id (vision_live.py string check)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    config.use_checkout("VLLO_REPO", "models")
    from models import build_model_and_tokenizer  # type: ignore
    from models.arguments_live import LiveOnePlusTrainingArguments  # type: ignore
    args = LiveOnePlusTrainingArguments(
        llm_pretrained=llama, resume_from_checkpoint=ckpt, attn_implementation=attn,
        output_dir=str(Path(os.environ.get("FLUID_TMP", "/tmp")) / "vllo_args"),
        report_to=[])
    model, tokenizer = build_model_and_tokenizer(is_training=False, set_vision_inside=True,
                                                 torch_dtype=dtype, **asdict(args))
    # The checkpoint ships its training-time tokenizer files (eos = <|eot_id|>, the
    # turn terminator the LoRA was trained on). Upstream rebuilds the tokenizer from
    # `llm_pretrained`; some Llama-3 snapshots set eos to <|end_of_text|>, which
    # would make generation run past every turn end.
    # Rebuild from the checkpoint dir with the vendor function (same <v> id 128256).
    from models.tokenization_live import build_live_tokenizer_and_update_config  # type: ignore
    tokenizer = build_live_tokenizer_and_update_config(ckpt, model.config)
    assert tokenizer.eos_token == "<|eot_id|>", tokenizer.eos_token
    model.to(device)
    model.eval()
    return model, tokenizer


class FrameSource:
    """Native 2 FPS frames from the sealed 8 fps causal frame cache of the session
    (fluid.data.frame_provenance.for_session(task, sid)): frame k = source index
    4k+2 (middle of the 0.5 s window [k/2, k/2+0.5)). Vendor preprocessing
    (data/utils.py::ffmpeg_once): bicubic scale so the long side is 384, black
    pad to 384x384."""

    def __init__(self, task: str, sid: str, resolution: int):
        from fluid.data.frame_provenance import for_session
        # the sealed PTS manifest of the contract or, under explicit unsealed
        # diagnostics, the prepared cache under FLUID_FRAMES_ROOT
        self.manifest = for_session(task, sid)
        self.res = resolution

    def path(self, k: int) -> Path:
        step = FRAMES_SRC_FPS // FPS
        return self.manifest.get(k * step + step // 2)[0]

    def t_capture(self, k: int) -> float:
        """Video time of frame k (source index 4k+2) = the moment it EXISTS on
        the measured-rt clock; inference on it can start no earlier."""
        step = FRAMES_SRC_FPS // FPS
        return float(self.manifest.rows[k * step + step // 2]["available_t"])

    def tensor(self, k: int):
        import torch
        from PIL import Image, ImageOps
        import numpy as np
        p = self.path(k)
        img = Image.open(p).convert("RGB")
        img = ImageOps.pad(img, (self.res, self.res), method=Image.BICUBIC, color=(0, 0, 0))
        return torch.from_numpy(np.array(img)).permute(2, 0, 1).unsqueeze(0)


class VLLOStream:
    """LiveInfer's stream state (past_key_values + the template state that decides
    the ids fed before the next token), with explicit KV rollback for the
    Teacher-forced setting."""

    def __init__(self, model, tokenizer, system_prompt: str, eos_threshold: float,
                 max_new_tokens: int, audit: bool = False):
        import torch
        self.model, self.tok = model, tokenizer
        self.audit = audit
        self.hist = None
        self.last_logits = None
        cfg = model.config
        self.hidden = cfg.hidden_size
        self.interval_id = cfg.frame_token_interval_id
        self.eos_id = cfg.eos_token_id
        self.eos_str = tokenizer.eos_token
        self.thr = eos_threshold
        self.max_new = max_new_tokens
        self.start_ids = tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt}], add_stream_prompt=True,
            return_tensors="pt").to(model.device)                                    # <sys>\n\n[
        # generation prompts (vendor template strings): from the stream / after a user turn
        self.stream_gen_text = tokenizer.apply_chat_template(
            [{}], add_stream_generation_prompt=True, tokenize=False)         # ]\nAssistant:
        self.user_gen_text = tokenizer.apply_chat_template(
            [{}], add_generation_prompt=True, tokenize=False)                # \nAssistant:
        assert self.stream_gen_text == "]\nAssistant:" and self.user_gen_text == "\nAssistant:", \
            (self.stream_gen_text, self.user_gen_text)
        assert torch.equal(self.ids(","), torch.tensor([[self.interval_id]], device=self.model.device)), \
            "',' must tokenize to the interval token"
        self.n_prompt_tokens = int(self.start_ids.shape[1])
        self.reset()

    # -------------------------------------------------------------- state
    def reset(self):
        self.kv = None
        self.state = "SYS"
        self.pending = ""        # rendered text turns not fed yet (tokenized together
        self.n_frames_ctx = 0    # with the next opener / generation prompt, as the
        self.hist = None         # vendor demo tokenizes `]\nUser: q\nAssistant:` whole)

    def kv_len(self) -> int:
        return int(self.kv.get_seq_length()) if self.kv is not None else 0

    def ids(self, text: str):
        return self.tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(self.model.device)

    def _embed(self, ids):
        return self.model.get_input_embeddings()(ids).view(1, -1, self.hidden)

    def _forward(self, embeds):
        import torch
        with torch.no_grad():
            out = self.model(inputs_embeds=embeds, use_cache=True, past_key_values=self.kv)
        self.kv = out.past_key_values
        if self.audit:
            self.hist = torch.cat([self.hist, embeds], 1) if self.hist is not None else embeds.clone()
        self.last_logits = out.logits[:, -1]
        return out.logits[:, -1]

    def crop(self, n: int, state: str, pending: str = ""):
        """Teacher-forced rollback: drop every KV entry after position n (own
        generated tokens) and restore the template state (+ the not-yet-fed text
        that must survive, e.g. the user turn whose answer is rolled back); the
        audit history is cropped in lockstep."""
        self.kv.crop(n)
        assert self.kv_len() == n, (self.kv_len(), n)
        if self.audit and self.hist is not None:
            self.hist = self.hist[:, :n]
        self.state = state
        self.pending = pending

    def audit_from_scratch(self) -> dict:
        """Recompute the last decision from the FULL history since the last reset in
        one pass (no cache) and compare with the incremental logits — the
        Teacher-forced equivalence gate (context == system + frames + GT turns +
        user turns, nothing of the model's own)."""
        import torch
        base = self.model.base_model.model      # LiveLlamaForCausalLM under the PEFT wrapper
        with torch.no_grad():
            h = base.model(inputs_embeds=self.hist, use_cache=False).last_hidden_state[:, -1:]
            full = base.lm_head(h)[:, -1].float()
        incr = self.last_logits.float()
        p_full = full.softmax(-1)[0, self.interval_id].item()
        p_incr = incr.softmax(-1)[0, self.interval_id].item()
        return {"hist_tokens": int(self.hist.shape[1]), "kv_len": self.kv_len(),
                "p_interval_incremental": round(p_incr, 6), "p_interval_scratch": round(p_full, 6),
                "max_abs_logit_diff": round(float((full - incr).abs().max()), 4),
                "argmax_same": bool(int(full.argmax(-1)) == int(incr.argmax(-1)))}

    # -------------------------------------------------------------- text
    def inject(self, msgs: list[tuple[str, str]]) -> str:
        """Queue text turns [(role, content)] rendered with the vendor transitions
        from the current state (assistant turns get the eos). They are teacher-
        forced together with the next opener / generation prompt (one
        tokenization, like the vendor's `]\\nUser: q\\nAssistant:`); no decision
        is read. Returns the rendered text."""
        txt = ""
        for role, content in msgs:
            if self.state == "SYS":
                raise RuntimeError("text before the first frame is not a template transition")
            txt += transition(self.state, role, self.eos_str) + content
            if role == "assistant":
                txt += self.eos_str
            self.state = "U" if role == "user" else "A"
        self.pending += txt
        return txt

    def _take_prefix(self, tail: str):
        """ids of (pending text + tail), pending cleared."""
        txt, self.pending = self.pending + tail, ""
        return self.ids(txt)

    # -------------------------------------------------------------- stream
    def feed_frame(self, frame_embeds, decide: bool = True) -> tuple[float, bool]:
        """opener ids (pending text + the transition to the stream) + one frame's
        10 visual tokens -> (P(','), speak?). The vendor rule: P(',') < thr is
        zeroed, then argmax; anything but ',' means speak."""
        import torch
        if self.state == "SYS":
            assert not self.pending
            opener = self.start_ids
        else:
            opener = self._take_prefix(transition(self.state, "stream", self.eos_str))
        embeds = torch.cat([self._embed(opener), frame_embeds.view(1, -1, self.hidden)], 1)
        logits = self._forward(embeds)
        self.state = "S"
        self.n_frames_ctx += 1
        probs = logits.softmax(-1)
        p_int = float(probs[0, self.interval_id])
        if not decide:
            return p_int, False
        if p_int < self.thr:
            probs[0, self.interval_id] = 0.0
        nxt = int(probs.argmax(-1))
        return p_int, nxt != self.interval_id

    def generate(self, prefix_text: str) -> tuple[str, int]:
        """Vendor fast_greedy_generate (greedy to eos, cap max_new) after the
        generation prompt `prefix_text` (`]\\nAssistant:` from the stream,
        `\\nAssistant:` after a user turn; pending text is tokenized with it); the
        KV keeps exactly the emitted tokens (eos itself is not fed, as upstream);
        state -> A_OPEN. Decoding also stops at the first self-generated template
        role header (TEMPLATE_MARKER): the returned text is the turn before it and
        `_gen_timing.stopped_at_marker` names the header (None otherwise); the
        raw decoded text and its per-token snapshots keep the header so the
        timing evidence stays complete."""
        import torch
        _t0 = time.perf_counter()
        tokens_ms: list[float] = []
        from fluid.evaluation.protocol.stream_timing import record_snapshot
        deltas = []
        embeds = self._embed(self._take_prefix(prefix_text))
        out: list[int] = []
        # the per-token snapshot decode (observed-deltas/1 evidence) is
        # instrumentation; its wall time is measured and excluded from every
        # token / total time and from the frame step's GPU occupancy
        overhead_ms = 0.0
        marker: str | None = None
        for i in range(self.max_new):
            logits = self._forward(embeds)
            nxt = int(logits.argmax(-1))                 # .item() syncs the device
            if nxt == self.eos_id:
                break
            out.append(nxt)
            tokens_ms.append(round((time.perf_counter() - _t0) * 1000.0 - overhead_ms, 1))
            _d0 = time.perf_counter()
            decoded = self.tok.decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            record_snapshot(deltas, decoded, tokens_ms[-1])
            _, marker = split_at_template_marker(decoded)
            overhead_ms += (time.perf_counter() - _d0) * 1000.0
            if marker is not None:
                break                                   # the turn ended at the header
            embeds = self._embed(torch.tensor([[nxt]], device=self.model.device))
        self.state = "A_OPEN"
        raw_text = self.tok.decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        text, marker = split_at_template_marker(raw_text)
        # measured-rt/1: per-token arrival times relative to this generation call
        self._gen_timing = {"tokens_ms": tokens_ms,
                            "total_ms": round((time.perf_counter() - _t0) * 1000.0 - overhead_ms, 1),
                            "decode_overhead_ms": round(overhead_ms, 1),
                            "raw_text": raw_text, "deltas": deltas,
                            "n_tokens": len(out), "stopped_at_marker": marker}
        return text.strip(), len(out)


def instructor_turns_by_frame(sess: dict) -> dict[int, list[dict]]:
    """Teacher-forced setting: release-table rows of the bench session `sess` (fluid.evaluation.protocol.history_release, deadline
    law: release_t = max(t1_n, D_n); a decision at t sees a row iff release_t < t,
    STRICT) keyed by frame int(release_t*FPS): injected before that frame, so the
    first decision that sees a row is (k+1)/FPS > release_t (later by the frame
    quantisation, never earlier or at release_t)."""
    table = GR.build_release_table(sess)
    by: dict[int, list[dict]] = {}
    for r in table["rows"]:
        assert r["release_t"] is not None, "deadline law: every row has a release time"
        by.setdefault(frame_for_release(float(r["release_t"])), []).append(r)
    return by


def frame_for_avail(t: float) -> int:
    """measured-rt/1 arrival order: the first frame whose capture time
    (k/FPS + 0.25 s, FrameSource.t_capture) is >= t — a text input available
    at t is queued before that frame and read at its inference start."""
    import math
    return max(0, math.ceil((float(t) - 0.25) * FPS - 1e-9))


def frame_for_release(release_t: float) -> int:
    """GT rows: the first frame whose capture time is STRICTLY > release_t."""
    import math
    return max(0, math.floor((float(release_t) - 0.25) * FPS + 1e-9) + 1)


# ------------------------------------------------------------------ session
def run_session(sess: dataset.BenchSession, out_dir: Path, model, tokenizer,
                system_prompt: str, instruction: str | None, a, speech) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_frames = int(sess.duration_s * FPS)
    frames = FrameSource(sess.task, sess.sid, int(model.config.frame_resolution))
    st = VLLOStream(model, tokenizer, system_prompt, a.eos_threshold, a.max_new_tokens,
                    audit=bool(a.gt_audit_every))
    audit_log: list[dict] = []
    deferred = (a.user_turn == "stream")

    # user language
    finals_by_frame: dict[int, list] = {}
    asr = AsrFinals(resolve_asr_root(a.asr_root), sess.task, sess.sid)
    for f in asr.finals:
        finals_by_frame.setdefault(frame_for_avail(f.t_avail), []).append(f)
    turns_by_frame = {k: [f.text for f in v] for k, v in finals_by_frame.items()}
    exposure = ExposureLog()
    gt_by_frame = instructor_turns_by_frame(sess.session) if a.gt_history else {}

    # the standing instruction / opening user turn, injected right after the first
    # frame of every (re)start (narration-stream pattern)
    first_turn = instruction if instruction is not None else (OPENING_USER_LINE if a.opening else None)
    # text turns as they were fed, per frame, for the silent replay after a reset
    # (own outputs are never in here)
    text_before: dict[int, list[tuple[str, str]]] = {}
    text_after: dict[int, list[tuple[str, str]]] = {}

    responses, gate_log, resets, gt_inject_log = [], [], [], []
    stats = {"frames": 0, "voiced": 0, "silent": 0, "speak_decisions": 0,
             "user_turns": 0, "user_turns_answered_immediately": 0, "responses_after_user_turn": 0,
             "user_turns_backchannel_stream": 0,
             "user_turn_frames": len(turns_by_frame), "gt_instr_turns": sum(len(v) for v in gt_by_frame.values()),
             "kv_peak": 0, "gen_tokens": 0,
             "marker_stops": 0, "marker_stops_empty": 0}   # generations cut at a template role header (empty turn = silence)
    gt_t1_max: float | None = None
    gt_last: dict | None = None           # the last release-table row in the KV (provenance)
    pending_user: dict | None = None      # latest user words not yet followed by a response
    t_wall0 = time.time()
    lat_ms: list[float] = []

    clock = ServerClock("gpu")          # measured-rt/1: one model request at a time
    cur: dict = {}                      # per-frame clock bookkeeping (set in the loop)
    stats["time_model"] = TIME_MODEL

    def record(text: str, k: int, src: str, query: str | None, n_tok: int, gen: dict | None = None, **extra):
        gen = gen or {}
        t_decision = round(float(gen.get("t_decision", cur["t_infer_start"])), 3)
        t_gen_start = float(gen.get("t_gen_start", t_decision))
        toks = gen.get("tokens_ms") or []
        raw_text = gen["raw_text"]
        sents = sentence_times(text, gen["deltas"], source_text=raw_text, start=raw_text.index(text))
        sent_abs = [{"text": s_["text"],
                     "t_text_ready": round(t_gen_start + float(s_["t_ms"] if s_["t_ms"] is not None else (gen.get("total_ms") or 0.0)) / 1000.0, 3)}
                    for s_ in sents]
        t_text_ready = sent_abs[0]["t_text_ready"]
        rid = f"resp_{len(responses):04d}"
        timing = {"raw_text": raw_text, "deltas": gen["deltas"],
                  "t_input_avail": cur["t_cap"], "t_asr_avail": (max(f_.t_avail for f_ in cur["asr"]) if cur.get("asr") else None),
                  "t_infer_start": round(cur["t_infer_start"], 3), "t_perception_done": round(cur.get("t_perc_done", t_decision), 3),
                  "t_decision": t_decision, "t_gen_start": round(t_gen_start, 3),
                  "t_first_token": round(t_gen_start + float(toks[0]) / 1000.0, 3) if toks else t_decision,
                  "t_text_ready": t_text_ready,
                  "wall_ms": {"gen": gen.get("total_ms"), "wait_for_gpu": round((cur["t_infer_start"] - cur["t_cap"]) * 1000.0, 1)},
                  "stopped_at_marker": gen.get("stopped_at_marker"),
                  "sentences": sent_abs}
        row = {"response_id": rid, "triggered_at_second": t_decision, "done_at_second": t_text_ready,
               "text": text, "query": query, "src_trigger": src,
               "n_tokens": n_tok, "chunks": [{"text": text, "timestamp": [t_decision, t_text_ready]}],
               "timing": timing, "t_text_ready": t_text_ready, **extra}
        if a.gt_history:
            row["history_cutoff_t"] = round(cur["t_infer_start"], 3)
            row["gt_hist_t1_max"] = round(gt_t1_max, 3) if gt_t1_max is not None else None
        # decision provenance (every setting): the real decision time and the last
        # instructor GT row that was in the KV at that moment
        row["t_decided"] = t_decision
        row.update(GR.provenance(gt_last))
        responses.append(row)
        # Transport is drained only AFTER model occupancy has been booked.
        cur.setdefault("speech_pending", []).append((rid, t_decision, sent_abs, query, timing))
        stats["voiced"] += 1
        stats["gen_tokens"] += n_tok

    def speak_now(k: int, src: str, query: str | None, gen_text: str, keep: str = "",
                  keep_state: str | None = None, **extra):
        """Generate after the generation prompt `gen_text` (pending text is fed
        with it); GT mode rolls the own turn out of the KV — back to the length
        before the pending text, re-queueing `keep` (the user turn whose answer is
        rolled back) in state `keep_state`."""
        nonlocal pending_user
        kv0, state0 = st.kv_len(), st.state
        # measured-rt/1: everything before this generation (replay, injections,
        # the frame's forward) is decision computation on the same GPU
        # (minus the instrumentation decode overhead of earlier generations
        # in this frame step, which never occupied the GPU)
        t_gen_start = (cur["t_infer_start"] + (time.perf_counter() - cur["w0"])
                       - cur.get("decode_overhead_ms", 0.0) / 1000.0)
        text, n_tok = st.generate(gen_text)
        gt = dict(getattr(st, "_gen_timing", {}) or {})
        gt.update({"t_decision": t_gen_start, "t_gen_start": t_gen_start})
        cur["decode_overhead_ms"] = cur.get("decode_overhead_ms", 0.0) + float(gt.get("decode_overhead_ms") or 0.0)
        if gt.get("stopped_at_marker"):
            stats["marker_stops"] += 1
            if not text:
                stats["marker_stops_empty"] += 1
        if text:
            record(text, k, src, query, n_tok, gen=gt, **extra)
            if pending_user is not None and query is None:
                stats["responses_after_user_turn"] += 1
            pending_user = None
        if a.gt_history:                             # own turn never stays in history
            st.crop(kv0, keep_state or state0, keep)

    emb_cache: dict[int, object] = {}       # frame k -> its 10 visual-token embeddings

    def frame_embeds(j: int):
        """The frame's SigLIP embeddings, computed once (first pass) and reused by
        the replay (the vendor demo also embeds a frame once)."""
        e = emb_cache.get(j)
        if e is None:
            fe = frames.tensor(j)
            e = model.visual_embed(fe.to(model.device)).detach()
            emb_cache[j] = e
            emb_cache.pop(j - int(a.replay_s * FPS), None)
        return e

    def replay(k: int):
        """Context law: reset to the system prompt and silently replay the last
        --replay-s seconds (frames + the text turns fed in that window; the
        instruction after the first replayed frame) — as ONE batched prefill of
        exactly the token / embedding sequence the incremental feed would have
        produced (a per-frame replay costs 20-25 s of GPU time per reset — a
        driver artifact, not a model property; the batched prefill of the same
        ~1.3k tokens costs ~0.6 s). The state machine below
        mirrors VLLOStream.inject / feed_frame(decide=False) step by step."""
        import torch
        st.reset()
        k0 = max(0, k - int(a.replay_s * FPS))
        state, pending, first, n_frames, pieces = "SYS", "", True, 0, []

        def render(msgs):
            nonlocal state, pending
            for role, content in msgs:
                pending += transition(state, role, st.eos_str) + content + (st.eos_str if role == "assistant" else "")
                state = "U" if role == "user" else "A"

        for j in range(k0, k):
            if not first and state != "SYS":
                render(text_before.get(j, []))
            e = frame_embeds(j)
            if state == "SYS":
                pieces.append(st._embed(st.start_ids))
            else:
                pieces.append(st._embed(st.ids(pending + transition(state, "stream", st.eos_str))))
                pending = ""
            pieces.append(e.view(1, -1, st.hidden))
            state = "S"
            n_frames += 1
            after = ([("user", instruction)] if (first and instruction) else []) + text_after.get(j, [])
            first = False
            render(after)
        n_tok = 0
        if pieces:
            big = torch.cat(pieces, 1)
            n_tok = int(big.shape[1])
            st._forward(big)                 # one prefill; KV == the incremental feed's KV
        st.state, st.pending, st.n_frames_ctx = state, pending, n_frames
        resets.append({"frame": k, "t": (k + 1) / FPS, "replayed_from": k0, "replayed_frames": n_frames,
                       "replay_tokens": n_tok, "mode": "batched_prefill",
                       "replayed_text_turns": sum(len(text_before.get(j, [])) + len(text_after.get(j, []))
                                                  for j in range(k0, k))})

    for k in range(n_frames):
        if a.max_seconds and (k + 1) / FPS > a.max_seconds:
            break
        # measured-rt/1: frame k exists at its capture time; its processing starts
        # when the GPU is free; t_dec below = the inference start (the real per-
        # response decision times are computed in speak_now/record)
        t_cap = frames.t_capture(k)
        t_infer_start = clock.start(t_cap)
        t0 = time.perf_counter()
        cur.clear()
        cur.update({"t_cap": t_cap, "t_infer_start": t_infer_start, "w0": t0, "asr": []})
        t_dec = t_infer_start
        if st.n_frames_ctx >= a.frame_budget:
            replay(k)
        before: list[tuple[str, str]] = []
        n_gt_here = 0
        # ---- GT instructor turns released in this frame's window -> native assistant turns
        if k in gt_by_frame:
            rows = gt_by_frame.pop(k)
            if st.state == "SYS":
                # nothing streamed yet (system -> assistant is not a template
                # transition): defer these rows to the next frame's window
                gt_by_frame[k + 1] = rows + gt_by_frame.get(k + 1, [])
            else:
                # release step FIRST (before this frame's decision / user turn)
                n_gt_here = len(rows)
                gt_t1_max = max([gt_t1_max if gt_t1_max is not None else -1.0] + [r["t1"] for r in rows])
                gt_last = rows[-1]
                gt_inject_log.append({"frame": k, "t_capture": t_cap, "t_decision": round(t_infer_start, 3),
                                      "uids": [r["uid"] for r in rows],
                                      "release_t": [r["release_t"] for r in rows]})
                before += [("assistant", r["text"]) for r in rows]
        if before:
            st.inject(before)
            text_before[k] = before
        # ---- the frame
        fe = frame_embeds(k)
        first_here = (st.state == "SYS")
        p_int, speak = st.feed_frame(fe)
        cur["t_perc_done"] = t_infer_start + (time.perf_counter() - t0)     # frame forward done
        stats["frames"] += 1
        if st.audit and a.gt_history and k > 0 and (k % a.gt_audit_every == 0) and st.hist is not None:
            audit_log.append({"frame": k, "t": round(t_dec, 3), **st.audit_from_scratch()})
        # ---- text after the frame: instruction / opening (unanswered), then the
        #      user turn of this frame (ASR finals at t_avail)
        after: list[tuple[str, str]] = []
        if first_here and first_turn:
            after.append(("user", first_turn))
        texts = list(turns_by_frame.pop(k, []))
        cur["asr"] = finals_by_frame.pop(k, [])
        if exposure is not None:
            for f in cur["asr"]:
                exposure.add(round(t_infer_start, 3), f, slot="]\\nUser: ... after frame k (read at the frame's inference start)", frame=k)
        query = "\n".join(texts) if texts else None
        answered_now = False
        if texts:
            stats["user_turns"] += 1
        # a user turn made only of acknowledgements / fillers is not a
        # query — it enters the stream unanswered (training pattern) and the
        # streaming-EOS head decides at the following frames
        all_backchannel = bool(texts) and all(is_backchannel(t_) for t_ in texts)
        if all_backchannel and a.backchannel == "stream":
            stats["user_turns_backchannel_stream"] += 1
        if query is not None and texts and not deferred and not (all_backchannel and a.backchannel == "stream"):
            # vendor demo rule: the query is answered right after the frame whose
            # window contains it (`]\nUser: q\nAssistant:`); the frame's own EOS
            # decision is overridden (LiveInfer returns the query first)
            kept = st.inject(after) if after else ""
            kept += st.inject([("user", query)])
            text_after[k] = list(after) + [("user", query)]
            stats["user_turns_answered_immediately"] += 1
            speak_now(k, "user_turn", query, st.user_gen_text, keep=kept, keep_state="U")
            answered_now = True
            if speak:
                stats["speak_decisions"] += 1
        else:
            if speak:
                # streaming-EOS speak decision on this frame (`]\nAssistant:`)
                stats["speak_decisions"] += 1
                speak_now(k, "frame", None, st.stream_gen_text,
                          **({"pending_user": pending_user} if pending_user else {}))
            else:
                stats["silent"] += 1
            if query is not None:
                after.append(("user", query))
            if after:
                st.inject(after)
                text_after[k] = after
            if texts:
                pending_user = {"t": round(t_dec, 3), "text": "\n".join(texts)}
        # the GPU is busy for the whole frame step, minus the instrumentation
        # decode overhead measured inside generate()
        dt = (time.perf_counter() - t0) * 1000 - cur.get("decode_overhead_ms", 0.0)
        t_ready = clock.occupy(t_infer_start, dt)
        for r_ in reversed(responses):                  # rows voiced in this frame step: the call ends here
            if (r_.get("timing") or {}).get("t_gen_done") is not None:
                break
            r_["timing"]["t_gen_done"] = round(t_ready, 3)
            r_["timing"]["server_free_at"] = round(clock.free_at, 3)
            r_["timing"].setdefault("wall_ms", {})["decode_overhead_excluded"] = round(cur.get("decode_overhead_ms", 0.0), 1)
        if speech is not None:
            for rid, decision, sentences, query, timing in cur.get("speech_pending", []):
                sp_t = speech.speak_rt(rid, decision, sentences, kind="answer" if query else "announce")
                if sp_t is not None:
                    timing["t_tts_start"] = sp_t["segments"][0]["t_tts_start"]
                    timing["t_audio_ready"] = sp_t["t_audio_ready"]
                    timing["tts"] = sp_t["segments"]
            speech.advance(t_ready)
        lat_ms.append(dt)
        kv_len = st.kv_len()
        stats["kv_peak"] = max(stats["kv_peak"], kv_len)
        gate_log.append({"frame": k, "t": round(t_dec, 3), "t_capture": t_cap, "t_ready": round(t_ready, 3),
                         "wait_ms": round((t_infer_start - t_cap) * 1000.0, 1), "p_interval": round(p_int, 5),
                         "speak": speak, "user_turn": bool(texts), "answered_now": answered_now,
                         "gt_injected": n_gt_here, "kv_len": kv_len, "frames_ctx": st.n_frames_ctx,
                         "ms": round(dt, 1)})

    stats["turns_beyond_stream"] = sum(len(v) for v in turns_by_frame.values())
    stats["gt_instr_beyond_stream"] = sum(len(v) for v in gt_by_frame.values())
    stats["resets"] = len(resets)
    stats["elapsed_sec"] = round(time.time() - t_wall0, 1)
    stats["ms_per_frame"] = round(sum(lat_ms) / len(lat_ms), 1) if lat_ms else None
    stats["x_faster_than_realtime"] = (round(stats["frames"] / FPS / (time.time() - t_wall0), 2)
                                       if stats["frames"] else None)
    stats["voice_rate_per_min"] = round(stats["voiced"] / (sess.duration_s / 60.0), 3)
    exposure.write(str(out_dir))
    stats["user_input"] = {**asr.provenance(), "exposure_rows": len(exposure.rows),
                           "slot": ("vendor query slot `]\\nUser: ...\\nAssistant:` right after the "
                                    "frame whose window contains t_avail (2 FPS), answered at once"
                                    if not deferred else
                                    "user turn `]\\nUser: ...\\n[` right after the frame whose window "
                                    "contains t_avail (2 FPS); the streaming-EOS head decides at the "
                                    "following frames")}
    if speech is not None:
        playback = speech.finalize()
        for r in responses:
            pb = playback.get(r["response_id"])
            if pb:
                r["audio_start_s"] = round(pb["audio_start_s"], 3)
                r["audio_end_s"] = (round(pb["audio_end_s"], 3)
                                    if pb["audio_end_s"] is not None else None)
        stats["speech"] = speech.meta()
    (out_dir / "responses.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in responses))
    (out_dir / "frames_gate.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in gate_log))
    (out_dir / "context_resets.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in resets))
    if a.gt_history:
        (out_dir / "gt_inject.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in gt_inject_log))
        stats["gt_rows_injected"] = sum(len(r["uids"]) for r in gt_inject_log)
    if audit_log:
        (out_dir / "gt_audit.jsonl").write_text("".join(json.dumps(r) + "\n" for r in audit_log))
        stats["gt_audit"] = {"n": len(audit_log),
                             "max_abs_logit_diff": max(r["max_abs_logit_diff"] for r in audit_log),
                             "max_p_interval_diff": round(max(abs(r["p_interval_incremental"] - r["p_interval_scratch"])
                                                              for r in audit_log), 6),
                             "argmax_agree": sum(r["argmax_same"] for r in audit_log)}
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="VideoLLM-online 8B v1+ on FLUID-Bench")
    ap.add_argument("--task", required=True)
    ap.add_argument("--sessions", nargs="+")
    ap.add_argument("--split", default="test", choices=["test", "teacher_source"])
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--n-shards", type=int, default=None)
    ap.add_argument("--ckpt", default=str(config.VLLO_CKPT_DEFAULT) if config.VLLO_CKPT_DEFAULT else None)
    ap.add_argument("--device", default=os.getenv("FLUID_MODEL_DEVICE") or "cuda", help="PyTorch device")
    ap.add_argument("--llama", default=str(config.LLAMA3_8B_INSTRUCT_PATH) if config.LLAMA3_8B_INSTRUCT_PATH else None)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--eos-threshold", type=float, default=EOS_THRESHOLD_UPSTREAM,
                    help="vendor LiveInfer frame_token_interval_threshold (0.725); diagnostics only")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS_UPSTREAM)
    ap.add_argument("--frame-budget", type=int, default=FRAME_BUDGET_UPSTREAM,
                    help="frames in context before a reset (upstream max_num_frames 1200)")
    ap.add_argument("--replay-s", type=float, default=60.0,
                    help="seconds of frames (+ their text turns) replayed silently after a context reset")
    ap.add_argument("--user-turn", default="answer", choices=["answer", "stream"],
                    help="answer = vendor demo rule (every user turn answered right after its frame; "
                         "the registered setting); stream = vendor training pattern (user turn enters the "
                         "stream, the streaming-EOS head decides at the following frames) - the head "
                         "almost never answers questions under it (.004 vs .053), diagnostics only")
    ap.add_argument("--instruction-slot", default="user", choices=["system", "user"],
                    help="where duties + task knowledge + delivery rules go: the system prompt "
                         "(after the vendor sentence) or the first user turn after the first frame "
                         "(the trained instruction slot; system prompt = vendor sentence only)")
    ap.add_argument("--no-opening", dest="opening", action="store_false",
                    help="system slot only: drop the fixed opening user line after the first frame")
    ap.add_argument("--asr-root", default=None)
    ap.add_argument("--gt-history", action="store_true",
                    help="Teacher-forced: own outputs rolled out of the KV; human instructor "
                         "utterances injected as native assistant turns before frame int(t1*fps)")
    ap.add_argument("--gt-audit-every", type=int, default=0,
                    help="Teacher-forced equivalence gate: every N frames recompute the decision "
                         "from the full history since the last reset (no cache) and log the "
                         "difference to gt_audit.jsonl (0 = off; costs one long forward per audit)")
    ap.add_argument("--speech", action="store_true")
    ap.add_argument("--tts-endpoint-file", default=None)
    ap.add_argument("--backchannel", default=None, choices=["stream", "answer"],
                    help="REQUIRED (the paper's runs: stream): what an ASR final made only of "
                         "acknowledgements / fillers ('okay', 'mm-hmm', ...; BACKCHANNEL_WORDS) without "
                         "question intent is: 'stream' = it enters the stream as an unanswered "
                         "user turn `]\\nUser: ...\\n[` (the vendor TRAINING pattern; the streaming-EOS head "
                         "decides at the next frames) — the demo's immediate-answer rule is kept for every "
                         "other user turn; 'answer' = every final is answered at once (the official demo's "
                         "query path; not the paper's setting)")
    ap.add_argument("--out-root", default=str(config.RUN_OUT / "videollm_online"))
    ap.add_argument("--dry-run", action="store_true")
    from fluid.baselines.common.run_provenance import add_args, bind_run, seal_completion, session_lock
    add_args(ap)
    a = ap.parse_args()
    from fluid.baselines.common.run_provenance import check_settings
    check_settings(ap, a, SYSTEM)
    if not 0 < int(a.replay_s * FPS) < a.frame_budget:
        ap.error("replay must contain at least one frame and fit within the frame budget")
    if not a.dry_run:
        identity = config.model_identity(a, SYSTEM)
    if a.backchannel is None:
        ap.error("--backchannel {stream,answer} is required: the rule is an experiment-definition "
                 "decision (vllo_backchannel, formal value: stream), never a driver default")

    sessions = dataset.bench_sessions(a.task, a.sessions, a.shard, a.n_shards, split=a.split)
    if not sessions:
        ap.error("no sessions selected")
    # task knowledge: ONE sealed pack per task (wtag) or one per session (holoassist:
    # `--task holoassist` selects every session, each with its own recipe pack); the
    # prompts are built per session from its pack (identical for every session of a
    # wtag task, so the wtag behaviour is unchanged)
    packs = {s.sid: knowledge_pack.build(s.task, sid=s.sid) for s in sessions}
    prompts = {sid: build_prompts(p.pack_text, a.instruction_slot) for sid, p in packs.items()}
    prompt_ids = {sid: sp + "\n\n===INSTRUCTION_TURN===\n\n" + (ins or "") for sid, (sp, ins) in prompts.items()}
    pack = packs[sessions[0].sid]
    (system_prompt, instruction), prompt_id = prompts[sessions[0].sid], prompt_ids[sessions[0].sid]

    print(f"[{SYSTEM}] task={a.task} sessions={[s.sid for s in sessions]} pack {pack.format} "
          f"pack_sha={pack.pack_sha256[:12]} sha={prompt_sha256(prompt_id)[:12]} thr={a.eos_threshold} "
          f"user_turn={a.user_turn} slot={a.instruction_slot} gt_history={a.gt_history}"
          + (f" | per-session packs: {len({p.pack_sha256 for p in packs.values()})} distinct"
             if len(packs) > 1 else ""))
    model = tokenizer = None
    hardware = hardware_info()
    run_config = {
        "system": SYSTEM, "task": a.task, "split": a.split, "ckpt": a.ckpt, "llama": a.llama, "device": a.device,
        "vision": "google/siglip-large-patch16-384 (upstream HF id, $HF_HOME cache)",
        "attn": a.attn, "fps": FPS, "frame_source": "sealed 8 fps causal frame cache index 4k+2 (window middle), "
                                                     "bicubic long-side 384 + black pad (vendor ffmpeg_once)",
        "eos_threshold": a.eos_threshold, "eos_threshold_source": "demo/inference.py LiveInfer default",
        "decoding": {"greedy": True, "max_new_tokens": a.max_new_tokens,
                     "sentence_stop": False, "vendor": "fast_greedy_generate",
                     "template_marker_stop": TEMPLATE_MARKER.pattern,
                     "template_marker_rule": ("decoding stops at the first self-generated chat-template role "
                                              "header (`\\nAssistant:` / `\\nUser:`); the text before it is the "
                                              "turn, an empty turn is silence; nothing else is truncated")},
        "context_law": {"frame_budget": a.frame_budget, "replay_s": a.replay_s,
                        "rule": "reset KV to the system prompt when frames-in-context reach the "
                                "budget, replay the last replay_s seconds with forced ',' (no "
                                "decisions): frames + instruction turn + the window's text turns "
                                "(GT / user); own outputs never; resume"},
        "user_turn": a.user_turn,
        "backchannel": a.backchannel,
        "backchannel_rule": ("a final made only of acknowledgement / filler words WITHOUT question "
                             "intent enters the stream unanswered; any final with question intent (question mark or a "
                             "confirmation / deictic query pattern, has_question_intent) takes the immediate-answer path"),
        "user_turn_rule": ("vendor demo: `]\\nUser: q\\nAssistant:` answered right after the frame"
                           if a.user_turn == "answer" else
                           "vendor training pattern: `]\\nUser: q\\n[` then the streaming-EOS head decides"),
        "instruction_slot": a.instruction_slot,
        "opening_user_line": (OPENING_USER_LINE if (a.instruction_slot == "system" and a.opening) else None),
        "sys_prompt": system_prompt,
        "instruction_turn": instruction,
        "sys_prompt_source": ("arguments_live.py system_prompt verbatim + role + knowledge pack + "
                              "prompt.DELIVERY_RULES + evidence sentence + EVENT NOTES"
                              if a.instruction_slot == "system" else
                              "arguments_live.py system_prompt verbatim ONLY; role + knowledge pack + "
                              "prompt.DELIVERY_RULES + evidence sentence + EVENT NOTES"
                              + " as the first user turn after the first frame"),
        "knowledge_pack": pack.meta(),
        "code": code_identity(),
        "prompt_version": f"{PROMPT_VERSION}/{a.instruction_slot}-slot/{a.user_turn}"
                          + "-evidence",
        "prompt_sha256": prompt_sha256(prompt_id),
        "user_input_mode": "asr",
        "asr_streams": resolve_asr_root(a.asr_root),
        "use_gt_context": bool(a.gt_history),
        "time_model": time_model_block(
            SYSTEM, hardware=hardware, backend=f"HF in-process re-implementation of the vendor LiveInfer loop (torch), attn={a.attn}",
            precision="unknown", batch_size=1, max_model_len=f"context reset at {a.frame_budget} frames + silent replay",
            generation_limit=f"{a.max_new_tokens} tokens",
            kv_cache="rolling KV (frames + text turns); own turns cropped after generation under --gt-history",
            concurrency="one process, one session, frames consumed in order at max(capture, gpu_free) (backlog, never dropped)",
            extra={"frame_availability": "frame k = sealed frame cache index 4k+2, exists at k/2 + 0.25 s; ASR finals queued "
                                         "before the first frame captured at/after t_avail; GT rows before the first frame "
                                         "captured after release_t",
                   "decision": "generation start (after replay / injections / the frame forward); t_text_ready = arrival of "
                               "the token completing the first sentence; TTS TTFA + queue on the clock (transport measured-rt/1)"}),
        "history": ({"method": "context_reset",
                     "implementation": "incremental KV equivalent: own generated tokens are "
                                       "cropped out of the KV right after generation (stream "
                                       "continues as if silent); bench instructor utterances are "
                                       "injected as native `]\\nAssistant: ...<|eot_id|>\\n[` turns "
                                       "before the first frame captured after release_t (frame_for_release; "
                                       "gt_release deadline law: release_t = max(t1, D), so the first "
                                       "decision that sees a row is strictly later than its release); "
                                       "user turns stay, their answers "
                                       "are cropped; context resets keep the law (replay is silent)",
                     "gt_source": "bench data/<dataset>/<sid>/utterances.jsonl (instructor rows only; "
                                  "user side = ASR finals)",
                     "release_law": GR.RELEASE_LAW, "release_protocol_version": GR.PROTOCOL_VERSION}
                    if a.gt_history else {"method": "closed_loop"}),
        "timestamp_semantics": ("measured-rt/1: t_decision = generation start on the GPU clock (frame forward, "
                                "replay and injections booked before it); t_text_ready = arrival of the "
                                "sentence-completing token; t_audible = playback start after the TTS clock "
                                "(transport measured-rt/1); every row carries the full trace in `timing`"),
    }
    ok = 0
    for i, s in enumerate(sessions):
        out_dir = Path(a.out_root) / s.task / s.sid
        pack, (system_prompt, instruction), prompt_id = packs[s.sid], prompts[s.sid], prompt_ids[s.sid]
        tag = f"[{SYSTEM}] [{i+1}/{len(sessions)}] {s.task}/{s.sid}"
        with nullcontext() if a.dry_run else session_lock(out_dir):
            if not a.dry_run:
                bind_run(out_dir, system=SYSTEM, args=a, task=s.task, sid=s.sid,
                         session=s.session, prompt=prompt_id, pack=pack, hardware=hardware,
                         extra={"model": identity})
                if (out_dir / ".done").exists():
                    print(f"{tag} already done")
                    continue
            try:
                print(f"{tag} start ({s.duration_s:.1f}s video)", flush=True)
                if a.dry_run:
                    n_gt = sum(len(v) for v in instructor_turns_by_frame(s.session).values())
                    print(f"{tag} DRY-RUN frames~{int(s.duration_s * FPS)} gt_instr={n_gt}")
                    ok += 1
                    continue
                if model is None:
                    t0 = time.time()
                    model, tokenizer = load_model(a.ckpt, a.llama, a.attn, a.device, a.dtype)
                    run_config["time_model"]["precision"] = str(model.dtype)
                    print(f"[{SYSTEM}] model loaded in {time.time() - t0:.1f}s")
                from fluid.baselines.common.speech_transport import session_speech
                with session_speech(out_dir, a) as speech:
                    stats = run_session(s, out_dir, model, tokenizer, system_prompt, instruction, a, speech)
                extra = {}
                if a.gt_history:
                    utt_p = Path(s.session["files"]["utterances"])
                    extra["gt_source_sha256"] = hashlib.sha256(utt_p.read_bytes()).hexdigest()
                    extra["gt_source_path"] = str(utt_p)
                    _tab = GR.build_release_table(s.session)
                    GR.write_table(_tab, str(out_dir))
                    extra["history"] = {**run_config["history"], **GR.history_meta(_tab)}
                    extra["release_table_sha256"] = _tab["sha256"]
                (out_dir / "run_params.json").write_text(json.dumps(
                    {**run_config, "task": s.task, "task_selector": a.task, "sid": s.sid, "video_source": s.video,
                     "sys_prompt": system_prompt, "instruction_turn": instruction, "knowledge_pack": pack.meta(),
                     "prompt_sha256": prompt_sha256(prompt_id), "stats": stats,
                     **extra}, indent=1, default=str))
                (out_dir / "system_prompt.txt").write_text(prompt_id)
                seal_completion(out_dir)
                (out_dir / ".done").touch()

                print(f"{tag} done in {stats['elapsed_sec']}s: {stats['voiced']} voiced / "
                      f"{stats['silent']} silent of {stats['frames']} frames, user_turns={stats['user_turns']}, "
                      f"resets={stats['resets']}, kv_peak={stats['kv_peak']}, "
                      f"{stats['x_faster_than_realtime']}x RT", flush=True)
                ok += 1
            except Exception:
                import traceback
                if not a.dry_run:
                    (out_dir / "error.log").write_text(traceback.format_exc())
                raise
    print(f"[{SYSTEM}] done: {ok} ok")


if __name__ == "__main__":
    main()
