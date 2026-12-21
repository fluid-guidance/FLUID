#!/usr/bin/env python3
"""Causal streaming ASR pass (Nemotron-Speech-Streaming-En-0.6B, cache-aware
FastConformer-RNNT, transformers>=5.13) over one session's user-only audio.

The systems' user-language input is the output of THIS pass, never the GT
transcript. The pass is strictly causal by
construction — the model consumes the wav as fixed-size chunks in order, the
encoder keeps only left context (cache) plus the chunk's own lookahead, and
every token is stamped with the chunk whose arrival made it decodable. The
chunk's real compute wall-clock is recorded so replay can inject it
(t_avail = t_audio_end + compute), the same discipline every system follows
to its model calls.

Output: <out>/asr_stream.jsonl, one event per line:
  meta    {model, lookahead_tokens, chunk_s, first_chunk_s, device, ...}
  chunk   {k, t_audio_start, t_audio_end, compute_ms, t_avail, n_tok_new,
           tokens_new: [{id, text, frame, t_frame}]}
  vad     {t_audio, t_avail, kind: onset|offset}          (Silero, causal aux)
  partial {utt, t_audio_end, t_avail, text, n_tok}        (new tokens in utt)
  final   {utt, t_onset_audio, t_offset_audio, t_avail, text, n_tok,
           endpoint_rule}
Segmentation (policy heuristic, declared): an utterance opens at the first
token after silence and closes when no token has been emitted for
END_SILENCE_S of audio — decided at the chunk boundary that first satisfies
it (so the final's t_audio_end is that chunk's end). No forced splits.

Run on a GPU (extras: fluid[asr]):
  fluid speech asr-stream --wav <audio_user.wav> --out <dir> [--lookahead 6]
      [--model-dir <hf snapshot dir>] [--lang en-US]
`--model-dir` defaults to NEMOTRON_ASR_DIR (nemotron-speech-streaming-en-0.6b);
`--lang` (default None) passes `language=<lang>` to the processor for prompt-
conditioned checkpoints (nemotron-3.5-asr-streaming-0.6b: "en-US"/"auto"...);
with the default (None) no language kwarg is passed and the en-0.6b invocation
is unchanged. `--force-lookahead` lets a right context the checkpoint's
processor config does not list (e.g. 3 for en-0.6b, trained on 0/1/6/13) be
used anyway; the meta row records `lookahead_supported_by_checkpoint`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

MODEL_DIR = os.environ.get("NEMOTRON_ASR_DIR")   # HF snapshot dir of nvidia/nemotron-speech-streaming-en-0.6b (required)
SR = 16000
END_SILENCE_S = 0.55      # policy: utterance closes after this much token-free audio
MIN_TOKENS_FINAL = 1


class ChunkTapStreamer:
    """BaseStreamer that records which chunk each generated step belongs to.
    generate() calls put() BEFORE it pulls the next chunk, so the counter
    read here is the chunk whose frames produced the token."""

    def __init__(self, counter):
        self.counter = counter          # list[int]: [current_chunk_idx]
        self.steps = []                 # (chunk_idx, token_id)

    def put(self, value):
        ids = value.reshape(-1).tolist() if hasattr(value, "reshape") else list(value)
        k = self.counter[0]
        for i in ids:
            self.steps.append((k, int(i)))

    def end(self):
        pass


def run(wav_path: str, out_dir: str, lookahead: int, device: str,
        model_dir: str = MODEL_DIR, lang: str | None = None,
        force_lookahead: bool = False,
        end_silence: float = END_SILENCE_S) -> dict:
    import soundfile as sf
    import torch
    from transformers import AutoModelForRNNT, AutoProcessor
    os.makedirs(out_dir, exist_ok=True)
    proc_kwargs = {} if lang is None else {"language": lang}
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == SR, f"expected {SR} Hz, got {sr}"
    dur_s = len(audio) / SR

    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForRNNT.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
    supported = list(processor.supported_num_lookahead_tokens)
    lookahead_supported = lookahead in supported
    if not lookahead_supported:
        if not force_lookahead:
            raise SystemExit(f"lookahead {lookahead} not in checkpoint-supported {supported}; "
                             "pass --force-lookahead to run it anyway (off-checkpoint right context)")
        processor.supported_num_lookahead_tokens = sorted(set(supported + [lookahead]), reverse=True)
    processor.set_num_lookahead_tokens(lookahead)
    n_first = processor.num_samples_first_audio_chunk
    n_per = processor.num_samples_per_audio_chunk
    hop = processor.feature_extractor.hop_length
    n_fft = processor.feature_extractor.n_fft
    mel_first = processor.num_mel_frames_first_audio_chunk
    mel_per = processor.num_mel_frames_per_audio_chunk
    frame_ms = processor._encoder_frame_ms

    # pad the tail with silence so the last speech gets its lookahead + an
    # endpoint decision; the padding is beyond the session end and is marked.
    pad = np.zeros(int(SR * (end_silence + 2.0)), dtype=np.float32)
    x = np.concatenate([audio, pad])

    # --- causal Silero VAD (aux onset/offset evidence), same chunk clock ----
    vad_events = []
    try:
        from silero_vad import load_silero_vad, VADIterator
        vad_model = load_silero_vad()
        vad_it = VADIterator(vad_model, threshold=0.3, sampling_rate=SR,
                             min_silence_duration_ms=300, speech_pad_ms=30)
        vad_ok = True
    except Exception as e:  # noqa: BLE001
        vad_ok = False
        vad_events.append({"error": repr(e)})

    # --- chunk generator with arrival/compute instrumentation -------------
    counter = [0]
    chunks_meta = []            # per chunk: t_audio_start/end, t_entry (wall)
    t_wall0 = time.perf_counter()

    def vad_feed(a: int, b: int, k: int):
        if not vad_ok:
            return
        seg = x[a:b]
        for j in range(0, len(seg) - 511, 512):
            w = torch.from_numpy(seg[j:j + 512])
            r = vad_it(w, return_seconds=False)
            if r:
                for kind, smp in r.items():
                    vad_events.append({"kind": "onset" if kind == "start" else "offset",
                                       "t_audio": round(smp / SR, 3), "chunk": k})

    first = processor(x[:n_first], sampling_rate=SR, is_streaming=True,
                      is_first_audio_chunk=True, return_tensors="pt", **proc_kwargs)
    first = first.to(device)
    chunks_meta.append({"k": 0, "t_audio_start": 0.0, "t_audio_end": n_first / SR,
                        "t_entry": time.perf_counter() - t_wall0})
    vad_feed(0, n_first, 0)

    def gen():
        yield first.input_features[:, :mel_first, :]
        mel_idx = mel_first
        start = mel_idx * hop - n_fft // 2
        k = 0
        while (end := start + n_per) < x.shape[0]:
            k += 1
            counter[0] = k
            chunks_meta.append({"k": k, "t_audio_start": max(0.0, start / SR),
                                "t_audio_end": end / SR,
                                "t_entry": time.perf_counter() - t_wall0})
            feats = processor(x[start:end], sampling_rate=SR, is_streaming=True,
                              is_first_audio_chunk=False, return_tensors="pt", **proc_kwargs)
            vad_feed(max(0, start), end, k)
            yield feats.input_features.to(device)
            mel_idx += mel_per
            start = mel_idx * hop - n_fft // 2
        chunks_meta.append({"k": k + 1, "t_audio_start": None, "t_audio_end": None,
                            "t_entry": time.perf_counter() - t_wall0, "exhausted": True})

    tap = ChunkTapStreamer(counter)
    gen_kwargs = {k_: v for k_, v in first.items()
                  if k_ not in ("num_lookahead_tokens",)}
    gen_kwargs["input_features"] = gen()          # generator replaces the tensor
    with torch.inference_mode():
        out = model.generate(**gen_kwargs, streamer=tap,
                             num_lookahead_tokens=lookahead,
                             return_dict_in_generate=True)
    t_wall_total = time.perf_counter() - t_wall0
    seq = out.sequences[0].tolist()
    durs = out.durations[0].tolist() if out.durations is not None else None
    blank = model.config.blank_token_id
    tok = processor.tokenizer

    # token -> (chunk, frame). sequences includes the decoder start token at
    # position 0 (durations prepended with 0 for it); streamer steps exclude
    # it. Align from the tail: the last len(steps) sequence entries are the
    # generated steps.
    steps = tap.steps
    gen_ids = seq[len(seq) - len(steps):]
    assert all(a == b for (_, a), b in zip(steps, gen_ids)), "streamer/sequence mismatch"
    frames = []
    if durs is not None:
        d = durs[len(durs) - len(steps):]
        f = 0
        for adv in d:
            frames.append(f)
            f += int(adv)
    tokens = []
    for i, (k, tid) in enumerate(steps):
        if tid == blank:
            continue
        tokens.append({"id": tid, "text": tok.decode([tid]), "chunk": k,
                       "frame": frames[i] if frames else None,
                       "t_frame": round(frames[i] * frame_ms / 1000.0, 3) if frames else None})

    # --- per-chunk compute + availability -------------------------------
    by_chunk = {}
    for t in tokens:
        by_chunk.setdefault(t["chunk"], []).append(t)
    chunk_rows = []
    for i, cm in enumerate(chunks_meta):
        if cm.get("exhausted"):
            break
        nxt = chunks_meta[i + 1]["t_entry"] if i + 1 < len(chunks_meta) else t_wall_total
        compute_ms = (nxt - cm["t_entry"]) * 1000.0
        cm["compute_ms"] = round(compute_ms, 1)
        cm["t_avail"] = round(cm["t_audio_end"] + compute_ms / 1000.0, 3)
        chunk_rows.append(cm)

    # --- utterance segmentation (causal, chunk-boundary decisions) --------
    events = []
    vad_by_chunk = {}
    for v in vad_events:
        if "chunk" in v:
            vad_by_chunk.setdefault(v["chunk"], []).append(v)
    utt_id, cur, last_tok_t = 0, None, None
    for cm in chunk_rows:
        k = cm["k"]
        for v in vad_by_chunk.get(k, []):
            events.append({"ev": "vad", "kind": v["kind"], "t_audio": v["t_audio"],
                           "t_avail": cm["t_avail"], "chunk": k})
        new = by_chunk.get(k, [])
        row = {"ev": "chunk", "k": k, "t_audio_start": round(cm["t_audio_start"], 3),
               "t_audio_end": round(cm["t_audio_end"], 3), "compute_ms": cm["compute_ms"],
               "t_avail": cm["t_avail"], "n_tok_new": len(new),
               "tokens_new": [{"id": t["id"], "text": t["text"], "frame": t["frame"],
                               "t_frame": t["t_frame"]} for t in new],
               "beyond_session_end": cm["t_audio_end"] > dur_s + 1e-6}
        events.append(row)
        if new:
            if cur is None:
                utt_id += 1
                first_t = new[0]["t_frame"] if new[0]["t_frame"] is not None else cm["t_audio_start"]
                cur = {"utt": utt_id, "tokens": [], "t_onset_audio": round(first_t, 3),
                       "t_onset_avail": cm["t_avail"]}
            cur["tokens"].extend(new)
            last_tok_t = (new[-1]["t_frame"] if new[-1]["t_frame"] is not None
                          else cm["t_audio_end"])
            text = tok.decode([t["id"] for t in cur["tokens"]]).strip()
            events.append({"ev": "partial", "utt": cur["utt"], "t_audio_end": row["t_audio_end"],
                           "t_avail": cm["t_avail"], "text": text, "n_tok": len(cur["tokens"]),
                           "t_onset_audio": cur["t_onset_audio"], "chunk": k})
        elif cur is not None and last_tok_t is not None and \
                cm["t_audio_end"] - last_tok_t >= end_silence:
            text = tok.decode([t["id"] for t in cur["tokens"]]).strip()
            if len(cur["tokens"]) >= MIN_TOKENS_FINAL and text:
                events.append({"ev": "final", "utt": cur["utt"],
                               "t_onset_audio": cur["t_onset_audio"],
                               "t_offset_audio": round(last_tok_t, 3),
                               "t_audio_end": row["t_audio_end"], "t_avail": cm["t_avail"],
                               "text": text, "n_tok": len(cur["tokens"]), "chunk": k,
                               "endpoint_rule": f"no_token_for_{end_silence}s"})
            cur = None
    if cur is not None:      # stream ended mid-utterance (padding should prevent this)
        text = tok.decode([t["id"] for t in cur["tokens"]]).strip()
        events.append({"ev": "final", "utt": cur["utt"], "t_onset_audio": cur["t_onset_audio"],
                       "t_offset_audio": round(last_tok_t, 3), "t_audio_end": round(chunk_rows[-1]["t_audio_end"], 3),
                       "t_avail": chunk_rows[-1]["t_avail"], "text": text, "n_tok": len(cur["tokens"]),
                       "chunk": chunk_rows[-1]["k"], "endpoint_rule": "stream_end"})

    prompt_ids = first.get("prompt_ids", None)
    meta = {"ev": "meta", "model": "nvidia/" + os.path.basename(os.path.normpath(model_dir)),
            "model_dir": model_dir, "lang": lang,
            "prompt_id": (int(prompt_ids.reshape(-1)[0]) if prompt_ids is not None else None),
            "lookahead_tokens": lookahead,
            "lookahead_supported_by_checkpoint": lookahead_supported,
            "checkpoint_supported_lookaheads": supported,
            "streaming_latency_ms": processor.streaming_latency_ms,
            "chunk_s": round(n_per / SR, 4), "first_chunk_s": round(n_first / SR, 4),
            "encoder_frame_ms": frame_ms, "device": device,
            "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
            "wav": os.path.abspath(wav_path), "audio_dur_s": round(dur_s, 3),
            "tail_pad_s": round(len(pad) / SR, 3), "end_silence_s": end_silence,
            "vad": ("silero-vad thr .3 min_sil 300ms (aux evidence only)" if vad_ok
                    else "unavailable"), "decode": "greedy RNNT (model default)",
            "n_chunks": len(chunk_rows), "n_tokens": len(tokens),
            "wall_total_s": round(t_wall_total, 2),
            "rtf": round(t_wall_total / dur_s, 4),
            "compute_ms_p50": round(float(np.median([c["compute_ms"] for c in chunk_rows])), 1),
            "compute_ms_p95": round(float(np.percentile([c["compute_ms"] for c in chunk_rows], 95)), 1),
            "n_utts": utt_id, "transformers": __import__("transformers").__version__,
            "torch": torch.__version__}
    from fluid.data.input_contract import digest, sha_file
    from fluid.utils.io import write_jsonl_atomic
    meta.update(audio_sha256=sha_file(wav_path), events_sha256=digest(events),
                n_finals=sum(e["ev"] == "final" for e in events))
    if not chunk_rows or chunk_rows[-1]["t_audio_end"] + .001 < dur_s:
        raise ValueError("ASR did not cover the input")
    write_jsonl_atomic(os.path.join(out_dir, "asr_stream.jsonl"), [meta, *events])
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fluid speech asr-stream", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lookahead", type=int, default=6,
                    help="right context in 80ms frames (en-0.6b: 0|1|6|13; 3.5: 0|3|6|13)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--model-dir", default=MODEL_DIR,
                    help="HF snapshot dir of a Nemotron cache-aware streaming RNNT checkpoint")
    ap.add_argument("--lang", default=None,
                    help="language prompt for prompt-conditioned checkpoints (e.g. en-US, auto); "
                         "default None = no language kwarg (en-0.6b behaviour)")
    ap.add_argument("--force-lookahead", action="store_true",
                    help="allow a lookahead the checkpoint's processor config does not list")
    ap.add_argument("--end-silence", type=float, default=END_SILENCE_S,
                    help="token-free audio (s) that closes an utterance "
                         "(endpoint rule; registered config = 0.55)")
    a = ap.parse_args(argv)
    if not a.model_dir:
        ap.error("--model-dir (or $NEMOTRON_ASR_DIR) must point to the Nemotron streaming ASR snapshot")
    if not a.device:
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = run(a.wav, a.out, a.lookahead, a.device, model_dir=a.model_dir, lang=a.lang,
               force_lookahead=a.force_lookahead, end_silence=a.end_silence)
    print(json.dumps({k: v for k, v in meta.items() if k != "ev"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
