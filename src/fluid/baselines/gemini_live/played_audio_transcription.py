"""Played-only text of the Gemini Live outputs (MiniCPM-o precedent: a native-audio
system is scored on a transcription of the audio it actually emitted).

The API's `output_audio_transcription` describes the audio the model GENERATED.
For a completed turn that audio is played in full, so the vendor transcript is
the exact played text (`text_source = vendor_output_transcription`). For an
INTERRUPTED turn (native barge-in: the user spoke, playback stopped at that
instant) only a prefix was heard; the vendor transcript covers words that were
still unplayed, and its arrival time is no proxy (transcript deltas run ahead
of 1x playback). The played prefix is on disk (`utts/<rid>.wav`, 24 kHz), so
it is transcribed with the offline ASR the benchmark already uses for audio
evidence (faster-whisper large-v3-turbo, CPU, int8) — `text_source = played_audio_asr`. The vendor text
stays in `text_full`, the recorder's arrival-prefix in `text_arrival_prefix`.
An interrupted fragment in which the ASR finds no words was not heard as
words: its row keeps an empty `text` (never scored; counted as
`played_no_words`, distinct from `untranscribed_spoken` = a completed turn the
vendor did not transcribe).

Runs INSIDE the driver before the completion seal (the products are immutable
afterwards). `--played-text vendor` keeps the arrival-prefix rule (diagnostic).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

ENGINE = "faster-whisper large-v3-turbo (CPU, int8; the benchmark's audio-evidence ASR)"
MODEL_NAME = "large-v3-turbo"


def _model():
    from faster_whisper import WhisperModel
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    return WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")


def transcribe(model, wav: Path) -> tuple[str, list[dict]]:
    segments, info = model.transcribe(str(wav), language="en", beam_size=5, vad_filter=False,
                                      condition_on_previous_text=False)
    segs = [{"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()} for s in segments]
    return " ".join(s["text"] for s in segs if s["text"]).strip(), segs


def apply(out_dir: str | Path, mode: str = "asr") -> dict:
    """Rewrite responses.jsonl in place: `text` of every interrupted row = ASR of the
    played prefix (mode 'asr'); every row records `text_source`. Returns stats."""
    out_dir = Path(out_dir)
    p = out_dir / "responses.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    stats = {"mode": mode, "engine": (ENGINE if mode == "asr" else None), "n_rows": len(rows),
             "n_interrupted": 0, "n_transcribed": 0, "played_no_words": 0, "untranscribed_spoken": 0,
             "wall_s": 0.0}
    model = None
    t0 = time.time()
    for r in rows:
        full = (r.get("text_full") if r.get("text_full") is not None else r.get("text")) or ""
        if not full.strip():
            stats["untranscribed_spoken"] += 1
        if not r.get("interrupted"):
            r["text_source"] = "vendor_output_transcription"
            continue
        stats["n_interrupted"] += 1
        r["text_arrival_prefix"] = r.get("text", "")
        if mode != "asr":
            r["text_source"] = "vendor_transcript_prefix_by_arrival (diagnostic)"
            continue
        wav = out_dir / "utts" / f"{r['response_id']}.wav"
        if not wav.exists():
            raise FileNotFoundError(f"missing interrupted playback: {wav}")
        if model is None:
            model = _model()
        text, segs = transcribe(model, wav)
        r["text"] = text
        r["text_source"] = "played_audio_asr"
        r["played_asr_segments"] = segs
        stats["n_transcribed"] += 1
        if not text:
            stats["played_no_words"] += 1
    stats["wall_s"] = round(time.time() - t0, 1)
    p.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
    return stats
