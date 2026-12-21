"""Content-addressed input contract shared by every inference driver.

Two input modes, never mixed silently:

* **sealed**: `FLUID_INPUT_CONTRACT` names a prepared contract
  (`fluid data prepare-inputs`); every ASR stream, knowledge text and frame cache a
  driver consumes is checked against it. Required for `--run-purpose formal`.
* **UNSEALED_DIAGNOSTIC**: no contract, `FLUID_DIAGNOSTIC_INPUTS=1` set explicitly. The
  knowledge is rendered from the bench file, frames come from `FLUID_FRAMES_ROOT` and the
  ASR stream is the file named on the command line; every artifact of the run is stamped
  `input_mode = UNSEALED_DIAGNOSTIC` (`formal_eligible = False`). Smoke runs only.
"""
from __future__ import annotations

import math
import json
import os
from pathlib import Path

SCHEMA = "fluid-inputs/2"
from fluid.utils.env import INPUT_CONTRACT as CONTRACT_ENV, DIAGNOSTIC_INPUTS as DIAGNOSTIC_ENV
SEALED = "sealed"
UNSEALED = "UNSEALED_DIAGNOSTIC"


from fluid.utils.io import digest, sha256_file as sha_file  # noqa: F401


def diagnostic_inputs() -> bool:
    """Explicit opt-in to unsealed inputs (diagnostics only)."""
    return os.environ.get(DIAGNOSTIC_ENV) == "1"


def input_mode() -> str:
    return SEALED if os.environ.get(CONTRACT_ENV) else UNSEALED


def load_contract(path: str | None = None, *, required: bool = True) -> dict | None:
    """The sealed contract, or None when unsealed diagnostics are explicitly
    allowed and `required` is False. Never falls back to a default tree."""
    path = path or os.environ.get(CONTRACT_ENV)
    if not path:
        if required or not diagnostic_inputs():
            raise RuntimeError(
                f"{CONTRACT_ENV} is required (prepare one with fluid data prepare-inputs); "
                f"for a diagnostic smoke run set {DIAGNOSTIC_ENV}=1 explicitly")
        return None
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != SCHEMA or doc.get("sha256") != digest(doc["inputs"]):
        raise ValueError("invalid input contract or content digest")
    return doc


def check_audio(session):
    """Check the PCM container against its preparation recipe without transcribing it."""
    import wave

    expected = json.loads(Path(session["audio_prep"]).read_text())["duration_s"]
    with wave.open(session["audio_user"], "rb") as wav:
        if ((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000)
                or wav.getnframes() != round(expected * 16000) or not wav.getnframes()):
            raise ValueError("audio format or duration differs from the preparation recipe")
        wav.setpos(wav.getnframes() - 1)
        if len(wav.readframes(1)) != 2:
            raise ValueError("truncated audio")
    return expected


def asr_identity(path, *, wav=None, rows=None) -> dict:
    if rows is None:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or rows[0].get("ev") != "meta":
        raise ValueError(f"ASR meta missing: {path}")
    meta = rows[0]
    finals = [r for r in rows if r.get("ev") == "final"]
    chunks = {r["k"]: r for r in rows if r.get("ev") == "chunk"}
    if wav is not None or "events_sha256" in meta:
        ends = [r["t_audio_end"] for r in chunks.values()]
        if (not chunks or not meta.get("model") or not meta.get("audio_sha256")
                or type(meta.get("audio_dur_s")) not in (int, float)
                or not math.isfinite(meta["audio_dur_s"]) or meta["audio_dur_s"] <= 0
                or any(type(k) is not int for k in chunks)
                or any(b <= a for a, b in zip(ends, ends[1:]))
                or any(r.get("ev") not in {"chunk", "partial", "final", "vad"} for r in rows[1:])
                or list(chunks) != list(range(meta["n_chunks"]))
                or len(chunks) != sum(r.get("ev") == "chunk" for r in rows)
                or len(finals) != meta["n_finals"] or digest(rows[1:]) != meta["events_sha256"]
                or chunks[len(chunks)-1]["t_audio_end"] < meta["audio_dur_s"]):
            raise ValueError(f"truncated or incomplete ASR stream: {path}")
        if wav is not None and sha_file(wav) != meta["audio_sha256"]:
            raise ValueError(f"ASR source audio changed: {wav}")
        for row in rows[1:]:
            if row["ev"] == "final" and (not isinstance(row.get("text"), str) or not row["text"].strip()):
                raise ValueError(f"empty final ASR segment: {path}")
            if row["ev"] in ("partial", "final"):
                chunk = chunks.get(row.get("chunk"))
                if chunk is None or row["t_avail"] != chunk["t_avail"] or row["t_audio_end"] != chunk["t_audio_end"]:
                    raise ValueError(f"ASR timing differs from producing chunk: {path}")
    for row in rows[1:]:
        if any(type(row[k]) not in (int, float) or not math.isfinite(row[k]) or row[k] < 0
               for k in ("t_avail", "t_audio_end") if k in row):
            raise ValueError(f"invalid ASR time: {path}")
        if row.get("ev") in ("partial", "final", "chunk"):
            if float(row["t_avail"]) < float(row["t_audio_end"]) - 1e-6:
                raise ValueError(f"ASR before audio availability: {path}")
        # VAD t_audio is an estimated boundary, not its input watermark:
        # availability is checked against the chunk that produced it.
        if row.get("ev") == "vad":
            chunk = chunks.get(row.get("chunk"))
            if chunk is None or float(row["t_avail"]) < float(chunk["t_audio_end"]) - 1e-6:
                raise ValueError(f"VAD lacks a causal producing chunk: {path}")
    return {"audio_dur_s": meta.get("audio_dur_s"), "audio_sha256": meta.get("audio_sha256"), "stream_sha256": sha_file(path), "final_sha256": digest(finals),
            "n_finals": len(finals), "engine": meta.get("engine"), "model": meta.get("model"),
            "end_silence_s": meta.get("end_silence_s"),
            "lookahead_tokens": meta.get("lookahead_tokens"), "chunk_s": meta.get("chunk_s")}


def verify_asr(path, *, rows=None) -> dict:
    """Identity of one ASR stream. Sealed: must match the contract entry for its
    task/session under the contract's root. Unsealed diagnostic: the identity is
    computed and stamped `input_mode = UNSEALED_DIAGNOSTIC`."""
    doc = load_contract(required=False)
    path = Path(path).resolve()
    if doc is None:
        return dict(asr_identity(path, rows=rows), input_mode=UNSEALED)
    inputs = doc["inputs"]
    root = Path(inputs["asr_root"]).resolve()
    try:
        rel = path.relative_to(root)
    except ValueError:
        raise ValueError("ASR root differs from the input contract") from None
    key = "/".join(rel.parts[:2])
    actual = asr_identity(path, rows=rows)
    if actual != inputs["asr"][key]:
        raise ValueError(f"ASR content/config mismatch: {key}")
    return dict(actual, input_mode=SEALED)


def frame_record(task: str, sid: str) -> dict | None:
    """The contract's frame-cache record for a session, or None when unsealed
    diagnostics are allowed and no sealed cache exists for it."""
    doc = load_contract(required=False)
    if doc is None:
        return None
    rec = doc["inputs"]["frames"].get(f"{task}/{sid}")
    if rec is None:
        if diagnostic_inputs():
            return None
        raise KeyError(f"input contract has no sealed frame cache for {task}/{sid} "
                       f"(fluid data prepare-inputs --frames {task}/{sid}); unsealed frames need "
                       f"{DIAGNOSTIC_ENV}=1")
    return rec


KNOWLEDGE_SCHEMA = "knowledge-canonical/1"
KNOWLEDGE_SCHEMA_RECIPE = "knowledge-recipe/1"   # per-session knowledge (HoloAssist); contract key "<task>/<sid>"


def knowledge_record(doc: dict, task: str, sid: str | None = None) -> tuple[str, dict]:
    """(key, record) of the contract knowledge a session consumes: the per-session
    entry `<task>/<sid>` when the contract seals one, else the task-level entry
    `<task>`. Never both."""
    knowledge = doc["inputs"]["knowledge"]
    if sid is not None and f"{task}/{sid}" in knowledge:
        return f"{task}/{sid}", knowledge[f"{task}/{sid}"]
    if task not in knowledge:
        raise KeyError(f"input contract seals no knowledge for {task}" + (f"/{sid}" if sid else ""))
    return task, knowledge[task]
