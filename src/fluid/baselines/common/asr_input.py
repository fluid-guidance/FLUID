"""User-language input for the text baselines: separated user audio → causal
streaming ASR → utterance finals, released to the model at their real
availability time (audio end + ASR compute).

Unified-audio-input protocol: every
system hears the same `audio_user.wav`. Native duplex models take the audio
directly; FLUID takes the ASR partials AND finals; the text baselines
(ProAssist / JoyAI / VideoLLM-online) take the FINALS only — a turn-based model that
cannot perceive the user mid-utterance is measured as such (nothing simulates
partial text for it), and its native input slot (a user message / a tick's
text / a turn's trailing text) is unchanged. The GT transcript never enters
any driver in this mode; it stays evaluator-only.

The ASR stream is the producer-agnostic `asr_stream.jsonl` (schema:
fluid.speech.asr.stream) precomputed per session as a
causal pass (`fluid speech asr-precompute`). Swapping the
ASR engine = pointing `--asr-root` at another precompute tree.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass



@dataclass(frozen=True)
class AsrFinal:
    t_avail: float          # session time at which the final EXISTS (audio end + compute)
    text: str
    utt: int
    t_onset_audio: float
    t_offset_audio: float
    t_audio_end: float      # audio end of the endpoint-deciding chunk (causal bound)


class AsrFinals:
    """Ordered utterance finals of one session's ASR stream."""

    def __init__(self, asr_root: str, task: str, sid: str):
        self.asr_root = os.path.abspath(asr_root)
        self.path = os.path.join(self.asr_root, task, sid, "asr_stream.jsonl")
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"no ASR stream for {task}/{sid} under {self.asr_root} — run "
                "`fluid speech asr-precompute` first)")
        # sealed: identity checked against the input contract; unsealed
        # diagnostics: identity computed and stamped UNSEALED_DIAGNOSTIC
        from fluid.data.input_contract import verify_asr
        from fluid.utils.io import read_jsonl
        rows = read_jsonl(self.path)
        self.contract_identity = verify_asr(self.path, rows=rows)
        self.meta = rows[0] if rows and rows[0].get("ev") == "meta" else {}
        fin = [r for r in rows if r.get("ev") == "final" and (r.get("text") or "").strip()]
        fin.sort(key=lambda r: (float(r["t_avail"]), int(r["utt"])))
        self.finals = [AsrFinal(t_avail=float(r["t_avail"]), text=r["text"].strip(),
                                utt=int(r["utt"]), t_onset_audio=float(r["t_onset_audio"]),
                                t_offset_audio=float(r["t_offset_audio"]),
                                t_audio_end=float(r["t_audio_end"])) for r in fin]
        self.n_partials = sum(1 for r in rows if r.get("ev") == "partial")
        self.sha256 = self.contract_identity["stream_sha256"]

    def provenance(self) -> dict:
        m = self.meta
        return {"mode": "asr", "asr_root": self.asr_root, "stream": self.path,
                "stream_sha256": self.sha256,
                "final_sha256": self.contract_identity["final_sha256"],
                "input_mode": self.contract_identity.get("input_mode"),
                "engine": m.get("engine"), "model": m.get("model"),
                "chunk_s": m.get("chunk_s"), "end_silence_s": m.get("end_silence_s"),
                "lookahead_tokens": m.get("lookahead_tokens"),
                "n_finals": len(self.finals), "n_partials": self.n_partials,
                "release_rule": "utterance FINAL at t_avail = audio end + ASR compute "
                                "(partials never shown to a turn-based model)"}


def resolve_asr_root(arg: str | None) -> str:
    """Explicit launch argument, checked against the sealed contract when one is
    bound; under explicit unsealed diagnostics the explicit argument stands on
    its own. There is no default tree."""
    from fluid.data.input_contract import load_contract
    if not arg:
        raise ValueError("--asr-root must be explicit (no default ASR tree)")
    root = os.path.realpath(arg)
    contract = load_contract(required=False)
    if contract is not None and root != os.path.realpath(contract["inputs"]["asr_root"]):
        raise ValueError("--asr-root differs from the canonical input contract")
    return root


class ExposureLog:
    """Driver-recorded user-text exposure: one row per (release moment,
    text) as the model actually received it. This is the RECORDED input
    release the pipeline needs (release_builder "driver_exposure_log"); the
    release is never reconstructed from a rule."""

    def __init__(self):
        self.rows: list[dict] = []

    def add(self, t_decision: float, final: AsrFinal, slot: str, **extra):
        self.rows.append({"t": round(float(t_decision), 3), "kind": "text_segment",
                          "sched_t": round(final.t_avail, 3), "asr_utt": final.utt,
                          "asr_span": [final.t_onset_audio, final.t_offset_audio],
                          "t_audio_end": final.t_audio_end, "text": final.text,
                          "slot": slot, **extra})

    def write(self, out_dir: str) -> str:
        os.makedirs(out_dir, exist_ok=True)
        p = os.path.join(out_dir, "exposure.jsonl")
        with open(p, "w") as fh:
            for r in self.rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        return p
