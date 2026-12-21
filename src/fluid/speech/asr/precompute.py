"""Causal streaming-ASR precompute over FLUID-Bench: every session's audio input
(audio_user.wav) to <out>/<task>/<sid>/asr_stream.jsonl.
The text baselines consume only final ASR events.

    fluid speech asr-precompute --out <tree> [--split test] [--dataset wtag] [--task coffee] [--sid T11]
        [--lookahead 6] [--model-dir <nemotron snapshot>] [--device cuda]

Runs on a GPU (extras: fluid[asr]). Existing streams must match the input and settings.
"""
from __future__ import annotations

import argparse
import os
import sys

from fluid.data import loader


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fluid speech asr-precompute", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output tree: <out>/<task>/<sid>/asr_stream.jsonl")
    ap.add_argument("--split", default="test", help="manifest split (test | teacher_source | any)")
    ap.add_argument("--dataset", default="wtag", choices=("wtag", "holoassist"))
    ap.add_argument("--task", default=None)
    ap.add_argument("--sid", default=None, help="one session id")
    ap.add_argument("--lookahead", type=int, default=6)
    ap.add_argument("--model-dir", default=os.environ.get("NEMOTRON_ASR_DIR"))
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    if not a.model_dir:
        ap.error("--model-dir (or $NEMOTRON_ASR_DIR) is required")
    from fluid.speech.asr import nemotron
    device = a.device
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = loader.sessions(dataset=a.dataset, split=(None if a.split == "any" else a.split), task=a.task)
    if a.sid:
        rows = [s for s in rows if s["sid"] == a.sid]
    if not rows:
        ap.error("no sessions selected")
    print(f"[asr-precompute] {len(rows)} session(s) dataset={a.dataset} split={a.split} out={a.out} device={device}")
    n_done = n_skip = n_fail = 0
    for s in rows:
        d = os.path.join(a.out, s["task"], s["sid"])
        wav = s["audio_user"]
        stream = os.path.join(d, "asr_stream.jsonl")
        if os.path.exists(stream):
            from fluid.data.input_contract import asr_identity
            rec = asr_identity(stream, wav=wav)
            expected_model = "nvidia/" + os.path.basename(os.path.normpath(a.model_dir))
            if (rec["model"] != expected_model or rec["lookahead_tokens"] != a.lookahead
                    or rec["end_silence_s"] != nemotron.END_SILENCE_S):
                raise ValueError(f"existing stream settings differ: {stream}")
            n_skip += 1
            continue
        if not os.path.exists(wav):
            n_fail += 1
            print(f"FAIL {s['task']}/{s['sid']}: audio_user.wav not built ({wav}; fluid data prepare-media)")
            continue
        try:
            meta = nemotron.run(wav, d, a.lookahead, device, model_dir=a.model_dir)
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            print(f"FAIL {s['task']}/{s['sid']}: {type(e).__name__}: {e}")
            continue
        line = f"done {s['task']}/{s['sid']} finals={meta.get('n_utts')} rtf={meta.get('rtf')}"
        print(line)
        n_done += 1
    print(f"[asr-precompute] done={n_done} skipped={n_skip} failed={n_fail}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
