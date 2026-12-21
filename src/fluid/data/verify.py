"""Check a FLUID-Bench root: the release checksums, the files every session needs, and
the locally built media inputs.

    fluid data verify [--root DIR] [--checksums] [--media] [--dataset wtag|holoassist]

--checksums   every file listed in CHECKSUMS.sha256 is present and unchanged
--media       the built inputs of every session (`fluid data prepare-media`): audio_user.wav
              is 16 kHz mono s16, exactly as long as audio_prep.json says and silent inside
              every mute interval; video.mp4 is present, and a HoloAssist video.mp4 equals the
              paper's file (a WTaG video.mp4 carries the locally built audio and differs)
Exit status 0 when nothing is missing, malformed or changed.
"""
from __future__ import annotations

import argparse
import os
import sys
import wave

from fluid.data import loader
from fluid.data.input_contract import sha_file

SAMPLE_RATE = 16000


def check_files(bench: str, dataset: str | None) -> list[str]:
    problems = []
    for s in loader.sessions(dataset=dataset, split=None, bench=bench):
        for key, p in s["files"].items():
            if not os.path.exists(p):
                problems.append(f"{s['dataset']}/{s['sid']}: missing {key} ({os.path.relpath(p, bench)})")
    return problems


def check_checksums(bench: str) -> tuple[int, list[str]]:
    p = os.path.join(bench, "CHECKSUMS.sha256")
    if not os.path.exists(p):
        return 0, ["CHECKSUMS.sha256 missing"]
    problems, n = [], 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            want, rel = line.split(None, 1)
            rel = rel.lstrip("*")
            fp = os.path.join(bench, rel)
            n += 1
            if not os.path.exists(fp):
                problems.append(f"missing: {rel}")
            elif sha_file(fp) != want:
                problems.append(f"changed: {rel}")
    return n, problems


def check_audio(sess: dict) -> str | None:
    """None when the built audio_user.wav is well-formed: 16 kHz mono s16, exactly the length
    of audio_prep.json, digital silence inside every mute interval; else the problem."""
    try:
        with wave.open(sess["audio_user"], "rb") as w:
            prm = w.getparams()
            if (prm.nchannels, prm.sampwidth, prm.framerate) != (1, 2, SAMPLE_RATE):
                return "audio_user.wav is not 16 kHz mono s16"
            data = w.readframes(prm.nframes)
    except Exception as e:  # noqa: BLE001
        return f"audio_user.wav unreadable ({e})"
    prep = loader.load_audio_prep(sess)
    want = int(round(float(prep["duration_s"]) * SAMPLE_RATE))
    if prm.nframes != want:
        return f"audio_user.wav has {prm.nframes} frames, audio_prep.json says {want}"
    bad = 0
    for a, e in prep["mute_intervals"]:
        i0, i1 = max(0, int(a * SAMPLE_RATE)), min(prm.nframes, int(e * SAMPLE_RATE))
        if i1 > i0 and any(data[2 * i0:2 * i1]):
            bad += 1
    return f"audio_user.wav is not silent in {bad} mute intervals" if bad else None


def check_media(bench: str, dataset: str | None) -> tuple[dict, list[str]]:
    counts = {"audio_built": 0, "audio_valid": 0, "audio_missing": 0, "video_built": 0, "video_missing": 0,
              "video_paper_identical": 0}
    problems = []
    for s in loader.sessions(dataset=dataset, split=None, bench=bench):
        where = f"{s['dataset']}/{s['sid']}"
        if os.path.exists(s["audio_user"]):
            counts["audio_built"] += 1
            problem = check_audio(s)
            if problem:
                problems.append(f"{where}: {problem}")
            else:
                counts["audio_valid"] += 1
        else:
            counts["audio_missing"] += 1
            problems.append(f"{where}: audio_user.wav not built")
        if os.path.exists(s["video"]):
            counts["video_built"] += 1
            same = sha_file(s["video"]) == s["media"]["paper_video_sha256"]
            counts["video_paper_identical"] += same
            if s["dataset"] == "holoassist" and not same:
                problems.append(f"{where}: video.mp4 differs from the official HoloAssist export")
        else:
            counts["video_missing"] += 1
            problems.append(f"{where}: video.mp4 not built")
    return counts, problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fluid data verify", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="FLUID-Bench directory (default $FLUID_BENCH_ROOT)")
    ap.add_argument("--dataset", default=None, choices=(None, *loader.DATASETS))
    ap.add_argument("--checksums", action="store_true")
    ap.add_argument("--media", action="store_true")
    a = ap.parse_args(argv)
    bench = os.path.abspath(a.root or loader.bench_root())
    m = loader.load_manifest(bench)
    print(f"{m['name']} {m['version']} at {bench}")
    problems = check_files(bench, a.dataset)
    print(f"session files: {'ok' if not problems else f'{len(problems)} missing'}")
    if a.checksums:
        n, p = check_checksums(bench)
        print(f"checksums: {n} files listed, {len(p)} problems")
        problems += p
    if a.media:
        c, p = check_media(bench, a.dataset)
        print(f"audio_user.wav: built {c['audio_built']}, valid {c['audio_valid']}, missing {c['audio_missing']}; "
              f"video.mp4: built {c['video_built']}, missing {c['video_missing']}, identical to the paper's "
              f"{c['video_paper_identical']}")
        problems += p
    for p in problems[:50]:
        print("  ", p)
    if len(problems) > 50:
        print(f"   ... {len(problems) - 50} more")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
