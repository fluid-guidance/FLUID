"""Build the media inputs of FLUID-Bench from the WTaG and HoloAssist distributions.

    fluid data prepare-media --wtag-root WTAG_DIR --holoassist-root HOLO_DIR [--root FLUID-Bench]
                             [--sessions T11,R129-25Aug-GraphicsCard] [--jobs 4] [--no-video]
                             [--holoassist-video copy|symlink|hardlink] [--overwrite] [--report OUT.json]

FLUID-Bench distributes no audio and no video. For every session it ships an audio
preparation record (data/<dataset>/<sid>/audio_prep.json: the alignment offset, the target
length and the mute intervals with which the benchmark audio input was made), and this
command turns the recordings obtained from the source datasets, under their own terms,
into the two files a system under test receives:

    data/<dataset>/<sid>/audio_user.wav   the user-only audio: the audio track of the upstream
                                           video decoded at its presentation timestamps, 16 kHz
                                           mono PCM s16, shifted by the record's offset and cut
                                           to its length, with every mute interval set to digital
                                           silence (the instructor's speech removed, user overlap kept)
    data/<dataset>/<sid>/video.mp4        WTaG: the upstream video stream copied without
                                           re-encoding, with audio_user.wav as its AAC track;
                                           HoloAssist: the official pitch-shifted export, unchanged
                                           (byte-identical to the paper's file)

WTAG_DIR holds the session folders of the WTaG audio-video distribution
(WTAG_DIR/<sid>/Video/Video.mpeg); HOLO_DIR holds the HoloAssist video folders
(HOLO_DIR/<sid>/Export_py/Video_pitchshift.mp4). Either root may be omitted. Needs ffmpeg and
ffprobe on PATH.

The paper's audio files additionally went through a speech-enhancement chain that is not
part of the release: a built audio_user.wav carries the same speech, silenced in the same
intervals, on the same time base, but is not byte-identical to the paper's file (the
manifest records the paper's digest, `paper_audio_sha256`, for reference). A built
HoloAssist video.mp4 must equal the paper's file (`paper_video_sha256`); a built WTaG
video.mp4 differs because its audio track is the freshly built audio.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed

from fluid.data import loader
from fluid.data.input_contract import sha_file

FFMPEG = ["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error"]
SAMPLE_RATE = 16000
WTAG_UPSTREAM = "{session_id}/Video/Video.mpeg"
HOLO_UPSTREAM = "{session_id}/Export_py/Video_pitchshift.mp4"
# the audio track is decoded at its presentation timestamps (gaps in the recording become
# silence: aresample=async with hard compensation), so that it sits on the video's time base
EXTRACT_FILTER = f"aresample=async={SAMPLE_RATE}:first_pts=0"


def run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(" ".join(cmd[:3]) + " ...: " + r.stderr.strip()[-800:])
    return r.stdout


def extract_track(src_video: str, out_wav: str) -> None:
    """The upstream audio track decoded at its presentation timestamps, 16 kHz mono PCM s16."""
    run(FFMPEG + ["-i", src_video, "-vn", "-af", EXTRACT_FILTER, "-ac", "1", "-ar", str(SAMPLE_RATE),
                  "-c:a", "pcm_s16le", "-f", "wav", out_wav])


def read_pcm(path: str) -> bytes:
    with wave.open(path, "rb") as w:
        prm = w.getparams()
        if (prm.nchannels, prm.sampwidth, prm.framerate) != (1, 2, SAMPLE_RATE):
            raise RuntimeError(f"unexpected audio format {prm} (expected 16 kHz mono s16)")
        return w.readframes(prm.nframes)


def write_pcm(path: str, pcm: bytes) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)


def shape_audio(pcm: bytes, prep: dict) -> tuple[bytes, int]:
    """Apply an audio preparation record to a decoded 16 kHz mono s16 track: shift by
    `offset_s` (positive: silence prepended; negative: leading samples dropped), cut or
    zero-pad to `duration_s`, set every mute interval ([start, end) in seconds from frame 0)
    to digital silence. Returns (pcm, muted samples)."""
    if int(prep.get("sample_rate", SAMPLE_RATE)) != SAMPLE_RATE:
        raise ValueError(f"audio_prep sample_rate {prep.get('sample_rate')} != {SAMPLE_RATE}")
    buf = bytearray(pcm)
    shift = int(round(float(prep["offset_s"]) * SAMPLE_RATE))
    if shift > 0:
        buf[0:0] = bytes(2 * shift)
    elif shift < 0:
        del buf[:2 * (-shift)]
    n = int(round(float(prep["duration_s"]) * SAMPLE_RATE))
    if len(buf) < 2 * n:
        buf.extend(bytes(2 * n - len(buf)))
    del buf[2 * n:]
    muted = 0
    for a, b in prep["mute_intervals"]:
        i0, i1 = max(0, int(a * SAMPLE_RATE)), min(n, int(b * SAMPLE_RATE))
        if i1 > i0:
            buf[2 * i0:2 * i1] = bytes(2 * (i1 - i0))
            muted += i1 - i0
    return bytes(buf), muted


def build_audio(src_video: str, prep: dict, out: str) -> tuple[float, float]:
    """audio_user.wav from the upstream audio track and the session's preparation record.
    Returns (duration_s, muted_s)."""
    tmp = out + ".extract.wav"
    try:
        extract_track(src_video, tmp)
        pcm, muted = shape_audio(read_pcm(tmp), prep)
        write_pcm(out, pcm)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return len(pcm) / 2 / SAMPLE_RATE, muted / SAMPLE_RATE


def mux_video(src_video: str, audio_wav: str, out: str) -> None:
    """Upstream video stream (copied, not re-encoded) + audio_user.wav as an AAC track."""
    run(FFMPEG + ["-i", src_video, "-i", audio_wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                  "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out])


def video_duration(path: str) -> float:
    """Container duration in seconds (ffprobe), the figure the manifest records."""
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path])
    return round(float(json.loads(out)["format"]["duration"]), 3)


def place(src: str, dst: str, mode: str) -> None:
    if os.path.lexists(dst):
        os.remove(dst)
    if mode == "copy":
        shutil.copyfile(src, dst)
    elif mode == "symlink":
        os.symlink(os.path.abspath(src), dst)
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        raise ValueError(mode)


def prepare_session(sess: dict, roots: dict, patterns: dict, holo_video_mode: str, overwrite: bool,
                    no_video: bool, dry_run: bool) -> dict:
    ds, sid = sess["dataset"], sess["sid"]
    med = sess["media"]
    rec = {"session_id": sid, "dataset": ds, "status": "ok"}
    root = roots.get(ds)
    if not root:
        rec["status"] = f"skipped (no --{ds}-root)"
        return rec
    # the folder name inside the source dataset's download (manifest media.upstream_video); it equals the
    # session id except for one HoloAssist video whose upstream name contains a space
    upstream_id = med["upstream_video"].split("/")[0]
    src = os.path.join(root, patterns[ds].format(session_id=upstream_id))
    rec["upstream_video"] = src
    if not os.path.exists(src):
        rec["status"] = "missing upstream video"
        return rec
    audio_out, video_out = sess["audio_user"], sess["video"]
    if not overwrite and os.path.exists(audio_out) and (no_video or os.path.exists(video_out)):
        rec["status"] = "exists (use --overwrite)"
        return rec
    if dry_run:
        rec["status"] = "dry-run"
        return rec
    os.makedirs(os.path.dirname(audio_out), exist_ok=True)
    prep = loader.load_audio_prep(sess)
    if overwrite or not os.path.exists(audio_out):
        dur, muted_s = build_audio(src, prep, audio_out)
        rec["audio"] = {"path": audio_out, "sha256": sha_file(audio_out), "duration_s": round(dur, 3),
                        "muted_s": round(muted_s, 3), "n_intervals": len(prep["mute_intervals"])}
        rec["audio"]["matches_paper"] = rec["audio"]["sha256"] == med.get("paper_audio_sha256")
    if no_video:
        return rec
    if ds == "wtag":
        mux_video(src, audio_out, video_out)
    else:
        place(src, video_out, holo_video_mode)
    digest = sha_file(video_out)
    rec["video"] = {"path": video_out, "sha256": digest, "matches_paper": digest == med["paper_video_sha256"],
                    "duration_s": video_duration(video_out)}
    if ds == "holoassist" and not rec["video"]["matches_paper"]:
        rec["status"] = "error: video.mp4 does not match the paper's file (the official Video_pitchshift.mp4 export)"
    elif abs(rec["video"]["duration_s"] - med["paper_video_duration_s"]) > 0.1:
        rec["status"] = f"error: video.mp4 duration {rec['video']['duration_s']} s != paper {med['paper_video_duration_s']} s"
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fluid data prepare-media", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="FLUID-Bench directory (default $FLUID_BENCH_ROOT)")
    ap.add_argument("--wtag-root", default=None, help="directory holding the WTaG session folders (<sid>/Video/Video.mpeg)")
    ap.add_argument("--holoassist-root", default=None,
                    help="directory holding the HoloAssist video folders (<sid>/Export_py/Video_pitchshift.mp4)")
    ap.add_argument("--wtag-video", default=WTAG_UPSTREAM, help="upstream WTaG video path relative to --wtag-root")
    ap.add_argument("--holoassist-video-path", default=HOLO_UPSTREAM,
                    help="upstream HoloAssist video path relative to --holoassist-root")
    ap.add_argument("--holoassist-video", default="copy", choices=("copy", "symlink", "hardlink"),
                    help="how to place the unchanged HoloAssist video (default copy)")
    ap.add_argument("--no-video", action="store_true", help="build audio_user.wav only")
    ap.add_argument("--sessions", default=None, help="comma-separated session ids (default: every session of the given roots)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", default=None, help="write the per-session report as JSON")
    a = ap.parse_args(argv)
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            print(f"{tool} not found on PATH", file=sys.stderr)
            return 2
    bench = os.path.abspath(a.root or loader.bench_root())
    roots = {"wtag": a.wtag_root, "holoassist": a.holoassist_root}
    patterns = {"wtag": a.wtag_video, "holoassist": a.holoassist_video_path}
    rows = loader.sessions(split=None, bench=bench)
    if a.sessions:
        want = set(a.sessions.split(","))
        rows = [r for r in rows if r["sid"] in want]
        missing = want - {r["sid"] for r in rows}
        if missing:
            print(f"unknown session ids: {sorted(missing)}", file=sys.stderr)
            return 2
    results = []
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        futs = {ex.submit(prepare_session, r, roots, patterns, a.holoassist_video, a.overwrite, a.no_video, a.dry_run): r
                for r in rows}
        for f in as_completed(futs):
            r = futs[f]
            try:
                rec = f.result()
            except Exception as e:  # noqa: BLE001
                rec = {"session_id": r["sid"], "dataset": r["dataset"], "status": f"error: {e}"}
            results.append(rec)
            flags = []
            if "audio" in rec:
                flags.append(f"audio {rec['audio']['duration_s']} s, {rec['audio']['muted_s']} s muted")
            if "video" in rec:
                flags.append("video=paper" if rec["video"]["matches_paper"] else "video=built")
            print(f"{rec['dataset']}/{rec['session_id']}: {rec['status']}" + (" (" + "; ".join(flags) + ")" if flags else ""),
                  flush=True)
    results.sort(key=lambda x: (x["dataset"], x["session_id"]))
    ok = sum(r["status"] == "ok" for r in results)
    errors = [r for r in results if r["status"].startswith("error")]
    print(f"\n{ok} sessions prepared, {len(errors)} errors, {len(results) - ok - len(errors)} skipped")
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump({"bench": bench, "sessions": results}, f, indent=1)
        print(f"report written to {a.report}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
