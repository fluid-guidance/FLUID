"""Prepare and seal the inputs every system under test consumes: the input contract.

    fluid data prepare-inputs --out DIR --dataset wtag|holoassist \\
        --asr-root TREE --expect-lookahead 6 --expect-endpoint 0.55 \\
        [--frames all | --frames coffee/T11 ...] [--frames-root DIR] \\
        [--input-version NAME] [--asr-sessions test|all] [--reuse-frames-from CONTRACT] [--no-contract]

Inputs, per dataset lane:
  knowledge   the task knowledge of every task (WTaG) or session (HoloAssist) read from the
              bench (`knowledge_store.json`) and its rendered text
  asr         the causal streaming-ASR tree (`fluid speech asr-precompute`), one
              asr_stream.jsonl per session, identity-checked against the expected
              lookahead / endpoint
  frames      the causal PTS frame caches decoded from each session's video.mp4 (new
              outputs under --frames-root; never written into the bench)

The contract pins every artifact by sha256; drivers refuse to run under a contract whose
artifacts changed. Runs on a CPU; never launches inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fluid.data import loader
from fluid.data import knowledge_canonical as kc
from fluid.data.input_contract import SCHEMA, asr_identity, check_audio, digest, sha_file


def write_json(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != doc:
            raise ValueError(f"immutable artifact already exists with different content: {path}")
        return
    path.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


# ---------------------------------------------------------------- frames
def video_end(video: Path, horizon: float) -> float:
    """Bound the visual grid by the actual video track, excluding an audio-only tail."""
    import av
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if not stream.duration or not container.duration:
            raise ValueError(f"missing video duration: {video}")
        end = float(((stream.start_time or 0) + stream.duration) * stream.time_base)
        # Container remuxing may move the end by a fraction of a grid interval.
        # Require every full 2 Hz slot's midpoint even if audio continues longer.
        if container.duration / av.time_base < horizon - 1 / 8 or end <= int(horizon * 2) / 2 - .25:
            raise ValueError(f"truncated media: {video} (track {end}, horizon {horizon})")
        return min(end, horizon)


def prepare_frames(video: Path, duration_s: float, out: Path, stop: float | None):
    """Decode `video` into the causal frame cache `out` (causal-frames/1: one 384-px and one
    768-px JPEG per 8-fps grid tick, each carrying the PTS of the source frame it shows)."""
    from PIL import Image
    from fluid.data.frame_provenance import decode_pts
    video = Path(video)
    if stop is not None and not 0 < stop < float("inf"):
        raise ValueError("--frame-stop must be positive and finite")
    end = min(duration_s, stop) if stop is not None else duration_s
    if (out / "frame_manifest.json").exists():
        doc = json.loads((out / "frame_manifest.json").read_text())
        from fluid.data.frame_provenance import FrameManifest
        FrameManifest(out).check_coverage(end)
        if doc["duration_s"] != end or doc["source_sha256"] != sha_file(video):
            raise ValueError("existing frame cache has a different source/duration; use a new root")
        return
    if not video.is_file():
        raise FileNotFoundError(f"{video}: the session video is not built (fluid data prepare-media)")
    out.mkdir(parents=True, exist_ok=True)
    for w in (384, 768):
        (out / f"frames_8fps{('_768' if w == 768 else '')}").mkdir(exist_ok=True)
    rows, prev, prev_pts, tick = [], None, None, 0
    source_ticks = 0

    def save(t):
        """Grid tick t shows the latest source frame with PTS <= t. Before the first decoded
        frame exists there is nothing to show: those ticks carry the FIRST frame and become
        available only at its PTS (available_t = max(t, source_pts); causal by construction)."""
        images = {}
        for w in (384, 768):
            h = max(2, round(prev.height * w / prev.width / 2) * 2)
            folder = "frames_8fps_768" if w == 768 else "frames_8fps"
            path = out / folder / f"f_{len(rows):05d}.jpg"
            prev.resize((w, h), Image.Resampling.BICUBIC).save(path, quality=95)
            images[str(w)] = {"path": str(path.relative_to(out)), "sha256": sha_file(path)}
        rows.append({"index": len(rows), "sample_t": t, "available_t": max(t, prev_pts),
                     "source_pts": prev_pts, "images": images})

    pending: list[int] = []            # grid ticks before the first decoded frame
    for pts, img in decode_pts(video):
        # wait until the next source PTS: only the preceding source image can be
        # selected at grid times strictly earlier than this incoming PTS
        while tick / 8.0 < min(pts, end):
            if prev is None:
                pending.append(tick)
            else:
                save(tick / 8.0)
            tick += 1
        if pts >= end:
            if prev is None:
                raise ValueError(f"{video}: no frame before {end} s")
            break
        if pts >= source_ticks / 2:
            source_ticks += 1
        if prev is None and pending:
            prev, prev_pts = img, pts
            for tk in pending:          # the first frame, available at ITS pts
                save(tk / 8.0)
            pending = []
        prev, prev_pts = img, pts
    # Hold the last image only within the final 8 Hz sample interval.
    if prev is None or end - prev_pts > 1 / 8 + 1e-9:
        raise ValueError(f"{video}: missing video coverage up to {end} s (last PTS {prev_pts})")
    while tick / 8.0 < end:
        save(tick / 8.0)
        tick += 1
    write_json(out / "frame_manifest.json", {"schema": "causal-frames/1", "fps": 8,
               "source_video": str(video), "source_sha256": sha_file(video),
               "sampling": ("grid t = k/8 s shows the latest source frame with PTS <= t (PyAV presentation order); "
                            "available_t = max(t, source_pts): ticks before the first decoded frame show it and "
                            "become available at its PTS; origin is media presentation time"),
               "duration_s": end, "last_pts": prev_pts, "source_ticks_2hz": source_ticks, "frames": rows})


# ---------------------------------------------------------------- knowledge
def prepare_knowledge(dataset: str) -> dict:
    """Seal the knowledge of every task (WTaG) or test session (HoloAssist) of the lane:
    the bench file by sha and its rendered text."""
    manifest = loader.load_manifest()
    per_session = manifest["datasets"][dataset].get("knowledge") == "per_session"
    if per_session:
        items = [(f"{s['task']}/{s['sid']}", s["knowledge_store"], s["task"], s["sid"])
                 for s in sorted(loader.test_sessions(dataset=dataset), key=lambda s: (s["task"], s["sid"]))]
    else:
        items = [(task, loader.task_knowledge_path(task), task, None)
                 for task in sorted(manifest["datasets"][dataset]["tasks"])]
    packs = {}
    for key, kpath, task, sid in items:
        K = kc.load(kpath)
        rec = {"schema": K["schema"], "task": task, "path": str(Path(kpath).resolve()), "sha256": sha_file(kpath),
               "canonical_sha256": kc.k_digest(K), "text_sha256": kc.text_sha256(K),
               "rendering": "knowledge_canonical.render_text(K)", "n_steps": len(K["steps"])}
        if sid is not None:
            rec["session"] = sid
        packs[key] = rec
    print(json.dumps({"knowledge": len(packs), "dataset": dataset}), flush=True)
    return packs


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="fluid data prepare-inputs", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="the contract directory (frames, input_contract.json)")
    ap.add_argument("--dataset", choices=loader.DATASETS, default="wtag")
    ap.add_argument("--asr-root", required=True,
                    help="the ASR tree of the run (<root>/<task>/<sid>/asr_stream.jsonl; fluid speech asr-precompute)")
    ap.add_argument("--expect-lookahead", type=int, required=True,
                    help="lookahead_tokens every stream's meta must declare (the paper: 6)")
    ap.add_argument("--expect-endpoint", type=float, required=True,
                    help="end_silence_s every stream's meta must declare (the paper: 0.55)")
    ap.add_argument("--frames", nargs="*", default=[],
                    help="`all` (every test session of the lane) or task/SID keys of any split; prepares a PTS-proven cache unless one exists")
    ap.add_argument("--frames-root", default=None,
                    help="where the frame caches live (default <out>/frames; a large, fast local disk)")
    ap.add_argument("--frame-stop", type=float, help="smoke only: prefix length, recorded in the manifest")
    ap.add_argument("--input-version", default=None,
                    help="name of this sealed input version (default: '<release> <version> <dataset>')")
    ap.add_argument("--no-contract", action="store_true",
                    help="prepare knowledge / frames only (parallel workers); the contract is written by a "
                         "final run that names every session in --frames")
    ap.add_argument("--asr-sessions", choices=("test", "all"), default="test",
                    help="which sessions' ASR streams to seal: the test sessions, or all = test + the "
                         "teacher_source sessions (WTaG demonstration sessions, never scored)")
    ap.add_argument("--reuse-frames-from", default=None,
                    help="an earlier sealed contract whose frame caches are reused unchanged (each manifest sha "
                         "re-verified); sessions also named in --frames are still prepared/verified")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    frames_root = Path(a.frames_root).resolve() if a.frames_root else out / "frames"
    manifest = loader.load_manifest()
    input_version = a.input_version or f"{manifest.get('name')} {manifest.get('version')} {a.dataset}"
    packs = prepare_knowledge(a.dataset)

    reused = {}
    if a.reuse_frames_from:
        prev = json.loads(Path(a.reuse_frames_from).read_text())
        if prev.get("schema") != SCHEMA or prev.get("sha256") != digest(prev["inputs"]):
            raise ValueError("--reuse-frames-from is not a valid sealed contract")
        for key, rec in prev["inputs"]["frames"].items():
            if sha_file(Path(rec["root"]) / "frame_manifest.json") != rec["sha256"]:
                raise ValueError(f"reused frame cache changed: {key}")
            reused[key] = rec

    root = Path(a.asr_root).resolve()
    sessions = sorted(loader.test_sessions(dataset=a.dataset), key=lambda s: (s["task"], s["sid"]))
    if a.asr_sessions == "all":
        sessions += loader.sessions(dataset=a.dataset, split="teacher_source")
    if a.frames and a.frames != ["all"]:
        keys = set(a.frames) | set(reused)
        sessions = [s for s in sessions if f"{s['task']}/{s['sid']}" in keys]
        if len(sessions) != len(keys):
            ap.error("unknown frame session or split (see --asr-sessions)")
    asr = {}
    for s in sessions:
        key = f"{s['task']}/{s['sid']}"
        file = root / key / "asr_stream.jsonl"
        if a.no_contract and not file.exists():
            continue          # knowledge / frame workers may run while the ASR tree is still being produced
        rec = asr_identity(file, wav=s["audio_user"])
        if rec["audio_dur_s"] != round(check_audio(s), 3):
            raise ValueError(f"ASR duration differs from source: {file}")
        if rec["lookahead_tokens"] != a.expect_lookahead or abs(float(rec["end_silence_s"]) - a.expect_endpoint) > 1e-9:
            raise ValueError(f"ASR stream declares lookahead {rec['lookahead_tokens']} / endpoint "
                             f"{rec['end_silence_s']}, expected {a.expect_lookahead} / {a.expect_endpoint}: {file}")
        asr[key] = rec

    frame_keys = list(a.frames)
    if frame_keys == ["all"]:
        frame_keys = [f"{s['task']}/{s['sid']}" for s in loader.test_sessions(dataset=a.dataset)]
    frames = dict(reused)
    for key in frame_keys:
        task, sid = key.split("/")
        sess = loader.require_session(task, sid)
        target = frames_root / task / sid
        video = Path(sess["video"])
        horizon = loader.inference_horizon(sess)
        end = video_end(video, horizon)
        prepare_frames(video, end, target, a.frame_stop)
        frames[key] = {"horizon_s": horizon, "video_end_s": end, "root": str(target), "sha256": sha_file(target / "frame_manifest.json")}
        print(json.dumps({"frames_ready": key, "root": str(target)}), flush=True)
    if a.no_contract:
        print(json.dumps({"out": str(out), "asr_sessions": len(asr), "frames": list(frames), "contract": "skipped"}))
        return
    inputs = {"input_version": input_version, "dataset": a.dataset,
              "release": {"name": manifest.get("name"), "version": manifest.get("version")},
              "asr_root": str(root),
              "asr_expected": {"lookahead_tokens": a.expect_lookahead, "end_silence_s": a.expect_endpoint},
              "asr": asr, "knowledge": packs, "frames": frames}
    write_json(out / "input_contract.json", {"schema": SCHEMA, "inputs": inputs, "sha256": digest(inputs)})
    print(json.dumps({"out": str(out), "input_version": input_version, "asr_sessions": len(asr),
                      "frames": len(frames), "input_sha256": digest(inputs)}))


if __name__ == "__main__":
    main()
