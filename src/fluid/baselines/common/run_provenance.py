"""Run identity and completion receipts of a baseline session.

`bind_run` is called by every driver before it checks `.done`, opens a stream or calls a model.
It writes `freeze_manifest.json` into the session directory: the effective arguments, the hashes
of the `fluid` sources and of the third-party checkouts, dependency versions, the input contract,
the identity of the ASR stream / user audio and of the frames, the prompt, the task knowledge and
the history release table. A directory whose recorded identity differs is never reused.
`seal_completion` adds `completion.json` (the sha256 of every artifact) when the session is done.

`--run-purpose formal` is the setting of the paper's runs: the inputs must come from a sealed
input contract (`fluid data prepare-inputs`), the frames must cover the whole session and no
cached model call or synthesis is replayed. `smoke` (default) also accepts unsealed inputs with
`FLUID_DIAGNOSTIC_INPUTS=1`.
"""
from __future__ import annotations

import importlib.metadata
import json
import math
import os
import platform
from functools import lru_cache
import shutil
import subprocess
import time
from pathlib import Path

from fluid.data.loader import inference_horizon
from fluid.data.input_contract import SEALED, UNSEALED, check_audio, diagnostic_inputs, digest, load_contract, sha_file, verify_asr
from fluid.utils import env as _env
from fluid.utils.io import write_json_atomic

FREEZE_SCHEMA = "fluid-run/1"
COMPLETION_SCHEMA = "fluid-completion/1"
# systems that hear the user audio themselves (no ASR stream to pin)
NATIVE_AUDIO_SYSTEMS = frozenset({"gemini_live_38"})
DEPENDENCIES = ("torch", "transformers", "vllm", "tokenizers", "numpy", "av", "peft", "flash-attn", "google-genai")
# arguments that select sessions or name a deployment: recorded, not part of the experiment's identity
VOLATILE_ARGS = frozenset({
    "out_root", "sessions", "sid", "shard", "n_shards", "split", "task", "dry_run", "tts_endpoint_file",
    "server_hw_file", "vllm", "timeout", "run_purpose", "resume_incomplete",
})


def add_args(ap, *, native_audio=False) -> None:
    ap.add_argument("--run-purpose", choices=("smoke", "formal"), default="smoke",
                    help="formal = the paper's setting: sealed inputs, whole sessions, nothing replayed from a "
                         "cache; smoke = a trial run (unsealed inputs allowed with FLUID_DIAGNOSTIC_INPUTS=1)")
    if not native_audio:
        ap.add_argument("--max-seconds", type=float, default=0.0, help="short smoke run only (0 = full media)")
    ap.add_argument("--resume-incomplete", action="store_true",
                    help="re-run a session that was bound with the identical identity but never completed; "
                         "its partial artifacts are removed first (logged in resume_log.jsonl)")


def check_settings(parser, args, system):
    """Reject changes to the published profile before importing a model or contacting a service."""
    if getattr(args, "max_seconds", 0) < 0:
        parser.error("--max-seconds must be finite and non-negative")
    if any(isinstance(v, float) and not math.isfinite(v) for v in vars(args).values()):
        parser.error("runtime parameters must be finite")
    if args.run_purpose != "formal":
        return
    pins = {"gt_history": True}
    if system in NATIVE_AUDIO_SYSTEMS:
        pins.update(model="gemini-3.8-live", gt_mode="rebuild", tpm_cap=90000, retries=3,
                    quota_backoff_s=30, quota_retries=200, reconnect_delay=10, budget_usd=16)
    else:
        pins["speech"] = True
    if system == "videollm_online_8b":
        pins["backchannel"] = "stream"
    changeable = {"task", "out_root", "asr_root", "tts_endpoint_file", "run_purpose",
                  "resume_incomplete", "server_hw_file", "vllm", "ckpt", "llama", "device", "dtype", "timeout"}
    bad = [name for name, value in vars(args).items() if name not in changeable
           and value != pins.get(name, parser.get_default(name))]
    if bad:
        parser.error(f"incompatible formal settings: {', '.join(bad)} (see configs/baselines)")


def identity_args(args) -> dict:
    """The experiment-defining arguments: everything except VOLATILE_ARGS."""
    src = vars(args) if not isinstance(args, dict) else args
    return {k: v for k, v in src.items() if not k.startswith("_") and k not in VOLATILE_ARGS}


@lru_cache(maxsize=1)
def source_hashes() -> dict:
    root = _env.package_root()
    return {str(p.relative_to(root.parent)): sha_file(p)
            for p in sorted(root.rglob("*.py")) if "__pycache__" not in p.parts}


def vendor_identity(path, package) -> dict:
    """Revision and local modifications of a third-party checkout."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    if Path(git("rev-parse", "--show-toplevel")).resolve() != Path(path).resolve():
        raise ValueError("expected the upstream checkout root")
    # Only the model package enters the import path. Ignore unrelated demos.
    patch = git("status", "--porcelain", "--untracked-files=all", "--", f"{package}/*.py")
    return {"path": str(Path(path).resolve()), "revision": git("rev-parse", "HEAD"),
            "modified": bool(patch)}


def bind_run(out, *, system, args, task, sid, session, prompt, pack=None, extra=None, hardware=None) -> dict:
    """Record the identity of the session about to run in `out`; refuse a directory bound to another one."""
    from fluid.data.frame_provenance import for_session
    from fluid.evaluation.protocol import history_release
    out = Path(out)
    purpose = args.run_purpose
    if purpose == "formal" and diagnostic_inputs():
        raise ValueError(f"{_env.DIAGNOSTIC_INPUTS} is for smoke runs; a formal run needs the sealed input contract")
    if purpose == "formal" and session.get("split") != "test":
        raise ValueError("formal inference requires a test session")
    contract = load_contract(required=(purpose == "formal"))
    input_mode = SEALED if contract is not None else UNSEALED
    if system in NATIVE_AUDIO_SYSTEMS:
        wav = Path(session["audio_user"])
        asr = {"mode": "native_audio", "audio_user": str(wav), "audio_user_sha256": sha_file(wav),
               "input_mode": input_mode}
    else:
        if not getattr(args, "asr_root", None):
            raise ValueError("pass --asr-root: the ASR streams of the user audio (fluid speech asr-precompute)")
        root = contract["inputs"]["asr_root"] if contract is not None else args.asr_root
        if Path(args.asr_root).resolve() != Path(root).resolve():
            raise ValueError("--asr-root differs from the input contract")
        path = Path(root) / task / sid / "asr_stream.jsonl"
        if contract is None:
            asr = verify_asr(path)
        else:
            asr = dict(contract["inputs"]["asr"][f"{task}/{sid}"], input_mode=SEALED)
            if sha_file(path) != asr["stream_sha256"]:
                raise ValueError("ASR content differs from contract")
    if purpose == "formal":
        inputs = contract["inputs"]
        sealed = inputs["asr"][f"{task}/{sid}"]
        if (inputs.get("dataset") != session["dataset"] or sealed.get("audio_sha256") != sha_file(session["audio_user"])
                or sealed["audio_dur_s"] != round(check_audio(session), 3)
                or sealed["model"] != "nvidia/nemotron-speech-streaming-en-0.6b"
                or sealed["lookahead_tokens"] != 6 or sealed["end_silence_s"] != 0.55):
            raise ValueError("dataset, audio source or ASR settings differ from the formal contract")
    frames = for_session(task, sid)
    if purpose == "formal" and Path(frames.doc["source_video"]).resolve() != Path(session["video"]).resolve():
        raise ValueError("frame manifest is bound to a different video")
    if purpose == "formal":
        if not frames.sealed:
            raise ValueError("formal runs require sealed frames")
        horizon = inference_horizon(session)
        record = inputs["frames"][f"{task}/{sid}"]
        if record["horizon_s"] != horizon:
            raise ValueError("session duration differs from prepared media")
        frames.check_coverage(record["video_end_s"])
        if not int(horizon * 2) <= frames.doc["source_ticks_2hz"] <= math.ceil(horizon * 2):
            raise ValueError("incomplete native 2 Hz frame stream")
    dependencies = {}
    for name in DEPENDENCIES:
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
    run = {"horizon_s": inference_horizon(session), "system": system, "task": task, "sid": sid, "run_purpose": purpose, "input_mode": input_mode,
           "hardware": hardware,
           "identity_args": identity_args(args),
           "code_sha256": digest(source_hashes()),
           "dependencies": dependencies, "python": platform.python_version(),
           "input_contract": {"sha256": contract["sha256"], "schema": contract["schema"]} if contract else None,
           "asr": asr, "frames": frames.identity(),
           "prompt": prompt, "prompt_sha256": digest(prompt),
           "knowledge_sha256": pack.pack_sha256 if pack else None,
           "knowledge_canonical_sha256": getattr(pack, "canonical_sha256", None) if pack else None,
           "history_release": history_release.build_release_table(session),
           "extra": extra or {}}
    doc = {"schema": FREEZE_SCHEMA, "run": run, "sha256": digest(run)}
    path = out / "freeze_manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != doc:
            raise ValueError(f"{out} was bound to a different run identity: use a new output root")
        if (out / "completion.json").exists():
            verify_completion(out)
            if not (out / ".done").exists():
                (out / ".done").touch()
        elif not getattr(args, "resume_incomplete", False):
            raise ValueError(f"incomplete earlier run in {out}: pass --resume-incomplete to re-run it, "
                             "or use a new output root")
        else:
            with open(out / "resume_log.jsonl", "a") as fh:
                fh.write(json.dumps({"t": time.time(), "host": platform.node(), "pid": os.getpid(),
                                     "removed": _clear_partial(out)}) + "\n")
        return doc
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} holds files of an unbound run: use a new output root")
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(str(path), doc)
    return doc


def _clear_partial(out: Path) -> list[str]:
    """Remove the partial artifacts of a bound session (freeze and resume log kept)."""
    removed = []
    for p in sorted(out.iterdir()):
        if p.name in ("freeze_manifest.json", "resume_log.jsonl", "attempts.jsonl", "budget.json"):
            continue
        removed.append(p.name)
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()
    return removed


def _artifacts(out):
    return {str(p.relative_to(out)): sha_file(p) for p in out.rglob("*")
            if p.is_file() and p.relative_to(out).as_posix() not in ("completion.json", ".done", "error.log")}


def seal_completion(out) -> None:
    out = Path(out)
    freeze = json.loads((out / "freeze_manifest.json").read_text())
    run = freeze["run"]
    if run.get("run_purpose") == "formal":
        from fluid.evaluation.pipeline.predictions import played_predictions
        from fluid.data.loader import require_session
        from fluid.utils.io import read_jsonl

        session = require_session(run["task"], run["sid"])
        played_predictions(read_jsonl(out / "responses.jsonl"), session)
        params = json.loads((out / "run_params.json").read_text())
        stats = params.get("stats", params)
        duration = inference_horizon(session)
        system = run["system"]
        if stats.get("untranscribed_spoken") or ((stats.get("speech") or {}).get("stats") or {}).get("synth_errors"):
            raise ValueError("playback failed or spoken text is unavailable")
        if system == "joyai_vl_recon":
            if stats["ticks_ok"] != int(duration) or sum(stats["decisions"].values()) != int(duration):
                raise ValueError("incomplete or unparseable JoyAI stream")
        elif system in NATIVE_AUDIO_SYSTEMS:
            for field, planned in (("frames", "n_frames"), ("audio_chunks", "n_audio_chunks")):
                if stats["feed"][field] != stats["media"][planned]:
                    raise ValueError(f"missing native {field}")
        else:
            planned = run["frames"]["source_ticks_2hz"] if system == "proassist_8b" else int(duration * 2)
            if stats["frames"] != planned:
                raise ValueError(f"incomplete frame stream: expected {planned}, got {stats['frames']}")
    artifacts = _artifacts(out)
    doc = {"schema": COMPLETION_SCHEMA, "freeze_sha256": freeze["sha256"], "artifacts": artifacts,
           "input_mode": freeze["run"].get("input_mode"), "run_purpose": freeze["run"].get("run_purpose")}
    write_json_atomic(str(out / "completion.json"), doc)


def verify_completion(out) -> bool:
    out = Path(out)
    doc = json.loads((out / "completion.json").read_text())
    freeze = json.loads((out / "freeze_manifest.json").read_text())
    if freeze["sha256"] != digest(freeze["run"]) or doc["freeze_sha256"] != freeze["sha256"]:
        raise ValueError("completion / freeze identity mismatch")
    if doc["schema"] != COMPLETION_SCHEMA or doc["artifacts"] != _artifacts(out):
        raise ValueError("completed artifact modified, added or missing")
    return True


def lock_server(endpoint: str):
    """One driver per endpoint or output directory; the kernel lock is released when the process exits."""
    directory = Path(os.environ.get(_env.SERVER_LOCK_DIR) or (Path.home() / ".cache" / "fluid" / "server_locks"))
    directory.mkdir(parents=True, exist_ok=True)
    return _lock(directory / digest(endpoint))


def session_lock(out):
    # Keep the lock next to the output, shared by writers on different hosts.
    out.parent.mkdir(parents=True, exist_ok=True)
    return _lock(out.parent / f".{out.name}.lock")


def _lock(path):
    import fcntl

    fh = open(path, "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise RuntimeError(f"another driver already holds {path}") from None
    return fh


def code_identity() -> dict:
    repo = _env.repo_root()

    def _git(*args: str) -> str | None:
        if repo is None:
            return None
        try:
            out = subprocess.run(["git", *args], cwd=str(repo), capture_output=True,
                                 text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    head = _git("rev-parse", "HEAD")
    if head is None:
        return {"git_head": None, "git_dirty": None, "git_dirty_paths": None,
                "note": "git unavailable at launch (no source checkout)"}
    status = _git("status", "--porcelain", "--", "src/fluid/baselines", "src/fluid/evaluation/protocol",
                  "src/fluid/data", "src/fluid/speech", "src/fluid/utils") or ""
    dirty = [ln[3:] for ln in status.splitlines() if ln.strip()]
    return {"git_head": head, "git_dirty": bool(dirty),
            "git_dirty_paths": dirty[:40] + (["..."] if len(dirty) > 40 else []),
            "note": ("tree dirty at launch: the inference code (baselines, evaluation/protocol, data, speech, utils) changed vs HEAD "
                     "(commit + tag before a formal run)" if dirty else "clean tree")}
