"""Offline tests of the Gemini Live driver (mock API: no network, no key, no cost).

Pure modules: causal media schedule, strict history release. Mock end to end: the teacher-forced
session with history reconstruction, the rebuild guards, the prediction export, dry-run / preflight.
The API tests use the google-genai SDK and synthetic PCM/JPEG inputs, without network access.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
TASK, SID, DUR = "framing", "S1", 120
try:
    import google.genai  # noqa: F401
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False


@pytest.fixture
def tmp_root(synthetic_bench, tmp_path, monkeypatch):
    """A sealed frame stream with alternating voice activity and silence."""
    from PIL import Image
    from fluid.data.input_contract import SCHEMA, digest, sha_file
    from fluid.data.prepare_inputs import prepare_knowledge
    from fluid.data.loader import require_session

    manifest = synthetic_bench / "manifest.json"
    doc = json.loads(manifest.read_text())
    doc["sessions"][0]["duration_s"] = DUR
    doc["sessions"][0]["media"]["paper_video_duration_s"] = DUR
    manifest.write_text(json.dumps(doc))
    session = require_session(TASK, SID)
    with wave.open(session["audio_user"], "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes((b"\0\0"*48000 + b"\0\x20"*16000)*(DUR//4))
    image = tmp_path / "frame.jpg"
    Image.new("RGB", (64, 16), "blue").save(image)
    frame = {"path": image.name, "sha256": sha_file(image)}
    frames = [{"index": i, "available_t": i/8, "source_pts": i/8, "images": {"768": frame}}
              for i in range(DUR*8)]
    path = tmp_path / "frame_manifest.json"
    path.write_text(json.dumps(dict(schema="causal-frames/1", duration_s=DUR, source_video=str(image),
                                    source_sha256=sha_file(image), frames=frames)))
    inputs = {"frames": {f"{TASK}/{SID}": {"root": str(tmp_path), "sha256": sha_file(path)}},
              "knowledge": prepare_knowledge("wtag")}
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(dict(schema=SCHEMA, inputs=inputs, sha256=digest(inputs))))
    monkeypatch.setenv("FLUID_INPUT_CONTRACT", str(contract))
    monkeypatch.delenv("FLUID_DIAGNOSTIC_INPUTS", raising=False)
    return tmp_path


@pytest.fixture
def sess(tmp_root):
    from fluid.baselines.common import dataset
    return dataset.bench_sessions(TASK, [SID])[0]


def _env(tmp_root: Path, extra: dict | None = None) -> dict:
    env = dict(os.environ)
    env.pop("PYTHONNOUSERSITE", None)
    env["FLUID_SERVER_LOCK_DIR"] = str(tmp_root / "locks")
    env.pop("FLUID_DIAGNOSTIC_INPUTS", None)
    env.update(extra or {})
    return env


# ---------------------------------------------------------------- pure modules
def test_schedule_is_causal(sess, tmp_root):
    from fluid.baselines.gemini_live import media as M
    sched, stats = M.build_schedule(sess.task, sess.sid, sess.session, sess.duration_s, until=DUR)
    assert stats["n_audio_chunks"] == DUR * 10 and stats["n_frames"] == DUR
    for it in sched:
        if it.kind == "audio":
            assert it.t >= it.t1 - 1e-9 and it.t1 - it.t0 <= 0.1 + 1e-9
        else:
            assert it.t >= it.t0 - 1e-9 and it.t >= it.t_nominal - 1e-9   # never before availability / grid
    assert stats["frames"]["manifest"]["input_mode"] == "sealed"
    ts = [it.t for it in sched]
    assert ts == sorted(ts)


def test_gt_release_strict(sess):
    from fluid.baselines.gemini_live.gt_history import GtRelease
    from fluid.evaluation.protocol import history_release as GR
    gt = GtRelease(sess.session)
    assert gt.sha256 == GR.build_release_table(sess.session)["sha256"]
    assert gt.rows and all(r.release_t >= r.t1 - 1e-9 for r in gt.rows)
    r0 = gt.rows[0]
    assert gt.pop_due(r0.release_t) == []                 # released AT release_t is not due (strict)
    due = gt.pop_due(r0.release_t + 1e-3)
    assert due and due[0].uid == r0.uid
    assert all(r.release_t < r0.release_t + 1e-3 for r in due)
    assert [r.uid for r in gt.released(r0.release_t)] == []
    assert gt.remaining() == len(gt.rows) - len(due)
    rest = gt.pop_due(sess.duration_s + 1e3)
    assert gt.remaining() == 0 and len(rest) == len(gt.rows) - len(due)


# ---------------------------------------------------------------- mock end-to-end
def _run_driver(tmp_root: Path, out_root: Path, extra: list[str], env_extra: dict | None = None,
                purpose: str = "smoke", duration: int | None = DUR) -> Path:
    cmd = [sys.executable, "-m", "fluid.cli", "baseline", "gemini-live", "--task", TASK, "--sessions", SID,
           "--mock", "--pace", "0", "--out-root", str(out_root), "--run-purpose", purpose,
           "--reconnect-delay", "0"] + extra
    if duration:
        cmd += ["--duration", str(duration)]
    env = _env(tmp_root, env_extra)
    env.setdefault("FLUID_MOCK_GEMINI_STATS", str(out_root / "mock_stats.json"))
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    d = out_root / TASK / SID
    assert (d / ".done").exists() and not (d / "error.log").exists(), r.stdout[-2000:]
    return d


def _products(d: Path):
    rows = [json.loads(l) for l in (d / "responses.jsonl").read_text().splitlines()]
    from fluid.evaluation.pipeline.predictions import played_predictions
    from fluid.data.loader import require_session
    res = played_predictions(rows, require_session(TASK, SID))
    feed = [json.loads(l) for l in (d / "feed_log.jsonl").read_text().splitlines()]
    params = json.loads((d / "run_params.json").read_text())
    assert rows, "mock produced no audible utterances"
    assert len(res) == len(rows)
    for r in rows:
        assert r["output_modality"] == "native_audio" and r["utt_id"] == r["response_id"]
        tr = r["timing"]
        assert r["t_decided"] == tr["t_decision"] == r["triggered_at_second"]
        assert tr["t_text_ready"] == tr["t_audio_ready"] <= r["audio_start_s"] < r["audio_end_s"]
        assert tr["t_decision"] >= tr["t_input_avail"] - 1e-6 and tr["deltas"] is not None
        with wave.open(str(d / "utts" / f"{r['utt_id']}.wav")) as w:
            assert abs(w.getnframes() / 24000 - r["audio_duration_sec"]) < 2e-3
    for a, b in zip(rows, rows[1:]):
        assert b["audio_start_s"] >= a["audio_end_s"] - 1e-6, "same-lane overlap"
    for r in rows:                                   # played-only text for interrupted outputs
        if r["interrupted"]:
            assert r["t_stop"] == r["audio_end_s"]
            assert r["text_source"] == "played_audio_asr" and "text_arrival_prefix" in r   # ASR of utts/<rid>.wav
        else:
            assert r["text"] == r["text_full"] and r["text_source"] == "vendor_output_transcription"
    assert params["stats"]["speech"]["stats"]["untranscribed_spoken"] == 0
    assert params["stats"]["played_text"]["n_interrupted"] == sum(1 for r in rows if r["interrupted"])
    assert params["delivery_rules_variant"]["gemini_sentence"] in (d / "system_prompt.txt").read_text()
    assert params["event_notes"] is False
    for f in feed:
        assert f["t_send"] >= (f["t1"] if f["ev"] == "audio" else f["t_frame"]) - 1e-6
    assert (d / "freeze_manifest.json").exists() and (d / "completion.json").exists()
    fz = json.loads((d / "freeze_manifest.json").read_text())["run"]
    assert fz["input_mode"] == "sealed" and fz["asr"]["mode"] == "native_audio"
    assert params["time_model"]["native_audio_output"] and params["user_input_mode"] == "native_audio"
    return rows, res, params, feed


@pytest.mark.skipif(not HAS_GENAI, reason="requires google-genai")
def test_gt_mock_end_to_end(tmp_root):
    d = _run_driver(tmp_root, tmp_root / "gt", ["--gt-history"])
    rows, res, params, feed = _products(d)
    _rebuild_checks(d, rows, params)
    backend = params["stats"]["backend"]
    assert backend["quota"]["refusals"] == 0 and backend["epochs"]
    assert any(json.loads(line)["ev"] == "cut" for line in (d / "events.jsonl").read_text().splitlines())
    # export -> the prediction rows carry the provenance
    pub = tmp_root / "pred_gt"
    r = subprocess.run([sys.executable, "-m", "fluid.cli", "baseline", "export",
                        "--run-root", str(tmp_root / "gt"), "--out", str(pub), "--allow-subset", "--dataset", "wtag"],
                       cwd=REPO, capture_output=True, text=True, env=_env(tmp_root))
    assert r.returncode == 0, r.stderr
    assert (pub / f"{TASK}_{SID}.jsonl").exists(), r.stderr[-1500:]
    cand = [json.loads(l) for l in (pub / f"{TASK}_{SID}.jsonl").read_text().splitlines()]
    assert cand == res
    assert cand and all(("gt_last_uid" in c and "t_decided" in c and c["t"] < c["t_end"])
                        for c in cand)


def _rebuild_checks(d: Path, rows, params):
    """The rebuild (strict teacher-forced by session rebuild) contract on the products."""
    from fluid.baselines.gemini_live.prompts import GT_HISTORY_NOTE_REBUILD
    b = params["stats"]["backend"]
    h = params["history"]
    assert b["history_condition"] == "gt_history" and b["gt_mode"] == "rebuild"
    assert h["method"] == "context_reset" and h["self_outputs_retained"] is False and h["restore"] == "rebuild"
    assert h["gt_history_note"] == GT_HISTORY_NOTE_REBUILD
    sp = (d / "system_prompt.txt").read_text()
    assert GT_HISTORY_NOTE_REBUILD in sp
    assert "/rebuild" in params["prompt_version"]
    rs = [json.loads(l) for l in (d / "reseeds.jsonl").read_text().splitlines()]
    rb = b["rebuild"]
    assert rs and len(rs) == rb["n_reseeds"]
    rel = {int(r["uid"]): float(r["release_t"]) for r in json.loads((d / "gt_release_table.json").read_text())["rows"]}
    for r in rs:
        assert r["closed_with_turn_complete"] is True and r["n_messages_sent"] >= 1
        assert r["gt_in_history"] >= 1 and r["gt_in_history_max_release_t"] < r["t_cut"]       # strict
        for uid in r["cut_uids"]:
            assert rel[uid] < r["t_cut"]
        assert r["t_inl"] <= r["t_q"] <= r["t_cut"] + 1e-9
        assert r["seed"]["ends_with"] in ("model", "user") and r["seed"]["n_gt_text"] == r["gt_in_history"]
        assert r["seed"]["est_tokens"] <= h["seed"]["max_tokens"] + 2000
        turns = r["turns"]
        assert all(t["role"] in ("user", "model") for t in turns)
        assert sum(t["n_frames"] for t in turns) == r["seed"]["n_frames"]
    # every audible row: strict GT boundary, the cutoff is the decision instant, the segment is known
    for x in rows:
        assert x["history_cutoff_t"] == x["t_decided"]
        if x["gt_last_release_t"] is not None:
            assert x["gt_last_release_t"] < x["t_decided"]
        assert x["extra"]["phase"] in ("live", "tail") and "segment_start_t" in x["extra"]
    # the mock saw one seeded (history_config) connect per rebuild and nothing was injected in place
    ms = json.loads((d.parents[1] / "mock_stats.json").read_text())
    assert ms["history_config_connects"] == len(rs) == ms["seed_closed"] == ms["seeded_sessions"]
    assert ms["seed_tally"]["model_turns"] >= len(rs) and ms["seed_tally"]["audio"] >= len(rs)
    assert ms["model_turns_injected"] == b["gt"]["injected_in_place"] == 0
    assert b["gt"]["absorbed_by_rebuild"] + b["gt"]["beyond_feed"] + b["gt"]["beyond_stream"] == b["gt"]["n_instructor"]
    return rs


@pytest.mark.skipif(not HAS_GENAI, reason="requires google-genai")
def test_rebuild_seed_guards(tmp_root):
    """A seeding-phase output and a leak right after a restore are discarded (never
    audible, never scored), the leak policy rebuilds once more, and the next genuine
    output is not swallowed by the discarded row."""
    d = _run_driver(tmp_root, tmp_root / "rbg", ["--gt-history", "--gt-mode", "rebuild", "--tail-replay", "off"],
                    env_extra={"FLUID_MOCK_GEMINI_SEED_VIOLATION": "1", "FLUID_MOCK_GEMINI_LEAK": "1"})
    rows, res, params, feed = _products(d)
    _rebuild_checks(d, rows, params)
    b = params["stats"]["backend"]
    assert b["rebuild"]["seed_violations"] == 1 and b["rebuild"]["seed_leaks"] == 1
    assert b["rebuild"]["reasons"].get("seed_leak") == 1
    dec = [json.loads(l) for l in (d / "decisions.jsonl").read_text().splitlines()]
    disc = [x for x in dec if x.get("trigger") in ("seed_violation", "seed_leak")]
    assert {x["trigger"] for x in disc} == {"seed_violation", "seed_leak"}
    assert all(x["outcome"] != "spoken" for x in disc)
    assert not any(r["src_trigger"] in ("seed_violation", "seed_leak") for r in rows)
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines()]
    i = next(k for k, e in enumerate(ev) if e["ev"] == "seed_output_violation")
    done = [e for e in ev[i:] if e["ev"] == "response_done"]
    assert done[0]["status"] == "discarded_seed_violation"
    genuine = [e for e in done if e["status"] == "completed" and e["audio_s"] > 0]
    assert genuine and genuine[0]["rid"] != done[0]["rid"]
    assert any(e["ev"] == "seed_leak" for e in ev)


@pytest.mark.skipif(not HAS_GENAI, reason="requires google-genai")
def test_dry_run_and_preflight(tmp_root):
    for extra in (["--dry-run", "--gt-history"], ["--preflight"]):
        r = subprocess.run([sys.executable, "-m", "fluid.cli", "baseline", "gemini-live", "--task", TASK, "--sessions", SID,
                            "--mock", "--out-root", str(tmp_root / "dry")] + extra,
                           cwd=REPO, capture_output=True, text=True, env=_env(tmp_root))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert not (tmp_root / "dry" / TASK / SID).exists()


@pytest.mark.skipif(not HAS_GENAI, reason="requires google-genai")
def test_rebuild_survives_refused_handle(tmp_root):
    tmp_path = tmp_root
    out = tmp_path / "rb_handle"
    env = _env(tmp_path, {"FLUID_MOCK_GEMINI_HANDLE_FAIL": "1"})
    env.setdefault("FLUID_MOCK_GEMINI_STATS", str(out / "mock_stats.json"))
    cmd = [sys.executable, "-m", "fluid.cli", "baseline", "gemini-live", "--task", TASK, "--sessions", SID, "--mock",
           "--pace", "0", "--out-root", str(out), "--run-purpose", "smoke", "--reconnect-delay", "0",
           "--gt-history", "--gt-mode", "rebuild", "--retries", "1"]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    d = out / TASK / SID
    assert (d / ".done").exists() and not (d / "error.log").exists(), r.stdout[-2000:]
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    dropped = [e for e in ev if e["ev"] == "handle_dropped"]
    assert dropped, "the refused handle was never dropped"
    assert all(e["n_failures"] == 2 for e in dropped)                       # dropped on the 2nd refusal, not later
    refused = [e for e in ev if e["ev"] == "connect_error" and "Internal error" in e.get("err", "")]
    assert len(refused) == 2 * len(dropped)                                  # exactly two refusals per drop
    rs = [json.loads(l) for l in (d / "reseeds.jsonl").read_text().splitlines() if l.strip()]
    assert any(x.get("reason") == "connection_lost" for x in rs)            # the segment was rebuilt from the record
    # every seeded connect is handle-free and the run never went fatal / never restarted from scratch
    conn = [e for e in ev if e["ev"] == "connect_attempt" and e.get("rebuild")]
    assert conn and all(not c["with_handle"] for c in conn)
    assert not (d / "attempts.jsonl").exists()
    params = json.loads((d / "run_params.json").read_text())
    assert params["stats"]["backend"]["rebuild"]["seed_violations"] == 0
