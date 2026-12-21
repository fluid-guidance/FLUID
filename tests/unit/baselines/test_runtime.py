"""Public profile, streaming failure and audio binding checks. No model calls."""
import importlib
import io
import json
import shlex
import sys
from pathlib import Path

import pytest

from fluid.baselines.common import run_provenance
from fluid.baselines.joyai.stream import post_stream
from fluid.data.input_contract import asr_identity, digest, sha_file


@pytest.mark.parametrize("name", ["joyai", "gemini-live", "videollm-online", "proassist"])
def test_published_profile(monkeypatch, name):
    driver = importlib.import_module("fluid.baselines." + name.replace("-", "_") + ".driver")
    profile = Path(__file__).parents[3] / "configs" / "baselines" / (name + ".args")
    args = ["fluid", "--out-root", "out", "--task", "coffee", "--run-purpose", "formal", *shlex.split(profile.read_text(), comments=True)]
    if name == "joyai":
        args += ["--server-hw-file", "host", "--vllm", "http://localhost"]
    if name != "gemini-live":
        args += ["--asr-root", "asr", "--tts-endpoint-file", "tts"]

    class PreflightPassed(Exception):
        pass

    check = run_provenance.check_settings

    def stop(parser, opts, system):
        check(parser, opts, system)
        raise PreflightPassed

    monkeypatch.setattr(run_provenance, "check_settings", stop)
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(PreflightPassed):
        driver.main()
    extra = {"joyai": ["--model", "wrong"], "gemini-live": ["--mock"],
             "videollm-online": ["--backchannel", "answer"], "proassist": ["--threshold", "0.5"]}
    monkeypatch.setattr(sys, "argv", args + extra[name])
    with pytest.raises(SystemExit, match="2"):
        driver.main()


def test_joyai_delta_and_truncation(monkeypatch):
    data = b'data: {"choices":[{"delta":{"content":"yes"}}]}\n'
    for ending in (b'data: {"choices":[{"finish_reason":"stop"}]}\ndata: [DONE]\n', b"", b"data: invalid\n", b'data: {"error":"bad"}\n'):
        monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: io.BytesIO(data + ending))
        if b"[DONE]" in ending:
            result = post_stream("http://localhost", {}, {}, 1)
            assert result["content"] == "yes" and result["deltas"][0][0] == 3
        else:
            with pytest.raises(ValueError):
                post_stream("http://localhost", {}, {}, 1)


def test_sealed_stream(tmp_path):
    wav = tmp_path / "source"
    wav.write_bytes(b"synthetic")
    path = tmp_path / "stream"
    chunks = [dict(ev="chunk", k=0, t_avail=1.01, t_audio_end=1)]
    rows = [dict(ev="meta", model="fixture", audio_sha256=sha_file(wav), audio_dur_s=1,
                 events_sha256=digest(chunks), n_chunks=1, n_finals=0), *chunks]
    path.write_text("\n".join(map(json.dumps, rows)))
    assert asr_identity(path, wav=wav)["n_finals"] == 0
    with pytest.raises(ValueError):
        asr_identity(path, wav=wav, rows=rows[:1])
    wav.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source audio"):
        asr_identity(path, wav=wav)


def test_formal_asr_default():
    from fluid.speech.asr.nemotron import END_SILENCE_S
    assert END_SILENCE_S == 0.55


def test_fifo_queued_intervals(tmp_path):
    from fluid.speech.tts.channel import SpeechChannel
    from fluid.speech.tts.timeline import TimelineLog
    log = TimelineLog(str(tmp_path / "log"))
    channel = SpeechChannel(log)
    for start, uid, length in [(1, "a", 2), (1.5, "b", 1), (5, "c", 1)]:
        channel.emit(start, uid, f"{uid}.0", length)
    channel.advance(2)
    assert [r["utt"] for r in log.rows if r["ev"] == "playback_start"] == ["a"]
    channel.advance(6)
    assert [r["t"] for r in log.rows if r["ev"].startswith("playback_")] == [1, 3, 3, 4, 5, 6]
    log.close()


def test_joyai_visual_block(monkeypatch):
    from fluid.baselines.joyai import driver
    monkeypatch.setattr(driver, "frame_path", lambda sess, tick: str(tick))
    monkeypatch.setattr(driver, "data_url", lambda frame: frame)
    for tick, first in ((0, 0), (139, 0), (140, 70), (209, 70), (210, 140)):
        messages, count = driver.build_messages("system", {}, {0: "question"}, {0: "answer"}, tick)
        assert count == tick - first + 1
        assert "question" in str(messages)
        assert ("answer" in str(messages)) == (tick > 0)
        assert str(messages[-1]["content"][-1]["image_url"]["url"]) == str(tick)


def test_short_recording(tmp_path, monkeypatch):
    from fluid.data.loader import inference_horizon
    from fluid.baselines.common.dataset import BenchSession
    from fluid.baselines.gemini_live.media import load_audio_chunks
    from fluid.data import prepare_inputs, frame_provenance
    import wave
    from PIL import Image

    session = {"duration_s": 628.665, "media": {"paper_video_duration_s": 474.176}}
    assert BenchSession(session).duration_s == inference_horizon(session) == 474.176
    assert int(inference_horizon(session) * 2) == 948
    session["duration_s"] = 1
    assert inference_horizon(session) == 1
    for bad in (0, False, float("nan"), -1):
        with pytest.raises(ValueError):
            inference_horizon(dict(session, duration_s=bad))
    wav = tmp_path / "test.wav"
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(32000))
    audio, _ = load_audio_chunks(wav, until=0.2925)
    assert len(audio) == 3 and audio[-1].t == .2925
    image = Image.new("RGB", (32, 18))
    monkeypatch.setattr(frame_provenance, "decode_pts", lambda _: [(0, image), (.125, image)])
    with pytest.raises(ValueError, match="coverage"):
        prepare_inputs.prepare_frames(wav, 1, tmp_path / "bad", None)
    prepare_inputs.prepare_frames(wav, .25, tmp_path / "frames", None)
    cache = frame_provenance.FrameManifest(tmp_path / "frames")
    cache.check_coverage(.25)
    assert len(cache.rows) == 2
    with pytest.raises(ValueError):
        cache.check_coverage(1)


@pytest.mark.parametrize("finish", ["error", "length", None])
def test_sse_rejects_invalid_completion(monkeypatch, finish):
    event = {"choices": [{"delta": {"content": "</silence>"}, "finish_reason": finish}]}
    raw = f"data: {json.dumps(event)}\ndata: [DONE]\n".encode()
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: io.BytesIO(raw))
    with pytest.raises(ValueError):
        post_stream("http://localhost", {}, {}, 1)


def test_joyai_actions_and_bounded_cache(tmp_path):
    from fluid.baselines.joyai import stream
    assert stream.split_decision("</silence>") == ("silence", "")
    assert stream.split_decision("</response> Hello!<|im_end|>") == ("response", "Hello!")
    for text in ("", "plain", "</response>", "</silence> bad", "</response>yes</silence>"):
        with pytest.raises(ValueError):
            stream.split_decision(text)
    path = tmp_path / "image"
    urls = set()
    for i in range(145):
        new = tmp_path / "new"
        new.write_bytes(bytes([i]))
        new.replace(path)
        urls.add(stream.data_url(path, max_pixels=0))
    assert len(urls) == 145 and stream._data_url.cache_info().currsize <= 140


def test_session_lock_released_on_failure(tmp_path):
    out = tmp_path / "session"
    with pytest.raises(InterruptedError), run_provenance.session_lock(out):
        with pytest.raises(RuntimeError, match="already holds"):
            run_provenance.session_lock(out)
        raise InterruptedError
    with run_provenance.session_lock(out):
        assert not out.exists()


@pytest.mark.parametrize("unknown", [False, True])
def test_gemini_retry_budget(tmp_path, monkeypatch, unknown):
    from types import SimpleNamespace
    from fluid.baselines.gemini_live import backend, driver

    a = SimpleNamespace(model=backend.MODEL_DEFAULT, mock=False, retries=4, budget_usd=1.5)
    bot = backend.GeminiBackend(a)
    costs = []

    async def fail(bot, *args):
        costs.append(bot.cost_usd)
        price = backend.PRICING_PER_1M[a.model]["in_audio"]
        bot._bill(backend._State(), {"prompt": round(1e6 / price)})
        bot.unsettled = unknown
        raise ConnectionError("lost connection")

    monkeypatch.setattr(driver, "_run_one", fail)
    args = bot, None, tmp_path, "", a, None, None
    with pytest.raises(ConnectionError):
        driver.run_attempts(*args)
    assert len(costs) == (1 if unknown else 2)
    assert costs[0] == 0 and bot.cost_usd == pytest.approx(len(costs), abs=.001)
    bot.cost_usd = 0
    with pytest.raises(RuntimeError, match="unconfirmed|cap"):
        driver.run_attempts(*args)
    assert len(costs) == (1 if unknown else 2)
    assert not (tmp_path / ".done").exists()


def test_t55b_track_ends_before_container(monkeypatch):
    import av
    from contextlib import nullcontext
    from fractions import Fraction
    from types import SimpleNamespace
    from fluid.data import frame_provenance, prepare_inputs
    from fluid.baselines.proassist.driver import FrameStream
    from PIL import Image

    video = SimpleNamespace(start_time=0, duration=42650181, time_base=Fraction(1, 90000))
    container = SimpleNamespace(duration=474112000, streams=SimpleNamespace(video=[video]))
    monkeypatch.setattr(av, "open", lambda path: nullcontext(container))
    end = prepare_inputs.video_end("video.mp4", 474.176)
    assert end == pytest.approx(473.8909)
    image = Image.new("RGB", (2, 2))
    pts = [i / 2 for i in range(948)] + [473.8561444444]
    monkeypatch.setattr(frame_provenance, "decode_pts", lambda p: ((t, image) for t in pts))
    times = [t for _, _, t in FrameStream("video.mp4", 2, 474.176, crop_to=None)]
    assert len(times) == 948 and times[-1] == 473.5
    with pytest.raises(ValueError, match="truncated"):
        prepare_inputs.video_end("video.mp4", 628.665)
    video.duration = 40000000
    with pytest.raises(ValueError, match="truncated"):
        prepare_inputs.video_end("video.mp4", 474.176)


def test_late_usage_before_goaway():
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    from fluid.baselines.gemini_live import backend
    a = NS(model=backend.MODEL_DEFAULT, budget_usd=None)
    bot = backend.GeminiBackend(a)
    ctx = NS(args=a, rec=Mock(epoch=2), clock=Mock())
    ctx.clock.media.return_value = 20
    st = backend._State()
    msg = NS(usage_metadata=NS(prompt_token_count=1000), go_away=NS(time_left=1))
    assert bot._on_message(msg, ctx, st) == "goaway"
    assert bot.cost_usd > 0
    ctx.rec.add_usage.assert_called_once()
    a.budget_usd = bot.cost_usd * 2
    next_state = backend._State()
    assert bot._on_message(msg, ctx, next_state) == "error"
    assert next_state.dead.is_set() and "budget" in next_state.fatal


def test_gemini_local_error_does_not_reconnect(monkeypatch, tmp_path):
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock, Mock
    from fluid.baselines.gemini_live import driver
    run = AsyncMock(return_value={})
    monkeypatch.setattr(driver, "_run_one", run)
    monkeypatch.setattr(driver, "_write_products", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        driver.run_attempts(NS(), None, tmp_path, "", NS(mock=False, retries=3, budget_usd=1), None, None)
    run.assert_awaited_once()
    assert not (tmp_path / ".done").exists()


def test_interrupted_audio_required(tmp_path):
    from fluid.baselines.gemini_live import played_audio_transcription
    (tmp_path / "responses.jsonl").write_text(json.dumps(dict(response_id="r1", interrupted=True, text="hello")))
    with pytest.raises(FileNotFoundError):
        played_audio_transcription.apply(tmp_path, mode="asr")

def test_joyai_server_metadata(monkeypatch):
    from fluid.baselines.joyai.driver import server_metadata

    def models_only(url, timeout):
        if url == "http://server/v1/models":
            return io.BytesIO(b'{"data":[{"id":"served"}]}')
        assert url == "http://server/version"
        raise OSError("version unavailable")

    monkeypatch.setattr("urllib.request.urlopen", models_only)
    assert server_metadata("http://server/v1/", "served", formal=True) == {
        "served_model": "served", "version": "unknown", "max_model_len": "unknown"}
    with pytest.raises(ValueError, match="does not match"):
        server_metadata("http://server/v1", "other", formal=True)
