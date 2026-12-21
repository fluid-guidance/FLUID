"""Run the public drivers on fictional media. Only model / service boundaries are fake."""
import io
import json
import shlex
import sys
from dataclasses import make_dataclass
from unittest.mock import Mock
import wave
from pathlib import Path
from types import SimpleNamespace as NS

import av
import numpy as np
import pytest
import torch

from fluid.cli import main
from fluid.baselines.common import config, run_provenance, speech_transport
from fluid.data import loader
from fluid.data.input_contract import digest, sha_file
from fluid.evaluation import paths
from fluid.evaluation.matching.reference_matching import Encoder
from fluid.utils.io import read_jsonl, write_jsonl_atomic


def prepare(bench, tmp_path, monkeypatch):
    # A longer inventory than actual media exercises the same case as T55b.
    duration = 24
    manifest = bench / "manifest.json"
    doc = json.loads(manifest.read_text())
    for s in doc["sessions"]:
        s["media"]["paper_video_duration_s"] = duration
    manifest.write_text(json.dumps(doc))
    for s in loader.test_sessions(dataset="wtag"):
        with av.open(s["video"], "w") as video:
            stream = video.add_stream("mpeg4", rate=8)
            stream.width, stream.height = 64, 16
            for i in range(duration * 8):
                rgb = np.full((16, 64, 3), i, dtype=np.uint8)
                video.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
            video.mux(stream.encode())
        recipe = Path(s["audio_prep"])
        recipe.write_text(json.dumps(dict(json.loads(recipe.read_text()), duration_s=duration)))
        with wave.open(s["audio_user"], "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes((b"\0\0"*48000 + b"\0\x20"*16000)*(duration//4))
        events = []
        for k, (end, text) in enumerate([(1, "okay"), (6, "where does it go?"), (duration, "")]):
            stamp = dict(t_audio_end=end, t_avail=end + .25)
            events.append(dict(ev="chunk", k=k, **stamp))
            if text:
                events.append(dict(ev="final", chunk=k, utt=k, text=text,
                                   t_onset_audio=end-1, t_offset_audio=end, **stamp))
        meta = dict(ev="meta", model="nvidia/nemotron-speech-streaming-en-0.6b", audio_dur_s=duration,
                    audio_sha256=sha_file(s["audio_user"]), events_sha256=digest(events), n_chunks=3,
                    n_finals=2, lookahead_tokens=6, end_silence_s=.55)
        write_jsonl_atomic(str(tmp_path / "asr" / "framing" / s["sid"] / "asr_stream.jsonl"), [meta, *events])
    out = tmp_path / "inputs"
    assert main(["data", "prepare-inputs", "--out", str(out), "--dataset", "wtag", "--asr-root",
                 str(tmp_path / "asr"), "--expect-lookahead", "6", "--expect-endpoint", ".55", "--frames", "all"]) == 0
    monkeypatch.setenv("FLUID_INPUT_CONTRACT", str(out / "input_contract.json"))
    monkeypatch.delenv("FLUID_DIAGNOSTIC_INPUTS", raising=False)


class TTS:
    base = "synthetic"

    def __init__(self, **kwargs):
        self.run_namespace = kwargs["namespace"]

    def health(self):
        return dict(device="cuda", server_identity="synthetic", engine="mock")

    def synth(self, text, **kwargs):
        assert text.strip()
        return dict(synth_ms=40, ttfa_ms=20, duration_s=.3, cached=False, wav="synthetic")


def weights(tmp, monkeypatch, system):
    pa = system == "proassist_8b"
    var, revision, _ = config.MODEL_PINS[system]
    monkeypatch.setenv(var, str(tmp))
    monkeypatch.setattr(run_provenance, "vendor_identity", lambda path, package: dict(revision=revision, modified=False))
    ckpt, base = tmp / "ckpt", tmp / "base"
    ckpt.mkdir()
    base.mkdir()
    (ckpt / "adapter_config.json").write_text(json.dumps(dict(
        base_model_name_or_path="Meta-Llama-3.1-8B-Instruct" if pa else "Meta-Llama-3-8B-Instruct",
        peft_type="LORA", r=128, lora_alpha=256, task_type="CAUSAL_LM",
        modules_to_save=["mm_projector" if pa else "connector"],
        target_modules="model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|lm_head$")))
    (base / "config.json").write_text(json.dumps(dict(model_type="llama", hidden_size=4096, num_hidden_layers=32,
        vocab_size=128256, max_position_embeddings=131072 if pa else 8192)))
    if pa:
        cfg = json.loads((base / "config.json").read_text())
        (ckpt / "config.json").write_text(json.dumps(dict(cfg, llm_pretrained="/training/Llama-3.1-8B-Instruct",
                                                         vision_pretrained="google/siglip-so400m-patch14-384")))
    shard = base / "model.safetensors"
    shard.write_bytes(b"base")
    adapter = ckpt / "adapter_model.safetensors"
    adapter.write_bytes(b"synthetic")
    monkeypatch.setitem(config.MODEL_PINS, system, (var, revision, sha_file(adapter)))
    args = NS(run_purpose="formal", ckpt=ckpt, llama=base)
    identity = config.model_identity(args, system)
    spec = ckpt / "adapter_config.json"
    original = spec.read_text()
    spec.write_text(json.dumps(dict(json.loads(original), lora_alpha=32)))
    with pytest.raises(ValueError, match="incompatible"):
        config.model_identity(args, system)
    spec.write_text(original)
    adapter.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="weights"):
        config.model_identity(args, system)
    adapter.write_bytes(b"synthetic")
    shard.write_bytes(b"replacement")
    assert config.model_identity(args, system) != identity
    return ["--ckpt", str(ckpt), "--llama", str(base)]


def test_proassist_identity(tmp_path, monkeypatch):
    system = "proassist_8b"
    _, ckpt, _, base = weights(tmp_path, monkeypatch, system)
    args = NS(run_purpose="formal", ckpt=ckpt, llama=base)
    path = Path(ckpt) / "config.json"
    original = json.loads(path.read_text())
    # Cached Hub IDs and renamed local directories must resolve to the same files.
    model_id = "meta-llama/Llama-3.1-8B-Instruct"
    snapshot = Mock(return_value=base)
    monkeypatch.setitem(sys.modules, "huggingface_hub", NS(snapshot_download=snapshot))
    path.write_text(json.dumps(dict(original, llm_pretrained=model_id)))
    args.llama = model_id
    assert config.model_identity(args, system)["base"] == "Meta-Llama-3.1-8B-Instruct"
    snapshot.assert_called_once_with(repo_id=model_id, local_files_only=True)
    for mismatch in (dict(llm_pretrained="meta-llama/Meta-Llama-3-8B-Instruct"),
                     dict(chat_formatter_cls="OtherChat"), dict(num_key_value_heads=16),
                     dict(_name_or_path="unrelated/model")):
        path.write_text(json.dumps({**original, **mismatch}))
        with pytest.raises(ValueError, match="incompatible"):
            config.model_identity(args, system)
    path.write_text(json.dumps(original))
    base_cfg = Path(base) / "config.json"
    base_cfg.write_text(json.dumps(dict(json.loads(base_cfg.read_text()), _name_or_path="other/model")))
    with pytest.raises(ValueError, match="incompatible"):
        config.model_identity(args, system)


class Tokenizer:
    chat_formatter = None
    eos_token = "<|eot_id|>"

    def __init__(self):
        self.text = []

    def decode(self, ids, **kwargs):
        return "Insert hook." if 2 in ids else ""

    def apply_chat_template(self, messages, **kwargs):
        if kwargs.get("add_stream_prompt"):
            return torch.tensor([[4]])
        return ("]" if kwargs.get("add_stream_generation_prompt") else "") + "\nAssistant:"

    def __call__(self, text, **kwargs):
        self.text.append(text)
        return NS(input_ids=torch.tensor([[0 if text == "," else 4]]))


class Processor:
    def __init__(self, tok, *args):
        self.tok = tok

    def get_input_sequence(self, n, msgs, **kwargs):
        self.tok.text.extend(m["content"] for m in msgs)
        return torch.tensor([[4]]), None

    def cleanup_text(self, text):
        return [text]


def logits(token):
    out = torch.zeros(1, 1, 5)
    out[0, 0, token] = 20
    return out


class ProAssist:
    config = NS(w2t_target_id=0, eos_token_id=1)
    device, dtype = "cpu", torch.float32

    def __init__(self):
        self.steps = []

    def joint_embed(self, ids, images):
        assert images.shape == (1, 3, 384, 384)
        return ids

    def get_input_embeddings(self):
        return lambda x: x

    def forward(self, inputs_embeds, past_key_values, **kwargs):
        n = past_key_values[0][0].shape[2] if past_key_values else 0
        gate = inputs_embeds.item() == 4
        if gate:
            self.steps.append(n)
        cache = ((torch.zeros(1, 1, n+1),),)
        return NS(past_key_values=cache, logits=logits(2 if gate else 1),
                  w2t_probs=torch.tensor([[0.01 if n in (13, 29, 40) else .99]]))


class VideoLLM:
    config = NS(frame_resolution=16, hidden_size=1, frame_token_interval_id=0, eos_token_id=1)
    device, dtype = "cpu", torch.float32

    def __init__(self):
        self.frames = self.crops = self.length = 0

    def get_input_embeddings(self):
        return lambda ids: ids.float()

    def visual_embed(self, frame):
        self.frames += 1
        return torch.ones(1, 10, 1) * 3

    def get_seq_length(self):
        return self.length

    def crop(self, n):
        assert self.length > n
        self.crops += 1
        self.length = n

    def __call__(self, inputs_embeds, past_key_values, **kwargs):
        if past_key_values is None:
            self.length = 0
        self.length += inputs_embeds.shape[1]
        last = inputs_embeds[0, -1, 0].item()
        token = (2 if self.frames % 14 == 0 else 0) if last == 3 else (1 if last == 2 else 2)
        return NS(logits=logits(token), past_key_values=self)


def evaluate(monkeypatch, out):
    calls = []

    def reply(req, timeout):
        if isinstance(req, str):
            return io.BytesIO(b'{"data":[{"id":"Qwen3.8-27B"}]}')
        calls.append(json.loads(req.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": '{"grade":4,"reason":"fixture"}'}}]}).encode())

    monkeypatch.setattr("urllib.request.urlopen", reply)
    monkeypatch.setattr(Encoder, "_load_model", lambda self: NS(
        encode=lambda texts, **kwargs: np.ones((len(texts), 1), dtype=np.float32)))
    assert main(["eval", "score", "--predictions", str(out), "--dataset", "wtag", "--teacher-forced",
                 "--run-id", "cpu", "--judge-url", "http://localhost"]) == 0
    manifest = json.loads(Path(paths.run_dir("cpu", "manifest.json")).read_text())
    assert len(manifest["metrics"]) == 4 and manifest["sessions"] == ["framing_S1", "framing_S2"]
    assert Path(paths.run_dir("cpu", "summary.json")).stat().st_size and calls
    assert all(c["temperature"] == 0 and not c["chat_template_kwargs"]["enable_thinking"] for c in calls)
    return {c["messages"][0]["content"] for c in calls}


@pytest.mark.parametrize("name", ["joyai", "proassist", "videollm-online", "gemini-live"])
def test_cpu_driver(name, synthetic_bench, tmp_path, monkeypatch):
    prepare(synthetic_bench, tmp_path, monkeypatch)
    run = tmp_path / "run"
    profile = Path(__file__).parents[2] / "configs" / "baselines" / (name + ".args")
    cmd = ["baseline", name, "--task", "wtag", "--out-root", str(run),
           *shlex.split(profile.read_text(), comments=True)]
    if name != "gemini-live":
        monkeypatch.setattr(speech_transport, "TtsClient", TTS)
        cmd += ["--asr-root", str(tmp_path / "asr")]
    session = run / "framing/S1"
    if name == "joyai":
        hw = tmp_path / "host.hw"
        hw.write_text("synthetic\n")
        cmd += ["--server-hw-file", str(hw), "--run-purpose", "formal"]
        ticks = []

        def respond(req, timeout):
            if isinstance(req, str):
                if req.endswith("/version"):
                    return io.BytesIO(b'{"version":"0.11.2"}')
                assert req.endswith("/v1/models")
                return io.BytesIO(b'{"data":[{"id":"jdopensource/JoyAI-VL-Interaction","max_model_len":35840}]}')
            ticks.append(json.loads(req.data)["messages"])
            text = "</response>Insert hook. Pull gently." if len(ticks) % 24 in (7, 15, 21) else "</silence>"
            ch = {"delta": {"content": text}, "finish_reason": "stop"}
            body = json.dumps({"choices": [ch]})
            return io.BytesIO(f"data: {body}\ndata: [DONE]\n".encode())

        # The first request fails before the first completed tick. No other session
        # should be bound, and resumption must keep the original identity.
        monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout:
                            respond(req, timeout) if isinstance(req, str) else io.BytesIO(b"data: [DONE]\n"))
        with pytest.raises(ValueError, match="finish_reason"):
            main(cmd)
        assert (session / "error.log").exists() and not (session / ".done").exists()
        assert not (run / "framing/S2").exists()
        with pytest.raises(ValueError, match="resume-incomplete"):
            main(cmd)
        cmd.append("--resume-incomplete")
        monkeypatch.setattr("urllib.request.urlopen", respond)
    elif name == "gemini-live":
        cmd += ["--mock", "--pace", "0", "--reconnect-delay", "0"]
    else:
        tok = Tokenizer()
        if name == "proassist":
            from fluid.baselines.proassist import driver
            model = ProAssist()
            cmd += ["--run-purpose", "formal"]
            model.init_multimodal_modules = Mock()
            model.init_vision_encoder = Mock()
            model.eval = Mock()
            base = Mock(return_value=model)
            adapter = Mock(return_value=NS(merge_and_unload=lambda: model))
            monkeypatch.setitem(sys.modules, "peft", NS(PeftModel=NS(from_pretrained=adapter)))
            def load_config(settings):
                assert settings["llm_pretrained"] == "meta-llama/Meta-Llama-3.1-8B-Instruct"
                assert settings["vision_pretrained"] == "google/siglip-so400m-patch14-384"
                return NS(**settings)

            monkeypatch.setattr(driver, "_import_mmassist", lambda: dict(
                prompts=["fixture"], StreamProcessor=Processor,
                ProActLlamaConfig=NS(from_dict=load_config),
                ProActLlamaForCausalLM=NS(from_pretrained=base),
                build_tokenizer_and_update_config=lambda cfg: tok))
        else:
            from fluid.baselines.videollm_online import driver
            model = VideoLLM()
            cmd += ["--frame-budget", "16", "--replay-s", "3"]
            model.to = Mock()
            model.eval = Mock()
            build = Mock(return_value=(model, None))
            args_type = make_dataclass("Arguments", ["llm_pretrained", "resume_from_checkpoint",
                                                      "attn_implementation", "output_dir", "report_to"])
            monkeypatch.setattr(config, "use_checkout", lambda var, package: None)
            monkeypatch.setitem(sys.modules, "models", NS(build_model_and_tokenizer=build))
            monkeypatch.setitem(sys.modules, "models.arguments_live", NS(LiveOnePlusTrainingArguments=args_type))
            monkeypatch.setitem(sys.modules, "models.tokenization_live", NS(
                build_live_tokenizer_and_update_config=lambda path, cfg: tok))
        monkeypatch.setattr(driver, "hardware_info", lambda: {"gpus": ["synthetic"], "n_gpus": 1})
        cmd += [*weights(tmp_path, monkeypatch, driver.SYSTEM), "--device", "cpu"]
        # Exercise the real loading sequence and fail before frame 0. Restart in
        # the same directory as a separate CLI invocation.
        loader_call = base if name == "proassist" else build
        loader_call.side_effect = RuntimeError("unavailable checkpoint")
        with pytest.raises(RuntimeError, match="unavailable checkpoint"):
            main(cmd)
        assert not (session / "completion.json").exists() and not (run / "framing/S2").exists()
        loader_call.side_effect = None
        loader_call.reset_mock()
        cmd.append("--resume-incomplete")

    assert main(cmd) == 0
    assert (session / ".done").exists()
    if name != "gemini-live":
        assert (session / "resume_log.jsonl").exists() and not (session / "error.log").exists()
        exposures = read_jsonl(str(session / "exposure.jsonl"))
        assert len(exposures) == 2 and all(x["t"] >= x["sched_t"] >= x["t_audio_end"] for x in exposures)
    params = json.loads((session / "run_params.json").read_text())
    stats = params["stats"]
    if name == "proassist":
        base.assert_called_once()
        assert base.call_args.args == (str(tmp_path / "base"),)
        assert base.call_args.kwargs["device_map"] == "cpu"
        assert not base.call_args.kwargs.get("ignore_mismatched_sizes")
        model.init_multimodal_modules.assert_called_once()
        model.init_vision_encoder.assert_called_once()
        adapter.assert_called_once_with(model, str(tmp_path / "ckpt"))
        assert base.call_args.kwargs["config"].llm_pretrained == str(tmp_path / "base")
        assert model.steps == list(range(48)) * 2 and stats["voiced"] == 3
    elif name == "videollm-online":
        build.assert_called_once()
        model.to.assert_called_once_with("cpu")
        assert build.call_args.kwargs["torch_dtype"] == "auto"
        assert params["time_model"]["precision"] == str(model.dtype)
        assert build.call_args.kwargs["resume_from_checkpoint"] == str(tmp_path / "ckpt")
        assert build.call_args.kwargs["is_training"] is False
        assert model.frames == 96 and model.crops > 0 and stats["user_turns_backchannel_stream"] == 1
        resets = read_jsonl(str(session / "context_resets.jsonl"))
        assert resets[0]["frame"] == 16 and resets[0]["replayed_frames"] == 6
    elif name == "joyai":
        assert params["serving"] == {"served_model": "jdopensource/JoyAI-VL-Interaction",
                                      "version": "0.11.2", "max_model_len": 35840}
        assert params["time_model"]["max_model_len"] == 35840
        assert params["time_model"]["precision"] == "unknown"
        assert len(ticks) == 48 and stats["ticks_ok"] == 24
        assert "where does" not in str(ticks[5]) and "where does" in str(ticks[6])
        assert "Insert hook." not in str(ticks[7])
    else:
        assert params["time_model"]["hardware"]["source"] == "offline mock"
        assert params["time_model"]["backend"] == "offline mock"
        assert len(stats["backend"]["epochs"]) >= 2 and stats["feed"]["frames"] == 24
    if name in ("proassist", "videollm-online"):
        assert "where does" in str(tok.text) and "Insert hook." not in str(tok.text)
    assert main(["baseline", "verify", str(run), "--dataset", "wtag"]) == 1
    out = tmp_path / "pred"
    assert main(["baseline", "export", "--run-root", str(run), "--dataset", "wtag",
                 "--out", str(out), "--allow-subset"]) == 0
    rows = read_jsonl(str(out / "framing_S1.jsonl"))
    assert rows and all(r["t_decided"] <= r["t"] < r["t_end"] for r in rows)
    assert any(r["gt_last_uid"] is not None for r in rows)
    assert main(cmd) == 0
    prompts = evaluate(monkeypatch, out)
    if name == "joyai":
        timeline = read_jsonl(str(session / "speech_timeline.jsonl"))
        first = [e for e in timeline if e["utt"] == "resp_0001"]
        for event_name in ("tts_synth_done", "content_ready", "playback_start", "playback_end"):
            assert [e["seg"] for e in first if e["ev"] == event_name] == ["resp_0001.0", "resp_0001.1"]
        response = read_jsonl(str(session / "responses.jsonl"))[0]
        assert [e["t"] for e in first if e["ev"] == "tts_synth_done"] == [
            seg["tts_free_at"] for seg in response["timing"]["tts"]]
        start, end, next_start, last_end = [e["t"] for e in first if e["ev"].startswith("playback_")]
        assert start < end == next_start < last_end
        assert len(rows) == 3 and (rows[0]["t"], rows[0]["t_end"]) == (start, last_end)
        from fluid.evaluation.judges import content, event
        assert prompts == {content.JUDGE_SYSTEM, *event.JUDGE_SYSTEM_BY_SIDE.values()}
    if name in ("proassist", "videollm-online"):
        loader_call.assert_called_once()
    (session / "responses.jsonl").write_text("")
    assert main(["baseline", "export", "--run-root", str(run), "--dataset", "wtag",
                 "--out", str(tmp_path / "broken"), "--allow-subset"]) == 2
    assert not (tmp_path / "broken").exists()


def test_silence_and_tts_failure(synthetic_bench, tmp_path, monkeypatch):
    prepare(synthetic_bench, tmp_path, monkeypatch)
    run = tmp_path / "raw"
    cmd = ["baseline", "joyai", "--task", "framing", "--sid", "S1", "--gt-history", "--speech",
           "--asr-root", str(tmp_path / "asr"), "--out-root", str(run), "--max-seconds", "2"]
    monkeypatch.setattr(speech_transport, "TtsClient", TTS)
    text = "</response>Hello."

    def reply(req, timeout):
        ch = {"delta": {"content": text}, "finish_reason": "stop"}
        body = json.dumps({"choices": [ch]})
        return io.BytesIO(f"data: {body}\ndata: [DONE]\n".encode())

    monkeypatch.setattr("urllib.request.urlopen", reply)
    monkeypatch.setattr(TTS, "synth", lambda *a, **k: dict(ttfa_ms=20, synth_ms=10, duration_s=.2, cached=False))
    with pytest.raises(RuntimeError, match="invalid playback timing"):
        main(cmd)
    out = run / "framing/S1"
    assert not (out / ".done").exists()
    text = "</silence>"
    assert main([*cmd, "--resume-incomplete"]) == 0
    assert json.loads((out / "run_params.json").read_text())["time_model"]["hardware"] == {"source": "unknown"}
    assert (out / "responses.jsonl").read_bytes() == b""
    assert len(read_jsonl(str(out / "ticks.jsonl"))) == 2
    assert main(["baseline", "export", "--run-root", str(run), "--dataset", "wtag",
                 "--allow-subset", "--out", str(tmp_path / "silent")]) == 0
    assert (tmp_path / "silent/framing_S1.jsonl").read_bytes() == b""
    assert not (tmp_path / "silent/framing_S2.jsonl").exists()
