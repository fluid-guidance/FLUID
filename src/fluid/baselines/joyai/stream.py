"""JoyAI causal ASR grouping, frame encoding and streamed chat completions."""
from __future__ import annotations

import base64
import json
from functools import lru_cache
import urllib.request
from pathlib import Path

SILENCE = "</silence>"
RESPONSE = "</response>"
JOYAI_MAX_PIXELS = 262144      # upstream live_adapter AdapterConfig.max_pixels (per frame)


def frame_path(sess: dict, second: int, fps_src: int = 8) -> Path:
    """Mid-second frame of video second `second` (index 8*second+4) from the
    sealed causal frame cache of the input contract (fluid.data.
    frame_provenance.for_session; 768-px JPEG, content re-validated against the
    manifest). `sess` is the bench session dict (its task and sid select the
    cache). The frame must exist by the tick's capture time (source PTS <=
    second + 0.5); a later PTS is a contract error, never silently skipped."""
    from fluid.data.frame_provenance import for_session
    manifest = for_session(sess["task"], sess["sid"])
    path, row = manifest.get(second * fps_src + fps_src // 2, 768)
    if row["available_t"] > tick_capture_t(second) + 1e-9:
        raise ValueError("JoyAI frame not yet available")
    return path


def tick_capture_t(sec: int) -> float:
    """measured-rt/1: tick `sec` reads the mid-second frame (index 8*sec+4),
    which EXISTS at sec + 0.5; the tick's inference can start no earlier."""
    return float(sec) + 0.5


def tick_for_avail(t: float) -> int:
    """First tick whose frame capture time (sec + 0.5) is >= t: a text input
    available at t is queued before that tick's frame."""
    import math
    return max(0, math.ceil(float(t) - 0.5 - 1e-9))


def user_text_by_second_asr(finals) -> tuple[dict[int, str], dict[int, list]]:
    """Unified audio input under the measured-rt clock: inputs are consumed in
    arrival order; an ASR final that exists at t_avail rides on the first tick whose frame is
    captured at or after t_avail (tick ceil(t_avail - 0.5)); that tick's
    inference starts at max(sec + 0.5, gpu_free) >= t_avail. Returns
    (second -> text, second -> [AsrFinal]) — finals only, never partials."""
    by: dict[int, list] = {}
    for f in finals:
        by.setdefault(tick_for_avail(f.t_avail), []).append(f)
    return {k: " ".join(f.text for f in v) for k, v in by.items()}, by


def post_stream(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    """OpenAI-compatible chat completion with `stream: true`; returns the full
    content plus the arrival time (ms from request start) of every delta and
    the cumulative character count after it — measured-rt/1 token timing."""
    import time as _time
    data = json.dumps({**payload, "stream": True}).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    t0 = _time.perf_counter()
    from fluid.evaluation.protocol.stream_timing import record_snapshot
    text, deltas, trace = "", [], []
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if not isinstance(obj, dict):
                raise ValueError("invalid JoyAI event")
            if obj.get("error"):
                raise ValueError(f"JoyAI stream failed: {obj['error']}")
            if obj.get("choices") == [] and obj.get("usage"):
                continue
            if not isinstance(obj.get("choices"), list) or len(obj["choices"]) != 1 or finish is not None:
                raise ValueError("invalid JoyAI stream choices or data after finish")
            ch = obj["choices"][0]
            if not isinstance(ch, dict) or ch.get("index", 0) != 0:
                raise ValueError("invalid JoyAI choice")
            finish = ch.get("finish_reason")
            if finish == "length":
                raise ValueError("truncated JoyAI response (finish_reason=length)")
            if finish not in (None, "stop"):
                raise ValueError(f"JoyAI inference failed (finish_reason={finish})")
            delta = ch.get("delta", {})
            if not isinstance(delta, dict) or delta.get("tool_calls"):
                raise ValueError("unexpected JoyAI delta")
            d = delta.get("content")
            if d is not None and not isinstance(d, str):
                raise ValueError("expected a JoyAI text delta")
            if d:
                text += d
                deltas.append((len(text), round((_time.perf_counter() - t0) * 1000.0, 1)))
                record_snapshot(trace, text, deltas[-1][1])
        else:
            raise ValueError("JoyAI stream ended before [DONE]")
    if finish != "stop":
        raise ValueError("JoyAI stream missing successful finish_reason")
    total_ms = round((_time.perf_counter() - t0) * 1000.0, 1)
    return {"content": text, "finish_reason": finish, "deltas": deltas, "delta_trace": trace, "total_ms": total_ms,
            "first_token_ms": (deltas[0][1] if deltas else total_ms),
            "tokens_ms": [ms for _, ms in deltas]}


def data_url(path: Path, max_pixels: int = JOYAI_MAX_PIXELS) -> str:
    """Bound reuse to the active visual block and the current file identity."""
    return _data_url(path.read_bytes(), max_pixels)


@lru_cache(maxsize=140)
def _data_url(data, max_pixels):
    if max_pixels:
        from PIL import Image
        import io
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            if w * h > max_pixels:
                scale = (max_pixels / (w * h)) ** 0.5
                new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
                im = im.convert("RGB").resize(new_size, Image.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=95)
                url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                return url
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def split_decision(content: str) -> tuple[str, str]:
    """Only explicit action tokens constitute a decision (Appendix E.2)."""
    c = content.strip().removesuffix("<|im_end|>").strip()
    if c == SILENCE:
        return "silence", ""
    text = c.removeprefix(RESPONSE).strip()
    if not c.startswith(RESPONSE) or not text or RESPONSE in text or SILENCE in text or "<|" in text:
        raise ValueError("missing, empty or conflicting JoyAI action")
    # The released adapter speaks only the first line.
    return "response", " ".join(text.splitlines()[0].split())
