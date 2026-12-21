"""Kokoro-82M (hexgrad), the TTS engine of every run. Non-autoregressive; it
samples noise at inference, so a fixed torch seed per call makes it
byte-deterministic. Streams one chunk per Kokoro phrase split."""
from __future__ import annotations

from typing import Iterator

import numpy as np


class Kokoro:
    streaming_text_input = False
    name = "kokoro"
    sample_rate = 24000
    deterministic = True
    default_voice = "af_heart"
    streaming_output = True

    def __init__(self, voice: str | None = None, device: str = "cpu", seed: int = 0):
        self.voice = voice or self.default_voice
        self.device = device
        self.seed = seed
        from kokoro import KPipeline
        self.pipe = KPipeline(lang_code="a", device=device)

    def synth_stream(self, text: str, speed: float = 1.0) -> Iterator[np.ndarray]:
        import torch
        torch.manual_seed(self.seed)
        for _, _, audio in self.pipe(text, voice=self.voice, speed=speed):
            a = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            yield a.astype(np.float32)

    def warmup(self):
        for _ in self.synth_stream("Warm up."):
            pass

    def info(self) -> dict:
        return {"engine": self.name, "voice": self.voice, "sample_rate": self.sample_rate,
                "deterministic": self.deterministic, "streaming_output": self.streaming_output,
                "streaming_text_input": self.streaming_text_input, "device": self.device,
                "seed": self.seed}
