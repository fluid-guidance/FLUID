"""Stdlib HTTP client for the TTS server (`fluid speech tts-server`, Kokoro).

The client stays stdlib-only: heavy TTS deps live in the server process,
mirroring the vLLM server pattern. Endpoint discovery: an explicit endpoint
file, else `$FLUID_TTS_ENDPOINT_FILE`, else the URL in `$FLUID_TTS_URL`.
"""
from __future__ import annotations

import json
import os
import urllib.request

from fluid.utils import env as _env


def endpoint_candidates(explicit: str | None = None) -> list[str]:
    """Endpoint FILES to read, in order (an explicit file never falls back)."""
    if explicit:
        return [explicit]
    return [os.environ[_env.TTS_ENDPOINT_FILE]] if os.environ.get(_env.TTS_ENDPOINT_FILE) else []


def read_endpoint(path: str | None = None) -> str:
    for p in endpoint_candidates(path):
        if os.path.exists(p):
            with open(p) as f:
                return f.read().strip()
    if not path and os.environ.get(_env.TTS_URL):
        return os.environ[_env.TTS_URL].strip()
    raise FileNotFoundError(f"no TTS endpoint: pass an endpoint file, or set {_env.TTS_ENDPOINT_FILE} / {_env.TTS_URL}")


class TtsClient:
    def __init__(self, base_url: str | None = None,
                 endpoint_file: str | None = None, timeout_s: float = 60.0, *,
                 namespace: str, fresh: bool):
        self.base = (base_url or read_endpoint(endpoint_file)).rstrip("/")
        self.timeout_s = timeout_s
        self.server_identity = None
        self.run_namespace = namespace
        self.fresh = fresh

    def synth(self, text: str, voice: str | None = None,
              speed: float = 1.0) -> dict:
        """-> {"duration_s", "synth_ms", "ttfa_ms", "n_chunks", "wav", "cached",
        "sample_rate", "engine", "voice"}. voice=None = the server's pinned voice."""
        if self.server_identity is None:
            health = self.health() or {}
            self.server_identity = health.get("server_identity")
        if not self.server_identity or not self.run_namespace:
            raise RuntimeError("TTS requires a namespaced server and a bound run freeze")
        payload = {"text": text, "voice": voice, "speed": speed,
                   "server_identity": self.server_identity, "run_namespace": self.run_namespace,
                   "fresh": self.fresh}
        return self._http_synth(payload)

    def _http_synth(self, payload: dict) -> dict:
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            self.base + "/tts", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            result = json.loads(r.read())
            if result.get("server_identity") != self.server_identity or result.get("run_namespace") != self.run_namespace:
                raise ValueError("TTS response identity mismatch")
            return result

    def health(self) -> dict | None:
        try:
            req = urllib.request.Request(self.base + "/health")
            with urllib.request.urlopen(req, timeout=5.0) as r:
                return json.loads(r.read()) if r.status == 200 else None
        except Exception:
            return None
