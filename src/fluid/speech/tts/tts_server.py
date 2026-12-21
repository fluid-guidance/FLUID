#!/usr/bin/env python3
"""Kokoro HTTP server. Model dependencies stay in this process.

POST /tts {"text", "voice"=<engine default>, "speed"=1.0}
  -> {"duration_s","synth_ms","ttfa_ms","n_chunks","wav","sample_rate","cached","engine","voice"}
GET /health -> 200 {"ok", "engine", "voice", "sample_rate", "streaming_output"}

Streaming semantics: the engine's synth_stream() yields audio chunks in
playback order; `ttfa_ms` (time to the first chunk; measured-rt/1: a cache
hit returns the value measured at the first synthesis, never 0) is the live-mode
first-audible latency of the engine, `synth_ms` the whole synthesis. Both
are recorded per call and enter the session clock (measured-rt/1). Results are
cached by (engine, voice, speed, text) so stimuli are reproducible; a cache hit
reports the ttfa_ms / synth_ms MEASURED at the first synthesis, never 0.

Run:  fluid speech tts-server --engine kokoro --device cuda --port 8071 --endpoint-file <file>
      (the endpoint file receives http://<host>:<port>; the baseline drivers read it)
"""
import argparse
import hashlib
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from fluid.speech.tts.kokoro import Kokoro

ENGINE = None
CACHE_DIR = None
SERVER_IDENTITY = {}
# ThreadingHTTPServer serves requests concurrently, but seeding is a
# process-global write and engines are not documented thread-safe:
# serialize synthesis; cache hits stay lock-free.
SYNTH_LOCK = threading.Lock()


def synth(text: str, voice: str | None, speed: float, *, run_namespace="warmup", fresh=False) -> dict:
    voice = voice or ENGINE.voice
    if voice != ENGINE.voice:
        raise ValueError(f"server engine {ENGINE.name} is pinned to voice {ENGINE.voice!r}; "
                         f"got {voice!r} (one voice per server; start another server)")
    key = hashlib.sha256(json.dumps([SERVER_IDENTITY, run_namespace, voice, speed, text],
                                   sort_keys=True).encode()).hexdigest()
    wav_path = os.path.join(CACHE_DIR, f"{key}.wav")
    meta_path = os.path.join(CACHE_DIR, f"{key}.json")
    def _hit(meta: dict) -> dict | None:
        # measured-rt/1: the cache is a determinism / speed device, never a
        # latency estimate. A hit reports the TTFA / synth wall-clock that was
        # MEASURED when this text was first synthesized on this engine + device
        # (the deployed system would pay it every time); an entry without a
        # measured timing is re-synthesized.
        if meta.get("ttfa_ms_measured") is None:
            return None
        meta = dict(meta)
        meta["cached"] = True
        meta["ttfa_ms"] = meta["ttfa_ms_measured"]
        meta["synth_ms"] = meta["synth_ms_measured"]
        meta["timing_source"] = "measured at first synthesis (same engine/device)"
        return meta
    if not fresh and os.path.exists(meta_path):
        with open(meta_path) as f:
            hit = _hit(json.load(f))
        if hit is not None:
            return hit
    with SYNTH_LOCK:
        if not fresh and os.path.exists(meta_path):       # lost the race: another request
            with open(meta_path) as f:      # synthesized it while we waited
                hit = _hit(json.load(f))
            if hit is not None:
                return hit
        t0 = time.monotonic()
        chunks, ttfa = [], None
        for c in ENGINE.synth_stream(text, speed=speed):
            if ttfa is None:
                ttfa = (time.monotonic() - t0) * 1000.0
            chunks.append(np.asarray(c, dtype=np.float32).reshape(-1))
        synth_ms = (time.monotonic() - t0) * 1000.0
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        sr = ENGINE.sample_rate
        tmp = wav_path + ".tmp"
        import soundfile as sf
        sf.write(tmp, audio, sr, format="WAV")   # extension-less tmp name:
        os.replace(tmp, wav_path)           # meta written after wav: a meta
        meta = {"duration_s": round(len(audio) / sr, 3),   # file implies a
                "synth_ms": round(synth_ms, 1), "ttfa_ms": round(ttfa or 0.0, 1),
                "synth_ms_measured": round(synth_ms, 1), "ttfa_ms_measured": round(ttfa or 0.0, 1),
                "timing_source": "measured now",
                "n_chunks": len(chunks), "wav": wav_path,   # whole wav
                "sample_rate": sr, "cached": False, "engine": ENGINE.name, "voice": voice,
                "server_identity": SERVER_IDENTITY, "run_namespace": run_namespace}
        with open(meta_path + ".tmp", "w") as f:
            json.dump(meta, f)
        os.replace(meta_path + ".tmp", meta_path)
        return meta


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):     # quiet
        pass

    def _send(self, code: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, **ENGINE.info(), "server_identity": SERVER_IDENTITY})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/tts":
            self._send(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n))
            text = req["text"].strip()
            if not text:
                self._send(400, {"error": "empty text"})
                return
            if req.get("server_identity") != SERVER_IDENTITY or not req.get("run_namespace"):
                self._send(409, {"error": "TTS server/run identity mismatch"})
                return
            meta = synth(text, req.get("voice"), float(req.get("speed", 1.0)),
                         run_namespace=req["run_namespace"], fresh=bool(req.get("fresh", False)))
            self._send(200, meta)
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


def main(argv=None):
    global CACHE_DIR, ENGINE, SERVER_IDENTITY
    ap = argparse.ArgumentParser(prog="fluid speech tts-server", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["kokoro"], default="kokoro")
    ap.add_argument("--voice", default=None, help="engine default if omitted")
    ap.add_argument("--device", default=None, help="cuda|cpu (engine default if omitted)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8071)
    ap.add_argument("--cache-dir", default=None,
                    help="synthesis cache (default ./tts_cache/<engine>__<voice>__<device>)")
    ap.add_argument("--endpoint-file", default=None,
                    help="file that receives the server URL (what the baseline drivers read); printed when omitted")
    args = ap.parse_args(argv)

    kw = {}
    if args.device:
        kw["device"] = args.device
    ENGINE = Kokoro(voice=args.voice, **kw)
    import uuid
    import torch
    SERVER_IDENTITY = {"launch_namespace": uuid.uuid4().hex, "engine": ENGINE.info(),
                       "engine_kwargs": kw, "torch": torch.__version__, "cuda": torch.version.cuda,
                       "host": os.uname().nodename,
                       "code_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
    # cache per (engine, voice, device): CPU and GPU kernels of the same engine
    # are not guaranteed sample-identical, and stimuli must be reproducible
    CACHE_DIR = args.cache_dir or os.path.join(os.getcwd(), "tts_cache",
                                               f"{ENGINE.name}__{ENGINE.voice}__{ENGINE.device}".replace("/", "_"))
    os.makedirs(CACHE_DIR, exist_ok=True)
    ENGINE.warmup()                          # warm load before advertising
    _ = synth("Warm up.", None, 1.0)         # first-call graph warmup (cached)

    host = args.host
    server = ThreadingHTTPServer((host, args.port), Handler)
    if args.endpoint_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.endpoint_file)), exist_ok=True)
        with open(args.endpoint_file, "w") as f:
            f.write(f"http://{host}:{args.port}")
    print(f"[tts_server] ready http://{host}:{args.port} engine={ENGINE.name} "
          f"voice={ENGINE.voice} sr={ENGINE.sample_rate} cache={CACHE_DIR}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
