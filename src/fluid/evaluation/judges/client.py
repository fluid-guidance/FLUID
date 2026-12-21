"""The evaluation judge client + verdict-cache discipline shared by the
judge-dependent scorers (LLM-Judged F1 and intervention matching —
Reactive / Proactive Correct, Evidence Latencies).

ONE registered judge (JUDGE_* below): Qwen3.8-27B served by
vLLM (OpenAI-compatible chat endpoint), temperature 0, thinking disabled per
request, strict-JSON verdicts parsed by the callers. The live endpoint comes
from --server-url / --judge-url, else `$FLUID_JUDGE_URL`, else the URL inside
`$FLUID_JUDGE_ENDPOINT_FILE` (docs/evaluation.md, "Serving the judge").

Modes: live (the endpoint judges cache misses) or offline (no endpoint: every
verdict must come from the cache; a miss raises JudgeUnavailable). Failures
never degrade into a default score — after the bounded retries a JudgeError
propagates and aborts the scorer.

Verdict caches (VerdictCache) are keyed on sha256(prompt name, prompt sha256,
full judge input) — the input contains the dialogue-history block, the task
state and the utterances, so context is part of the key by construction; the
cache file sits under caches/judge/<role>/<judge tag>/<prompt sha12>/ so a
judge or prompt change can never hit another configuration's verdicts.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request


# The judge: one model and decoding configuration for every judged metric, for every system and run
# (paper Appendix C.8): Qwen3.8-27B (bf16) behind an OpenAI-compatible server, temperature 0,
# thinking disabled, strict-JSON verdicts. FLUID_JUDGE_MODEL / FLUID_JUDGE_TAG select another judge
# for experiments; its verdict caches live under its own tag and never mix with the registered one.
REGISTERED_JUDGE_MODEL = "Qwen3.8-27B"
REGISTERED_JUDGE_TAG = "vllm_qwen38-27b_temp0"
JUDGE_BACKEND = "vllm"
JUDGE_MODEL = os.environ.get("FLUID_JUDGE_MODEL", REGISTERED_JUDGE_MODEL)       # served-model-name
JUDGE_MODEL_PATH = os.environ.get("FLUID_JUDGE_MODEL_PATH")                      # local weights path (provenance only)
JUDGE_TEMPERATURE = 0
JUDGE_TAG = os.environ.get("FLUID_JUDGE_TAG", REGISTERED_JUDGE_TAG)             # verdict-cache directory tag
JUDGE_MAX_CONCURRENCY = int(os.environ.get("FLUID_JUDGE_CONCURRENCY", "8"))     # concurrent requests; throughput only
from fluid.utils import env as _env


class JudgeUnavailable(RuntimeError):
    """Raised on a cache miss in offline mode."""


class JudgeError(Exception):
    """A judge call failed after the bounded retries (transport, timeout,
    malformed output). Deliberately NOT a RuntimeError so the scorers'
    fail-closed handlers (which catch RuntimeError) do not swallow it."""


_JSON_RE = re.compile(r"\{.*\}", re.S)


class VllmJudge:
    """Qwen3.8-27B via the vLLM OpenAI-compatible chat endpoint. One system
    prompt + one user message per call; temperature 0; thinking off."""

    def __init__(self, base_url: str, model: str = JUDGE_MODEL,
                 timeout_s: float = 120.0, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s, self.retries = timeout_s, retries
        self.calls = {"ok": 0, "retried": 0, "failed": 0}
        self._lock = threading.Lock()
        if not self.health():
            raise JudgeError(f"judge endpoint not healthy or does not serve "
                             f"{model!r}: {self.base_url}")

    def served_models(self) -> list[str]:
        try:
            with urllib.request.urlopen(self.base_url + "/v1/models", timeout=5) as r:
                return [m["id"] for m in json.loads(r.read()).get("data", [])]
        except (urllib.error.URLError, OSError, ValueError, KeyError):
            return []

    def health(self) -> bool:
        return self.model in self.served_models()

    def identity(self) -> dict:
        return {"backend": JUDGE_BACKEND, "provider": "self-hosted vLLM",
                "model": self.model, "model_path": JUDGE_MODEL_PATH,
                "temperature": JUDGE_TEMPERATURE,
                "thinking": "disabled (chat_template_kwargs.enable_thinking=false)",
                "endpoint": self.base_url, "tag": JUDGE_TAG}

    def chat_json(self, system_prompt: str, user_text: str,
                  max_tokens: int = 200) -> dict | None:
        """One judged call -> parsed JSON object, or None when the model's
        output carried no parseable JSON (the caller decides how to fail
        closed). Raises JudgeError after the bounded retries on transport
        failures."""
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": user_text}],
            "temperature": JUDGE_TEMPERATURE, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode()
        last = None
        for attempt in range(1, self.retries + 1):
            try:
                req = urllib.request.Request(
                    self.base_url + "/v1/chat/completions", data=body,
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    out = json.loads(r.read())
                text = out["choices"][0]["message"]["content"] or ""
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
                with self._lock:
                    self.calls["ok"] += 1
                m = _JSON_RE.search(text)
                if not m:
                    return None
                try:
                    d = json.loads(m.group(0))
                except json.JSONDecodeError:
                    return None
                return d if isinstance(d, dict) else None
            except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
                last = e
                with self._lock:
                    self.calls["retried"] += 1
                time.sleep(2.0 * attempt)
        with self._lock:
            self.calls["failed"] += 1
        raise JudgeError(f"judge call failed after {self.retries} attempts: {last}")


def parse_grade(value):
    grade = value.get("grade") if isinstance(value, dict) else None
    if type(grade) is str and grade.strip() in ("1", "2", "3", "4", "5"):
        grade = int(grade)
    return grade if type(grade) is int and 1 <= grade <= 5 else None


def cache_identity():
    return {"version": 2, "model": JUDGE_MODEL, "tag": JUDGE_TAG,
            "revision": os.getenv("FLUID_JUDGE_REVISION") or "unspecified",
            "template": os.getenv("FLUID_JUDGE_TEMPLATE") or "unspecified",
            "temperature": JUDGE_TEMPERATURE, "thinking": False, "token_limits": [160, 256]}


def verdict_trace(prompt_name, user_text):
    from fluid.evaluation.judges.prompts import prompt_sha256
    sha = prompt_sha256(prompt_name)
    return {"prompt": prompt_name, "prompt_sha256": sha,
            "input_sha256": VerdictCache.key(prompt_name, sha, user_text)}


class VerdictCache:
    """Reject corrupt or ambiguous verdicts before scoring. Opening is read-only."""

    def __init__(self, path: str):
        self.path = path
        self.d = {}
        self._lock = threading.Lock()
        self.duplicates = 0
        if not os.path.exists(path):
            return
        conflicts, crossings, invalid = set(), set(), 0
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    key, value = row["k"], row["v"]
                    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
                        raise ValueError
                    grade = parse_grade(value)
                    if grade is None:
                        raise ValueError
                except (TypeError, KeyError, ValueError):
                    invalid += 1
                    continue
                if key in self.d:
                    self.duplicates += 1
                    previous = parse_grade(self.d[key])
                    if grade != previous:
                        conflicts.add(key)
                        if (grade >= 4) != (previous >= 4):
                            crossings.add(key)
                    # Same-grade explanations may vary. Keep deterministic metadata.
                    if json.dumps(value, sort_keys=True) >= json.dumps(self.d[key], sort_keys=True):
                        continue
                self.d[key] = value
        if invalid or conflicts:
            raise JudgeError(f"{path}: duplicates={self.duplicates}, invalid={invalid}, "
                             f"conflicts={len(conflicts)}, crossing grade 4={len(crossings)}; "
                             "provide an unambiguous read-only snapshot")

    @staticmethod
    def key(prompt_name: str, prompt_sha: str, user_text: str) -> str:
        return hashlib.sha256(f"{prompt_name}\x00{prompt_sha}\x00{user_text}"
                              .encode("utf-8")).hexdigest()

    def has(self, k: str) -> bool:
        return k in self.d

    def get(self, k: str):
        return self.d.get(k)

    def put(self, k: str, v: dict | None, **extra) -> None:
        if parse_grade(v) is None:
            raise JudgeError("expected a grade from 1 to 5")
        if os.environ.get("FLUID_VERDICT_SNAPSHOT"):
            raise JudgeError("verdict snapshots are read-only")
        with self._lock:
            if k in self.d:
                if parse_grade(v) != parse_grade(self.d[k]):
                    raise JudgeError(f"conflicting verdict for {k}")
                return
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")
            self.d[k] = v


def judge_json(client: VllmJudge | None, cache: VerdictCache, prompt_name: str,
               system_prompt: str, user_text: str, max_tokens: int = 200,
               **extra) -> tuple[dict | None, bool]:
    """Abort on a cache miss offline or a second malformed live verdict."""
    from fluid.evaluation.judges import prompts as P
    k = VerdictCache.key(prompt_name, P.prompt_sha256(prompt_name), user_text)
    if cache.has(k):
        return cache.get(k), True
    if client is None:
        raise JudgeUnavailable(f"offline mode: no cached {prompt_name} verdict "
                               f"for input digest {k}")
    v = client.chat_json(system_prompt, user_text, max_tokens=max_tokens)
    if parse_grade(v) is None:
        v = client.chat_json(system_prompt, user_text + "\nReturn STRICT JSON only; "
                             "keep the reason under 20 words.", max_tokens=max_tokens + 96)
    if parse_grade(v) is None:
        raise JudgeError(f"invalid {prompt_name} verdict after retry: {k}")
    cache.put(k, v, **extra)
    return v, False


def judge_many(fn, items: list, workers: int | None = None, key=None) -> list:
    """Apply fn(item) over items with a bounded thread pool (vLLM batches the
    concurrent requests); order preserved; the first exception propagates.
    `key(item)`: items with the same key are judged ONCE and share
    the verdict — identical judge inputs (a system repeating itself) must never
    reach the judge concurrently as separate cache misses."""
    workers = workers or JUDGE_MAX_CONCURRENCY
    if not items:
        return []
    if key is not None:
        uniq: dict = {}
        order = []
        for it in items:
            k = key(it)
            if k not in uniq:
                uniq[k] = it
                order.append(k)
        if len(order) < len(items):
            res = dict(zip(order, judge_many(fn, [uniq[k] for k in order], workers)))
            return [res[key(it)] for it in items]
    if workers <= 1 or len(items) == 1:
        return [fn(it) for it in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


# ---------------------------------------------------------------- factory

def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=5) as r:
            ids = [m.get("id") for m in json.loads(r.read().decode("utf-8")).get("data", [])]
        return JUDGE_MODEL in ids
    except Exception:  # noqa: BLE001
        return False


def endpoint_from_file() -> str | None:
    """The configured endpoint ($FLUID_JUDGE_URL, else the URL inside
    $FLUID_JUDGE_ENDPOINT_FILE) when it is healthy and serves the registered
    judge model; a dead endpoint is never silently reused."""
    cands = []
    url, endpoint_file = _env.get(_env.JUDGE_URL), _env.get(_env.JUDGE_ENDPOINT_FILE)
    if url:
        cands.append(("FLUID_JUDGE_URL", url))
    if endpoint_file and os.path.exists(endpoint_file):
        cands.append((endpoint_file, open(endpoint_file).read().strip()))
    for src, u in cands:
        if u and _healthy(u):
            return u
        print(f"[judge] endpoint from {src} ({u}) is not serving {JUDGE_MODEL!r}")
    return None


def make_client(server_url: str | None = None, *, offline: bool = False):
    """The registered judge client, or None in offline mode. The endpoint is
    --server-url, else the endpoint file; neither → SystemExit (never a
    default URL)."""
    if offline:
        return None
    if os.getenv("FLUID_VERDICT_SNAPSHOT"):
        raise JudgeError("use --offline with a frozen verdict snapshot")
    url = server_url or endpoint_from_file()
    if not url:
        raise SystemExit("judge needs --server-url/--judge-url, or FLUID_JUDGE_URL / "
                         "FLUID_JUDGE_ENDPOINT_FILE pointing at a healthy judge server "
                         "(docs/evaluation.md, \"Serving the judge\")")
    client = VllmJudge(url)
    if not client.health():
        raise JudgeUnavailable(f"endpoint does not serve {JUDGE_MODEL}")
    return client


def judge_tag() -> str:
    if os.environ.get("FLUID_VERDICT_SNAPSHOT"):
        if JUDGE_MODEL != REGISTERED_JUDGE_MODEL or JUDGE_TAG != REGISTERED_JUDGE_TAG:
            raise JudgeError("verdict snapshots require the registered judge")
        return REGISTERED_JUDGE_TAG
    digest = hashlib.sha256(json.dumps(cache_identity(), sort_keys=True).encode()).hexdigest()
    return "v2-" + digest[:24]


def judge_identity(client) -> dict:
    if client is None:
        return {"backend": "offline (cache only)", "model": JUDGE_MODEL,
                "tag": JUDGE_TAG, "temperature": JUDGE_TEMPERATURE}
    return client.identity()


def endpoint_of(client) -> str:
    return client.base_url if client is not None else "offline (cache only)"
