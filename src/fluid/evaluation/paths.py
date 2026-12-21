"""Where the evaluation reads and writes.

`FLUID_BENCH_ROOT` (FLUID-Bench) is read-only. Everything the evaluation produces goes under
`FLUID_RESULTS_ROOT`:

  runs/<run_id>/predictions/        the validated predictions the scorers read
  runs/<run_id>/manifest.json       input identity, metrics and checksums
  runs/<run_id>/similarity_f1/      one directory per metric family with session_stats.json
  runs/<run_id>/llm_judged_f1/        and per-session matches / pairs, judge panels for judged metrics
  runs/<run_id>/interventions/      intervention matching: pairs/, events/, utterances/ (Timely Correctness,
                                    Response Latency, Intervention Precision, Correctness)
  runs/<run_id>/speech_overlap/
  runs/<run_id>/summary.json        every metric with its 95% session-cluster bootstrap interval
  events/<dataset>-<fingerprint>/   the intervention events, release tables and user timeline of one
                                    dataset (fluid.evaluation.protocol.intervention_events)
  caches/embeddings/, caches/judge/<judge>/<judge tag>/<prompt sha12>/verdicts.jsonl
  comparisons/<a>__vs__<b>/         paired comparisons
"""
from __future__ import annotations

import os
import re

from fluid.utils import env as _env

PROTOCOL_VERSION = "1.0"  # Identifies compatible scoring results and event caches.


def bench_root() -> str:
    return _env.bench_root()


def results_root() -> str:
    return _env.results_root()


def results_path(*parts: str) -> str:
    return os.path.join(results_root(), *parts)


def run_dir(run_id: str, *parts: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}", run_id):
        raise ValueError(f"invalid run ID: {run_id!r}")
    return results_path("runs", run_id, *parts)


def events_dir(events_key: str, name: str | None = None) -> str:
    return results_path("events", events_key, *([name] if name else []))


def emb_cache_dir(scorer: str) -> str:
    return results_path("caches", "embeddings", scorer)


def judge_cache_path(judge: str, judge_tag: str, prompt_tag: str) -> str:
    """Verdict cache of one judge under one judge identity (model + decoding tag) and one prompt
    (sha256[:12] of its text): a judge or prompt change gets a fresh cache by construction."""
    root = os.environ.get("FLUID_VERDICT_SNAPSHOT") or results_path("caches", "judge")
    return os.path.join(root, judge, judge_tag, prompt_tag, "verdicts.jsonl")


def comparisons_dir(a: str, b: str) -> str:
    return results_path("comparisons", f"{a}__vs__{b}")
