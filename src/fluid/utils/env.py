"""Environment variables and root resolution shared by every FLUID component.

Every external resource is an explicit, configurable runtime input: there are no
default data roots, endpoints or weight paths anywhere in the package. A missing
variable raises `MissingEnvironment` with the name and what it must point to.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---- dataset / results roots
BENCH_ROOT = "FLUID_BENCH_ROOT"            # FLUID-Bench root (manifest.json, data/<dataset>/<session>/)
RESULTS_ROOT = "FLUID_RESULTS_ROOT"        # evaluation products: runs/ events/ caches/ comparisons/
INPUT_CONTRACT = "FLUID_INPUT_CONTRACT"    # sealed input contract (fluid data prepare-inputs)
DIAGNOSTIC_INPUTS = "FLUID_DIAGNOSTIC_INPUTS"   # "1" = unsealed diagnostic inputs (smoke runs only)
FRAMES_ROOT = "FLUID_FRAMES_ROOT"          # unsealed frame caches for diagnostic runs (<root>/<task>/<sid>/)
# ---- runtime
SERVER_LOCK_DIR = "FLUID_SERVER_LOCK_DIR"
TTS_URL = "FLUID_TTS_URL"
TTS_ENDPOINT_FILE = "FLUID_TTS_ENDPOINT_FILE"
# ---- benchmark
JUDGE_URL = "FLUID_JUDGE_URL"
JUDGE_ENDPOINT_FILE = "FLUID_JUDGE_ENDPOINT_FILE"
# ---- baselines: third-party checkouts and weights (never defaulted)


class MissingEnvironment(RuntimeError):
    """A required external resource was not configured."""


def get(name: str) -> str | None:
    v = os.environ.get(name)
    return v if v else None


def require(name: str, what: str) -> str:
    v = get(name)
    if not v:
        raise MissingEnvironment(f"{name} is not set: it must point to {what}")
    return v


def bench_root() -> str:
    return require(BENCH_ROOT, "the FLUID-Bench root directory (manifest.json, data/<dataset>/<session>/)")


def results_root() -> str:
    return require(RESULTS_ROOT, "the evaluation results root (an empty or existing results tree)")


def package_root() -> Path:
    """The installed `fluid` package directory."""
    return Path(__file__).resolve().parents[1]


def repo_root() -> Path | None:
    """The source checkout (the directory holding pyproject.toml) when the package is
    installed in editable mode or run from the tree; None for a wheel install."""
    p = package_root().parent.parent
    return p if (p / "pyproject.toml").is_file() else None
