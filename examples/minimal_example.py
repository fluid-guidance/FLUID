#!/usr/bin/env python3
"""Score a set of predictions end to end, with no download, no GPU and no judge server.

    python examples/minimal_example.py [--keep DIR]

The script writes a small fictional benchmark in the FLUID-Bench layout (two sessions of a
picture-framing task, `fluid.data.synthetic`) and scores the prediction files of
`examples/predictions/` on it with one command:

    fluid eval score --predictions examples/predictions --run-id example_run --offline \\
        --metrics interventions,speech_overlap

The judge verdicts of this example are preset: `examples/judge_cache/` holds verdicts written by a
word-overlap rule, not by the judge model, so that the judged metrics run offline. The numbers
illustrate the pipeline and its outputs; they say nothing about any system. Similarity F1 and
LLM-Judged F1 are left out because they need an embedding model (the `eval` extra). On the
real benchmark, point FLUID_BENCH_ROOT at FLUID-Bench and pass `--judge-url` (docs/evaluation.md).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from fluid.data.synthetic import write_synthetic_bench

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", default=None, help="work directory to keep (default: a temporary one, removed at the end)")
    a = ap.parse_args()
    work = Path(a.keep or tempfile.mkdtemp(prefix="fluid_example_")).resolve()
    try:
        bench = write_synthetic_bench(work / "bench")
        results = work / "results"
        env = dict(os.environ, FLUID_VERDICT_SNAPSHOT=str(HERE / "judge_cache"), FLUID_BENCH_ROOT=str(bench), FLUID_RESULTS_ROOT=str(results))
        cmd = ["eval", "score", "--predictions", str(HERE / "predictions"), "--run-id", "example_run",
               "--dataset", "wtag", "--offline", "--metrics", "interventions,speech_overlap"]
        print("$ fluid", " ".join(cmd), flush=True)
        subprocess.run([sys.executable, "-m", "fluid.cli", *cmd], env=env, check=True)
        print(f"\nresults tree: {results}" if a.keep else "\n(done; pass --keep DIR to keep the results tree)")
    finally:
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
