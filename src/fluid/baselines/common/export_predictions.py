"""Export only audible responses from completed sessions in the public prediction format."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from fluid.baselines.common import verify
from fluid.data import loader
from fluid.evaluation.pipeline.predictions import played_predictions
from fluid.utils.io import read_jsonl, write_jsonl_atomic


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fluid baseline export", description=__doc__)
    ap.add_argument("--run-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dataset", required=True, choices=("wtag", "holoassist"))
    ap.add_argument("--allow-subset", action="store_true", help="export completed smoke sessions only")
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error("choose a new output directory")
    if verify.main([str(args.run_root), "--dataset", args.dataset] + (["--allow-subset"] if args.allow_subset else [])):
        ap.error("run verification failed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with TemporaryDirectory(dir=args.out.parent) as temp:
        for s in loader.test_sessions(dataset=args.dataset):
            root = args.run_root / s["task"] / s["sid"]
            if not (root / ".done").is_file():
                if args.allow_subset:
                    continue
                ap.error(f"incomplete session: {s['key']}")
            rows = played_predictions(read_jsonl(root / "responses.jsonl"), s)
            write_jsonl_atomic(str(Path(temp) / (s["key"] + ".jsonl")), rows)
            count += 1
        if not count:
            ap.error("no completed sessions")
        Path(temp).rename(args.out)
    print(f"Exported {count} sessions to {args.out}")
    return 0
