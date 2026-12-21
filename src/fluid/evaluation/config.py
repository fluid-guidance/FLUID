"""The evaluation settings as one record.

    fluid eval config [--out FILE] [--check FILE]

Every constant that enters a score (matching windows, thresholds, the judge model and
sampling, context sizes, the release law, the clock, bootstrap settings) is defined in the
module that uses it. This command collects them, with the sha256 of the three judge
prompts, into one JSON document; `configs/evaluation/protocol.json` is that document for
this version of the code, and a test keeps the two equal. The record documents the
settings; changing a value means changing the module that defines it, which is a protocol
change.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys

# module -> why its constants matter
MODULES = {
    "fluid.evaluation.paths": "protocol version",
    "fluid.evaluation.protocol.history_release": "teacher-forced history release",
    "fluid.evaluation.protocol.realtime_clock": "measured real-time clock",
    "fluid.evaluation.protocol.intervention_events": "intervention events and their windows",
    "fluid.evaluation.pipeline.predictions": "prediction validation tolerances",
    "fluid.evaluation.matching.reference_matching": "reference matching of Similarity F1",
    "fluid.evaluation.matching.intervention_matching": "intervention matching",
    "fluid.evaluation.metrics.llm_judged_f1": "LLM-Judged F1",
    "fluid.evaluation.metrics.intervention_correctness": "intervention outcomes",
    "fluid.evaluation.metrics.timely_correctness": "timing score of Timely Correctness",
    "fluid.evaluation.judges.client": "judge model and sampling",
    "fluid.evaluation.judges.context": "judge context sizes",
    "fluid.evaluation.statistics": "session-cluster bootstrap and paired comparisons",
}
# set per machine (environment, output locations): not protocol
ENV_DEPENDENT = {"JUDGE_MODEL", "JUDGE_MODEL_PATH", "JUDGE_TAG", "JUDGE_MAX_CONCURRENCY", "OUT", "OUT_DEFAULT", "RES"}


def _plain(v, depth=0):
    """A JSON value for a constant, or None when it is not a plain setting (objects, long text, paths)."""
    if isinstance(v, bool) or v is None or isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        return v if len(v) <= 160 and "\n" not in v and not v.startswith("/") else None
    if depth > 3:
        return None
    if isinstance(v, (tuple, list, frozenset, set)):
        items = sorted(v, key=repr) if isinstance(v, (set, frozenset)) else list(v)
        out = [_plain(x, depth + 1) for x in items]
        return out if all(x is not None or y is None for x, y in zip(out, items)) else None
    if isinstance(v, dict):
        out = {}
        for k, x in v.items():
            if not isinstance(k, (str, int, float)):
                return None
            y = _plain(x, depth + 1)
            if y is None and x is not None:
                return None
            out[str(k)] = y
        return out
    return None


def protocol_record() -> dict:
    rec: dict = {"schema": "fluid-eval-config/1", "modules": {}}
    for name, why in MODULES.items():
        mod = importlib.import_module(name)
        consts = {}
        for k, v in vars(mod).items():
            if not k.isupper() or k.startswith("_") or k in ENV_DEPENDENT:
                continue
            if getattr(v, "__module__", None) not in (None, name) and not isinstance(v, (int, float, str, tuple, list, dict, frozenset)):
                continue
            p = _plain(v)
            if p is not None or v is None:
                consts[k] = p
        rec["modules"][name] = {"role": why, "constants": dict(sorted(consts.items()))}
    from fluid.evaluation.judges import prompts
    rec["judge_prompts_sha256"] = {
        k: hashlib.sha256(getattr(prompts, k).encode("utf-8")).hexdigest()
        for k in sorted(vars(prompts)) if k.endswith("_JUDGE_SYSTEM") and isinstance(getattr(prompts, k), str)}
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fluid eval config", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="write the record here (default: print)")
    ap.add_argument("--check", default=None, help="compare with a stored record; exit 1 when they differ")
    a = ap.parse_args(argv)
    rec = protocol_record()
    text = json.dumps(rec, indent=1, sort_keys=True) + "\n"
    if a.check:
        stored = json.load(open(a.check, encoding="utf-8"))
        if stored != json.loads(text):
            print(f"{a.check} differs from the settings in the code", file=sys.stderr)
            return 1
        print(f"{a.check}: equal to the settings in the code")
        return 0
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {a.out}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
