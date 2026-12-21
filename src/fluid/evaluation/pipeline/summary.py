"""Metric summaries of scored runs, and paired comparisons between two runs.

    fluid eval summary RUN_ID [RUN_ID ...]          one row per run: every metric with its 95% interval
    fluid eval summary --mean RUN_ID RUN_ID         one row: the mean of repeated runs of one system
    fluid eval compare RUN_A RUN_B                  pooled difference A - B with a paired bootstrap interval

`runs/<run_id>/summary.json` is written by `fluid eval score`; it merges the per-session statistics
of the scorers and holds every metric's pooled value and session-cluster bootstrap interval
(fluid.evaluation.statistics).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from fluid.data.loader import load_manifest, test_sessions
from fluid.data.fingerprint import dataset_fingerprint
from fluid.evaluation.config import protocol_record
from fluid.evaluation.judges.client import cache_identity
from fluid.evaluation.protocol.intervention_events import events_key
from fluid.utils.io import sha256_file, sha256_jsonable
from decimal import ROUND_HALF_UP, Decimal

from fluid.evaluation import paths, statistics
from fluid.utils.io import read_json, write_json_atomic

# metric id -> (column title, decimals)
COLUMNS = {"similarity_f1": ("Similarity F1", 3), "llm_judged_f1": ("LLM-Judged F1", 3),
           "reactive_timely_correctness": ("Timely Corr. (reactive)", 3),
           "proactive_timely_correctness": ("Timely Corr. (proactive)", 3),
           "response_latency": ("Response Latency (s)", 2), "intervention_precision": ("Intervention Precision", 3),
           "speech_overlap_ratio": ("Speech Overlap Ratio", 3)}
SCORER_DIRS = ("similarity_f1", "llm_judged_f1", "interventions", "speech_overlap")


def metadata(run_id, dataset, rows, metrics, system_id, teacher_forced, instructor):
    expected = sorted(s["key"] for s in test_sessions(dataset=dataset))
    snapshot = os.environ.get("FLUID_VERDICT_SNAPSHOT")
    return {"judge": cache_identity(), "snapshot_sha256": _digest(Path(snapshot)) if snapshot else None,
            "run_id": run_id, "system_id": system_id or run_id, "dataset": dataset,
            "revision": load_manifest().get("version"), "dataset_sha256": dataset_fingerprint(dataset),
            "events_key": events_key(dataset), "protocol": paths.PROTOCOL_VERSION,
            "config_sha256": sha256_jsonable(protocol_record()), "metrics": metrics,
            "sessions": sorted(rows), "complete": sorted(rows) == expected,
            "instructor_reference": instructor, "teacher_forced": teacher_forced,
            "predictions_sha256": sha256_jsonable(rows)}


def _digest(root):
    return sha256_jsonable([(str(p.relative_to(root)), sha256_file(p))
                            for p in sorted(root.rglob("*")) if p.is_file() and p != root / "manifest.json"])


def _read_stats(run_id, meta):
    sessions = {key: {} for key in meta["sessions"]}
    for metric in meta["metrics"]:
        rows = read_json(paths.run_dir(run_id, metric, "session_stats.json"))["sessions"]
        if rows.keys() != sessions.keys():
            raise ValueError(f"{run_id}: session mismatch in {metric}")
        for key, row in rows.items():
            sessions[key].update(row)
    return sessions


def finalize(stage, meta):
    if meta["events_key"] != events_key(meta["dataset"]):
        raise ValueError("dataset changed during scoring")
    table = statistics.ci_table({**meta, "sessions": _read_stats(stage, meta)})
    table.update(n_boot=statistics.N_BOOT, seed=statistics.SEED, dataset=meta["dataset"])
    write_json_atomic(paths.run_dir(stage, "summary.json"), table)
    meta["artifacts_sha256"] = _digest(Path(paths.run_dir(stage)))
    write_json_atomic(paths.run_dir(stage, "manifest.json"), meta)
    return table


def manifest(run_id):
    root = Path(paths.run_dir(run_id))
    m = read_json(root / "manifest.json")
    if (m["run_id"] != run_id or m["protocol"] != paths.PROTOCOL_VERSION
            or m["config_sha256"] != sha256_jsonable(protocol_record())
            or m["events_key"] != events_key(m["dataset"]) or m["artifacts_sha256"] != _digest(root)):
        raise ValueError(f"{run_id}: data, protocol or run artifacts changed")
    return m


def checked_runs(ids, *, formal=False, dataset=None):
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("expected distinct run IDs")
    metas = [manifest(i) for i in ids]
    for m in metas:
        if any(m[k] != metas[0][k] for k in ("dataset", "revision", "dataset_sha256", "sessions",
                                             "judge", "metrics", "teacher_forced", "instructor_reference")):
            raise ValueError("incompatible runs")
        if formal:
            expected = sorted(s["key"] for s in test_sessions(dataset=m["dataset"]))
            if (dataset and m["dataset"] != dataset or not m["complete"] or m["sessions"] != expected
                    or len(expected) != {"wtag": 43, "holoassist": 72}[m["dataset"]]):
                raise ValueError("expected a complete test split for the specified dataset")
    return metas


def paper_runs(path):
    def unique(entries):
        obj = dict(entries)
        if len(entries) != len(obj):
            raise ValueError("duplicate key in runs file")
        return obj
    rows = json.loads(Path(path).read_text(), object_pairs_hook=unique)
    if not rows or not all(rows.values()):
        raise ValueError("empty paper roster")
    used = set()
    judges = []
    for dataset, systems in rows.items():
        for label, ids in systems.items():
            instructor = label == "Human instructor"
            if used.intersection(ids):
                raise ValueError("run reused across rows")
            used.update(ids)
            m = checked_runs(ids, formal=True, dataset=dataset)[0]
            judges.append(m["judge"])
            if m["judge"] != judges[0]:
                raise ValueError("different judge configurations in one report")
            required = {"interventions", "speech_overlap"} if instructor else set(SCORER_DIRS)
            if (m["instructor_reference"] != instructor or set(m["metrics"]) != required
                    or not instructor and not m["teacher_forced"]):
                raise ValueError(f"{label}: incorrect role, history or metric set")
    return rows


def session_stats(run_id):
    return _read_stats(run_id, manifest(run_id))


def mean_summary(run_ids: list[str], label: str | None = None) -> dict:
    metas = checked_runs(run_ids)
    runs = [_read_stats(i, m) for i, m in zip(run_ids, metas)]
    label = label or "mean(" + ", ".join(run_ids) + ")"
    return {"run_id": label, "runs": list(run_ids), "n_boot": statistics.N_BOOT, "seed": statistics.SEED,
            "metrics": statistics.ci_table({"sessions": statistics.mean_of_runs(runs)})["metrics"]}


def paper_summary(ids, label):
    result = mean_summary(ids, label)
    meta = manifest(ids[0])
    if meta["instructor_reference"] and meta["complete"]:
        for metric in ("similarity_f1", "llm_judged_f1"):
            result["metrics"][metric] = {"point": 1.0, "ci95": None, "status": "defined"}
    return result


def _fixed(x: float, nd: int) -> str:
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def _cell(m: dict, nd: int) -> str:
    """Pooled value ± half-width of the 95% interval, rounded half up."""
    if not m or m.get("point") is None:
        return "--"
    s = _fixed(m.get("exact", m["point"]), nd)
    if m.get("ci95"):
        s += f" ±{_fixed((m['ci95'][1] - m['ci95'][0]) / 2, nd)}"
    return s


def format_table(summaries: list[dict]) -> str:
    head = "| run | " + " | ".join(t for t, _ in COLUMNS.values()) + " |"
    lines = [head, "|---|" + "---|" * len(COLUMNS)]
    for s in summaries:
        lines.append(f"| {s['run_id']} | " + " | ".join(_cell(s["metrics"].get(m), nd) for m, (_, nd) in COLUMNS.items()) + " |")
    return "\n".join(lines)


def compare(run_a: str, run_b: str) -> dict:
    """Paired comparison on the sessions both runs cover."""
    ma, mb = checked_runs([run_a, run_b], formal=True)
    a, b = _read_stats(run_a, ma), _read_stats(run_b, mb)
    shared = sorted(set(a) & set(b))
    out = statistics.paired_table({**ma, "sessions": {k: a[k] for k in shared}},
                                  {**mb, "sessions": {k: b[k] for k in shared}})
    out["n_shared_sessions"] = len(shared)
    out["sessions_only_in"] = {run_a: sorted(set(a) - set(b)), run_b: sorted(set(b) - set(a))}
    write_json_atomic(os.path.join(paths.comparisons_dir(run_a, run_b), "paired.json"), out)
    return out


def main_summary(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fluid eval summary", description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--mean", action="store_true",
                    help="the runs are repetitions of one system: report their mean (the paper's convention)")
    ap.add_argument("--json", action="store_true", help="print the summaries as JSON")
    a = ap.parse_args(argv)
    summaries = [mean_summary(a.runs)] if a.mean else [mean_summary([r], r) for r in a.runs]
    print(json.dumps(summaries, indent=1) if a.json else format_table(summaries))
    return 0


def main_compare(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fluid eval compare", description="Paired comparison of two scored runs (A - B).")
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    a = ap.parse_args(argv)
    out = compare(a.run_a, a.run_b)
    print(f"{a.run_a} - {a.run_b} on {out['n_shared_sessions']} shared sessions (* = the 95% interval excludes 0)")
    for m, (title, nd) in COLUMNS.items():
        r = out["metrics"].get(m)
        if not r or r.get("delta_pooled") is None:
            continue
        ci = r.get("delta_pooled_ci95")
        star = "*" if ci and (ci[0] > 0 or ci[1] < 0) else ""
        print(f"  {title:26s} {r['delta_pooled']:+.{nd}f}{star}" + (f"  [{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]" if ci else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main_summary())
