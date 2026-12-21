"""Score a set of predictions: load -> validate -> match -> score -> aggregate.

    fluid eval score --predictions DIR --run-id ID [--dataset wtag|holoassist] [--system-id NAME]
                     [--teacher-forced] [--judge-url URL | --offline] [--metrics m1,m2,...]
    fluid eval score --instructor-reference --run-id ID [--dataset ...]     # the human instructor's own utterances

Writes everything under $FLUID_RESULTS_ROOT/runs/<run_id>/ (fluid.evaluation.paths) and prints the
metrics with their 95% session-cluster bootstrap intervals. The judged metrics need the judge
server (`--judge-url`, or FLUID_JUDGE_URL); `--offline` reads the verdict cache only.
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys

from fluid.evaluation.protocol.intervention_events import events_key
from fluid.data.loader import knowledge_key, load_actions, load_utterances, test_sessions
from fluid.evaluation import paths
from fluid.evaluation.pipeline import predictions, summary
from fluid.utils.io import read_json, sha256_file, write_json_atomic, write_jsonl_atomic

METRICS = ("similarity_f1", "llm_judged_f1", "interventions", "speech_overlap")
JUDGED = ("llm_judged_f1", "interventions")


def ensure_events(dataset: str) -> str:
    """The events directory of the dataset, built on first use."""
    from fluid.evaluation.protocol import intervention_events
    key = events_key(dataset)
    root = Path(paths.events_dir(key))
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root.parent) as tmp:
            intervention_events.build(dataset, tmp)
            try:
                (Path(tmp) / key).rename(root)
            except OSError:
                if not root.is_dir():
                    raise
    manifest = read_json(root / intervention_events.EVENTS_DIRNAME / "_manifest.json")
    expected = {path.format(sid=s["sid"]) for s in test_sessions(dataset=dataset)
                for path in ("evidence_events/proactive/{sid}.jsonl", "evidence_events/reactive/{sid}.jsonl",
                             "release_tables/{sid}.json", "user_timeline/{sid}.json")}
    if (manifest["events_key"] != key or set(manifest["files"]) != expected or
            any(sha256_file(root / path) != digest for path, digest in manifest["files"].items())):
        raise ValueError(f"invalid event cache: {root}")
    return str(root)


def score_interventions(out_dir, run_id, dataset, events_root, rows, *, judge_url, offline):
    """Intervention matching and the event metrics of one run (Timely Correctness, Response Latency,
    Intervention Precision, Correctness) -> runs/<run_id>/interventions/."""
    from fluid.evaluation.judges import context as C
    from fluid.evaluation.judges.client import endpoint_of, judge_identity, judge_tag, make_client
    from fluid.evaluation.matching import intervention_matching as IM
    from fluid.evaluation.metrics import intervention_correctness as IC
    from fluid.evaluation.metrics.timely_correctness import LAMBDA_EARLY, LATE_DECAY_EXPONENT, event_timing_score
    from fluid.evaluation.protocol.intervention_events import EVENTS_DIRNAME, RELEASE_DIRNAME

    client = make_client(judge_url, offline=offline)
    judge = IM.Judge(client, judge_tag())
    knowledge: dict[str, dict] = {}
    sessions: dict[str, dict] = {}
    for sess in test_sessions(dataset=dataset):
        key = f"{sess['task']}_{sess['sid']}"
        if key not in rows:
            continue
        cands = rows[key]
        events = [e for e in IM.load_events(os.path.join(events_root, EVENTS_DIRNAME), sess["sid"])
                  if e["policy"] in IM.MATCH_POLICIES]
        table, _ = IM.load_release_table(os.path.join(events_root, RELEASE_DIRNAME), sess["sid"], sess)
        kkey = knowledge_key(sess)                    # one knowledge text per task (WTaG) / per session (HoloAssist)
        if kkey not in knowledge:
            knowledge[kkey] = C.task_knowledge(sess)
        matching = IM.match_session(sess, events, cands, load_utterances(sess), load_actions(sess), table,
                                    knowledge[kkey]["text"], judge)
        event_rows = IC.event_outcomes(sess, events, cands, matching)
        for row in event_rows:
            row["timing_score"], row["timing_branch"] = event_timing_score(row)
        res = {"task": sess["task"], "sid": sess["sid"], "pairs": matching["pairs"], "claim": matching["claim"],
               "events": event_rows, "utterances": IC.utterance_outcomes(events, cands, matching),
               "n_pred": len(cands), "t_in_source": matching["t_in_source"]}
        sessions[key] = res
        for sub in ("pairs", "events", "utterances"):
            write_jsonl_atomic(os.path.join(out_dir, sub, key + ".jsonl"), res[sub])
        oc = collections.Counter(r["outcome"] for r in event_rows if r["policy"] == IM.METRIC_POLICY)
        print(f"{key:28s} events={len(events):3d} played={len(cands):3d} pairs={len(matching['pairs']):4d} "
              f"claimed={len(matching['claim']):3d} correct={oc['correct']:3d}  judge new={judge.stats['new']} "
              f"cached={judge.stats['cached']}", flush=True)

    failures = IC.invariants(sessions)
    stats = IC.session_stats(sessions)
    pooled = {m: {"num": sum(s[m]["num"] for s in stats.values() if m in s),
                  "den": sum(s[m]["den"] for s in stats.values() if m in s)}
              for m in ("reactive_timely_correctness", "proactive_timely_correctness", "intervention_precision")}
    panel = {"metric": "interventions", "run_id": run_id, "dataset": dataset, "protocol": paths.PROTOCOL_VERSION,
             "events_key": os.path.basename(events_root),
             "rules": {"match_grade": IM.MATCH_GRADE, "matching": "docs/evaluation.md (paper Appendix C.4)",
                       "lambda_early": LAMBDA_EARLY, "late_decay_exponent": LATE_DECAY_EXPONENT},
             "judge": {**judge_identity(client), "judge_tag": judge_tag(), "endpoint": endpoint_of(client),
                       "prompt_sha256_reactive": IM.JP.prompt_sha256("REACTIVE_JUDGE_SYSTEM"),
                       "prompt_sha256_proactive": IM.JP.prompt_sha256("PROACTIVE_JUDGE_SYSTEM"),
                       "context": C.context_meta(),
                       "knowledge": {k: {"text_sha256": v["text_sha256"], "schema": v["schema"]} for k, v in knowledge.items()}},
             "judge_calls": {**judge.stats, "n_pairs": sum(len(s["pairs"]) for s in sessions.values())},
             "n_sessions": len(sessions),
             "timely_correctness": {side: {**pooled[f"{side}_timely_correctness"],
                                           "value": _ratio(pooled[f"{side}_timely_correctness"])} for side in IM.SIDES},
             "intervention_precision": {**pooled["intervention_precision"], "value": _ratio(pooled["intervention_precision"])},
             "invariants_ok": not failures, "invariant_failures": failures}
    write_json_atomic(os.path.join(out_dir, "panel.json"), panel)
    write_json_atomic(os.path.join(out_dir, "session_stats.json"), {"sessions": stats})
    if not panel["invariants_ok"]:
        raise RuntimeError(f"{run_id}: intervention scoring invariants failed: {panel['invariant_failures'][:3]}")


def _ratio(x: dict):
    return round(x["num"] / x["den"], 4) if x["den"] else None


def score_run(stage, manifest, rows, *, judge_url, offline):
    """Pass the same validated playback records to every scorer."""
    dataset, metrics = manifest["dataset"], manifest["metrics"]
    events = ensure_events(dataset)
    tables = os.path.join(events, "release_tables")
    if "similarity_f1" in metrics:
        from fluid.evaluation.matching import reference_matching
        from fluid.evaluation.metrics import similarity_f1
        out = paths.run_dir(stage, "similarity_f1")
        matches = reference_matching.score(rows, dataset, os.path.join(out, "matches"), tables)
        similarity_f1.score(matches, out)
    if "llm_judged_f1" in metrics:
        from fluid.evaluation.metrics import llm_judged_f1
        llm_judged_f1.score(rows, dataset, paths.run_dir(stage, "llm_judged_f1"), tables,
                            judge_url=judge_url, offline=offline)
    if "interventions" in metrics:
        score_interventions(paths.run_dir(stage, "interventions"), manifest["run_id"], dataset, events,
                            rows, judge_url=judge_url, offline=offline)
    if "speech_overlap" in metrics:
        from fluid.evaluation.metrics import speech_overlap
        speech_overlap.score(rows, dataset, paths.run_dir(stage, "speech_overlap"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fluid eval score", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default=None, help="directory of per-session prediction files (docs/prediction_format.md)")
    ap.add_argument("--instructor-reference", action="store_true",
                    help="score the human instructor's own utterances instead of --predictions")
    ap.add_argument("--run-id", required=True, help="a name for this run (letters, digits, '-', '_', '.')")
    ap.add_argument("--system-id", default=None, help="the system's name (default: the run id)")
    ap.add_argument("--dataset", default="wtag", choices=["wtag", "holoassist"])
    ap.add_argument("--teacher-forced", action="store_true",
                    help="the system ran under the teacher-forced protocol (rows carry the history fields)")
    ap.add_argument("--judge-url", default=None, help="the judge server (default: FLUID_JUDGE_URL / FLUID_JUDGE_ENDPOINT_FILE)")
    ap.add_argument("--offline", action="store_true", help="use cached judge verdicts only; a missing verdict aborts")
    ap.add_argument("--metrics", default=None,
                    help=f"comma list of {', '.join(METRICS)} (the judged ones: {', '.join(JUDGED)}); default: all, "
                         "or interventions and speech_overlap for --instructor-reference (the instructor's "
                         "content scores against their own utterances are 1 by definition)")
    a = ap.parse_args(argv)
    if a.metrics is None:
        a.metrics = "interventions,speech_overlap" if a.instructor_reference else ",".join(METRICS)
    if bool(a.predictions) == a.instructor_reference or (a.instructor_reference and a.teacher_forced):
        ap.error("give either --predictions DIR [--teacher-forced] or --instructor-reference")
    metrics = sorted(a.metrics.split(","))
    if set(metrics) - set(METRICS) or len(metrics) != len(set(metrics)):
        ap.error("unknown or duplicated metric")
    if a.instructor_reference and any(m.endswith("_f1") for m in metrics):
        ap.error("instructor reference fidelity is defined, not judged")
    try:
        dest = Path(paths.run_dir(a.run_id))
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"run already exists: {a.run_id}")
        rows, warnings = predictions.prepare(a.dataset, a.predictions, a.teacher_forced, a.instructor_reference)
        if "speech_overlap" in metrics and warnings:
            raise ValueError("speech_overlap requires a playback end on every row")
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix="_staging_") as tmp:
        stage = Path(tmp).name
        for key, session_rows in rows.items():
            write_jsonl_atomic(paths.run_dir(stage, "predictions", key + ".jsonl"), session_rows)
        manifest = summary.metadata(a.run_id, a.dataset, rows, metrics, a.system_id,
                                    a.teacher_forced, a.instructor_reference)
        if not manifest["complete"]:
            print(f"Subset: scoring {len(rows)} sessions", file=sys.stderr)
        for key, notes in warnings.items():
            print(f"{key}: {notes[0]}", file=sys.stderr)
        score_run(stage, manifest, rows, judge_url=a.judge_url, offline=a.offline)
        out = summary.finalize(stage, manifest)
        # POSIX rename never replaces an existing non-empty run, including a concurrent winner.
        try:
            os.rename(tmp, dest)
        except OSError:
            if not dest.exists():
                raise
            print(f"run already exists: {a.run_id}", file=sys.stderr)
            return 1
    print(summary.format_table([out]))
    print(f"results: {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
