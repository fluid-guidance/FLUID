#!/usr/bin/env python3
"""Correctness by trigger type and by instructor taxonomy (paper Figure 4) from scored runs.

    python scripts/reproduce/correctness_by_type.py RUNS.json --out DIR

RUNS.json is the file of main_results.py. For every dataset and system, the necessary interventions
are grouped by their trigger type and by the taxonomy label of the reference instructor utterance;
a cell is the share of the group's interventions the system got correct (matched inside the
intervention window), averaged over the system's runs. Groups with fewer than 10 interventions are
left grey. Writes correctness_by_type.json and correctness_by_type.{pdf,png}.
"""
import argparse
import collections
import glob
import json
import os

from fluid.evaluation.protocol.intervention_events import events_key
from fluid.evaluation import paths
from fluid.evaluation.pipeline import summary
from fluid.evaluation.pipeline.score import ensure_events

MIN_EVENTS, COLOR_MAX = 10, 0.40
TRIGGER_TYPES = [("STEP_DONE", "Step Done"), ("PROGRESS_OK", "Progress OK"), ("ERROR", "Error"), ("STUCK", "Stuck"),
                 ("RECOVERY", "Recovery"), ("USER_QUERY", "User Query"), ("USER_REPORT", "User Report")]
TAXONOMY = [("I1", "Answer"), ("I2", "Approval"), ("I3", "Instruction"), ("I4", "Advisory"),
            ("I5", "Question to User"), ("I6", "Reassurance"), ("I7", "Pacing / Closure"), ("I9", "Correction")]
BLOCKS = [("Trigger Type", "trigger_type", TRIGGER_TYPES), ("Instructor Taxonomy", "taxonomy", TAXONOMY)]


def read_jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def reference_taxonomy(dataset: str) -> dict:
    """{event id: taxonomy label of the reference instructor utterance}."""
    ensure_events(dataset)
    root = paths.events_dir(events_key(dataset), "evidence_events")
    return {e["ev_id"]: e["ref"].get("intent")
            for path in glob.glob(os.path.join(root, "*", "*.jsonl")) for e in read_jsonl(path)}


def correctness(run_ids: list[str], taxonomy: dict) -> dict:
    """{"trigger_type" | "taxonomy": {group: {"n": interventions, "rate": mean share correct over the runs}}}."""
    out = {"trigger_type": collections.defaultdict(lambda: [0, 0.0]), "taxonomy": collections.defaultdict(lambda: [0, 0.0])}
    for run_id in run_ids:
        for path in glob.glob(paths.run_dir(run_id, "interventions", "events", "*.jsonl")):
            for row in read_jsonl(path):
                if row["policy"] != "NECESSARY":
                    continue
                for block, group in (("trigger_type", row["primary_type"]), ("taxonomy", taxonomy.get(row["ev_id"]))):
                    cell = out[block][group]
                    cell[0] += 1
                    cell[1] += row["outcome"] == "correct"
    n_runs = len(run_ids)
    return {block: {g: {"n": n // n_runs, "rate": k / n} for g, (n, k) in cells.items() if g and n}
            for block, cells in out.items()}


def draw(result: dict, out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    datasets = list(result)
    fig, axes = plt.subplots(len(BLOCKS), len(datasets), figsize=(3.6 * len(datasets), 4.4), squeeze=False,
                             gridspec_kw={"height_ratios": [len(rows) for _, _, rows in BLOCKS]})
    for i, (title, block, rows) in enumerate(BLOCKS):
        for j, dataset in enumerate(datasets):
            ax, systems = axes[i][j], list(result[dataset])
            for y, (group, _) in enumerate(rows):
                for x, system in enumerate(systems):
                    cell = result[dataset][system][block].get(group)
                    scored = cell is not None and cell["n"] >= MIN_EVENTS
                    shade = min(cell["rate"], COLOR_MAX) / COLOR_MAX if scored else None
                    ax.add_patch(plt.Rectangle((x, y), 0.96, 0.92, color=plt.cm.Blues(0.08 + 0.8 * shade) if scored else "#e6e6e6"))
                    if scored:
                        ax.text(x + 0.48, y + 0.46, f"{100 * cell['rate']:.1f}", ha="center", va="center", fontsize=6.5,
                                color="white" if shade > 0.55 else "black")
            ax.set_xlim(0, len(systems))
            ax.set_ylim(len(rows), 0)
            ax.set_xticks([x + 0.48 for x in range(len(systems))], systems if i == 0 else [], fontsize=6)
            ax.xaxis.tick_top()
            ax.set_yticks([y + 0.46 for y in range(len(rows))], [label for _, label in rows] if j == 0 else [], fontsize=7)
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(dataset, fontsize=8, pad=14)
            if j == 0:
                ax.set_ylabel(title, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"correctness_by_type.{ext}"), dpi=300)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-figure", action="store_true", help="write the numbers only")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    result = {}
    for dataset, rows in summary.paper_runs(a.runs).items():
        taxonomy = reference_taxonomy(dataset)
        result[dataset] = {system: correctness(run_ids, taxonomy) for system, run_ids in rows.items()
                           if run_ids and system != "Human instructor"}
    json.dump(result, open(os.path.join(a.out, "correctness_by_type.json"), "w"), indent=1)
    if not a.no_figure:
        draw(result, a.out)
    print(f"wrote {a.out}/correctness_by_type.json")


if __name__ == "__main__":
    main()
