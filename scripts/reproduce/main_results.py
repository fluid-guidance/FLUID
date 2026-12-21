#!/usr/bin/env python3
"""Main results table (paper Table 1) from scored runs.

    python scripts/reproduce/main_results.py RUNS.json [--out DIR]

RUNS.json names, per dataset, the scored runs of every row (scripts/reproduce/runs.example.json):

    {"wtag": {"ProAssist": ["proassist_wtag_1", "proassist_wtag_2"], "Human instructor": ["human_wtag"]}, ...}

A row with several runs is the mean of the runs (fluid.evaluation.statistics.mean_of_runs); every
cell is the pooled value ± the half-width of the 95% session-cluster bootstrap interval.
"""
import argparse
import json
import os
from fluid.evaluation.pipeline import summary

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("runs")
ap.add_argument("--out", default=None, help="also write main_results.md and main_results.json here")
a = ap.parse_args()
result, lines = {}, []
for dataset, rows in summary.paper_runs(a.runs).items():
    summaries = [summary.paper_summary(run_ids, label) for label, run_ids in rows.items() if run_ids]
    result[dataset] = {s["run_id"]: s for s in summaries}
    lines += [f"## {dataset}", "", summary.format_table(summaries), ""]
print("\n".join(lines))
if a.out:
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "main_results.md"), "w").write("\n".join(lines))
    json.dump(result, open(os.path.join(a.out, "main_results.json"), "w"), indent=1)
