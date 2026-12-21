#!/usr/bin/env bash
# The paper's main results (Table 1) and the Correctness-by-type figure (Figure 4) from baseline predictions.
#
#   JUDGE_URL=http://localhost:8038 bash scripts/reproduce/main_results.sh <runs.json> <predictions root> [<out dir>]
#   OFFLINE=1 bash scripts/reproduce/main_results.sh ...        # judge verdicts from the cache only
#
#   runs.json          which runs form each table row (scripts/reproduce/runs.example.json)
#   predictions root   one prediction directory per run id: <root>/<run_id>/<task>_<session>.jsonl
#                      (written by scripts/run_baseline.sh); "Human instructor" rows need none
#
# Environment: FLUID_BENCH_ROOT, FLUID_RESULTS_ROOT.
set -euo pipefail
RUNS=${1:?runs.json}; PREDICTIONS=${2:?predictions root}; OUT=${3:-./paper_out}
: "${FLUID_BENCH_ROOT:?FLUID_BENCH_ROOT}" "${FLUID_RESULTS_ROOT:?FLUID_RESULTS_ROOT}"
[[ ! -e "$OUT" ]] || { echo "Choose a new report directory"; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
if [ "${OFFLINE:-0}" = 1 ]; then JUDGE=(--offline); else JUDGE=(--judge-url "${JUDGE_URL:?JUDGE_URL (or OFFLINE=1)}"); fi
# dataset <TAB> row label <TAB> run id, one line per run
python - "$RUNS" <<'PY' | while IFS=$'\t' read -r dataset label run; do
import json, sys
for dataset, rows in json.load(open(sys.argv[1])).items():
    for label, runs in rows.items():
        for run in runs:
            print(dataset, label, run, sep="\t")
PY
  if [ "$label" = "Human instructor" ]; then
    fluid eval score --instructor-reference --run-id "$run" --dataset "$dataset" "${JUDGE[@]}" < /dev/null
  else
    fluid eval score --predictions "$PREDICTIONS/$run" --run-id "$run" --dataset "$dataset" --teacher-forced "${JUDGE[@]}" < /dev/null
  fi
done
python "$HERE/main_results.py" "$RUNS" --out "$OUT"
python "$HERE/correctness_by_type.py" "$RUNS" --out "$OUT"
