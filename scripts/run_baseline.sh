#!/usr/bin/env bash
# Run one baseline on one benchmark with the paper's configuration, check the run and export its predictions.
#
#   bash scripts/run_baseline.sh <system> <dataset> <run_id>
#
#   system    proassist | videollm-online | joyai | gemini-live     (configs/baselines/<system>.args)
#   dataset   wtag | holoassist
#   run_id    a name for this run; its predictions are written to $PREDICTIONS/<run_id>/
#
# Environment: FLUID_BENCH_ROOT, FLUID_INPUT_CONTRACT (the input contract of <dataset>), RUN_ROOT (a new
# output directory for this run), PREDICTIONS (default ./predictions), ASR_ROOT (text baselines),
# TTS_ENDPOINT_FILE (text baselines; fluid speech tts-server), JOYAI_VLLM_URL (joyai), GEMINI_API_KEY
# (gemini-live), JOYAI_HW (optional server GPU inventory), and the checkouts / weights of the baseline (.env.example,
# docs/baselines.md).
set -euo pipefail
SYSTEM=${1:?system}; DATASET=${2:?dataset}; RUN_ID=${3:?run_id}; shift 3
[[ "$DATASET" == wtag || "$DATASET" == holoassist ]] || exit 2
[[ "$RUN_ID" =~ ^[[:alnum:]_][[:alnum:]_.-]{0,127}$ ]] || exit 2
(( $# == 0 )) || { echo "Formal profiles do not accept overrides. Use fluid baseline for smoke runs."; exit 2; }
case "$SYSTEM" in proassist|videollm-online|joyai|gemini-live) ;; *) exit 2 ;; esac
HERE=$(cd "$(dirname "$0")/.." && pwd)
ARGS_FILE=$HERE/configs/baselines/$SYSTEM.args
[ -f "$ARGS_FILE" ] || { echo "unknown system $SYSTEM (no $ARGS_FILE)"; exit 2; }
read -r -a ARGS <<< "$(grep -v '^\s*#' "$ARGS_FILE" | tr '\n' ' ')"
: "${RUN_ROOT:?RUN_ROOT: the output directory of this run}"
[[ ! -e "${PREDICTIONS:-./predictions}/$RUN_ID" ]] || { echo "Prediction destination exists"; exit 2; }
case "$SYSTEM" in
  proassist|videollm-online) IO=(--asr-root "${ASR_ROOT:?ASR_ROOT}/$DATASET" --tts-endpoint-file "${TTS_ENDPOINT_FILE:?TTS_ENDPOINT_FILE}") ;;
  joyai)           IO=(--vllm "${JOYAI_VLLM_URL:?JOYAI_VLLM_URL}" --asr-root "${ASR_ROOT:?ASR_ROOT}/$DATASET" --tts-endpoint-file "${TTS_ENDPOINT_FILE:?TTS_ENDPOINT_FILE}") ;;
  gemini-live)     IO=() ;;      # native audio: no ASR tree, no TTS server
esac
if [[ $SYSTEM == joyai && -n ${JOYAI_HW:-} ]]; then IO+=(--server-hw-file "$JOYAI_HW"); fi
if [[ ${RESUME_INCOMPLETE:-0} == 1 ]]; then ARGS+=(--resume-incomplete); fi
fluid baseline "$SYSTEM" --task "$DATASET" "${ARGS[@]}" "${IO[@]}" --run-purpose formal --out-root "$RUN_ROOT"
fluid baseline export --run-root "$RUN_ROOT" --out "${PREDICTIONS:-./predictions}/$RUN_ID" --dataset "$DATASET"
echo "score it with: fluid eval score --predictions ${PREDICTIONS:-./predictions}/$RUN_ID --run-id $RUN_ID --dataset $DATASET --teacher-forced --judge-url <url>"
