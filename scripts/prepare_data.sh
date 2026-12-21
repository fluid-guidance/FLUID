#!/usr/bin/env bash
# Obtain FLUID-Bench and build every input the evaluation needs.
#
#   BENCH=/data/FLUID-Bench WTAG_DIR=/data/wtag HOLO_DIR=/data/holoassist bash scripts/prepare_data.sh [step ...]
#
# Steps (default: all, in this order):
#   download   FLUID-Bench from the Hugging Face Hub (annotations, task knowledge, audio recipes)   [network]
#   media      audio_user.wav and video.mp4 of every session from your WTaG / HoloAssist downloads   [ffmpeg]
#   asr        the causal streaming-ASR trees the text baselines read                                [GPU, NEMOTRON_ASR_DIR]
#   contracts  the sealed input contracts of both benchmarks (frame caches, ASR identity, knowledge) [CPU]
#
# Scoring your own predictions needs only `download` (the scorer builds its intervention events itself).
set -euo pipefail
BENCH=${BENCH:?BENCH: where FLUID-Bench is (or will be) stored}
REPO_ID=${FLUID_BENCH_REPO:-sled-umich/FLUID-Bench}
ASR_ROOT=${ASR_ROOT:-$(dirname "$BENCH")/asr}
CONTRACTS=${CONTRACTS:-$(dirname "$BENCH")/contracts}
export FLUID_BENCH_ROOT=$BENCH
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=(download media asr contracts)
for step in "${STEPS[@]}"; do
  case "$step" in
    download)
      fluid data download --repo "$REPO_ID" --revision "${FLUID_BENCH_REVISION:?set the authorized Hub revision}" --out "$BENCH"
      fluid data verify --root "$BENCH" --checksums ;;
    media)
      fluid data prepare-media --root "$BENCH" --wtag-root "${WTAG_DIR:?WTAG_DIR}" --holoassist-root "${HOLO_DIR:?HOLO_DIR}"
      fluid data verify --root "$BENCH" --media ;;
    asr)
      for ds in wtag holoassist; do
        fluid speech asr-precompute --dataset "$ds" --out "$ASR_ROOT/$ds" --model-dir "${NEMOTRON_ASR_DIR:?NEMOTRON_ASR_DIR}"
      done ;;
    contracts)
      fluid data prepare-inputs --out "$CONTRACTS/wtag" --dataset wtag --asr-root "$ASR_ROOT/wtag" \
          --expect-lookahead 6 --expect-endpoint 0.55 --frames all
      fluid data prepare-inputs --out "$CONTRACTS/holoassist" --dataset holoassist --asr-root "$ASR_ROOT/holoassist" \
          --expect-lookahead 6 --expect-endpoint 0.55 --frames all ;;
    *) echo "unknown step $step (download | media | asr | contracts)"; exit 2 ;;
  esac
done
