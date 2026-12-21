# Recompute Table 1 and Figure 4

Use an authorized [benchmark](data.md), the [baseline environments](baselines.md), `.[eval,figures]` in the scoring environment, and a [judge server](evaluation.md). This procedure estimates the baseline and instructor rows. The paper's model outputs, its speech-enhanced audio, its judge verdicts and FLUID-Agent are not distributed. Exact printed values are not guaranteed. Response Latency and Speech Overlap Ratio depend on hardware and server load. For a consistent comparison, score all systems with the same evaluator. The [verification scope](baselines.md#verification-scope) states which parts of the pipeline were run with real models.

1. Prepare media, ASR and contracts for each dataset. Use the run names in [runs.example.json](../scripts/reproduce/runs.example.json). Run each text baseline twice independently per dataset and Gemini Live once. Instructor rows use the reference itself.
2. For example, with the ProAssist environment and TTS server ready, run

```bash
export FLUID_INPUT_CONTRACT=/data/contracts/wtag/input_contract.json
export ASR_ROOT=/data/asr TTS_ENDPOINT_FILE=/data/tts.endpoint
export RUN_ROOT=/data/outputs/proassist_wtag_1
bash scripts/run_baseline.sh proassist wtag proassist_wtag_1
```

3. With a prediction directory per run and the scoring environment active, run

```bash
export FLUID_RESULTS_ROOT="$PWD/results"
JUDGE_URL=http://localhost:8038 bash scripts/reproduce/main_results.sh scripts/reproduce/runs.example.json ./predictions ./paper_out
```

The shell script creates new scores. `OFFLINE=1` requires complete unambiguous judge caches, and local embeddings or model weights. For existing scored runs, regenerate reports directly in a fresh directory.

```bash
python scripts/reproduce/main_results.py scripts/reproduce/runs.example.json --out report
python scripts/reproduce/correctness_by_type.py scripts/reproduce/runs.example.json --out report
```

The outputs are `main_results.{md,json}` and `correctness_by_type.{json,pdf,png}`. Reports require unique run IDs, the exact 43 WTaG or 72 HoloAssist test IDs, compatible data, judge settings and protocol, and all required scores. Instructor fidelity is defined as 1.000 only for explicit instructor-reference rows. It has no estimated interval or generated judge verdict. See [evaluation and statistics](evaluation.md#statistics-appendix-c9) for differences from the published calculations.
