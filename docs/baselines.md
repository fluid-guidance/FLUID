# Baseline inference (Appendix E)

Use separate environments for frame preparation (`.[inputs]`), ASR (`.[asr]`), Kokoro (`.[tts]`), model drivers and vLLM servers. Use `python -m pip install -e '.[joyai]'` for the JoyAI client, substituting the appropriate extra for each environment. An extra installs FLUID dependencies. Upstream repositories supply their own additional dependencies and model weights.

## CPU regression

From the repository root, install a CPU build of PyTorch, then run

```bash
python -m pip install -e '.[dev,inputs]' 'google-genai>=2.3.0'
python -m pytest -q tests/integration/test_inference.py tests/unit/baselines
```

The tests generate fictional media and ASR events, run each CLI and evaluate newly exported predictions. Neural model calls, TTS, Gemini Live, the embedding encoder and judge responses are simulated. No dataset, credentials or GPU are needed.

## Model setup

- **ProAssist** (`proassist`). Clone [ProAssist](https://github.com/pro-assist/ProAssist) at `9d0b2b2994152f9d60690591d25ba47387935d55`. Set `PROASSIST_ROOT` to the parent of `mmassist`, `PROASSIST_CKPT` to ProAssist-Model-L4096-I10 and `LLAMA31_8B_PATH` to Llama-3.1-8B-Instruct. Start with a separate Python 3.10 environment and the checkout's requirements (Transformers 4.43.1, torch 2.3.1, peft 0.11.1). Install those requirements and FLUID together to check resolution. The upstream stack includes headless OpenCV.
- **VideoLLM-online** (`videollm`). Clone [VideoLLM-online](https://github.com/showlab/videollm-online) at `3da6322` and install its inference requirements in a separate environment. Set `VLLO_REPO` to the parent of `models`, `VLLO_CKPT` to chenjoya/videollm-online-8b-v1plus, and `LLAMA3_8B_INSTRUCT_PATH` to Meta-Llama-3-8B-Instruct. Provision google/siglip-large-patch16-384. `VLLO_HF_HOME` overrides `HF_HOME`. Both drivers import from the requested checkout. Start a new process when switching checkouts. Record the resolved commit and weight revisions. A tested combination used Python 3.10, torch 2.7.1, Transformers 4.55.4 and PEFT 0.19.1.
- **JoyAI** (`joyai`). Use the [JoyAI-VL-Interaction](https://github.com/jd-opensource/JoyAI-VL-Interaction) checkpoint behind a separate vLLM server. This client reconstructs the interaction format. It does not run the upstream adapter. In the server environment set `MODEL_PATH` to local weights.
- **Gemini Live** (`gemini`). Configure `GEMINI_API_KEY` securely, verify access to `gemini-3.8-live` and provision faster-whisper for interrupted playback. The service receives audio, video, task knowledge and transcript context. Confirm data permissions, model availability and cost limits before connecting. An estimated spend cap cannot guarantee the final bill.

Formal ProAssist and VideoLLM-online runs check the upstream revision and changes to Python files in the imported package, adapter SHA-256 and model configuration. See `MODEL_PINS` in `src/fluid/baselines/common/config.py`. Use local safetensors directories or prefetch complete Hub snapshots and pass their `owner/model` IDs. For example, set `LLAMA31_8B_PATH=meta-llama/Llama-3.1-8B-Instruct` with that snapshot already in the Hub cache. Local directories take precedence. ProAssist validates the checkpoint, adapter and base before selecting the upstream Llama 3 chat format. The resolved base directory supplies the tokenizer and weights. Each driver hashes the base shards and JSON configuration once on startup and records a combined digest. A changed digest prevents resume and mixing models in a single run. These release checks do not certify the exact training history or historical paper downloads. Record the base, tokenizer and vision checkpoint revisions alongside your run. ProAssist needs `google/siglip-so400m-patch14-384` available to its vision loader.

## Deployment choices

The paper used one accelerator per local model and batch size one (Appendix C.3 and Table 14). Each driver issues one request at a time. Plan memory for the language model, vision encoder, adapter loading and growing attention cache. For ProAssist and VideoLLM-online, choose a PyTorch device with `--device` or `FLUID_MODEL_DEVICE` (default `cuda`). The in-process loaders target a single device. ProAssist accepts `--dtype bf16` (default), `fp16` or `fp32`. VideoLLM-online follows the checkpoint by default (`auto`) or accepts `bfloat16`, `float16` or `float32`. Check operator support before selecting a device and precision. ASR and Kokoro accept their own `--device`.

For JoyAI and judges, use an existing service or pass vLLM deployment flags after the role in `scripts/serve_vllm.sh`. Choose dtype, tensor parallelism, memory budget and context capacity on the server. Allow up to 140 images plus prompt, retained text and generation for JoyAI. An undersized context can stop a run. Keep the driver sampling settings unchanged. Record the server command and checkpoint revision alongside the run.

## Local services

Run each command in its own environment and terminal. The clients below assume local loopback. For remote resources configure a protected endpoint and set a reachable client URL. Replace the example paths and ports with your own.

```bash
fluid speech tts-server --device cuda --endpoint-file /data/tts.endpoint
MODEL_PATH=/models/JoyAI-VL-Interaction SERVED_NAME=jdopensource/JoyAI-VL-Interaction PORT=7060 ENDPOINT_FILE=/data/joyai.endpoint bash scripts/serve_vllm.sh joyai
```

Check `/health` on the TTS server and `/v1/models` on vLLM before running. Export the following in the driver shell after [preparing inputs](data.md).

```bash
export FLUID_BENCH_ROOT=/data/FLUID-Bench FLUID_INPUT_CONTRACT=/data/contracts/wtag/input_contract.json
export ASR_ROOT=/data/asr TTS_ENDPOINT_FILE=/data/tts.endpoint
export JOYAI_VLLM_URL=http://127.0.0.1:7060/v1
```

JoyAI records the served ID and context limit from `/v1/models` and the version from `/version` when exposed. Formal runs require the requested model ID. A served alias alone cannot establish weight identity. Missing information, including precision and cache policy, remains `unknown`. Optionally supply a server inventory with `--server-hw-file` (`JOYAI_HW` in the script), one GPU description per line. Client package versions describe the client environment.

## Smoke tests

Run only the command for the configured environment. The first three typically require GPU resources. The last calls a paid service. Use a fresh output root for each independent run. Add `--dry-run` to either of the first two for local checks. For offline Gemini tests use `python -m pytest tests/unit/baselines/test_gemini_live_offline.py` with the SDK, Pillow and pytest installed.

```bash
TMP=$(mktemp -d)
fluid baseline proassist --sessions T11 --task coffee --gt-history --speech --threshold 0.2 --asr-root "$ASR_ROOT/wtag" --tts-endpoint-file "$TTS_ENDPOINT_FILE" --out-root "$TMP/pa" --max-seconds 12 --run-purpose smoke
fluid baseline videollm-online --sessions T11 --task coffee --gt-history --speech --instruction-slot user --user-turn answer --backchannel stream --asr-root "$ASR_ROOT/wtag" --tts-endpoint-file "$TTS_ENDPOINT_FILE" --out-root "$TMP/vl" --max-seconds 12 --run-purpose smoke
fluid baseline joyai --sid T11 --task coffee --gt-history --speech --asr-root "$ASR_ROOT/wtag" --tts-endpoint-file "$TTS_ENDPOINT_FILE" --vllm "$JOYAI_VLLM_URL" --out-root "$TMP/joy" --max-seconds 12 --run-purpose smoke
fluid baseline gemini-live --task coffee --sessions T11 --gt-history --gt-mode rebuild --pace 1 --duration 20 --budget-usd 1 --retries 0 --quota-retries 0 --out-root "$TMP/live" --run-purpose smoke
```

Inspect `responses.jsonl`, `run_params.json`, input exposure, `speech_timeline.jsonl`, `freeze_manifest.json` and `completion.json`. Silence alone cannot validate speech. Use `fluid baseline export --allow-subset --dataset wtag --run-root "$TMP/pa" --out "$TMP/pa-pred"` for a completed smoke run. The [formal workflow](reproduction.md) uses `scripts/run_baseline.sh` with no overrides and a fresh `RUN_ROOT` per run. It verifies a full split before export. `--resume-incomplete` discards partial products only for an identical bound session. Preserve any diagnostics first.

## What the models see

The text models consume Nemotron finals at the first eligible sample after or at their recorded availability. Each request starts at the later of frame availability and completion of the previous request. A backlog delays inference without adding future inputs. For the text drivers, `history_cutoff_t` is inference start. The last instructor UID records the prefix actually supplied. Decisions use the gate step, generation start or streamed action marker, respectively. Gemini uses its first response event as the upper bound on the input history.

Kokoro synthesizes each sentence. A second clock accounts for the measured synthesis time and time to first audio. A smoke cache hit reuses the original measured times. Formal runs require fresh synthesis. Playback is simulated in FIFO order, starting when audio is ready and the previous segment has ended. Export one utterance from first onset to last end, even when queued work finishes after media input stops. No physical speaker is required.

- ProAssist decodes presentation timestamps, takes the first source frame at or after each 2 Hz sample within the media horizon, cover-resizes and center-crops to 384². The learned gate uses 0.2. Greedy decoding uses up to 100 tokens.
- VideoLLM-online consumes 2 Hz frames. Backchannels enter the stream, other user turns enter the answer slot. A 1,200-frame context reset uses batched replay. Generation stops at a role header.
- JoyAI rebuilds messages per second. Tick `s` sees the frame at `s + 0.5` and ASR finals available by then. A released line occupies slot `max(0, floor(release_t - 0.5))` and is visible on subsequent ticks. The visual window advances in 70-tick blocks with at most 140 images. Older turns retain text. SSE deltas determine text timing.
- Gemini uses 100 ms native audio chunks and 1 Hz visual samples. A release requests a fresh session seeded with the actual record. Responses can delay cuts. Media time pauses during reconnects and restores. Current-segment outputs persist until reconstruction. Interrupted utterances are scored from the played prefix. Inspect `reseeds.jsonl` and `feed_log.jsonl` for reconstruction and delivery.

## Verification scope

Real checkpoints for the three local baselines completed a short prefix and one full HoloAssist session, with Nemotron, Kokoro, export and offline similarity and overlap scoring. ProAssist and VideoLLM-online ran with the model split across two devices in those tests, a setup the released single-device loaders do not use. These results establish limited coverage. The released loaders on a single device, other hardware combinations, long sessions, live Gemini and network judges still need deployment-specific checks. CPU tests exercise all four drivers with simulated model and service boundaries. The real-checkpoint runs predate the final release and were not repeated on the released code. Live Gemini runs and network judges were not exercised with the released code.

## Runtime acceptance

Use writable local media and output directories. To prepare just the two WTaG test sessions below, run ASR in its environment and prepare frames in the inputs environment. Set `NEMOTRON_ASR_DIR` to the local `nemotron-speech-streaming-en-0.6b` directory. Use a new contract directory.

```bash
export TMP=$(mktemp -d)
for sid in T11 T55b; do
  fluid speech asr-precompute --dataset wtag --sid "$sid" --lookahead 6 --device cuda --out "$TMP/asr/wtag" --model-dir "$NEMOTRON_ASR_DIR"
done
fluid data prepare-inputs --out "$TMP/inputs" --dataset wtag --asr-root "$TMP/asr/wtag" --expect-lookahead 6 --expect-endpoint 0.55 --frames coffee/T11 mugcake/T55b
export FLUID_INPUT_CONTRACT="$TMP/inputs/input_contract.json" ASR_ROOT="$TMP/asr"
```

Keep `TMP` and the exported variables when switching environments. Start the local services as above. Run the short commands first, omitting the second `mktemp`. For a full session, run the corresponding command below in its own driver environment. Gemini requires explicit permission for remote processing and billing. Its offline preflight can be run without opening a Live stream.

```bash
fluid baseline proassist --task mugcake --sessions T55b --gt-history --speech --threshold 0.2 --asr-root "$ASR_ROOT/wtag" --tts-endpoint-file "$TTS_ENDPOINT_FILE" --out-root "$TMP/full-pa"
fluid baseline videollm-online --task coffee --sessions T11 --gt-history --speech --instruction-slot user --user-turn answer --backchannel stream --asr-root "$ASR_ROOT/wtag" --tts-endpoint-file "$TTS_ENDPOINT_FILE" --out-root "$TMP/full-vl"
fluid baseline joyai --task coffee --sid T11 --gt-history --speech --asr-root "$ASR_ROOT/wtag" --tts-endpoint-file "$TTS_ENDPOINT_FILE" --vllm "$JOYAI_VLLM_URL" --out-root "$TMP/full-joy"
fluid baseline gemini-live --task coffee --sessions T11 --gt-history --gt-mode rebuild --preflight --out-root "$TMP/full-live"
# Only after approval
fluid baseline gemini-live --task coffee --sessions T11 --gt-history --gt-mode rebuild --budget-usd 16 --retries 0 --quota-retries 0 --out-root "$TMP/full-live"
```

Check the ASR source digest, final chunk coverage and exposure times. Verify at least one spoken response with a positive interval, FIFO playback and no synthesis errors for each text system. The reference T55b recording yields 948 ProAssist frames. T11 should trigger a VideoLLM reset after 1,200 frames, with 120 replayed frames. Inspect JoyAI ticks 139 and 140 for 140 and 71 images. Only a successful stop with `[DONE]` and an explicit action is accepted. A length limit, server error, invalid marker or incomplete stream fails the session. Confirm Gemini live feeds, rebuilds, recorded PCM and played-prefix transcription (`faster-whisper` large-v3-turbo, CPU int8).

`--budget-usd` applies to one Gemini output session, including rebuilds, reconnects and repeated attempts. `budget.json` persists the local estimate across retries. Missing usage or an interrupted write may require manual billing reconciliation. Reported costs are estimates using the in-code rates. Delayed metadata, interrupted turns and service pricing can cause over- or underestimates. This is not a provider spending limit. Check provider quotas before starting.

In the scoring environment, run each completed smoke test through the verifier, exporter and evaluator. Set `id` to `full-pa`, `full-vl`, `full-joy` or `full-live`. Use a new results root, a local [judge](evaluation.md#judges-appendix-c8) and all-mpnet-base-v2.

```bash
id=full-pa
export FLUID_RESULTS_ROOT="$TMP/results"
fluid baseline verify "$TMP/$id" --dataset wtag --allow-subset
fluid baseline export --dataset wtag --allow-subset --run-root "$TMP/$id" --out "$TMP/$id-pred"
fluid eval score --dataset wtag --teacher-forced --predictions "$TMP/$id-pred" --run-id "$id" --judge-url http://127.0.0.1:8038
fluid eval summary "$id"
```

A successful score writes `manifest.json` and `summary.json` under `runs/$id/`. An empty JSONL file represents a completed, silent session. Smoke verification never certifies a formal split. Use `RESUME_INCOMPLETE=1` with the formal shell launcher to retry a failed session after inspecting the error. Completed sessions must still match their receipts.
