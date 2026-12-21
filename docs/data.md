# Data and external artifacts

Use separate writable work directories for downloads and preparation. Scoring only reads the benchmark.
FLUID-Bench 1.0.0 is hosted at [`sled-umich/FLUID-Bench`](https://huggingface.co/datasets/sled-umich/FLUID-Bench), revision `73646b060c0c6c50ffd15c1c07d6aa6e5915efb4`.

## FLUID-Bench (`FLUID_BENCH_ROOT`)

The benchmark: 43 WTaG test sessions (three tasks), 72 HoloAssist test sessions and the
three WTaG teacher-demonstration sessions (`teacher_source`). See the dataset card and its `docs/schema.md` for file definitions.

```
<bench>/manifest.json                         the inventory: every file path of every session
<bench>/taxonomy.json                         label definitions and controlled vocabularies
<bench>/data/<dataset>/<sid>/                 everything of one session:
    utterances.jsonl triggers.jsonl actions.jsonl steps_gt.json     the annotation layers
    knowledge_store.json                      the task knowledge: WTaG = the knowledge of the session's task
                                              (knowledge-canonical/1, the same file in every session of the task),
                                              HoloAssist = the session's recipe (knowledge-recipe/1)
    audio_prep.json                           how the audio input is made: offset, length, mute intervals (distributed)
    audio_user.wav                            the audio input, built locally (not distributed)
    video.mp4                                 the video input, built locally (not distributed)
```

The release contains no audio and no video: the WTaG and HoloAssist recordings, and the
audio derived from them, stay with the source datasets under their own terms.

`fluid.data.loader` is the only data access layer; it reads paths from the manifest and
never lists directories.

### Obtain the annotations

The download command defaults to [`sled-umich/FLUID-Bench`](https://huggingface.co/datasets/sled-umich/FLUID-Bench) and requires the `data` extra. Pin the
revision below; the dataset's terms are in its `LICENSE`. Skip the download step for an existing copy.

```bash
export FLUID_BENCH_ROOT=/data/FLUID-Bench
export FLUID_BENCH_REVISION=73646b060c0c6c50ffd15c1c07d6aa6e5915efb4
fluid data download --out "$FLUID_BENCH_ROOT" --revision "$FLUID_BENCH_REVISION"
fluid data verify --root "$FLUID_BENCH_ROOT" --checksums
```

### Media inputs: audio and video, built locally

Use video.mp4 for frames only. The designated audio input is audio_user.wav (16 kHz mono).
What the release provides instead is, per session, `audio_prep.json`: the mute intervals
(the instructor's speech minus user overlap, in seconds from video frame 0, as used for
the paper), the offset that aligns the upstream audio track with that time base, and the
length of the audio input.

1. Obtain the recordings from the source datasets under their terms: the WTaG
   audio-video distribution from the WTaG authors
   (https://github.com/sled-group/Watch-Talk-and-Guide; a separate agreement is
   required), `WTAG_DIR/<sid>/Video/Video.mpeg`; the HoloAssist videos from
   https://holoassist.github.io/ (CDLA-Permissive-2.0),
   `HOLO_DIR/<sid>/Export_py/Video_pitchshift.mp4`.
2. Build both inputs (ffmpeg and ffprobe on PATH; either root may be omitted):

```bash
fluid data prepare-media --root /data/FLUID-Bench --wtag-root WTAG_DIR --holoassist-root HOLO_DIR --jobs 4
fluid data verify --root /data/FLUID-Bench --media
```

For every session the command decodes the audio track of the upstream video at its
presentation timestamps (16 kHz mono), applies the session's offset, cuts the track to
the recorded length, silences the mute intervals and writes `audio_user.wav`; then it
writes `video.mp4`: for WTaG the upstream video stream, frames unchanged, with
`audio_user.wav` as its audio track; for HoloAssist the official pitch-shifted export
copied unchanged. `fluid data verify --media` checks the format, the exact length and the
silence of every built `audio_user.wav`, and that every built HoloAssist `video.mp4` equals
the paper's file.

How this relates to the paper's files: the mute intervals, the alignment and the lengths
are those of the paper's audio, so a built `audio_user.wav` carries the same speech,
silenced in the same places, on the same time base as the annotations (the dataset
authors measured the alignment against the paper's audio: within about 10 ms). The
paper's files had additionally been passed through a speech-enhancement chain that is not
part of the release, so the bytes differ; the manifest records the paper's digests
(`paper_audio_sha256`, `paper_video_sha256`) for reference. A built HoloAssist `video.mp4`
equals the paper's file exactly; a built WTaG `video.mp4` carries the freshly built audio
track and differs. The built files are for your own use under the source datasets' terms.

## Baseline inputs: the input contract (`FLUID_INPUT_CONTRACT`)

Scoring predictions needs none of this. Running a baseline does: every baseline consumes the
video frames and the designated audio and the task knowledge, and an input contract
(`fluid.data.input_contract`, schema `fluid-inputs/2`) pins them by sha256 per dataset:

1. the causal frame caches (`causal-frames/1`, 384 and 768 px JPEGs on the 8-fps grid, each tick
   carrying the presentation time of the source frame it shows), decoded from `video.mp4`;
2. the streaming-ASR streams (`asr_stream.jsonl` per session, `fluid speech asr-precompute`),
   checked for the lookahead and endpoint settings of the paper;
3. the task knowledge of every task or session (the bench file by sha256) and its rendered text.

```bash
export FLUID_BENCH_ROOT=/data/FLUID-Bench
# 1. the ASR streams (GPU, Nemotron streaming checkpoint)
fluid speech asr-precompute --dataset wtag --out /data/asr/wtag --model-dir $NEMOTRON_ASR_DIR
fluid speech asr-precompute --dataset holoassist --out /data/asr/holoassist --model-dir $NEMOTRON_ASR_DIR
# 2. the contracts (CPU; decodes every video once)
fluid data prepare-inputs --out /data/contracts/wtag --dataset wtag \
    --asr-root /data/asr/wtag --expect-lookahead 6 --expect-endpoint 0.55 --frames all
fluid data prepare-inputs --out /data/contracts/holoassist --dataset holoassist \
    --asr-root /data/asr/holoassist --expect-lookahead 6 --expect-endpoint 0.55 --frames all
```

`scripts/prepare_data.sh` runs download, media, ASR and contracts in order. A baseline run with
`--run-purpose formal` requires the contract; `FLUID_DIAGNOSTIC_INPUTS=1` admits unsealed inputs
(`FLUID_FRAMES_ROOT`, the bench knowledge file) for trial runs and stamps the run
`UNSEALED_DIAGNOSTIC`.

### Duration and availability

All times use seconds from the start of the recording. The inventory and annotation timeline may outlast the media. The input horizon is the earlier of `duration_s` and `media.paper_video_duration_s`. The visual grid stops at the earlier of that horizon and the actual video track end. A video with no final coverage fails preparation. The frame manifest records the final source PTS and the exact number of native 2 Hz samples. Each sample uses the first PTS at or after its scheduled time for ProAssist. Grid-based drivers use only available frames. Audio stops at its own end or the input horizon. Playback already queued can finish later.

For example, WTaG mugcake/T55b has a 628.665 s inventory and a 474.176 s reference container duration. Neither padding the last image to 628.665 s nor scheduling further inference from the annotation tail is valid. The frame count depends on the track PTS, including the last partial slot. This correction can change predictions relative to runs using the longer inventory. Annotation times and scoring windows are unchanged.

Use a fresh directory for `fluid-inputs/2`. Passing `--frames task/session ...` limits ASR validation to the selected and reused sessions. Use `--frames all` for the complete test split. See [runtime acceptance](baselines.md#runtime-acceptance).

## Models

| role | model | how it is served | provenance in a run |
|---|---|---|---|
| evaluation judge | Qwen3.8-27B, temperature 0, thinking off | `scripts/serve_vllm.sh judge`; `FLUID_JUDGE_URL` | verdict caches keyed on prompt sha + full input |
| streaming ASR | nvidia/nemotron-speech-streaming-en-0.6b, lookahead 6, endpoint 0.55 s | `NEMOTRON_ASR_DIR`; `fluid speech asr-precompute` | the contract's ASR identity |
| TTS | Kokoro-82M, voice af_heart, GPU in the paper | `fluid speech tts-server` | `server_identity` in every synthesis |
| embedding (Similarity F1, LLM-Judged F1 pair filter) | sentence-transformers/all-mpnet-base-v2 | downloaded by sentence-transformers | per-session match records |

The baselines' weights and checkouts: `docs/baselines.md`.

## Constants

Everything a model sees or a metric uses is code: the baselines' generation settings and the
ProAssist threshold (`fluid.baselines.common.config`, the drivers' defaults), the prompt pieces
(`fluid.baselines.common.prompt`), the judge prompts (`fluid.evaluation.judges.prompts`,
sha256-pinned) and the metric constants in the modules that use them, collected in
`configs/evaluation/protocol.json`.

## Results tree (`FLUID_RESULTS_ROOT`)

`fluid.evaluation.paths`: `runs/<run_id>/` per scored run, `events/<dataset>-<fingerprint>/` (the
intervention events, release tables and user timeline of a dataset), `caches/` (embeddings, judge
verdicts) and `comparisons/`. The events of a dataset are keyed by the sha256 of its annotation and
knowledge files (`fluid.data.fingerprint`), so scores produced under different releases of the
benchmark are never mixed. The paper's scored runs, judge verdict caches and raw run products are
not distributed; docs/reproduction.md states what can be regenerated from what.

Keep the checkpoint directory or symlink named `nemotron-speech-streaming-en-0.6b`.
Formal streams record source audio SHA-256, chunk and final counts, the event digest, six
lookahead tokens and the 0.55 s endpoint. Streams lacking this metadata cannot be
sealed into an input contract. Use a fresh output tree.
