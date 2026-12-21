# Third-party notices

The baseline drivers run released third-party models through their own code: the upstream packages (ProAssist
`mmassist`, VideoLLM-online `models`) are imported at run time and are not redistributed here. The items below are
taken from, or re-implemented after, three upstream repositories, all distributed under the Apache License,
Version 2.0; a copy of the license is in `LICENSES/Apache-2.0.txt`. The LICENSE files of these repositories name
no copyright holder, the files concerned carry no copyright headers, and none of the repositories ships a NOTICE
file. The adapted portions remain under Apache-2.0; everything else in this repository is under the MIT license in
`LICENSE`.

**Modified copies** (Apache-2.0; changed as stated)

- `src/fluid/baselines/proassist/decoding.py` — ProAssist `mmassist/model/modeling_proact.py`, `fast_greedy_generate`,
  modified to record per-token arrival times.
- `src/fluid/baselines/proassist/driver.py`, `resize_and_crop` — ProAssist `mmassist/datasets/utils/video_utils.py`,
  modified to take and return arrays.
- `src/fluid/baselines/joyai/stream.py`, `normalize_like_adapter` — JoyAI-VL-Interaction
  `services/webinfer/live_adapter.py`, `normalize_model_output`, condensed.

**Verbatim text**

- `src/fluid/baselines/videollm_online/driver.py`, `UPSTREAM_SYSTEM` — the VideoLLM-online system sentence
  (`models/arguments_live.py`).
- `src/fluid/baselines/joyai/prompt.py`, `JOYAI_ACTION_FORMAT` — the JoyAI-VL-Interaction default system prompt
  without delegation (`services/webinfer/live_adapter.py`).

**Independent re-implementations** (behaviour reproduced, no code copied)

- the VideoLLM-online streaming loop and chat-template turn transitions (`src/fluid/baselines/videollm_online/`);
- the ProAssist stream-inference loop (`src/fluid/baselines/proassist/driver.py`); the training system prompt is
  read from the upstream package at run time;
- the JoyAI-VL-Interaction frame pixel budget and the sampling settings of its launch script (values only,
  `src/fluid/baselines/joyai/`);
- the matching protocol of the ProAssist evaluator behind Similarity F1
  (`src/fluid/evaluation/matching/reference_matching.py`).

**Models and services used at run time, not included** (each under its own license or terms): Llama-3.1-8B-Instruct
and Llama-3-8B-Instruct, SigLIP, the ProAssist, VideoLLM-online and JoyAI-VL-Interaction checkpoints, Nemotron
streaming ASR, Kokoro text-to-speech, faster-whisper with the Whisper large-v3-turbo weights, sentence-transformers
`all-mpnet-base-v2`, the Qwen judge model, and the Gemini Live API.

Other dependencies (numpy, scipy, PyTorch, transformers, peft, PyAV, Pillow, soundfile, librosa, silero-vad, vLLM,
google-genai, huggingface_hub, matplotlib) are used unmodified under their own licenses.

**Data.** FLUID-Bench is distributed separately under its own terms (the FLUID annotations under CC BY-NC 4.0;
WTaG- and HoloAssist-derived content under the terms of those datasets). The MIT license of this repository
covers the code only.
