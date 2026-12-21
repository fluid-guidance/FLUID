<h1 align="center">FLUID: Flexible, Evidence-Grounded<br>Situated Task Guidance</h1>

<p align="center">
  Yunqi Zhao<sup>*</sup>&nbsp;&nbsp;
  <a href="https://roihn.github.io/">Run Peng</a><sup>*</sup>&nbsp;&nbsp;
  Ze Dong&nbsp;&nbsp;
  Ryan Lu&nbsp;&nbsp;
  <a href="https://yinpeidai.github.io/">Yinpei Dai</a>&nbsp;&nbsp;
  <a href="https://web.eecs.umich.edu/~chaijy/">Joyce Chai</a>
</p>

<p align="center">University of Michigan&nbsp;&nbsp;·&nbsp;&nbsp;<sup>*</sup>Equal contribution</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.26491"><b>Paper</b></a>&nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://fluid-guidance.github.io/"><b>Project Page</b></a>&nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://huggingface.co/datasets/sled-umich/FLUID-Bench"><b>Dataset</b></a>
</p>

<p align="center">
  <img src="assets/fluid-overview.png" width="100%" alt="Four-layer FLUID annotation of a WTaG coffee session: utterance taxonomy, action and state, trigger links with necessity, and evidence-derived intervention windows">
</p>

## Overview

Real-time task guidance is inherently flexible: multiple responses and timings can be appropriate, and sometimes the best action is to remain silent. FLUID is a unified framework for modeling, evaluating, and enabling flexible interaction in multimodal task guidance.

- **FLUID-Bench** provides evidence-grounded annotations of natural human-human task guidance from WTaG and HoloAssist.
- **FLUID-Evaluation** evaluates guidance based on its content, supporting evidence, necessity, and timing.
- **FLUID-Agent** uses this framework to provide real-time, context-aware task guidance.

This release includes FLUID-Bench, FLUID-Evaluation, and inference code for four baselines. FLUID-Agent is not yet released.

## Quick Start

The core package requires Python 3.10 or later. Once installed, the minimal example runs without a GPU, network access, model weights, or benchmark data.

```bash
git clone https://github.com/fluid-guidance/FLUID.git
cd FLUID
python -m pip install -e .
python examples/minimal_example.py
```

This example demonstrates the evaluation pipeline using synthetic data and preset judge verdicts.

## FLUID-Bench

| Test split | WTaG | HoloAssist |
|---|---:|---:|
| Sessions | 43 | 72 |
| Tasks | 3 | 14 |
| Video hours | 7.57 | 6.29 |

Three additional WTaG demonstration sessions provide task knowledge and are excluded from evaluation.

The annotations are hosted on Hugging Face at [`sled-umich/FLUID-Bench`](https://huggingface.co/datasets/sled-umich/FLUID-Bench).

```bash
python -m pip install -e '.[data]'
export FLUID_BENCH_ROOT=/path/to/FLUID-Bench
fluid data download --out "$FLUID_BENCH_ROOT" \
    --revision 73646b060c0c6c50ffd15c1c07d6aa6e5915efb4
fluid data verify --root "$FLUID_BENCH_ROOT" --checksums
```

FLUID-Bench contains annotations, task knowledge, and media preparation records, but no audio or video recordings. Scoring saved predictions requires only the annotations. To run inference, obtain the original recordings from [WTaG](https://github.com/sled-group/Watch-Talk-and-Guide) and [HoloAssist](https://holoassist.github.io/) under their respective terms and [prepare the media inputs](docs/data.md) locally.

```bash
fluid data prepare-media --root "$FLUID_BENCH_ROOT" \
    --wtag-root WTAG_DIR --holoassist-root HOLO_DIR
```

## FLUID-Evaluation

FLUID-Evaluation matches system utterances to annotated interventions based on content and supporting evidence, then evaluates their timing against intervention-specific windows. Necessary interventions that are missed or delivered outside their valid windows receive zero timing credit. Optional interventions are not penalized when unanswered.

Under the **teacher-forced protocol** used in the paper, systems condition on human instructor utterances instead of their own previous outputs. Instructor utterances with annotated intervention windows are released only after they have finished and their windows have closed. This provides a shared instructor history and isolates decisions from earlier system errors.

| Metric | Description |
|---|---|
| Timely&nbsp;Correctness&nbsp;↑ | Mean timing score over necessary interventions, reported for reactive and proactive guidance |
| Correctness&nbsp;↑ | Share of necessary interventions matched within their windows |
| Response&nbsp;Latency&nbsp;↓ | Median delay from the end of a user turn to a matched response to a necessary reactive intervention, among responses at or after turn end |
| Intervention&nbsp;Precision&nbsp;↑ | Share of played utterances matched to a necessary or optional intervention within its window |
| Speech&nbsp;Overlap&nbsp;Ratio&nbsp;↓ | Share of user speaking time overlapped by system speech |
| Similarity&nbsp;F1&nbsp;↑ | Embedding-based agreement with reference instructor utterances within a fixed timing window |
| LLM-Judged&nbsp;F1&nbsp;↑ | LLM-judged agreement with reference instructor utterances within a fixed timing window |

## Evaluate Your Own Model

**1. Write predictions.** Create one JSONL file per test session, named `<session_id>.jsonl`. Each line is one utterance as it was played, in seconds from the start of the recording:

```json
{"t": 3.42, "t_end": 4.21, "text": "Turn the handle."}
```

`t` is the first audible sample and `t_end` is the end of playback. An empty file means the system stayed silent for that session. Teacher-forced systems add the history fields of the [prediction format](docs/prediction_format.md).

**2. Score.** Speech Overlap Ratio runs with the core install and makes a good first check:

```bash
export FLUID_BENCH_ROOT=/path/to/FLUID-Bench
export FLUID_RESULTS_ROOT="$PWD/results"
fluid eval score --dataset wtag --predictions ./my_predictions \
    --run-id trial --metrics speech_overlap
```

To compute the full set of metrics, install the `eval` extra and configure an OpenAI-compatible judge server. The paper uses Qwen3.8-27B ([judge setup](docs/evaluation.md#judges-appendix-c8)).

```bash
python -m pip install -e '.[eval]'
fluid eval score --dataset wtag --predictions ./my_predictions \
    --run-id my_model_wtag --judge-url http://127.0.0.1:8038
```

Use `--dataset holoassist` for the other test set. For comparison with the paper, follow the teacher-forced protocol, include the required history fields, and add `--teacher-forced`. Each run needs its own run ID.

**3. Read the results.** The scorer prints the metric table and writes `summary.json`, `manifest.json` and per-session records under `$FLUID_RESULTS_ROOT/runs/<run_id>/`.

```bash
fluid eval summary my_model_wtag               # one run
fluid eval summary --mean run_1 run_2          # mean over repeated runs of one system
fluid eval compare my_model_wtag other_model   # paired comparison
```

## Baseline Inference

| Baseline | Command |
|---|---|
| [ProAssist](https://github.com/pro-assist/ProAssist) | `fluid baseline proassist` |
| [VideoLLM-online](https://github.com/showlab/videollm-online) | `fluid baseline videollm-online` |
| [JoyAI-VL-Interaction](https://github.com/jd-opensource/JoyAI-VL-Interaction) | `fluid baseline joyai` |
| [Gemini 3.8 Live](https://ai.google.dev/gemini-api/docs/live) | `fluid baseline gemini-live` |

The four baselines follow the teacher-forced, real-time protocol used in the paper. Set up model weights, dependencies, devices, and supporting services with the [baseline guide](docs/baselines.md) before running inference.

```bash
bash scripts/run_baseline.sh proassist wtag proassist_wtag_1
```

## Documentation

| Guide | Content |
|---|---|
| [Data Preparation](docs/data.md) | Benchmark layout, download, media preparation, model inputs |
| [Prediction Format](docs/prediction_format.md) | Prediction schema for ordinary and teacher-forced systems |
| [Evaluation](docs/evaluation.md) | Scoring pipeline, matching, metrics, judges and statistics |
| [Baseline Setup](docs/baselines.md) | Baseline setup, services, smoke tests, timing protocol |
| [Reproduction](docs/reproduction.md) | Recomputing Table 1 and Figure 4 |

Run `fluid --help` for the command list. Optional dependencies are listed in [`pyproject.toml`](pyproject.toml) and environment variables in [`.env.example`](.env.example).

The [reproduction guide](docs/reproduction.md) documents differences between the released evaluator and the paper, as well as known reproduction limitations.

## Acknowledgements

This work was supported in part by the Johns Hopkins Artificial Intelligence and Technology Collaboratory (JH AITC), funded by the National Institute on Aging of the National Institutes of Health under grant P30AG073104. The content is solely the responsibility of the authors and does not necessarily represent the official views of the National Institutes of Health.

## License

FLUID code is released under the [MIT License](LICENSE). Third-party code retains its original licenses ([Third-Party Notices](THIRD_PARTY_NOTICES.md)).

FLUID-Bench is subject to its [dataset license](https://huggingface.co/datasets/sled-umich/FLUID-Bench/blob/main/LICENSE). WTaG frames, model weights, and hosted services remain subject to their respective terms. Obtain the required permissions before sharing benchmark content with third-party model providers.

## Citation

```bibtex
@misc{zhao2026fluidflexibleevidencegroundedsituated,
  title={{FLUID}: Flexible, Evidence-Grounded Situated Task Guidance},
  author={Yunqi Zhao and Run Peng and Ze Dong and Ryan Lu and Yinpei Dai and Joyce Chai},
  year={2026},
  eprint={2611.26491},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2611.26491},
}
```

If you use FLUID-Bench, please also cite the source datasets, [WTaG](https://github.com/sled-group/Watch-Talk-and-Guide) (Bao et al., 2023) and [HoloAssist](https://holoassist.github.io/) (Wang et al., 2023).
