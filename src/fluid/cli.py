"""`fluid`: the command line of the package.

    fluid data      download | prepare-media | prepare-inputs | verify | info
    fluid eval      score | summary | compare | build-events | config
    fluid baseline  proassist | videollm-online | joyai | gemini-live | verify | export
    fluid speech    tts-server | asr-stream | asr-precompute

Every sub-command is a module with its own `--help`; this entry point only dispatches.
"""
from __future__ import annotations

import importlib
import sys

# group -> command -> "module[:function]" (function default: main)
COMMANDS = {
    "data": {
        "download": "fluid.data.download",
        "prepare-media": "fluid.data.media",
        "prepare-inputs": "fluid.data.prepare_inputs",
        "verify": "fluid.data.verify",
        "info": "fluid.data.info",
    },
    "eval": {
        "score": "fluid.evaluation.pipeline.score",
        "summary": "fluid.evaluation.pipeline.summary:main_summary",
        "compare": "fluid.evaluation.pipeline.summary:main_compare",
        "build-events": "fluid.evaluation.protocol.intervention_events",
        "config": "fluid.evaluation.config",
    },
    "baseline": {
        "proassist": "fluid.baselines.proassist.driver",
        "videollm-online": "fluid.baselines.videollm_online.driver",
        "joyai": "fluid.baselines.joyai.driver",
        "gemini-live": "fluid.baselines.gemini_live.driver",
        "verify": "fluid.baselines.common.verify",
        "export": "fluid.baselines.common.export_predictions",
    },
    "speech": {
        "tts-server": "fluid.speech.tts.tts_server",
        "asr-stream": "fluid.speech.asr.nemotron",
        "asr-precompute": "fluid.speech.asr.precompute",
    },
}
ALIASES = {"evaluation": "eval"}


def _usage() -> str:
    lines = [__doc__.strip().split("\n\n")[0], "", "commands:"]
    lines += [f"  fluid {g:<9} " + " | ".join(table) for g, table in COMMANDS.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage())
        return 0
    if argv[0] in ("-V", "--version"):
        from fluid import __version__
        print(f"fluid {__version__}")
        return 0
    group, rest = ALIASES.get(argv[0], argv[0]), argv[1:]
    if group not in COMMANDS or not rest or rest[0] in ("-h", "--help") or rest[0] not in COMMANDS[group]:
        ok = group in COMMANDS and (not rest or rest[0] in ("-h", "--help"))
        print(_usage(), file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 2
    target, _, fn = COMMANDS[group][rest[0]].partition(":")
    original = sys.argv
    sys.argv = [f"fluid {group} {rest[0]}", *rest[1:]]
    try:
        code = getattr(importlib.import_module(target), fn or "main")()
    except SystemExit as e:
        code = e.code
        if code is not None and not isinstance(code, int):
            print(code, file=sys.stderr)
            code = 1
    finally:
        sys.argv = original
    return 0 if code is None else int(code)


if __name__ == "__main__":
    sys.exit(main())
