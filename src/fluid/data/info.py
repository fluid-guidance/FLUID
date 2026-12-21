"""Print the inventory of a FLUID-Bench root.

    fluid data info [--root DIR] [--session SESSION_ID]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from fluid.data import loader


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fluid data info", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="FLUID-Bench directory (default $FLUID_BENCH_ROOT)")
    ap.add_argument("--session", default=None, help="one session id: its row and layer sizes")
    a = ap.parse_args(argv)
    bench = os.path.abspath(a.root or loader.bench_root())
    m = loader.load_manifest(bench)
    if a.session:
        s = loader.session_by_id(a.session, bench)
        if s is None:
            print(f"{a.session}: not in the manifest", file=sys.stderr)
            return 2
        row = {k: v for k, v in s.items() if k not in ("files", "media")}
        print(json.dumps(row, indent=1))
        built = lambda p: "built" if os.path.exists(p) else "not built (fluid data prepare-media)"  # noqa: E731
        print(f"utterances={len(loader.load_utterances(s))} triggers={len(loader.load_triggers(s))} "
              f"actions={len(loader.load_actions(s))} knowledge steps={len(loader.knowledge(s)['steps'])} "
              f"mute intervals={len(loader.load_audio_prep(s)['mute_intervals'])} "
              f"audio_user.wav={built(s['audio_user'])} video.mp4={built(s['video'])}")
        return 0
    print(f"{m['name']} {m['version']} ({m['generated_utc']}) at {bench}")
    for ds, d in m["datasets"].items():
        rows = loader.sessions(dataset=ds, split=None, bench=bench)
        n_audio = sum(1 for s in rows if os.path.exists(s["audio_user"]))
        n_video = sum(1 for s in rows if os.path.exists(s["video"]))
        print(f"  {ds}: {d['n_sessions']} sessions {d['splits']}, {d['n_utterances']} utterances, {d['n_triggers']} trigger rows, "
              f"{d['n_actions']} action blocks, {d['total_duration_s'] / 3600:.2f} h, knowledge {d['knowledge']}, "
              f"{len(d['tasks'])} tasks, media built: audio {n_audio}/{d['n_sessions']}, video {n_video}/{d['n_sessions']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
