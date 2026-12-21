"""Download FLUID-Bench from the Hugging Face Hub.

    fluid data download --repo sled-umich/FLUID-Bench --out FLUID-Bench [--revision REV]

The annotations, the task knowledge, the audio preparation records, the docs and the
manifest are on the Hub. No audio and no video is: build each session's audio_user.wav
and video.mp4 from the WTaG and HoloAssist distributions with `fluid data prepare-media`.
"""
from __future__ import annotations

import argparse
import sys

DEFAULT_REPO = "sled-umich/FLUID-Bench"
PATTERNS = ["README.md", "LICENSE", "manifest.json", "taxonomy.json", "sessions.parquet", "CHECKSUMS.sha256",
            ".gitattributes", ".gitignore", "LICENSES/*", "docs/*", "scripts/*", "examples/*",
            "data/*"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fluid data download", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"dataset repository id on the Hub (default {DEFAULT_REPO})")
    ap.add_argument("--out", default="FLUID-Bench", help="local directory (the future FLUID_BENCH_ROOT)")
    ap.add_argument("--revision", default=None, help="a tag / commit of the dataset repository")
    a = ap.parse_args(argv)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub is not installed: pip install 'fluid-bench[data]'", file=sys.stderr)
        return 2
    path = snapshot_download(repo_id=a.repo, repo_type="dataset", revision=a.revision, local_dir=a.out,
                             allow_patterns=PATTERNS)
    print(f"downloaded to {path}")
    print(f"next: fluid data verify --root {a.out} --checksums")
    print(f"      fluid data prepare-media --root {a.out} --wtag-root WTAG_DIR --holoassist-root HOLO_DIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
