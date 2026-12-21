"""The identity of the annotation and task-knowledge content of one dataset of FLUID-Bench.

    dataset_fingerprint(dataset) = sha256 over the sorted (relative path, sha256) list of
                                   manifest.json, taxonomy.json and, for every session of the
                                   dataset, its utterances / triggers / actions / steps_gt and
                                   task-knowledge files

Scores built from different releases of the annotations therefore never share events. Media are
not part of the fingerprint: scoring reads annotations and task knowledge only.
"""
from __future__ import annotations

import os
from functools import lru_cache

from fluid.data.loader import bench_root, load_manifest
from fluid.utils.io import sha256_file, sha256_jsonable

RELEASE_FILES = ("manifest.json", "taxonomy.json")
SESSION_FILES = ("utterances", "triggers", "actions", "steps_gt", "knowledge_store")


def governed_files(bench: str, dataset: str) -> list[str]:
    manifest = load_manifest(bench)
    if dataset not in manifest["datasets"]:
        raise KeyError(f"{dataset}: not a dataset of this release ({sorted(manifest['datasets'])})")
    rels = {f for f in RELEASE_FILES if os.path.exists(os.path.join(bench, f))}
    for s in manifest["sessions"]:
        if s["dataset"] == dataset:
            rels.update(s["files"][k] for k in SESSION_FILES if s["files"].get(k))
    missing = [r for r in rels if not os.path.exists(os.path.join(bench, r))]
    if missing:
        raise FileNotFoundError(f"FLUID-Bench files missing: {sorted(missing)[:5]}")
    return sorted(rels)


@lru_cache(maxsize=None)
def _fingerprint(bench: str, dataset: str, stat: tuple) -> str:
    return sha256_jsonable(sorted((r, sha256_file(os.path.join(bench, r))) for r in governed_files(bench, dataset)))


def dataset_fingerprint(dataset: str, bench: str | None = None) -> str:
    bench = os.path.abspath(bench or bench_root())
    stat = tuple((r, os.stat(os.path.join(bench, r)).st_mtime_ns) for r in governed_files(bench, dataset))
    return _fingerprint(bench, dataset, stat)
