"""Dataset access for the baseline driver: bench sessions through `fluid.data.loader`.

A BenchSession wraps one entry. Read the video as frames only and use the
designated audio_user.wav or its causal ASR stream for speech.
"""
from __future__ import annotations

from dataclasses import dataclass

from fluid.data import loader


@dataclass
class BenchSession:
    session: dict

    @property
    def task(self) -> str:
        return self.session["task"]

    @property
    def sid(self) -> str:
        return self.session["sid"]

    @property
    def dataset(self) -> str:
        return self.session["dataset"]

    @property
    def duration_s(self) -> float:
        return loader.inference_horizon(self.session)

    @property
    def task_id(self) -> str:
        return self.session["key"]

    @property
    def video(self) -> str:
        return self.session["video"]

    @property
    def audio_user(self) -> str:
        return self.session["audio_user"]

    @property
    def n_user_turns(self) -> int:
        return int(self.session.get("n_user") or 0)


def bench_sessions(task: str, sids: list[str] | None = None,
                   shard: int | None = None, n_shards: int | None = None,
                   split: str = "test") -> list[BenchSession]:
    """Sessions of `task` in manifest split `split` (default the test set; `teacher_source`
    = the WTaG demonstration sessions; "any" = every split, for explicit `sids`). `sids`
    filters; shard takes every row with index % n_shards == shard (stable because the
    order is sid-sorted).

    `task` may also name a DATASET (`holoassist`): then every test session of that
    dataset is returned, each BenchSession carrying its own task; the evaluation and
    knowledge unit is the session, one recipe each."""
    if (shard is None) != (n_shards is None) or shard is not None and not 0 <= shard < n_shards:
        raise ValueError("provide both shard and n_shards with 0 <= shard < n_shards")
    if sids is not None and (not sids or len(sids) != len(set(sids))):
        raise ValueError("expected a nonempty list of unique session IDs")
    m = loader.load_manifest()
    is_dataset = task in m["datasets"]
    if is_dataset:
        rows = loader.sessions(dataset=task, split=(None if split == "any" else split))
    else:
        rows = loader.sessions(task=task, split=(None if split == "any" else split))
    rows = sorted(rows, key=lambda s: s["sid"])
    out = [BenchSession(r) for r in rows]
    if sids:
        by_sid = {s.sid: s for s in out}
        missing = [s for s in sids if s not in by_sid]
        if missing:
            raise KeyError(f"sessions not in manifest for {task}: {missing}")
        out = [by_sid[s] for s in sids]
    if shard is not None and n_shards:
        out = [s for i, s in enumerate(out) if i % n_shards == shard]
    return out
