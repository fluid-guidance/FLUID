"""Energy gate: a user-activity proxy for the Gemini Live driver.

RMS per 100 ms chunk against a floor adapted to the session (mains buzz is common in WTaG
audio). It is used only to find quiet instants for the history rebuilds; it is never scored.
"""
from __future__ import annotations

from collections import deque

from fluid.baselines.gemini_live.media import pcm_energy_dbfs



class EnergyGate:
    """`active(now)` = any chunk ending within `hang_s` was above the floor."""

    def __init__(self, hang_s: float = 0.8, abs_floor_dbfs: float = -42.0,
                 rel_margin_db: float = 12.0, history: int = 600):
        self.hang_s = hang_s
        self.abs_floor = abs_floor_dbfs
        self.rel_margin = rel_margin_db
        self._levels: deque = deque(maxlen=history)   # (t1, dbfs)
        self._noise: deque = deque(maxlen=history)

    def feed(self, pcm: bytes, t1: float) -> float:
        lv = pcm_energy_dbfs(pcm)
        self._levels.append((t1, lv))
        if lv > float("-inf"):
            self._noise.append(lv)
        return lv

    def floor(self) -> float:
        if len(self._noise) < 20:
            return self.abs_floor
        s = sorted(self._noise)
        p20 = s[len(s) // 5]
        return max(self.abs_floor, p20 + self.rel_margin)

    def active(self, now: float) -> bool:
        thr = self.floor()
        return any(now - t1 <= self.hang_s and lv > thr for t1, lv in self._levels)

    def levels(self) -> list[tuple[float, float]]:
        """(t1, dBFS) of the retained chunks — the quiet-point search input."""
        return list(self._levels)
