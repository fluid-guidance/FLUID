"""Session clock: wall-paced media time with a pause for reconnect gaps, or a
virtual clock for offline (mock) runs.

`media()` is the session timeline every event is stamped on. In paced mode
it advances with wall time (× `pace`) except while paused — a reconnect gap
(Gemini GoAway → resume with handle) stops the media feed and resumes it from
the same cursor, so no media is dropped and causality is kept; the cost is
wall time > session time, disclosed as `paused_total_s`. In virtual mode the
feeder advances the clock explicitly (`advance_to`) and `sleep_until` never
sleeps — mocks only (the driver refuses a real API with pace 0).
"""
from __future__ import annotations

import asyncio
import time


class MediaClock:
    def __init__(self, pace: float = 1.0):
        if pace < 0:
            raise ValueError("pace must be >= 0 (0 = virtual)")
        self.pace = pace
        self.virtual = pace == 0
        self._t0 = time.time()
        self._paused_total = 0.0
        self._pause_at: float | None = None
        self._vt = 0.0
        self.frozen_media: float | None = None   # media time at which the clock was stopped

    # -- state -------------------------------------------------------------
    def wall(self) -> float:
        return time.time() - self._t0

    def media(self) -> float:
        if self.frozen_media is not None:
            return self.frozen_media
        if self.virtual:
            return self._vt
        ref = self._pause_at if self._pause_at is not None else time.time()
        return (ref - self._t0 - self._paused_total) * self.pace

    def pause(self) -> None:
        if self.virtual or self._pause_at is not None:
            return
        self._pause_at = time.time()

    def resume(self) -> float:
        if self._pause_at is None:
            return 0.0
        gap = time.time() - self._pause_at
        self._paused_total += gap
        self._pause_at = None
        return gap

    @property
    def paused(self) -> bool:
        return self._pause_at is not None

    @property
    def paused_total_s(self) -> float:
        return self._paused_total

    def freeze(self) -> None:
        """Stop the media timeline (session over): later events (drain-out,
        close) are stamped at the frozen time, wall keeps running."""
        self.frozen_media = self.media()

    # -- pacing ------------------------------------------------------------
    def advance_to(self, t: float) -> None:
        if self.virtual and t > self._vt:
            self._vt = t

    async def sleep_until(self, t_media: float, stop: asyncio.Event | None = None) -> bool:
        """Sleep until media time t (returns False if `stop` fired first).
        Virtual mode: advance the clock and yield once."""
        if self.virtual:
            self.advance_to(t_media)
            await asyncio.sleep(0)
            return True
        while True:
            now = self.media()
            if now >= t_media:
                return True
            dt = (t_media - now) / self.pace
            if stop is None:
                await asyncio.sleep(dt)
            else:
                try:
                    await asyncio.wait_for(stop.wait(), timeout=dt)
                    return False
                except asyncio.TimeoutError:
                    pass

    async def sleep(self, dt_media: float) -> None:
        await self.sleep_until(self.media() + dt_media)
