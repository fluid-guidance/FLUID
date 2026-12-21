"""Sequential playback of ready audio, driven by the session clock."""
from collections import deque
import math

from fluid.speech.tts.timeline import TimelineLog


class SpeechChannel:
    def __init__(self, timeline: TimelineLog):
        self.tl = timeline
        self.queue = deque()
        self.free_at = 0.0
        self.playing = None

    def emit(self, ready: float, utt_id: str, segment_id: str, duration: float, kind: str = "announce"):
        """Queue one synthesized sentence without advancing the clock."""
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("TTS returned an invalid duration")
        self.queue.append((ready, utt_id, segment_id, duration))
        self.tl.log("content_ready", ready, utt=utt_id, seg=segment_id, kind=kind)

    def advance(self, now: float):
        while True:
            if self.playing is not None:
                if now < self.free_at:
                    return
                utt, seg, duration = self.playing
                self.tl.log("playback_end", self.free_at, utt=utt, seg=seg, played_s=round(duration, 3))
                self.playing = None
            if not self.queue or self.queue[0][0] > now + 1e-9:
                return
            ready, utt, seg, duration = self.queue.popleft()
            start = max(ready, self.free_at)
            self.free_at = start + duration
            self.playing = utt, seg, duration
            self.tl.log("playback_start", start, utt=utt, seg=seg, dur_s=duration, overlap=False)
