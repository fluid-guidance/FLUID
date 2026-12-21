"""Gemini Live (gemini-3.8-live) baseline driver on FLUID-Bench.

Package layout (fluid.baselines.gemini_live):
  media.py       causal media schedule from the SEALED inputs (audio_user.wav +
                 the PTS frame manifest of the input contract)
  clock.py       wall-paced media clock (1x), paused during GT restores
  policy.py      energy gate (diagnostic) + optional application check-in
  prompts.py     system instruction: native framing + canonical knowledge +
                 the shared delivery rules (+ evidence sentence / EVENT NOTES)
  gt_history.py  teacher-forced under the deadline release law: release
                 table, checkpoint / restore planning, seed construction
  recorder.py    products: events, feed log, usage, speech timeline, played
                 audio, responses with the measured-rt/1 trace
  mock.py        offline scripted Live API (no network, no key, no cost)
  backend.py     the Live API session loop (native and teacher-forced)
  driver.py      run runner: sealed inputs, run freeze, products
Protocol: docs/baselines.md (Gemini Live).
"""
