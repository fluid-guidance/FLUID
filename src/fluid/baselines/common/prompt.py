"""Prompt pieces shared by the text baselines.

* `DELIVERY_RULES` — the task-agnostic spoken-delivery contract every text
  baseline appends to its own native prompt (ProAssist: the training system
  prompt; VideoLLM-online: the instruction user turn; JoyAI: the action-format
  system prompt). The wording was fixed on the three WTaG demonstration
  sessions (split teacher_source, never scored); every run records `prompt_sha256` of the fully
  assembled prompt.
* `EVIDENCE_SENTENCE`, `EVENT_NOTES` — the remaining shared pieces of the paper's prompts.
* `prompt_sha256` — the content hash of a fully assembled prompt.

Task knowledge is never part of these strings: every driver injects the sealed
task knowledge text (`fluid.data.knowledge_pack.build`) verbatim into the
model's most native slot. Prompts are never tuned per task.
"""
from __future__ import annotations

import hashlib

# One short sentence per turn, no preamble, no repetition of an instruction
# already given, silence on bare acknowledgements, no scene narration.
DELIVERY_RULES = (
    "Delivery rules: speak in ONE short spoken sentence (at most 15 words), "
    "no preamble like 'Great!' or 'Yes, that's correct'. Never repeat an "
    "instruction you already gave unless the user asks again or does it wrong. "
    "If the user only acknowledges (ok, yeah, mm-hmm, alright, umm), stay "
    "silent unless a new step is due. Never describe the scene."
)


# The instruction to speak only on concrete visual or auditory evidence (paper Appendix E.2), in each
# model's own wording. VideoLLM-online keeps its sentence next to its role text in its driver.
EVIDENCE_SENTENCE = {
    "proassist": ("Speak only when what you can currently see or hear gives you a "
                  "concrete reason: a step just finished, a mistake is visible, the "
                  "user is stuck, or the user asked or reported something; if you "
                  "cannot see or hear enough to be sure, stay silent rather than guess."),
    "joyai": ("Base every intervention on what is visible right now, on the task "
              "state you have tracked, and on what the user just said; if you cannot "
              "see or hear enough to be sure, stay silent rather than guess."),
}

# The closing paragraph of every text baseline's prompt in the paper's runs. It describes bracketed
# event notes; no note is ever sent in the main experiments, the paragraph is part of the prompt the
# reported numbers were obtained with and is kept byte for byte.
EVENT_NOTES = (
    "EVENT NOTES. Occasionally a bracketed line beginning with [EVENT ...] may "
    "appear in your input. It is written by the system, not spoken by the user. "
    "It says that, at that moment, evidence has just become available - in what "
    "you see, in what the user said, or in both - that would let an attentive "
    "instructor decide whether to intervene, and sometimes what kind of evidence "
    "it is. It never tells you what to say. You must still decide from the video, "
    "the task state and the dialogue what happened, whether to speak, and what to "
    "say. Such notes may never appear at all; their absence means nothing. Never "
    "repeat or mention a note.")


def prompt_sha256(text: str) -> str:
    """Content hash of a fully assembled system prompt, for run provenance."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
