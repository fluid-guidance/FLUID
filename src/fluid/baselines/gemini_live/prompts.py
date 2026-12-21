"""System instruction of the Gemini Live baseline (paper Appendix E).

The task knowledge is placed verbatim in the Live API's `system_instruction`, the only instruction
slot the API has. Around it, in this order:

  * `DUTIES` — the two-mode duties paragraph of the JoyAI / VideoLLM-online prompts with one
    modality edit: this model hears the user (native audio) instead of being told what they say;
  * the task knowledge;
  * the shared delivery rules with one sentence replaced (`DELIVERY_RULES_VARIANT`), followed by
    the instruction to speak only on concrete evidence (`EVIDENCE_SENTENCE`);
  * `SPEAKING_RULES` — when a reply is warranted and how to word it;
  * the interaction-history note, which says what the instructor's lines in the model's history are.

No task words anywhere; every run records `prompt_sha256` of the assembled instruction.
"""
from __future__ import annotations

import hashlib

from fluid.baselines.common.prompt import DELIVERY_RULES
from fluid.baselines.common.prompt import EVIDENCE_SENTENCE as _SHARED_EVIDENCE_SENTENCE

PROMPT_VERSION = "gemini_live/fluid-paper"   # label of the prompt assembly; `prompt_sha256` identifies the exact text

# Delivery rules = the shared frozen constant with ONE sentence replaced (this system
# only): the guidance in the history is the human instructor's rows AND
# (continuous session) the model's own turns; "an instruction you already gave" would
# cover only the latter.
_REPEAT_SHARED = ("Never repeat an instruction you already gave unless the user asks again or "
                  "does it wrong.")
_REPEAT_GEMINI = ("Never repeat guidance already provided in the interaction history unless the "
                  "user asks again or needs correction.")
assert _REPEAT_SHARED in DELIVERY_RULES, "shared DELIVERY_RULES wording changed; re-derive the Gemini variant"
DELIVERY_RULES_GEMINI = DELIVERY_RULES.replace(_REPEAT_SHARED, _REPEAT_GEMINI)
DELIVERY_RULES_VARIANT = {"shared_sentence": _REPEAT_SHARED, "gemini_sentence": _REPEAT_GEMINI,
                          "reason": "the guidance in this model's history is the human instructor's rows (model "
                                    "text turns) as well as its own turns (Gemini only); "
                                    "every other byte of DELIVERY_RULES is identical"}

# JoyAI DUTIES wording (joyai/prompt.py), one modality edit: "you are told what
# they SAY" -> "you HEAR what they say" (native audio input)
DUTIES = (
    "## Your Role\n"
    "The camera is the user's own first-person view: you SEE what they are doing and you "
    "HEAR what they say. You are their real-time task-guidance assistant, in two modes "
    "at once:\n"
    "(1) PROACTIVE GUIDANCE — without being asked, speak ONLY when it helps: confirm a step "
    "is done and give the next step, or correct a mistake (wrong tool, wrong object, wrong "
    "amount, wrong order) as soon as you see it. Do NOT narrate; stay silent when things "
    "are going fine.\n"
    "(2) REACTIVE QA — when the user asks something, answer concisely and immediately, "
    "grounded in the current task state.\n"
    "Keep spoken turns short and actionable. Respond in English."
)

KNOWLEDGE_HEAD = ("## Task Knowledge\n"
                  "Each step's instruction, when it counts as done, and which steps it requires, plus the "
                  "object names:")

# the ProAssist wording ("see or hear" fits a native-audio model)
EVIDENCE_SENTENCE = _SHARED_EVIDENCE_SENTENCE["proassist"]

_SPEAKING_RULES_BASE = (
    "## Speaking\n"
    "Most of what you hear needs no reply: acknowledgements, thinking aloud, ambient sounds. Speak "
    "only when (a) the user asks or reports something, (b) you can see that a step is complete and "
    "the next step has not been given yet, (c) you can see a mistake, or (d) the user has visibly "
    "stalled. Ground what you say in what the camera shows right now -- the tool, the amount, the "
    "state -- and say only what that state calls for: one short sentence, never a list of steps, "
    "never a step already covered. If you are not sure, stay silent."
)
SPEAKING_RULES = _SPEAKING_RULES_BASE + (
    " Never greet, thank, or narrate. Never say a sentence you have already said, and never restart "
    "a sentence the user interrupted -- they heard its beginning. If you could not make out what the "
    "user said, stay silent. Give a later step only when the camera shows the current one finished; "
    "if you cannot tell, ask one short question or stay silent."
)
# ---- teacher-forced history by session rebuild (`--gt-mode rebuild`, the paper's setting) ----
# The model's initial history is the real session so far — the user's audio / frames and the
# instructor's lines as text turns in its role — and holds none of its own earlier outputs.
# One paragraph, task-agnostic, no future information: whose words the text turns are, that
# the record has already happened, that it takes the instructor's role over from here.
GT_HISTORY_NOTE_REBUILD = (
    "## Interaction History\n"
    "This session was already under way when you joined. The conversation history you start "
    "from is the real record of it: the user's audio and camera frames, and, as text turns in "
    "your role, exactly what the human instructor said to this user at each moment. You are "
    "taking over the instructor's role from here on. Everything in that record has already "
    "happened and has already been heard by the user: it tells you what has been said and where "
    "the task stands; it is not a request to answer and not something to repeat or rephrase. From "
    "now on, watch and listen, and decide on your own whether, when, and what to say."
)
GT_MODES = ("rebuild",)



def build_prompt(pack_text: str, *, gt_history: bool = False, gt_mode: str = "rebuild") -> str:
    if gt_mode not in GT_MODES:
        raise ValueError(f"unknown gt_mode {gt_mode!r} (choices {GT_MODES})")
    parts = [DUTIES,
             KNOWLEDGE_HEAD + "\n<<<\n" + pack_text.strip() + "\n>>>",
             "## Delivery Rules\n" + DELIVERY_RULES_GEMINI + " " + EVIDENCE_SENTENCE,
             SPEAKING_RULES]
    if gt_history:
        parts.append(GT_HISTORY_NOTE_REBUILD)
    return "\n\n".join(parts)


def prompt_version(gt_history: bool = False, gt_mode: str = "rebuild") -> str:
    tag = PROMPT_VERSION + ("/gt-history" if gt_history else "") \
        + ("/rebuild" if (gt_history and gt_mode == "rebuild") else "")
    return (f"{tag} (two-mode duties with the native-audio modality edit + task knowledge in system_instruction "
            "+ delivery rules + evidence sentence + Speaking paragraph"
            + ((" + interaction-history note (rebuild: seeded real record, instructor role taken over)"
                if gt_mode == "rebuild" else " + interaction-history note") if gt_history else "") + ")")


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
