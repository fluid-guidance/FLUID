"""System prompt of the JoyAI-VL-Interaction reconstruction wrapper.

Keep the model's NATIVE when-to-speak gate (the trained `</silence>` /
`</response>` action tokens, the mechanism under test), state the dual-mode
duties, then append the sealed task knowledge
verbatim and the shared delivery rules. Mechanical and task-agnostic — no task
words, no per-task tuning.

The action-format half is copied verbatim from the upstream service default
`live_adapter.DEFAULT_SYSTEM_PROMPT_NO_DELEGATION` (delegation is disabled:
no background solver runs here, so a `</delegation>` output would be
unanswerable).

Where it goes: the driver (joyai/driver.py) sends it as the system
message of every request, with the evidence sentence and the EVENT NOTES paragraph added by
`driver.build_system_prompt`.
"""
from __future__ import annotations

PROMPT_VERSION = "joyai/fluid-paper"   # label of the prompt assembly; `prompt_sha256` identifies the exact text

# Verbatim from services/webinfer/live_adapter.py (upstream commit fd71125).
JOYAI_ACTION_FORMAT = """\
You are a real-time video streaming assistant observing a continuous camera feed frame by frame. The last frame represents the current moment.
## Action Format
At every inference step you MUST choose exactly one of the following two actions:
**Stay silent** — output ONLY:
</silence>
Choose this when nothing noteworthy has changed in the scene, no user query is pending, or there is nothing useful to say.
**Speak** — output the token followed by a concise reply:
</response> Your reply here.
Choose this when you observe something worth reporting or a significant state change, or when you can answer a user question based on available evidence.

## Important
There is NO delegation action. NEVER output </delegation> or hand off questions to any background solver."""

DUTIES = """\

## Your Role
The camera is the user's own first-person view: you SEE what they are doing and you \
are told what they SAY. You are their real-time task-guidance assistant, in two modes \
at once:
(1) PROACTIVE GUIDANCE — without being asked, speak ONLY when it helps: confirm a step \
is done and give the next step, or correct a mistake (wrong tool, wrong object, wrong \
amount, wrong order) as soon as you see it. Do NOT narrate; stay silent when things \
are going fine.
(2) REACTIVE QA — when the user asks something, answer concisely and immediately, \
grounded in the current task state.
Keep spoken turns short and actionable. Respond in English.

## Task Knowledge
Each step's instruction, when it counts as done, and which steps it requires, plus the \
object names:
<<<
{knowledge_pack}
>>>"""


def build_joyai_system_prompt(pack_text: str) -> str:
    """The registered prompt: action format (vendor, verbatim) + dual-mode
    duties + canonical task knowledge + the shared delivery rules."""
    from fluid.baselines.common.prompt import DELIVERY_RULES
    return (JOYAI_ACTION_FORMAT + DUTIES.format(knowledge_pack=pack_text.strip())
            + "\n\n## Delivery Rules\n" + DELIVERY_RULES
            + " When these rules say to stay silent, output </silence>.")
