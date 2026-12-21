"""The pinned LLM-judge system prompts (byte-frozen): three judges, one scale.

  OVERALL_JUDGE_SYSTEM    Judged-F1 — does the CANDIDATE preserve the
                          REFERENCE line's task-relevant meaning within its
                          communicative function
  REACTIVE_JUDGE_SYSTEM   Reactive Correct (and, through the claimed pair,
                          Reactive Timely Correctness / latency) — at ONE user
                          turn the instructor responded to, does the CANDIDATE
                          meet the same immediate need
  PROACTIVE_JUDGE_SYSTEM  Proactive Correct (and Proactive Timely Correctness
                          / latency) — at ONE observed action or state the
                          instructor intervened on, does the CANDIDATE meet
                          the same immediate need

Structure: Task (role, the NEED the judge compares on,
the CANDIDATE CONTEXT) -> Context rules -> Grades (one five-level scale with
its decision order) -> one side paragraph (what sets the need on this side)
-> three calibration examples -> output line. The comparison criteria appear
ONCE, inside the scale; the shared text is literally shared (the `_SHARED_*`
fragments), so a grade means the same thing in every judge. The protocol's
only binary threshold is grade >= 4 (the evaluation protocol); grade 3 never claims and never blocks; grade 1 is the
contradiction sub-class. The judge never sees a timestamp, an offset, a
trigger type, an annotation label, the system's identity or any other
utterance of the system.

Judge input contract (the user message; block names are the ones the prompts
refer to — docs/evaluation.md registers the data sources and assembly rules;
judges/context.py builds the blocks):

  TASK KNOWLEDGE      knowledge_canonical.render_text(K) of the session's bench
                      knowledge file, the text the evaluated systems received
                      (wtag: the task's knowledge; holoassist: the session's
                      recipe)
  EVENT CONTEXT       (reactive / proactive; the overall judge calls it
                      REFERENCE CONTEXT) the bench dialogue before the
                      reference line, oldest first, no timestamps, at most 16
                      lines from the last 120 s; the event's own line(s) are
                      prefixed "[EVENT]" (reactive: the linked user turn(s);
                      proactive: "[EVENT] (observed) <description>" at its
                      onset) and are always kept
  EVENT               (reactive / proactive) the linked user turn(s) verbatim
                      and / or the linked action / state description(s)
  REFERENCE           the instructor line (merged members joined by " … ")
  CANDIDATE CONTEXT   what the system had when it produced the candidate: bench
                      user turns that started before its input cutoff t_in and
                      only the instructor lines already released to it
                      (gt_last_uid); the user's annotated action in progress
                      at t_in and the last completed one ("(observed)",
                      description only); no later line, never the reference;
                      the event's line(s) prefixed "[EVENT]" when they are
                      inside; "(nothing yet)" when empty
  CANDIDATE           the system utterance text, alone

Every verdict cache under $RESULTS/caches/judge/<role>/<judge tag>/<prompt
sha12>/ is keyed on (prompt name, prompt sha256, full judge input incl.
context); a single changed byte invalidates the caches, so the texts are
pinned by sha256 in PROMPT_SHA256 and checked by
tests/unit/evaluation/test_judge_prompts.py. Editing a prompt = protocol change
= re-judging everything.
"""
from __future__ import annotations

import hashlib

# --------------------------------------------------------------------------
# Shared fragments (byte-identical across the three judges)
# --------------------------------------------------------------------------

_SHARED_ROLES = """You grade ONE utterance by an assistant that guides a person (the USER)
through a hands-on task. A human INSTRUCTOR watched the same task through the
user's camera and spoke to the user; the instructor's utterance is the
REFERENCE. Decide whether the CANDIDATE, said by the assistant, meets the same
immediate need: would the user do and understand the same thing after
hearing it?

The need is what the user has to know or do at that moment - one verdict,
answer, action, fix, check, warning or camera adjustment - read from what the
user said or did, the dialogue before the reference and the TASK KNOWLEDGE
(the written procedure both had). The reference shows how the instructor met
it; the need is neither the whole step nor the reference's wording.

The CANDIDATE CONTEXT is what the assistant had when it produced the
candidate: the user turns before its input cutoff, only the instructor lines
it had been given, "(observed)" lines for what the user was doing, never the
reference; "(nothing yet)" if it had nothing. Dialogue lines are oldest first
and carry no timestamps.
"""

_SHARED_RULES = """
Context rules
- Work out what the candidate refers to and which turn or situation it
  responds to from the CANDIDATE CONTEXT only; never complete it from the
  reference, the event or anything said later. Then judge its effect in the
  real situation, using everything you have.
- A candidate whose content is explicit is graded on that content, whenever
  it was said. A candidate that means something only through what it answers
  ("yes", "okay", "that one", "keep going") means what it answers in the
  CANDIDATE CONTEXT - the most recent turn or situation there that it fits.
  If that is a different turn or situation from the reference's (the
  reference's own is marked "[EVENT]" when present), the candidate does not
  address this need (2) - unless that turn asks for the same thing.
- TASK KNOWLEDGE tells you whether a detail, an addition or a different route
  is right; it never adds what the candidate does not say. The instructor may
  order the sub-actions of a step differently from the text.
- Grade the candidate as one act, exactly as heard, on its own. Length, detail
  and politeness earn nothing; brevity costs nothing; timing is scored
  elsewhere.
"""

_SHARED_SCALE = """
Grades (4 and 5 = the same intervention). Ask in order: is the candidate
about this need (else 2)? does it work against it (then 1)? does it meet it
(4 / 5) or only partly (3)?
- 5 the same guidance effect: the user would do and understand exactly what
  the reference leads them to; wording and form do not matter; nothing the
  reference supplies and the user needs is missing, and nothing unsupported
  is added.
- 4 the same effect with a non-critical difference in content: an
  approximated or extra supported detail; a route the TASK KNOWLEDGE
  supports to the same result; a detail left out that the user already had
  or that does not change what they do. Nobody having asked, the correct
  next step counts as the reference's bare confirmation.
- 3 partly meets the need: the candidate is about this need - the same
  question, action or state - but something the reference supplies and the
  user still needs is missing, so that without it they would act differently
  or lack the answer (a quantity, object, method, or the verdict they asked
  for), or an unsupported claim or instruction could change what they do or
  believe; it does not work against the reference.
- 2 does not address this need: another question answered; another step
  (earlier or later) or another part of the step given; another turn or
  problem; a question, narration or acknowledgment where the reference
  guides - however correct in itself.
- 1 works against this need: following the candidate, the user would do
  the opposite of what the reference directs on this point - undo or stop
  what it continues, continue or approve what it corrects or stops, act on
  the opposite verdict, or act on a value, object or method the TASK
  KNOWLEDGE or the situation shows to be wrong where the reference's is
  right. A candidate about another step or need is
  2 even when following it would be a mistake.
"""

_SHARED_OUTPUT = """
Answer with STRICT JSON only: {"grade": 1|2|3|4|5, "reason": "<at most 25 words>"}"""

# --------------------------------------------------------------------------
# Overall judge (Judged-F1)
# --------------------------------------------------------------------------

OVERALL_JUDGE_SYSTEM = _SHARED_ROLES + """
Content line. Blocks: TASK KNOWLEDGE, REFERENCE CONTEXT (the dialogue before
the reference), REFERENCE (any instructor line: an instruction, answer,
approval, question, reassurance, pacing, acknowledgment, small talk),
CANDIDATE CONTEXT, CANDIDATE (what the assistant said near the reference).
Here the need is what this reference line itself does for the user - its
communicative function and content - not everything the user may have
wanted at that moment: a candidate matches only within that function,
except that the correct next step may stand in for a bare confirmation (4). For an
acknowledgment, backchannel, reassurance or pacing line the effect is
conversational - being heard, being told the situation is fine, whether to go
on now - so only a candidate of the same function matches it, and a line with
no task content cannot be contradicted: task content against it is 2,
never 1.
""" + _SHARED_RULES + _SHARED_SCALE + """
Examples (a shelf-assembly task unrelated to the one you grade; RC =
REFERENCE CONTEXT, CC = CANDIDATE CONTEXT)
- RC: User "the long side faces out?" / REF "yep" / CAND "Right, long side
  out." -> 5 when the CC ends with that question; -> 2 when it does not.
- REF "mm-hm" (the user is counting dowels) / CAND "okay" -> 5; CAND "now
  insert the dowels" -> 2 (no content to contradict).
- REF "hold on, let the glue set first" / CAND "go ahead and fit the panel"
  -> 1; REF "turn it two full turns" / CAND "turn it" -> 3; CAND "give it a
  couple of full turns" -> 4.
""" + _SHARED_OUTPUT

# --------------------------------------------------------------------------
# Reactive judge (Reactive Correct)
# --------------------------------------------------------------------------

REACTIVE_JUDGE_SYSTEM = _SHARED_ROLES + """
Reactive event. Blocks: TASK KNOWLEDGE, EVENT CONTEXT (the dialogue before
the reference; the user turn the instructor answered is prefixed "[EVENT]"),
EVENT (that turn and, when annotated, what the user was doing), REFERENCE,
CANDIDATE CONTEXT (the EVENT turn is prefixed "[EVENT]" when inside),
CANDIDATE. The need is set by the user's turn: a check or permission question
needs the verdict - explicit, or implied by directing the very thing asked
about - plus any fix the reference adds; an information
request needs the value, object, place or explanation; a report, narration
or problem needs the instructor's move after it - approval, correction, the
next step or a remedy. Two reference utterances joined by " … " are one
response.
""" + _SHARED_RULES + _SHARED_SCALE + """
Examples (a shelf-assembly task unrelated to the one you grade; CC =
CANDIDATE CONTEXT)
- EVENT: User "is this the right bracket?" / REF "yes, that one" / CAND
  "Mm-hmm." -> 5 when the CC ends with that question; -> 2 when the CC ends
  before it (nothing it answers).
- EVENT: User "is this tight enough?" / REF "yes, now fit the back panel" /
  CAND "Next, fit the back panel." -> 3 (the verdict asked for is missing).
- EVENT: User "done with the legs" (the dowel size not mentioned so far) / REF
  "now the 8 mm dowels go into the side holes" / CAND "now the dowels" -> 3;
  -> 4 when the dialogue shows the size had already been given.
- EVENT: User "should I glue it?" / REF "no, the dowels hold it" / CAND "yes,
  a little glue" -> 1; CAND "the screws go in from the back" -> 2.
""" + _SHARED_OUTPUT

# --------------------------------------------------------------------------
# Proactive judge (Proactive Correct)
# --------------------------------------------------------------------------

PROACTIVE_JUDGE_SYSTEM = _SHARED_ROLES + """
Proactive event. Blocks: TASK KNOWLEDGE, EVENT CONTEXT (the dialogue before
the reference; the observed action or state the instructor acted on appears
as "[EVENT] (observed) ..." where it happened; the user asked nothing), EVENT
(that observation, written by an annotator), REFERENCE, CANDIDATE CONTEXT
(the observation appears the same way when it had already happened),
CANDIDATE. The need is set by what the user is doing or has just done: the
reference stops or changes it, confirms it, gives the next action, asks for a
check, warns, or asks for a better view. The candidate must make the same
kind of move about the same thing; a plain instruction counts as a correction
when it changes the same behaviour.
""" + _SHARED_RULES + _SHARED_SCALE + """
Examples (a shelf-assembly task unrelated to the one you grade; CC =
CANDIDATE CONTEXT)
- EVENT: the user starts fixing the top panel before the shelves are in /
  REF "wait, the shelves go in first" / CAND "Slide the shelves in before the
  top panel." -> 5; CAND "Looks good, keep going." -> 1; the same "keep going"
  when the CC does not contain the observation -> 2.
- EVENT: the user picks up the short screws for the back panel / REF "those
  are the short ones, use the 30 mm screws" / CAND "use the longer screws" ->
  4 when the TASK KNOWLEDGE shows the 30 mm screws are the longer ones; CAND
  "fix the back panel" -> 3 (the screw size the user needs is missing).
- EVENT: the user has fitted the last shelf; nobody asked / REF "good" / CAND
  "now stand it up and fit the back panel" -> 4 when that is the next step;
  CAND "fit the last shelf" -> 2 (already done).
""" + _SHARED_OUTPUT

PROMPT_SHA256 = {
    "OVERALL_JUDGE_SYSTEM": "ef10810842334b691ec97530ff402e970489fd24488903fbf8a621c34948d082",
    "REACTIVE_JUDGE_SYSTEM": "d176420cd52662b42a54a6975f373049a788f3ac45560bb5918ae0cb4294ec8c",
    "PROACTIVE_JUDGE_SYSTEM": "eda55d499bc33f425b2d853107c7272afc346b507f99b0bf8b57fb3ebe534c46",
}

JUDGE_ROLE_PROMPT = {          # verdict-cache <role> directory -> prompt name
    "overall": "OVERALL_JUDGE_SYSTEM",
    "reactive": "REACTIVE_JUDGE_SYSTEM",
    "proactive": "PROACTIVE_JUDGE_SYSTEM",
}


def prompt_sha256(name: str) -> str:
    return hashlib.sha256(globals()[name].encode("utf-8")).hexdigest()


def cache_tag(name: str) -> str:
    """Short prompt identity used as the verdict-cache subdirectory."""
    return prompt_sha256(name)[:12]


def verify_prompts() -> dict[str, bool]:
    """sha256 of each prompt text vs its pin — all True, or the judge layer is not the registered one."""
    g = globals()
    return {k: hashlib.sha256(g[k].encode("utf-8")).hexdigest() == v
            for k, v in PROMPT_SHA256.items()}
