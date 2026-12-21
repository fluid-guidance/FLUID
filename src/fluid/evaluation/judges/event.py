#!/usr/bin/env python3
"""Event judges (Reactive / Proactive Correct and, through the claimed pair,
the Evidence Latencies): one prompt per side, the same five-level scale as the
overall judge (prompts.REACTIVE_JUDGE_SYSTEM / PROACTIVE_JUDGE_SYSTEM).

    match   := grade >= MATCH_GRADE (4)     partial := grade == 3     harmful := grade == 1

The judge only grades; who is admissible, who claims, timing classes,
Correct and latency are the scorer's (fluid.evaluation.matching.intervention_matching).
Judge input: judges/context.build_event_input (TASK KNOWLEDGE, EVENT CONTEXT,
EVENT, REFERENCE, CANDIDATE CONTEXT, CANDIDATE). Invalid retries and transport failures abort scoring.
"""
from __future__ import annotations

from fluid.evaluation.judges.client import JUDGE_MODEL, JUDGE_TEMPERATURE, judge_json, parse_grade
from fluid.evaluation.judges.content import CREDIT, GRADES   # noqa: F401  (shared scale)
from fluid.evaluation.judges.prompts import PROACTIVE_JUDGE_SYSTEM, REACTIVE_JUDGE_SYSTEM

SIDES = ("reactive", "proactive")
PROMPT_NAME_BY_SIDE = {"reactive": "REACTIVE_JUDGE_SYSTEM", "proactive": "PROACTIVE_JUDGE_SYSTEM"}
JUDGE_SYSTEM_BY_SIDE = {"reactive": REACTIVE_JUDGE_SYSTEM, "proactive": PROACTIVE_JUDGE_SYSTEM}
ROLE_BY_SIDE = {"reactive": "reactive", "proactive": "proactive"}     # verdict-cache <role> dirs
MATCH_GRADE = 4
PARTIAL_GRADE = 3
HARMFUL_GRADE = 1
TEMPERATURE = JUDGE_TEMPERATURE
MODEL = JUDGE_MODEL


def judge_one(client, cache, side: str, user_text: str, *, ref: str, cand: str):
    """-> (grade in GRADES, reason, cache_hit) from the side's judge."""
    if side not in SIDES:
        raise ValueError(f"unknown event side {side!r}")
    v, hit = judge_json(client, cache, PROMPT_NAME_BY_SIDE[side], JUDGE_SYSTEM_BY_SIDE[side], user_text,
                        max_tokens=160, ref=ref, cand=cand)
    return parse_grade(v), str(v.get("reason", "")), hit
