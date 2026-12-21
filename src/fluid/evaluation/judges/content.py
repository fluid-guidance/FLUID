#!/usr/bin/env python3
"""Overall judge (Judged-F1's judge layer; prompts.OVERALL_JUDGE_SYSTEM).

Grades one (reference line, candidate) pair 5..1 on whether the candidate
preserves the reference's task-relevant meaning and communicative function.
The credit map turns grades into F1 credit IN CODE (never the judge's job):

    5 sufficient equivalence 1.0, 4 core delivered 0.75, 1–3 zero.

Judge input (judges/context.build_overall_input): TASK KNOWLEDGE, REFERENCE
CONTEXT (bench dialogue before the reference), REFERENCE, CANDIDATE CONTEXT
(what the system had at t_in), CANDIDATE. Invalid retries and transport failures abort scoring.
"""
from __future__ import annotations

from fluid.evaluation.judges.client import JUDGE_MODEL, JUDGE_TEMPERATURE, judge_json, parse_grade
from fluid.evaluation.judges.prompts import OVERALL_JUDGE_SYSTEM as JUDGE_SYSTEM

PROMPT_NAME = "OVERALL_JUDGE_SYSTEM"
ROLE = "overall"
GRADES = (5, 4, 3, 2, 1)
MATCH_GRADE = 4                                    # the protocol's only binary threshold
CREDIT = {5: 1.0, 4: 0.75, 3: 0.0, 2: 0.0, 1: 0.0, "ungraded": 0.0}                    # formal
TEMPERATURE = JUDGE_TEMPERATURE
MODEL = JUDGE_MODEL


def judge_one(client, cache, user_text: str, *, ref: str, cand: str):
    """-> (grade in GRADES, reason, cache_hit)."""
    v, hit = judge_json(client, cache, PROMPT_NAME, JUDGE_SYSTEM, user_text,
                        max_tokens=160, ref=ref, cand=cand)
    return parse_grade(v), str(v.get("reason", "")), hit
