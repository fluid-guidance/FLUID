"""Intervention Precision (paper Section 4.3, Appendix C.7).

P is the set of played, non-empty utterances of a run and P* the utterances that are the
claimed response of some necessary or optional event n and whose audible onset lies in the
intervention window W_n. Intervention Precision = |P*| / |P|.

Utterances that match no event, repeat a matched one, contradict the reference or start
outside the window lower the score; optional events count when answered and cost nothing
when left unanswered.
"""
from __future__ import annotations


def intervention_precision(event_rows: list[dict], n_played: int) -> dict:
    """{"num": |P*|, "den": |P|} of one session. `event_rows` are the scored events of both policies
    (`intervention_correctness.event_outcomes`); a claim is in its window when its outcome is
    `correct`, and an utterance is claimed by at most one event."""
    return {"num": sum(1 for r in event_rows if r["matched_p_idx"] is not None and r["outcome"] == "correct"),
            "den": n_played}
