"""The timing score of Timely Correctness (paper Eq. 1; lambda_E = 0.7, p_L = 0.5)."""
import math

import pytest

from fluid.evaluation.metrics.timely_correctness import (
    LAMBDA_EARLY, LATE_DECAY_EXPONENT, event_timing_score, timely_correctness, timing_score)


def test_parameters():
    assert (LAMBDA_EARLY, LATE_DECAY_EXPONENT) == (0.7, 0.5)


def test_reactive_window_is_half_open():
    # t_usr = 10, t_latest = 14
    assert timing_score("reactive", 9.9, 10, None, 14) == (0.0, "before_user_turn_end")
    assert timing_score("reactive", 10.0, 10, None, 14) == (1.0, "in_window")
    score, branch = timing_score("reactive", 12.0, 10, None, 14)
    assert branch == "in_window" and score == pytest.approx(math.cos(math.pi / 4) ** 0.5)
    assert timing_score("reactive", 14.0, 10, None, 14) == (0.0, "at_or_after_latest_useful")


def test_proactive_branches():
    # t_early = 4, t_evid = 8, t_latest = 12
    assert timing_score("proactive", 3.9, 8, 4, 12)[0] == 0.0
    assert timing_score("proactive", 4.0, 8, 4, 12) == (pytest.approx(0.3), "early")
    assert timing_score("proactive", 6.0, 8, 4, 12) == (pytest.approx(1 - 0.7 * 0.25), "early")
    assert timing_score("proactive", 8.0, 8, 4, 12) == (1.0, "in_window")
    assert timing_score("proactive", 10.0, 8, 4, 12)[0] == pytest.approx(math.cos(math.pi / 4) ** 0.5)
    assert timing_score("proactive", 12.0, 8, 4, 12)[0] == 0.0


def test_proactive_without_an_earlier_sign_has_no_early_branch():
    assert timing_score("proactive", 7.9, 8, None, 12) == (0.0, "before_earliest_sign")
    assert timing_score("proactive", 7.9, 8, 8, 12) == (0.0, "before_earliest_sign")
    assert timing_score("proactive", 8.0, 8, None, 12) == (1.0, "in_window")


def test_unclaimed_and_optional_interventions():
    claimed = {"side": "reactive", "policy": "NECESSARY", "matched_p_idx": 0, "matched_t": 10.0, "a": 10, "D": 14}
    unclaimed = dict(claimed, matched_p_idx=None, matched_t=None)
    assert event_timing_score(claimed) == (1.0, "in_window")
    assert event_timing_score(unclaimed) == (0.0, "unclaimed")
    rows = [dict(claimed, timing_score=1.0), dict(unclaimed, timing_score=0.0),
            dict(claimed, policy="OPTIONAL", timing_score=1.0)]
    assert timely_correctness(rows, "reactive") == {"num": 1.0, "den": 2}     # optional: not in the denominator
    assert timely_correctness(rows, "proactive") == {"num": 0, "den": 0}
