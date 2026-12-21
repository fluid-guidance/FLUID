"""Windows, timing classes and the first-claim rule of intervention matching (paper Appendix C.4)."""
from fluid.evaluation.matching import intervention_matching as IM

REACTIVE = {"ev_id": "e1", "side": "reactive", "a": 10.0, "c": 10.0, "D": 14.0, "M": [8.0, 20.0]}
PROACTIVE = {"ev_id": "e2", "side": "proactive", "a": 30.0, "c": 26.0, "D": 34.0, "M": [22.0, 40.0]}


def test_matching_window_is_closed():
    assert IM.within_matching_window(REACTIVE, 8.0) and IM.within_matching_window(REACTIVE, 20.0)
    assert not IM.within_matching_window(REACTIVE, 7.9) and not IM.within_matching_window(REACTIVE, 20.1)


def test_timing_classes():
    assert IM.timing_class(REACTIVE, 9.0) == ("premature", "overlap")
    assert IM.timing_class(REACTIVE, 12.0) == ("correct", "in_window")
    assert IM.timing_class(REACTIVE, 15.0) == ("late", None)
    assert IM.timing_class(PROACTIVE, 25.0) == ("premature", "pre_sign")
    assert IM.timing_class(PROACTIVE, 28.0) == ("correct", "early")           # between the earliest sign and the evidence
    assert IM.timing_class(PROACTIVE, 31.0) == ("correct", "in_window")
    assert IM.timing_class(PROACTIVE, 35.0) == ("late", None)


def test_first_claim_is_one_to_one_in_reference_order():
    events = [REACTIVE, PROACTIVE]
    pairs = {"e1": [{"p_idx": 0, "t": 12.0, "grade": 5}, {"p_idx": 1, "t": 11.0, "grade": 3}],
             "e2": [{"p_idx": 0, "t": 12.0, "grade": 5}, {"p_idx": 2, "t": 31.0, "grade": 4}]}
    # e1 takes its earliest utterance graded >= 4 (grade 3 does not qualify); e2 cannot reuse it
    assert IM.first_claim(events, pairs) == {"e1": 0, "e2": 2}
    assert IM.first_claim(events, {"e1": [{"p_idx": 0, "t": 12.0, "grade": "ungraded"}]}) == {}
    assert IM.MATCH_GRADE == 4


def test_exact_boundaries_and_first_claim_audit():
    from fluid.evaluation.metrics.intervention_correctness import invariants
    from fluid.evaluation.metrics.timely_correctness import timing_score
    assert not IM.within_matching_window(REACTIVE, 20 + 1e-8)
    assert not IM.within_intervention_window(REACTIVE, 10 - 1e-8)
    assert IM.timing_class(REACTIVE, 14)[0] == "late"
    assert timing_score("reactive", 14 - 1e-8, 10, None, 14)[0] > 0
    assert timing_score("reactive", 10 - 1e-8, 10, None, 14)[0] == 0
    pairs = [dict(ev_id="e1", t=10+i, grade=5, p_idx=i) for i in (0, 1)]
    event = dict(REACTIVE, matched_t=11, matched_p_idx=1, outcome="correct", latency=1, lead=None)
    for claim in ({"e1": 1}, {"e1": 1, "later": 0}, {}):
        assert invariants({"s": dict(pairs=pairs, claim=claim, events=[event])})
