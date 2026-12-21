"""Metric arithmetic that needs no model: F1 from counts and credit, speech overlap, precision."""
import pytest

from fluid.evaluation.metrics import llm_judged_f1, similarity_f1, speech_overlap
from fluid.evaluation.metrics.intervention_precision import intervention_precision


def test_similarity_f1_from_counts():
    out = similarity_f1.f1_from_counts(2, 4, 8)
    assert (out["P"], out["R"]) == (0.5, 0.25) and out["F1"] == pytest.approx(1 / 3, abs=1e-4)
    assert similarity_f1.f1_from_counts(0, 0, 5)["F1"] == 0.0


def test_llm_judged_credit_assignment_is_one_to_one():
    pairs = [(0, 0, 1.0), (0, 1, 0.75), (1, 0, 0.75), (1, 1, 0.0)]
    chosen = sorted(llm_judged_f1.credit_assignment(pairs, 2, 2))
    assert chosen == [(0, 1, 0.75), (1, 0, 0.75)]                  # total credit 1.5 beats 1.0 + nothing
    assert llm_judged_f1.credit_assignment([(0, 0, 0.0)], 1, 1) == []          # zero credit never uses a slot
    out = llm_judged_f1.f1_from_credit(1.5, 2, 3)
    assert (out["P"], out["R"], out["F1"]) == (0.75, 0.5, 0.6)
    assert llm_judged_f1.TOP_K == 4


def test_speech_overlap_ratio():
    assert speech_overlap.union_intervals([(0, 2), (1, 3), (5, 6)]) == [(0, 3), (5, 6)]
    assert speech_overlap.intersect_duration([(0, 3)], [(2, 5)]) == pytest.approx(1.0)
    user = [{"t0": 0.0, "t1": 4.0}, {"t0": 10.0, "t1": 14.0}]
    played = [{"t": 3.0, "t_end": 5.0}, {"t": 12.0, "t_end": 13.0}]
    out = speech_overlap.score_session(user, played)
    assert out["overlap_dur"] == 2.0 and out["speech_overlap_ratio"] == 0.25
    assert speech_overlap.score_session(user, [])["speech_overlap_ratio"] == 0.0
    with pytest.raises(ValueError):
        speech_overlap.score_session(user, [{"t": 3.0, "t_end": None}])


def test_intervention_precision_counts_both_policies():
    rows = [{"policy": "NECESSARY", "matched_p_idx": 0, "outcome": "correct"},
            {"policy": "OPTIONAL", "matched_p_idx": 1, "outcome": "correct"},
            {"policy": "NECESSARY", "matched_p_idx": 2, "outcome": "late"},
            {"policy": "NECESSARY", "matched_p_idx": None, "outcome": "missed"}]
    assert intervention_precision(rows, 5) == {"num": 2, "den": 5}


def test_maximum_credit_not_cardinality():
    import itertools
    from fluid.evaluation.metrics.llm_judged_f1 import credit_assignment

    edges = [(i, i, .75) for i in range(5)] + [(i, i + 1, 1.) for i in range(4)]
    assert sum(p[2] for p in credit_assignment(edges, 5, 5)) == 4
    assert credit_assignment([], 0, 0) == []
    for m, n in [(2, 3), (3, 2)]:
        for weights in itertools.product([0, .75, 1.], repeat=m*n):
            edges = [(i, j, weights[i*n+j]) for i in range(m) for j in range(n)]
            truth = max(sum(weights[i*n+j] for i, j in enumerate(order) if j < n)
                        for order in itertools.permutations(range(max(m, n)), m))
            chosen = credit_assignment(edges, m, n)
            assert sum(p[2] for p in chosen) == truth
            assert credit_assignment(edges[::-1], m, n) == chosen
