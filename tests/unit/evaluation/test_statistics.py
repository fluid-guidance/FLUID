"""Session-cluster bootstrap, paired comparison and the mean of repeated runs (paper Appendix C.9)."""
import pytest

from fluid.evaluation import statistics as S


def test_settings():
    assert (S.N_BOOT, S.SEED) == (10_000, 20260918)
    assert S.LOWER_IS_BETTER == {"response_latency", "speech_overlap_ratio"}


def test_pooled_values():
    assert S.pooled("rate", [{"num": 1, "den": 4}, {"num": 2, "den": 4}]) == pytest.approx(3 / 8)
    assert S.pooled("median", [{"values": [1.0, 5.0]}, {"values": [2.0]}]) == 2.0          # pooled over all events
    f1 = S.pooled("f1", [{"tp": 2, "n_cand": 4, "n_ref": 8}])
    assert f1 == pytest.approx(2 * 0.5 * 0.25 / 0.75)
    assert S.pooled("rate", [{"num": 0, "den": 0}]) is None


def test_bootstrap_is_deterministic_and_brackets_the_point():
    by_session = {f"s{i}": {"num": i % 3, "den": 4} for i in range(12)}
    a = S.cluster_bootstrap_ci("rate", by_session, n_boot=500)
    assert a == S.cluster_bootstrap_ci("rate", by_session, n_boot=500)
    assert a["ci95"][0] <= a["point"] <= a["ci95"][1] and a["n_sessions"] == 12


def test_paired_difference_of_identical_runs_is_zero():
    run = {f"s{i}": {"num": i % 2, "den": 2} for i in range(8)}
    out = S.paired("rate", run, run, n_boot=200)
    assert out["delta_pooled"] == 0 and out["delta_pooled_ci95"] == [0, 0]


def test_mean_of_runs():
    run_a = {"s1": {"intervention_precision": {"num": 2, "den": 10}, "response_latency": {"values": [1.0]},
                    "similarity_f1": {"tp": 2, "n_cand": 4, "n_ref": 5}}}
    run_b = {"s1": {"intervention_precision": {"num": 4, "den": 10}, "response_latency": {"values": [3.0]},
                    "similarity_f1": {"tp": 4, "n_cand": 6, "n_ref": 5}},
             "s2": {"intervention_precision": {"num": 1, "den": 1}}}
    with pytest.raises(ValueError):
        S.mean_of_runs([run_a, run_b])
    with pytest.raises(ValueError):
        S.mean_of_runs([])
    del run_b["s2"]
    run_b["s1"]["intervention_precision"]["den"] = 8
    run_b["s1"]["response_latency"]["values"] = [3., 3.]
    def table(runs):
        return S.ci_table({"sessions": S.mean_of_runs(runs)}, n_boot=50)["metrics"]
    a = table([run_a, run_b])
    assert table([run_b, run_a]) == a
    assert a["intervention_precision"]["exact"] == pytest.approx(.35)
    assert a["response_latency"]["exact"] == 2.
    assert a["similarity_f1"]["exact"] == pytest.approx((4/9 + 8/11)/2)
    run_b["s1"]["intervention_precision"] = dict(num=0, den=0)
    assert table([run_a, run_b])["intervention_precision"]["point"] is None


def test_aligned_draws_and_empty_sessions():
    d = {i: (dict(num=i, den=1), dict(num=1-i, den=1)) for i in range(2)}
    d[2] = (dict(num=0, den=0),)*2
    ci = S.cluster_bootstrap_ci("rate", d, n_boot=1000)
    assert ci["ci95"] == [.5, .5] and ci["n_sessions"] == 3
    assert 0 < ci["n_valid_draws"] < 1000
