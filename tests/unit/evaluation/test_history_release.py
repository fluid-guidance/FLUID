"""Teacher-forced history release (paper Appendix C.2): release = max(t1, t_latest), in order."""
from fluid.data import loader
from fluid.evaluation.protocol import history_release as HR


def test_release_table_of_every_session(synthetic_bench):
    sessions = loader.test_sessions(dataset="wtag")
    assert sessions
    for session in sessions:
        table = HR.build_release_table(session)
        assert HR.check_table(table) == [] and table["rows"]
        releases = [row["release_t"] for row in table["rows"]]
        assert releases == sorted(releases)                                   # non-decreasing
        for row in table["rows"]:
            assert row["release_t"] >= row["t1"]
            if row["D"] is not None:                                          # the utterance answers a scored event
                assert row["release_t"] >= row["D"]
        assert HR.table_sha256(table) == table["sha256"]


def test_only_released_rows_are_visible(synthetic_bench):
    table = HR.build_release_table(loader.test_sessions(dataset="wtag")[0])
    first = table["rows"][0]
    assert HR.released_rows(table, first["release_t"]) == []                  # release must be strictly before the decision
    assert [r["uid"] for r in HR.released_rows(table, first["release_t"] + 0.01)][:1] == [first["uid"]]
    assert HR.last_released(table, -1.0) is None


def test_check_table_reports_violations():
    bad = {"rows": [{"uid": 1, "t1": 5.0, "D": 7.0, "release_t": 6.0}, {"uid": 2, "t1": 3.0, "D": None, "release_t": 4.0}]}
    problems = HR.check_table(bad)
    assert any("< D" in p for p in problems) and any("order" in p for p in problems)
