"""The prediction interface: accepted spellings and what validation refuses (docs/prediction_format.md)."""
from fluid.evaluation.pipeline.predictions import normalise_row, validate_session


def test_both_time_spellings_are_accepted():
    assert normalise_row({"t": 1.0, "t_end": 2.0, "text": "hi"}) == {"t": 1.0, "t_end": 2.0, "text": "hi", "kind": "unknown"}
    exported = normalise_row({"t": 0.4, "audio_start_s": 1.0, "audio_end_s": 2.0, "text": "hi", "history_cutoff_t": 0.3})
    assert (exported["t"], exported["t_end"], exported["history_cutoff_t"]) == (1.0, 2.0, 0.3)
    assert normalise_row({"t": 0.4, "audio_start_s": 1.0, "audio_end_s": 1.0, "text": "never played"}) is None


def test_validation():
    ok = [{"t": 1.0, "t_end": 2.0, "text": "a"}, {"t": 2.0, "t_end": 3.0, "text": "b"}]
    assert validate_session(ok, 60.0, teacher_forced=False) == ([], [])
    errors, _ = validate_session([{"t": 1.0, "t_end": 2.5, "text": "a"}, {"t": 2.0, "t_end": 3.0, "text": "b"}], 60.0, False)
    assert any("overlap" in e for e in errors)                               # playback is sequential
    errors, _ = validate_session([{"t": 3.0, "t_end": 2.0, "text": "a"}], 60.0, False)
    assert any("t_end" in e for e in errors)
    errors, _ = validate_session([{"t": 500.0, "text": "a"}], 60.0, False)
    assert any("outside the session" in e for e in errors)
    _, warnings = validate_session([{"t": 1.0, "text": "a"}], 60.0, False)
    assert warnings                                                          # no playback end: overlap cannot be scored


def test_teacher_forced_rows_need_a_causal_history_cutoff():
    row = {"t": 5.0, "t_end": 6.0, "text": "a"}
    assert any("history_cutoff_t" in e for e in validate_session([row], 60.0, True)[0])
    assert validate_session([dict(row, history_cutoff_t=4.0)], 60.0, True)[0]
    empty = dict(row, history_cutoff_t=4., t_decided=4., gt_last_uid=None, gt_last_release_t=None)
    assert not validate_session([empty], 60., True)[0]
    assert any("after the audible onset" in e for e in validate_session([dict(row, history_cutoff_t=5.5)], 60.0, True)[0])


def test_strict_history_and_playback():
    table = {"rows": [{"uid": 1, "release_t": 1}, {"uid": 2, "release_t": 2}]}
    r = dict(t=5, t_end=7, history_cutoff_t=3, t_decided=4, text="OK", gt_last_uid=1, gt_last_release_t=1)
    assert not validate_session([r], 10, True, table)[0]  # honest lag
    for k, v in [("t", float("nan")), ("t_end", True), ("text", " "), ("history_cutoff_t", 1),
                 ("gt_last_uid", 3), ("gt_last_release_t", 0), ("t_decided", 2), ("t_decided", float("inf"))]:
        assert validate_session([{**r, k: v}], 10, True, table)[0]
    assert validate_session([r, dict(r, src_kind="other")], 10, True, table)[0]
