"""`fluid eval score` end to end on the synthetic benchmark, with the preset verdicts of examples/."""
import json
import shutil
from pathlib import Path

import pytest

from fluid.evaluation import paths
from fluid.evaluation.judges.client import JudgeUnavailable
from fluid.evaluation.pipeline import score, summary

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
METRICS = "interventions,speech_overlap"


def _score(run_id, *extra):
    return score.main(["--run-id", run_id, "--dataset", "wtag", "--offline", "--metrics", METRICS, *extra])


def test_score_predictions(synthetic_bench, monkeypatch):
    monkeypatch.setenv("FLUID_VERDICT_SNAPSHOT", str(EXAMPLES / "judge_cache"))
    assert _score("example_run", "--predictions", str(EXAMPLES / "predictions")) in (0, None)
    out = json.load(open(paths.run_dir("example_run", "summary.json")))
    metrics = out["metrics"]
    assert metrics["speech_overlap_ratio"]["point"] == 0.25
    assert metrics["intervention_precision"]["point"] == 0.4                  # 2 correct of 5 played utterances
    assert metrics["response_latency"]["point"] == 0.4
    assert 0 < metrics["reactive_timely_correctness"]["point"] < 1
    panel = json.load(open(paths.run_dir("example_run", "interventions", "panel.json")))
    assert panel["run_id"] == "example_run"
    assert panel["invariants_ok"] and panel["judge_calls"]["new"] == 0
    # every necessary intervention has one event row with a timing score in [0, 1]
    rows = [json.loads(line) for p in Path(paths.run_dir("example_run", "interventions", "events")).glob("*.jsonl")
            for line in open(p)]
    assert rows and all(0.0 <= r["timing_score"] <= 1.0 for r in rows)
    assert all(r["timing_score"] == 0.0 for r in rows if r["matched_p_idx"] is None)
    # the summary table and the mean of runs read the same statistics
    assert "example_run" in summary.format_table([out])
    with pytest.raises(ValueError):
        summary.mean_summary(["example_run", "example_run"])
    assert summary.mean_summary(["example_run"])["metrics"]["intervention_precision"]["point"] == 0.4


def test_offline_scoring_without_verdicts_fails_loudly(synthetic_bench):
    with pytest.raises(JudgeUnavailable):
        _score("no_cache", "--predictions", str(EXAMPLES / "predictions"))


def test_invalid_predictions_are_refused(synthetic_bench, tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "S1.jsonl").write_text('{"t": 5.0, "t_end": 4.0, "text": "ends before it starts"}\n')
    (bad / "S2.jsonl").write_text("")
    assert _score("bad_run", "--predictions", str(bad)) not in (0, None)
    assert not Path(paths.run_dir("bad_run")).exists()


def test_instructor_reference_is_judged_like_any_system(synthetic_bench):
    """The instructor's own utterances go through the same matching and judging: without cached
    verdicts an offline run stops instead of assuming a grade."""
    with pytest.raises(JudgeUnavailable):
        score.main(["--run-id", "human", "--dataset", "wtag", "--offline", "--instructor-reference"])


def test_isolation_and_checksums(synthetic_bench, tmp_path):
    pred = tmp_path / "pred"
    shutil.copytree(EXAMPLES / "predictions", pred)
    args = ["--predictions", str(pred), "--metrics", "speech_overlap", "--offline"]
    for name in ("", ".", "..", "../escape", "/absolute", "two words"):
        assert score.main(["--run-id", name, *args]) == 1
    assert score.main(["--run-id", "run", *args]) == 0
    (pred / "S1.jsonl").write_text("")
    assert score.main(["--run-id", "run", *args]) == 1
    assert summary.manifest("run")["metrics"] == ["speech_overlap"]
    (pred / "S2.jsonl").unlink()
    assert score.main(["--run-id", "subset", *args]) == 0
    assert not summary.manifest("subset")["complete"]
    with pytest.raises(ValueError):
        summary.compare("run", "subset")
    Path(paths.run_dir("run", "speech_overlap", "session_stats.json")).write_text("{}")
    with pytest.raises(ValueError, match="artifacts changed"):
        summary.session_stats("run")
    root = Path(score.ensure_events("wtag"))
    next(root.glob("evidence_events/reactive/*.jsonl")).unlink()
    with pytest.raises(FileNotFoundError):
        score.main(["--run-id", "retry", *args])
    assert not Path(paths.run_dir("retry")).exists()


def test_concurrent_publish(synthetic_bench):
    from concurrent.futures import ThreadPoolExecutor

    def run(_):
        return score.main(["--run-id", "race", "--metrics", "speech_overlap",
                           "--predictions", str(EXAMPLES / "predictions")])

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(run, range(2))) == [0, 1]
    assert summary.manifest("race")["complete"]
