import json
import pytest

from fluid.evaluation.judges.client import JudgeError, VerdictCache


def test_conflicts_fail_in_both_orders(tmp_path):
    key = "0"*64
    path = tmp_path / "cache"
    for a, b in [(3, 4), (4, 3), (1, 6), (5, True)]:
        path.write_text("".join(json.dumps(dict(k=key, v=dict(grade=g)))+"\n" for g in [a, b]))
        with pytest.raises(JudgeError):
            VerdictCache(str(path))
    path.write_text("bad\n")
    with pytest.raises(JudgeError, match="invalid=1"):
        VerdictCache(str(path))
    path.write_text((json.dumps(dict(k=key, v=dict(grade=4)))+"\n")*2)
    assert VerdictCache(str(path)).duplicates == 1
