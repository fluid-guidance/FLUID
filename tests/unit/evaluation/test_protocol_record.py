"""configs/evaluation/protocol.json is the record of the constants in the code."""
import json
from pathlib import Path

from fluid.evaluation import config


def test_protocol_record_matches_the_code():
    recorded = json.loads((Path(__file__).resolve().parents[3] / "configs" / "evaluation" / "protocol.json").read_text())
    assert config.protocol_record() == recorded
