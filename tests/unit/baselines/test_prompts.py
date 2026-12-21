"""The prompts of the paper's baseline runs are pinned byte for byte (paper Appendix E.2).

The hashes were recorded from the code that produced the paper's runs, on the fixed knowledge text
below; a change to any shared prompt piece or to a driver's prompt assembly fails here."""
import hashlib

import pytest

from fluid.baselines.common.prompt import DELIVERY_RULES, EVENT_NOTES, EVIDENCE_SENTENCE
from fluid.baselines.gemini_live import prompts as gemini_prompts

PACK = "Step 1: do the thing.\nDone when: it is done.\nObjects: mug, spoon\n"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_shared_prompt_pieces():
    assert sha(DELIVERY_RULES).startswith("7de37f59d8542275")
    assert sha(EVENT_NOTES).startswith("584023f18b48e716")
    assert sha(EVIDENCE_SENTENCE["proassist"]) == "f80aa79a9d580ec5edcb5c698ff2effb450314891c9a00a3724e7880d9842f8d"
    assert sha(EVIDENCE_SENTENCE["joyai"]) == "79b945f4fb9b796819c34548bac620e45d81f6794e307c8e3ba9feea7a941cd7"
    # what ProAssist appends to its training prompt
    assert sha(" " + DELIVERY_RULES + " " + EVIDENCE_SENTENCE["proassist"] + " " + EVENT_NOTES).startswith("c3becdbc3a22d5b9")


def test_gemini_live_prompt():
    prompt = gemini_prompts.build_prompt(PACK, gt_history=True, gt_mode="rebuild")
    assert sha(prompt).startswith("e334fd7708e2a848")
    assert PACK.strip() in prompt and "EVENT NOTES" not in prompt
    assert prompt.endswith(gemini_prompts.GT_HISTORY_NOTE_REBUILD)
    with pytest.raises(ValueError):
        gemini_prompts.build_prompt(PACK, gt_history=True, gt_mode="other")


def test_joyai_prompt():
    driver = pytest.importorskip("fluid.baselines.joyai.driver")
    assert sha(driver.build_system_prompt(PACK)).startswith("9d987cb3543d151a")


def test_videollm_online_prompts():
    driver = pytest.importorskip("fluid.baselines.videollm_online.driver")
    system, instruction = driver.build_prompts(PACK, "user")
    assert sha(system) == "c662a5b4a3bec606349fc8a8ff8c156c28383a11fb02c1b0f565746b3bce2210"
    assert sha(instruction) == "6b5a492e46a3ccd453514dcd28cec47e8e8f912dac895e327f8ec4a7ceb20d2a"
