"""The three judge prompts are pinned byte for byte: every cached verdict and every judged number
depends on their text (paper Appendix C.3)."""
from fluid.evaluation.judges import client, content, event, prompts

NAMES = ("OVERALL_JUDGE_SYSTEM", "REACTIVE_JUDGE_SYSTEM", "PROACTIVE_JUDGE_SYSTEM")
PINS = {"OVERALL_JUDGE_SYSTEM": "ef10810842334b691ec97530ff402e970489fd24488903fbf8a621c34948d082",
        "REACTIVE_JUDGE_SYSTEM": "d176420cd52662b42a54a6975f373049a788f3ac45560bb5918ae0cb4294ec8c",
        "PROACTIVE_JUDGE_SYSTEM": "eda55d499bc33f425b2d853107c7272afc346b507f99b0bf8b57fb3ebe534c46"}


def test_prompt_texts_match_their_pins():
    assert prompts.PROMPT_SHA256 == PINS
    assert all(prompts.verify_prompts().values())
    assert {name: prompts.prompt_sha256(name) for name in NAMES} == PINS


def test_three_distinct_prompts_share_scale_and_output_format():
    texts = [getattr(prompts, name) for name in NAMES]
    assert len(set(texts)) == 3
    for text in texts:
        assert prompts._SHARED_SCALE in text and prompts._SHARED_RULES in text
        assert text.endswith(prompts._SHARED_OUTPUT)
    assert '"grade": 1|2|3|4|5' in prompts._SHARED_OUTPUT


def test_judges_bind_the_pinned_prompts():
    assert content.JUDGE_SYSTEM is prompts.OVERALL_JUDGE_SYSTEM and content.PROMPT_NAME == "OVERALL_JUDGE_SYSTEM"
    assert event.JUDGE_SYSTEM_BY_SIDE["reactive"] is prompts.REACTIVE_JUDGE_SYSTEM
    assert event.JUDGE_SYSTEM_BY_SIDE["proactive"] is prompts.PROACTIVE_JUDGE_SYSTEM
    assert prompts.JUDGE_ROLE_PROMPT[content.ROLE] == content.PROMPT_NAME
    for side in event.SIDES:
        assert prompts.JUDGE_ROLE_PROMPT[event.ROLE_BY_SIDE[side]] == event.PROMPT_NAME_BY_SIDE[side]
    assert event.MATCH_GRADE == content.MATCH_GRADE == 4


def test_registered_judge():
    assert client.REGISTERED_JUDGE_MODEL == "Qwen3.8-27B" and client.JUDGE_TEMPERATURE == 0
