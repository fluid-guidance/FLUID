"""Observed text availability. Never infer character positions from token counts.

SSE producers append deltas; in-process tokenizers record decoded snapshots
(decoding an incomplete Unicode token can revise a prefix). Both retain the
actual text, cumulative character count and monotonic arrival time.
"""
from __future__ import annotations

import re

VERSION = "observed-deltas/1"


SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def record_snapshot(trace: list[dict], text: str, t_ms: float) -> None:
    previous = trace[-1]["text"] if trace else ""
    if trace and t_ms < trace[-1]["t_ms"]:
        raise ValueError("nonmonotonic delta arrival")
    trace.append({"text": text, "delta": text[len(previous):] if text.startswith(previous) else None,
                  "cumulative_chars": len(text), "t_ms": float(t_ms)})


def arrival_at_char(text: str, trace: list[dict], end: int) -> float:
    """First arrival of the final, stable prefix through character `end`."""
    if not trace or not 0 < end <= len(text):
        raise ValueError("missing observed delta trace or invalid text offset")
    if trace[-1]["text"] != text:
        raise ValueError("timing trace does not reconstruct output text (stale cache?)")
    prefix = text[:end]
    result = None
    # Prefix revisions must not make a sentence available retroactively.
    for row in reversed(trace):
        if not row["text"].startswith(prefix):
            break
        if row["cumulative_chars"] != len(row["text"]):
            raise ValueError("invalid cumulative character position")
        result = float(row["t_ms"])
    if result is None:
        raise ValueError("output boundary was never observed")
    return result


def normalized_sentence_times(text: str, raw: str, trace: list[dict], start: int) -> list[dict]:
    """Whitespace-only normalization with an explicit raw-character map.

Used by the official JoyAI first-line/whitespace output normalizer. Any
non-whitespace rewrite is rejected instead of receiving an invented time.
"""
    positions, j = [], start
    for ch in text:
        if ch.isspace():
            while j < len(raw) and raw[j].isspace():
                j += 1
            positions.append(j)
            continue
        while j < len(raw) and raw[j].isspace():
            j += 1
        if j >= len(raw) or raw[j] != ch:
            raise ValueError("normalization changed non-whitespace output")
        j += 1
        positions.append(j)
    out, pos = [], 0
    for part in SENTENCE_BREAK.split(text):
        sent = part.strip()
        if sent:
            end = text.index(sent, pos) + len(sent)
            raw_end = positions[end - 1]
            out.append({"text": sent, "t_ms": arrival_at_char(raw, trace, raw_end),
                        "source_end_char": raw_end, "timing_source": VERSION})
            pos = end
    return out


def align_normalized_sentence_times(text: str, raw: str, trace: list[dict]) -> tuple[list[dict], int]:
    """Locate an officially post-processed `text` inside the observed stream `raw`
    when the post-processing may have STRIPPED a prefix (e.g. a self-generated
    role header "assistant\\n\\n") and normalized whitespace, then time its
    sentences. Tries every offset where the first non-space character of `text`
    occurs in `raw`; the first whitespace-only mapping wins. Returns (sentences,
    start offset). Raises ValueError when no offset maps: never an estimate."""
    first = next((c for c in text if not c.isspace()), None)
    if first is None:
        raise ValueError("empty official text")
    errors = []
    for start in (i for i, ch in enumerate(raw) if ch == first):
        try:
            return normalized_sentence_times(text, raw, trace, start), start
        except ValueError as e:
            errors.append(str(e))
    raise ValueError("official text does not map onto the observed stream at any offset"
                     + (f" ({errors[-1]})" if errors else ""))


def sentence_times(text: str, trace: list[dict], *, source_text: str | None = None,
                   start: int = 0) -> list[dict]:
    """Time the actual delta containing each sentence end in an output slice.

`start` locates `text` in the raw stream, including markers/leading whitespace.
No estimated-time fallback: callers without observations must fail closed.
"""
    source = text if source_text is None else source_text
    if source[start:start + len(text)] != text:
        raise ValueError("spoken text is not an exact slice of raw output")
    result, pos = [], 0
    for part in SENTENCE_BREAK.split(text):
        sentence = part.strip()
        if sentence:
            left = text.index(sentence, pos)
            end = left + len(sentence)
            result.append({"text": sentence, "t_ms": arrival_at_char(source, trace, start + end),
                           "source_end_char": start + end, "timing_source": VERSION})
            pos = end
        # Search forward rather than assuming separator length.
    return result
