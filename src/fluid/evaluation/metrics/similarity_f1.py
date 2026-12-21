"""Similarity F1 (paper Section 4.3, Appendix C.5).

Computed over all instructor utterances of the test set from the reference-fidelity matching
(`fluid.evaluation.matching.reference_matching`): an assigned pair is correct when the cosine
similarity of the two sentence embeddings exceeds 0.5.

    precision = correct pairs / played utterances
    recall    = correct pairs / reference utterances          (both pooled over the test sessions)
    F1        = 2 P R / (P + R)

A session without played utterances has no precision and contributes its references to recall.

"""
from __future__ import annotations

import os

from fluid.utils.io import write_json_atomic


def f1_from_counts(n_correct: float, n_candidates: int, n_references: int) -> dict:
    """Pooled precision, recall and F1 from the three counts."""
    p = n_correct / n_candidates if n_candidates else None
    r = n_correct / n_references if n_references else None
    if not n_candidates:
        f1 = 0.0 if n_references else None
        r = 0.0 if n_references else None
    else:
        f1 = (2 * p * r / (p + r)) if (r is not None and p + r > 0) else (0.0 if r is not None else None)
    rnd = lambda v: None if v is None else round(v, 6)      # noqa: E731
    return {"P": rnd(p), "R": rnd(r), "F1": rnd(f1), "n_correct": n_correct,
            "n_candidates": n_candidates, "n_references": n_references}


def score(recs, out):
    """Store sufficient statistics for session pooling and resampling."""
    write_json_atomic(os.path.join(out, "session_stats.json"), {"sessions": {
        r["key"]: {"similarity_f1": {"tp": r["n_correct"], "n_cand": r["n_candidates"], "n_ref": r["n_references"]}}
        for r in recs}})
