"""Reference-fidelity matching (paper Section 4.3, Appendix C.5; after Zhang et al., 2025a).

Used by Similarity F1 and LLM-Judged F1. The references are all instructor utterances of a
test session, timestamped at their onset; the candidates are the played system utterances.

  pairing      a played utterance p may pair with a reference r if t(p) - t0(r) lies in
               [-6, +3] s and p is admissible for r: on a teacher-forced run p was decided
               before r entered the system's history
  assignment   one-to-one, minimising  0.3 * (|dt| / W)^1.5 + (1 - cos(e_p, e_r))  over the
               feasible pairs, W = 6 s when the candidate leads and 3 s when it lags, with the
               number of assigned pairs maximised first (infeasible pairs carry a large cost
               and are dropped after the assignment)
  encoder      sentence-transformers/all-mpnet-base-v2, cosine on L2-normalised embeddings
  correct      an assigned pair is correct when the cosine similarity exceeds 0.5

This is a different mechanism from evidence-grounded intervention matching
(`fluid.evaluation.matching.intervention_matching`), which uses event-specific windows.


writes one `<task>_<session_id>.json` per session with the assigned pairs and the unmatched lists.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from fluid.data.loader import load_utterances, test_sessions
from fluid.evaluation import paths
from fluid.evaluation.protocol.history_release import ReleaseIndex
from fluid.evaluation.protocol.history_release import build_release_table

W_EARLY = 6.0        # a candidate may lead the reference by at most this
W_LATE = 3.0         # a candidate may lag the reference by at most this
TIME_WEIGHT = 0.3
TIME_POWER = 1.5
COS_CORRECT = 0.5    # strict >
MODEL = "sentence-transformers/all-mpnet-base-v2"
BIG = 1e6            # cost of an infeasible pair


def seen_mask(cand: list[dict], ref: list[dict], rel: ReleaseIndex | None) -> np.ndarray:
    """bool [|C|, |R|]: True where the candidate had already seen the reference
    when it was decided (rows without gt_last_uid are never masked)."""
    m = np.zeros((len(cand), len(ref)), dtype=bool)
    if rel is None or not cand or not ref:
        return m
    rr = [rel.rank_of(r["uid"]) if r.get("uid") is not None else None for r in ref]
    for i, c in enumerate(cand):
        g = c.get("gt_last_uid")
        if g is None:
            continue
        kg = rel.rank_of(g)
        for j, k in enumerate(rr):
            if k is not None and kg >= k:
                m[i, j] = True
    return m


def admissible_pairs(cand, ref, rel, w_early=W_EARLY, w_late=W_LATE):
    """Shared time and history filter for reference fidelity (Appendix C.5)."""
    tc = np.array([c["t"] for c in cand], dtype=np.float64)[:, None]
    tr = np.array([r["t"] for r in ref], dtype=np.float64)[None, :]
    dt = tc - tr
    feasible = (dt >= -w_early) & (dt <= w_late)
    seen = seen_mask(cand, ref, rel) & feasible
    return dt, feasible & ~seen, int(seen.sum())


class Encoder:
    """all-mpnet-base-v2 with a per-session npz cache keyed by sha1(text).

    The model is loaded lazily, so fully cached runs need neither torch weights
    nor a GPU.  Cache layout: <cache_dir>/<key>.npz {keys: <U40, vecs: f4}.
    """

    def __init__(self, cache_dir: str, model_name: str = MODEL):
        self.cache_dir = cache_dir
        self.model_name = model_name
        self._model = None
        os.makedirs(cache_dir, exist_ok=True)

    def _load_model(self):
        if self._model is None:
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def embed(self, key: str, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        p = os.path.join(self.cache_dir, key + ".npz")
        cache: dict[str, np.ndarray] = {}
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            cache = {str(k): v for k, v in zip(z["keys"], z["vecs"])}
        digests = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
        todo = sorted({d: t for d, t in zip(digests, texts)
                       if d not in cache}.items())
        if todo:
            vecs = self._load_model().encode(
                [t for _, t in todo], normalize_embeddings=True,
                batch_size=32, show_progress_bar=False)
            for (d, _), v in zip(todo, np.asarray(vecs, dtype=np.float32)):
                cache[d] = v
            ks = sorted(cache)
            from tempfile import NamedTemporaryFile
            with NamedTemporaryFile(dir=self.cache_dir, delete=False) as tmp:
                np.savez(tmp, keys=np.array(ks, dtype="<U40"),
                         vecs=np.stack([cache[k] for k in ks]).astype(np.float32))
            os.replace(tmp.name, p)
        return np.stack([cache[d] for d in digests]).astype(np.float32)


def match(cand: list[dict], ref: list[dict], EC: np.ndarray, ER: np.ndarray,
          w_early: float = W_EARLY, w_late: float = W_LATE, rel: ReleaseIndex | None = None) -> dict:
    """One-to-one assignment of played utterances to reference utterances. `rel` is the session's
    release index: on a teacher-forced run a pair is feasible only if the candidate had not yet
    seen the reference when it was decided."""
    n, m = len(cand), len(ref)
    out = {"W_early": w_early, "W_late": w_late, "pairs": [],
           "unmatched_candidates": [], "unmatched_references": [],
           "seen": {"rule": "not seen(r, c): rank(gt_last_uid(c)) < rank(r)",
                    "applied": rel is not None, "n_pairs_excluded": 0, "n_candidates_with_provenance":
                    sum(1 for c in cand if c.get("gt_last_uid") is not None)}}
    if n and m:
        dt, feasible, excluded = admissible_pairs(cand, ref, rel, w_early, w_late)
        out["seen"]["n_pairs_excluded"] = excluded
        cos = EC @ ER.T
        w_side = np.where(dt < 0, w_early, w_late)
        cost = (TIME_WEIGHT * (np.abs(dt) / w_side) ** TIME_POWER
                + (1.0 - cos))
        M = np.where(feasible, cost, BIG)
        from scipy.optimize import linear_sum_assignment
        ri, ci = linear_sum_assignment(M)
        pairs = [(int(i), int(j)) for i, j in zip(ri, ci) if feasible[i, j]]
        pairs.sort(key=lambda p: cand[p[0]]["t"])
        for i, j in pairs:
            out["pairs"].append({
                "c_idx": i, "r_idx": j,
                "t_c": float(cand[i]["t"]), "t_r": float(ref[j]["t"]),
                "dt": round(float(dt[i, j]), 3),
                "cos": round(float(cos[i, j]), 4),
                "cost": round(float(cost[i, j]), 4),
                "correct": bool(cos[i, j] > COS_CORRECT),
                "cand_kind": cand[i].get("kind"),
                "ref_intent": ref[j].get("intent"),
                "ref_category": ref[j].get("category"),
                "cand_text": cand[i]["text"], "ref_text": ref[j]["text"]})
        mc = {i for i, _ in pairs}
        mr = {j for _, j in pairs}
        out["unmatched_candidates"] = [
            {"c_idx": i, "t": float(cand[i]["t"]), "kind": cand[i].get("kind"),
             "text": cand[i]["text"]} for i in range(n) if i not in mc]
        out["unmatched_references"] = [
            {"r_idx": j, "t": float(ref[j]["t"]), "intent": ref[j].get("intent"),
             "text": ref[j]["text"]} for j in range(m) if j not in mr]
    else:
        out["unmatched_candidates"] = [
            {"c_idx": i, "t": float(c["t"]), "kind": c.get("kind"),
             "text": c["text"]} for i, c in enumerate(cand)]
        out["unmatched_references"] = [
            {"r_idx": j, "t": float(r["t"]), "intent": r.get("intent"),
             "text": r["text"]} for j, r in enumerate(ref)]

    n_correct = sum(1 for p in out["pairs"] if p["correct"])
    out["n_matched"] = len(out["pairs"])
    out["n_correct"] = n_correct
    # empty-stream convention: |C| = 0 -> P = NaN (null), R = 0, F1 = 0
    # (silence collapse scores an explicit zero).  |R| = 0 never occurs in this
    # bench (min 6 instructor utterances/session) but is left undefined rather
    # than faked.
    P = (n_correct / n) if n else None
    R = (n_correct / m) if m else None
    if n == 0:
        R = 0.0 if m else None
    if P is not None and R is not None:
        F1 = (2 * P * R / (P + R)) if (P + R) > 0 else 0.0
    else:
        F1 = 0.0 if (n == 0 and m) else None
    out["P"] = None if P is None else round(P, 6)
    out["R"] = None if R is None else round(R, 6)
    out["F1"] = None if F1 is None else round(F1, 6)
    out["P_undefined"] = P is None
    return out


def load_reference(sess: dict) -> list[dict]:
    """The reference utterances of a session: every instructor utterance with text, by onset."""
    ref = [{"t": float(u["t0"]), "t1": float(u["t1"]), "text": u["text"].strip(),
            "intent": u.get("intent"), "category": u.get("category"),
            "idx": u.get("idx"), "uid": u.get("uid")}
           for u in load_utterances(sess)
           if u.get("speaker") == "instructor" and (u.get("text") or "").strip()]
    ref.sort(key=lambda r: r["t"])
    return ref


def load_release_index(release_tables: str | None, sess: dict) -> ReleaseIndex:
    p = os.path.join(release_tables, f"{sess['sid']}.json") if release_tables else None
    return ReleaseIndex(json.load(open(p)) if p and os.path.exists(p) else build_release_table(sess))


def score(predictions, dataset, out, release_tables):
    os.makedirs(out, exist_ok=True)
    enc = Encoder(paths.emb_cache_dir("similarity_f1"))
    records = []
    for s in test_sessions(dataset=dataset):
        key = f"{s['task']}_{s['sid']}"
        cand = predictions.get(key)
        if cand is None:
            continue
        ref = load_reference(s)
        rel = load_release_index(release_tables, s) if any(c.get("gt_last_uid") is not None for c in cand) else None
        E = enc.embed(key, [c["text"] for c in cand] + [r["text"] for r in ref])
        rec = {"task": s["task"], "sid": s["sid"], "key": key, "encoder": MODEL,
               "protocol": {"version": paths.PROTOCOL_VERSION, "W_early": W_EARLY, "W_late": W_LATE,
                            "time_weight": TIME_WEIGHT, "time_power": TIME_POWER, "cos_correct_gt": COS_CORRECT,
                            "release_table_sha256": (rel.sha256 if rel is not None else None)},
               "n_candidates": len(cand), "n_references": len(ref),
               **match(cand, ref, E[:len(cand)], E[len(cand):], rel=rel)}
        with open(os.path.join(out, key + ".json"), "w") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
        records.append(rec)
    return records
