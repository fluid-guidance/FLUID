"""LLM-Judged F1 (paper Section 4.3, Appendix C.5).

Computed over all instructor utterances of the test set, with the pairing rule of the
reference-fidelity matching (t(p) - t0(r) in [-6, +3] s, p admissible for r):

  1. the feasible pairs are pre-filtered to each reference's and each candidate's four most
     similar partners by sentence-embedding similarity (a pair survives if either side ranks it);
  2. every surviving pair is graded 1 to 5 by the content judge (`fluid.evaluation.judges.content`);
     grade 5 earns credit 1, grade 4 credit 0.75, lower grades nothing; an invalid retry aborts scoring;
  3. pairs are assigned one-to-one so as to maximise total credit;
  4. precision = credit / played utterances, recall = credit / references, pooled over the test
     sessions; F1 is their harmonic mean.

Verdicts are cached by the full judge input; `--offline` scores from the cache alone and fails
on a missing verdict.

"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from fluid.data.loader import knowledge_key, load_actions, load_utterances, test_sessions
from fluid.evaluation import paths
from fluid.evaluation.judges import content as gm
from fluid.evaluation.judges import context as C
from fluid.evaluation.judges import prompts as judge_prompts
from fluid.evaluation.judges.client import verdict_trace, VerdictCache, endpoint_of, judge_identity, judge_many, judge_tag, make_client
from fluid.evaluation.matching import reference_matching as ms
from fluid.evaluation.protocol.history_release import build_release_table
from fluid.utils.io import write_json_atomic

TOP_K = 4            # pre-filter: each side's most similar partners


def topk_filter(pairs, cos_of, k: int = TOP_K):
    """Bidirectional top-k union on embedding similarity (recall filter)."""
    by_c: dict[int, list] = {}
    by_r: dict[int, list] = {}
    for p in pairs:
        by_c.setdefault(p[0], []).append(p)
        by_r.setdefault(p[1], []).append(p)
    keep = set()
    for lst in by_c.values():
        for p in sorted(lst, key=lambda p: -cos_of(p))[:k]:
            keep.add((p[0], p[1]))
    for lst in by_r.values():
        for p in sorted(lst, key=lambda p: -cos_of(p))[:k]:
            keep.add((p[0], p[1]))
    return [p for p in pairs if (p[0], p[1]) in keep]


def credit_assignment(pairs_credit: list[tuple[int, int, float]],
                      n_c: int, n_r: int) -> list[tuple[int, int, float]]:
    """Independent one-to-one assignment maximizing total credit over pairs
    with credit > 0. Zero-credit pairs never consume a slot."""
    ed = [(c, r, w) for c, r, w in pairs_credit if w > 0]
    if not ed:
        return []
    from scipy.optimize import linear_sum_assignment
    cs = sorted({c for c, _, _ in ed})
    rs = sorted({r for _, r, _ in ed})
    ci = {c: i for i, c in enumerate(cs)}
    ri = {r: i for i, r in enumerate(rs)}
    # Missing edges are unmatched slots, never a cardinality penalty.
    M = np.zeros((len(cs), len(rs)))
    for c, r, w in ed:
        M[ci[c], ri[r]] = -w
    rows, cols = linear_sum_assignment(M)
    out = []
    for i, j in zip(rows, cols):
        if M[i, j] < 0:
            out.append((cs[i], rs[j], -M[i, j]))
    return out


def f1_from_credit(S: float, n_c: int, n_r: int) -> dict:
    P = (S / n_c) if n_c else float("nan")
    R_ = (S / n_r) if n_r else float("nan")
    F = 0.0
    if n_c and n_r and (P + R_) > 0:
        F = 2 * P * R_ / (P + R_)
    return {"P": None if math.isnan(P) else round(P, 4),
            "R": None if math.isnan(R_) else round(R_, 4),
            "F1": round(F, 4), "credit": round(S, 3),
            "n_cand": n_c, "n_ref": n_r}


def score_session(cand, ref, utts, enc, judge_fn, actions, table, knowledge_text,
                  key: str = "session") -> dict:
    n_c, n_r = len(cand), len(ref)
    rel = C.ReleaseIndex(table)
    dt, allowed, n_guarded = ms.admissible_pairs(cand, ref, rel)
    pairs = [(int(i), int(j), float(dt[i, j])) for i, j in zip(*allowed.nonzero())]
    n_feasible = len(pairs)
    if not pairs or not n_c:
        # no candidate / no feasible pair: zero credit, same record shape as a judged session
        return {**f1_from_credit(0.0, n_c, n_r), "n_feasible": n_feasible, "n_guarded": n_guarded,
                "n_judged": 0, "n_filtered_out": 0, "n_ungraded": 0, "grade_dist": {}, "pairs": []}
    EC = enc.embed(key + "_c", [c["text"] for c in cand])
    ER = enc.embed(key + "_r", [r["text"] for r in ref])
    cos = {(c, r): float(EC[c] @ ER[r]) for c, r, _ in pairs}
    kept = topk_filter(pairs, lambda p: cos[(p[0], p[1])])
    rows = C.dialogue_rows(utts)
    obs = C.observed_rows(actions)
    items = []
    for c, r, dt in kept:
        ref_uid = ref[r].get("uid")
        rc = C.reference_context(rows, ref[r]["t"], exclude_uids=({ref_uid} if ref_uid is not None else set()))
        cc = C.candidate_context(rows, obs, cand[c], rel, ref_uids=({ref_uid} if ref_uid is not None else set()))
        user = C.build_overall_input(knowledge_text, rc, ref[r]["text"], cc["lines"], cand[c]["text"])
        items.append((c, r, dt, user))
    verdicts = judge_many(lambda it: judge_fn(it[3], ref[it[1]]["text"], cand[it[0]]["text"]),
                          items, key=lambda it: it[3])           # identical inputs graded once per batch
    judged, n_ungraded, dist = [], 0, {}
    for (c, r, dt, user), (grade, reason) in zip(items, verdicts):
        if grade == "ungraded":
            n_ungraded += 1
        dist[str(grade)] = dist.get(str(grade), 0) + 1
        judged.append({**verdict_trace(gm.PROMPT_NAME, user), "c_idx": c, "r_idx": r, "dt": round(dt, 3),
                       "t_ref": ref[r]["t"], "t_cand": cand[c]["t"],
                       "cos": round(cos[(c, r)], 4), "grade": grade,
                       "credit": gm.CREDIT[grade],
                       "reason": reason, "ref": ref[r]["text"], "cand": cand[c]["text"]})
    assigned = credit_assignment(
        [(p["c_idx"], p["r_idx"], p["credit"]) for p in judged], n_c, n_r)
    amap = {(c, r): w for c, r, w in assigned}
    for p in judged:
        p["assigned"] = (p["c_idx"], p["r_idx"]) in amap
    S = sum(w for _, _, w in assigned)
    return {**f1_from_credit(S, n_c, n_r), "n_feasible": n_feasible, "n_guarded": n_guarded,
            "n_judged": len(judged),
            "n_filtered_out": n_feasible - len(kept),
            "n_ungraded": n_ungraded, "grade_dist": dist, "pairs": judged}


def score(predictions, dataset, out, release_tables, *, judge_url, offline):

    client = make_client(judge_url, offline=offline)
    cache = VerdictCache(paths.judge_cache_path(gm.ROLE, judge_tag(), judge_prompts.cache_tag(gm.PROMPT_NAME)))
    stats = {"new": 0, "cached": 0}

    def judge_fn(user_text: str, ref: str, cand: str):
        g, reason, hit = gm.judge_one(client, cache, user_text, ref=ref, cand=cand)
        stats["cached" if hit else "new"] += 1
        return g, reason

    enc = ms.Encoder(paths.emb_cache_dir("llm_judged_f1"))
    rows, knowledge = [], {}
    for s in test_sessions(dataset=dataset):
        key = f"{s['task']}_{s['sid']}"
        cand = predictions.get(key)
        if cand is None:
            continue
        kkey = knowledge_key(s)                       # one knowledge text per task (WTaG) / per session (HoloAssist)
        if kkey not in knowledge:
            knowledge[kkey] = C.task_knowledge(s)
        rt = os.path.join(release_tables, f"{s['sid']}.json") if release_tables else None
        table = json.load(open(rt)) if rt and os.path.exists(rt) else build_release_table(s)
        res = score_session(cand, ms.load_reference(s), load_utterances(s), enc, judge_fn, load_actions(s), table,
                            knowledge[kkey]["text"], key=key)
        pairs = res.pop("pairs")
        os.makedirs(os.path.join(out, "pairs"), exist_ok=True)
        with open(os.path.join(out, "pairs", key + ".jsonl"), "w") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        rows.append({"key": key, "task": s["task"], "sid": s["sid"], **res})

    panel = {"metric": "llm_judged_f1", "dataset": dataset, "protocol": paths.PROTOCOL_VERSION, "top_k": TOP_K,
             "judge": {**judge_identity(client), "judge_tag": judge_tag(), "endpoint": endpoint_of(client),
                       "match_grade": gm.MATCH_GRADE, "credit": {str(k): v for k, v in gm.CREDIT.items()},
                       "prompt_sha256": judge_prompts.prompt_sha256(gm.PROMPT_NAME), "context": C.context_meta(),
                       "knowledge": {k: {"text_sha256": v["text_sha256"], "schema": v["schema"]} for k, v in knowledge.items()}},
             "judge_calls": stats,
             "sessions": rows}
    write_json_atomic(os.path.join(out, "panel.json"), panel)
    write_json_atomic(os.path.join(out, "session_stats.json"), {"sessions": {
        r["key"]: {"llm_judged_f1": {"tp": r["credit"], "n_cand": r["n_cand"], "n_ref": r["n_ref"]}} for r in rows}})
    print(f"LLM-Judged F1 over {len(rows)} sessions "
          f"(judge calls: new {stats['new']}, cached {stats['cached']}) -> {out}")
