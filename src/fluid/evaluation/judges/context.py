"""Judge input construction: the ONE implementation of the judge-input rules of
the evaluation protocol (data sources and assembly rules: docs/evaluation.md,
"The LLM judge").

Two contexts, one knowledge text, no timestamps:

  TASK KNOWLEDGE      knowledge_canonical.render_text(K) of the session's bench
                      knowledge file (wtag: the task's knowledge; holoassist:
                      the session's recipe), byte-identical to the text every
                      system received. Never steps_gt.json, never a compiled plan.
  EVENT / REFERENCE   the bench dialogue (User / Instructor rows of
  CONTEXT             utterances.jsonl) before the reference line starts, with
                      the event's own line(s) prefixed "[EVENT]" and always
                      kept; the reference members excluded.
  CANDIDATE CONTEXT   the real interaction context the system HAD when it
                      produced the candidate (never its own ASR / perception):
                      bench user turns that started before t_in, only the
                      instructor lines already released to it (release-table
                      rank <= rank(gt_last_uid)), the event's own lines when
                      they were already there, plus what the user was doing at
                      t_in (annotated actions: the one in progress and the last
                      completed one, description only). Nothing that starts at
                      or after t_in; never the reference (admissibility ¬seen
                      guarantees it — asserted here); never the system's own
                      other utterances.
  t_in                history_cutoff_t (inference start) -> t_decided -> t_aud.

Every function raises ContextError instead of silently inventing context
(an invalid knowledge file, an unknown gt_last_uid, a reference inside the
candidate context).
"""
from __future__ import annotations

import hashlib

from fluid.data import knowledge_canonical as KC
from fluid.data import loader

TOL = 1e-6
HISTORY_WINDOW_S = 120.0       # seconds of dialogue kept before each context cut
HISTORY_MAX_LINES = 16          # most recent dialogue lines kept per context
SPEAKER = {"user": "User", "instructor": "Instructor"}
EMPTY_CANDIDATE_CONTEXT = "(nothing yet)"
EMPTY_REFERENCE_CONTEXT = "(nothing earlier)"


from fluid.evaluation.protocol.history_release import ContextError, ReleaseIndex


def task_knowledge(sess: dict) -> dict:
    """The TASK KNOWLEDGE text of a bench session (`fluid.data.loader` session dict):
    render_text(K) of its knowledge file, the bytes every system received.
    -> {"key", "text", "text_sha256", "schema", "path"}; key = loader.knowledge_key(sess)
    ("<task>" for task-level knowledge, "<task>/<sid>" for per-session knowledge)."""
    path = sess["knowledge_store"]
    try:
        K = KC.load(path)
    except KC.CanonicalKnowledgeError as e:
        raise ContextError(str(e)) from None
    text = KC.render_text(K)
    return {"key": loader.knowledge_key(sess), "text": text,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "schema": K["schema"], "path": path}


# ---------------------------------------------------------------- bench rows
def dialogue_rows(utts: list[dict]) -> list[dict]:
    """User / Instructor rows with text, ordered by (t0, idx)."""
    out = []
    for u in utts:
        sp = u.get("speaker")
        txt = (u.get("text") or "").strip()
        if sp not in SPEAKER or not txt:
            continue
        out.append({"uid": int(u["uid"]), "idx": u.get("idx"), "t0": float(u["t0"]),
                    "t1": float(u["t1"]), "speaker": sp, "text": txt})
    out.sort(key=lambda r: (r["t0"], r["idx"] if r["idx"] is not None else 0))
    return out


def observed_rows(actions: list[dict]) -> list[dict]:
    """Action / state rows reduced to what a judge may see: id, times, description."""
    out = []
    for a in actions:
        d = (a.get("description") or "").strip()
        if not d:
            continue
        out.append({"aid": a.get("aid"), "kind": a.get("kind"), "t0": float(a["t0"]),
                    "t1": float(a["t1"]), "description": d})
    out.sort(key=lambda r: (r["t0"], r["t1"]))
    return out


def fmt_line(row: dict) -> str:
    return f"{SPEAKER[row['speaker']]}: {row['text']}"


def t_in_of(cand: dict) -> tuple[float, str]:
    """The candidate's input cutoff: inference start, else decision time, else audible time."""
    for key, name in (("history_cutoff_t", "history_cutoff_t"), ("t_decided", "t_decided"), ("t", "t_aud")):
        v = cand.get(key)
        if v is not None:
            return float(v), name
    raise ContextError("candidate has no t / t_decided / history_cutoff_t")


def _event_obs_lines(event_obs: list[dict], before: float | None) -> list[tuple[float, int, str]]:
    out = []
    for a in event_obs or []:
        t0 = float(a["t0"])
        if before is not None and t0 >= before - TOL:
            continue
        out.append((t0, 1, f"[EVENT] (observed) {(a.get('description') or '').strip()}"))
    return out


# ---------------------------------------------------------------- reference side
def reference_context(rows: list[dict], t_ref: float, *, exclude_uids=(), event_uids=(),
                      event_obs: list[dict] | None = None,
                      window_s: float = HISTORY_WINDOW_S, max_lines: int = HISTORY_MAX_LINES) -> list[str]:
    """Dialogue before the reference starts (oldest first, no timestamps); the
    event's own user turn(s) are prefixed [EVENT] and never dropped by the cap;
    the event's observation(s) are inserted at their onset ("[EVENT] (observed)"),
    after the dialogue when the onset is not before the reference."""
    excl, evu = set(exclude_uids), set(event_uids)
    keep = [r for r in rows if r["uid"] in evu and r["uid"] not in excl]
    rest = [r for r in rows if r["uid"] not in evu and r["uid"] not in excl
            and r["t0"] < t_ref - TOL and r["t0"] >= t_ref - window_s]
    rest = rest[-max_lines:]
    items = [(r["t0"], 0, ("[EVENT] " if r["uid"] in evu else "") + fmt_line(r)) for r in keep + rest]
    for a in event_obs or []:
        t0 = float(a["t0"])
        key = t0 if t0 < t_ref - TOL else (max([i[0] for i in items] + [t_ref]) + 1e-3)
        items.append((key, 1, f"[EVENT] (observed) {(a.get('description') or '').strip()}"))
    items.sort(key=lambda x: (x[0], x[1]))
    return [s for _, _, s in items]


# ---------------------------------------------------------------- candidate side
def candidate_context(rows: list[dict], obs: list[dict], cand: dict, rel: ReleaseIndex | None, *,
                      event_uids=(), event_obs: list[dict] | None = None, ref_uids=(),
                      window_s: float = HISTORY_WINDOW_S, max_lines: int = HISTORY_MAX_LINES) -> dict:
    """What the system had at t_in: bench user turns (t0 < t_in), released
    instructor lines (rank <= rank(gt_last_uid)), the event's lines when already
    there, and the user's action at t_in (in progress + last completed)."""
    t_in, src = t_in_of(cand)
    g = cand.get("gt_last_uid")
    if g is not None and rel is None:
        raise ContextError("candidate carries gt_last_uid but no release table was given")
    kmax = rel.rank_of(g) if (rel is not None and g is not None) else -1
    evu, refu = set(event_uids), set(ref_uids)
    dialog = []
    n_rel = 0
    for r in rows:
        if r["t0"] >= t_in - TOL or r["t0"] < t_in - window_s:
            continue
        if r["speaker"] == "instructor":
            k = rel.rank.get(r["uid"]) if rel is not None else None
            if k is None or k > kmax:
                continue                 # not (yet) released to the system
            n_rel += 1
        dialog.append(r)
    inside_ref = [r["uid"] for r in dialog if r["uid"] in refu]
    if inside_ref:
        raise ContextError(f"reference row(s) {inside_ref} inside the candidate context — the pair is not "
                           "admissible (seen); filter admissibility before building inputs")
    keep = [r for r in dialog if r["uid"] in evu]
    rest = [r for r in dialog if r["uid"] not in evu][-max_lines:]
    items = [(r["t0"], 0, ("[EVENT] " if r["uid"] in evu else "") + fmt_line(r)) for r in keep + rest]
    ev_aids = {a.get("aid") for a in (event_obs or [])}
    items += _event_obs_lines(event_obs or [], t_in)
    # background observation: the action in progress at t_in and the last completed one
    background = []
    prog = [a for a in obs if a["aid"] not in ev_aids and a["t0"] <= t_in - TOL < a["t1"]]
    if prog:
        background.append(max(prog, key=lambda a: a["t0"]))
    done = [a for a in obs if a["aid"] not in ev_aids and a["t1"] <= t_in - TOL
            and (not background or a["aid"] != background[0]["aid"])]
    if done:
        background.append(max(done, key=lambda a: (a["t1"], a["t0"])))
    for a in background:
        items.append((a["t0"], 1, f"(observed) {a['description']}"))
    items.sort(key=lambda x: (x[0], x[1]))
    return {"t_in": round(t_in, 3), "t_in_source": src, "gt_last_uid": g, "rank_max": kmax,
            "n_released_instructor": n_rel, "n_observed": len(background) + len(_event_obs_lines(event_obs or [], t_in)),
            "lines": [s for _, _, s in items]}


# ---------------------------------------------------------------- rendering
def event_block(ev: dict) -> str:
    lines = []
    for u in ev.get("user_utt") or []:
        lines.append(f'The user said: "{(u.get("text") or "").strip() or "(no transcript)"}"')
    for a in ev.get("evidence") or []:
        d = (a.get("description") or "").strip() or "(no description)"
        lines.append(("While doing: " if ev.get("side") == "reactive" else "Observed: ") + d)
    return "\n".join(lines) if lines else "(no linked evidence)"


def _ctx(lines: list[str], empty: str) -> str:
    return "\n".join(lines) if lines else empty


def build_event_input(knowledge_text: str, event_lines: list[str], ev: dict,
                      cand_lines: list[str], cand_text: str) -> str:
    return ("TASK KNOWLEDGE\n" + knowledge_text.rstrip("\n") + "\n\n"
            "EVENT CONTEXT (what was said before the instructor's response, oldest first; \"[EVENT]\" marks the event)\n"
            + _ctx(event_lines, EMPTY_REFERENCE_CONTEXT) + "\n\n"
            "EVENT\n" + event_block(ev) + "\n\n"
            f'REFERENCE: "{ev["ref"]["text"]}"\n\n'
            "CANDIDATE CONTEXT (what the assistant had when it produced the candidate, oldest first; nothing later)\n"
            + _ctx(cand_lines, EMPTY_CANDIDATE_CONTEXT) + "\n\n"
            f'CANDIDATE: "{cand_text}"\n\n'
            "Grade now.")


def build_overall_input(knowledge_text: str, ref_lines: list[str], ref_text: str,
                        cand_lines: list[str], cand_text: str) -> str:
    return ("TASK KNOWLEDGE\n" + knowledge_text.rstrip("\n") + "\n\n"
            "REFERENCE CONTEXT (what was said before the reference, oldest first)\n"
            + _ctx(ref_lines, EMPTY_REFERENCE_CONTEXT) + "\n\n"
            f'REFERENCE: "{ref_text}"\n\n'
            "CANDIDATE CONTEXT (what the assistant had when it produced the candidate, oldest first; nothing later)\n"
            + _ctx(cand_lines, EMPTY_CANDIDATE_CONTEXT) + "\n\n"
            f'CANDIDATE: "{cand_text}"\n\n'
            "Grade now.")


def context_meta() -> dict:
    """Stamped into every judge panel so the context protocol is auditable."""
    return {"history_window_s": HISTORY_WINDOW_S, "history_max_lines": HISTORY_MAX_LINES,
            "timestamps": "none (order + [EVENT] markers only)",
            "reference_context": "bench User/Instructor rows with t0 < t0(reference); event lines kept",
            "candidate_context": "bench user rows with t0 < t_in; instructor rows with release rank <= rank(gt_last_uid); "
                                 "event lines when t0 < t_in; user action in progress at t_in + last completed (description only)",
            "t_in": "history_cutoff_t -> t_decided -> t_aud",
            "task_knowledge": "render_text(K) of the session's bench knowledge file (the text every system received)",
            "never_shown": ["timestamps", "offsets", "trigger type/policy/windows", "validity/task_effects/explanation",
                            "intent codes", "system identity", "the system's other utterances", "steps_gt / compiled plan"]}
