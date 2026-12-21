"""Canonical task knowledge K: the one task-knowledge artifact every system under test
receives (`data/**/knowledge_store.json` of FLUID-Bench).

    knowledge-canonical/1   per WTaG task: objects; steps[] with n, name, instruction,
                            done_when, prerequisites
    knowledge-recipe/1      per HoloAssist session: task, session, task_type; steps[] with
                            n, instruction, prerequisites

`render_text(K)` is the one knowledge text (byte-identical for every system) and `k_digest(K)`
the knowledge identity every run records.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SCHEMA = "knowledge-canonical/1"
SCHEMA_RECIPE = "knowledge-recipe/1"
DONE_WHEN_MAX_WORDS = 25

DEPENDENCY_RULE = ("How to read the steps: \"Prerequisites\" lists the steps that must be finished before a "
                   "step can start. Steps not linked by prerequisites were independent in the demonstration and "
                   "may be done in either order or at the same time; the numbering is the order the "
                   "demonstration used.")
RECIPE_DEPENDENCY_RULE = ("How to read the steps: \"Prerequisites\" lists the steps that must be finished before a "
                          "step can start. Steps not linked by prerequisites are independent and may be done in "
                          "either order or at the same time; the numbering is the order the recipe uses.")


class CanonicalKnowledgeError(RuntimeError):
    pass


# ------------------------------------------------------------------ helpers
from fluid.utils.io import digest, sha256_file as sha_file  # noqa: F401


_SNAKE_RE = re.compile(r"[^a-z0-9]+")


def snake(s: str) -> str:
    return _SNAKE_RE.sub("_", (s or "").strip().lower()).strip("_")


# ------------------------------------------------------------------ identity and validation
def k_digest(K: dict) -> str:
    """The knowledge identity: sha256 over the canonical JSON of K."""
    return digest(K)


def validate(K: dict) -> list[str]:
    if K.get("schema") == SCHEMA_RECIPE:
        return validate_recipe(K)
    errs = []
    if K.get("schema") != SCHEMA:
        errs.append(f"schema {K.get('schema')!r} != {SCHEMA}")
    objs = K.get("objects") or []
    if not objs or len({snake(o) for o in objs}) != len(objs):
        errs.append("objects missing or not unique")
    steps = K.get("steps") or []
    n = len(steps)
    if not steps:
        errs.append("no steps")
    for i, s in enumerate(steps):
        if s.get("n") != i + 1:
            errs.append(f"step at position {i} has n={s.get('n')}")
        for key in ("name", "instruction", "done_when"):
            if not str(s.get(key, "")).strip():
                errs.append(f"step {i + 1}: {key} missing")
        pre = s.get("prerequisites")
        if not isinstance(pre, list) or any((not isinstance(p, int)) or p < 1 or p > n or p == i + 1 for p in pre):
            errs.append(f"step {i + 1}: prerequisites must be 1..{n} excluding itself")
        if len(str(s.get("done_when", "")).split()) > DONE_WHEN_MAX_WORDS + 5:
            errs.append(f"step {i + 1}: done_when longer than {DONE_WHEN_MAX_WORDS + 5} words")
        extra = set(s) - {"n", "name", "instruction", "done_when", "prerequisites"}
        if extra:
            errs.append(f"step {i + 1}: unknown keys {sorted(extra)}")
    return errs


def validate_recipe(K: dict) -> list[str]:
    errs = []
    if K.get("schema") != SCHEMA_RECIPE:
        errs.append(f"schema {K.get('schema')!r} != {SCHEMA_RECIPE}")
    for key in ("task", "session", "task_type"):
        if not str(K.get(key, "")).strip():
            errs.append(f"{key} missing")
    if K.get("objects") not in ([], None):
        errs.append("a recipe K carries no objects")
    steps = K.get("steps") or []
    n = len(steps)
    if not steps:
        errs.append("no steps")
    for i, s in enumerate(steps):
        if s.get("n") != i + 1:
            errs.append(f"step at position {i} has n={s.get('n')}")
        if not str(s.get("instruction", "")).strip():
            errs.append(f"step {i + 1}: instruction missing")
        pre = s.get("prerequisites")
        if not isinstance(pre, list) or any((not isinstance(p, int)) or p < 1 or p > n or p == i + 1 for p in pre):
            errs.append(f"step {i + 1}: prerequisites must be 1..{n} excluding itself")
        extra = set(s) - {"n", "instruction", "prerequisites"}
        if extra:
            errs.append(f"step {i + 1}: unknown keys {sorted(extra)}")
    return errs


def load(path) -> dict:
    """Read and validate a knowledge file."""
    K = json.loads(Path(path).read_text(encoding="utf-8"))
    errs = validate(K)
    if errs:
        raise CanonicalKnowledgeError(f"{path}: invalid task knowledge: " + "; ".join(errs[:6]))
    return K


# ------------------------------------------------------------------ rendering
def _prereq_text(pre: list[int]) -> str:
    if not pre:
        return "none"
    if len(pre) == 1:
        return f"Step {pre[0]}"
    return "Steps " + ", ".join(str(p) for p in pre[:-1]) + f" and {pre[-1]}"


def render_text(K: dict) -> str:
    """The knowledge text every system receives (byte-identical across systems)."""
    if K.get("schema") == SCHEMA_RECIPE:
        return render_recipe_text(K)
    lines = [f"TASK KNOWLEDGE | task: {K['task']} | {len(K['steps'])} steps | source: Teacher Mode demonstration",
             "", "Objects: " + ", ".join(K["objects"]), "", DEPENDENCY_RULE]
    for s in K["steps"]:
        lines += ["", f"Step {s['n']} — {s['name']}", f"Instruction: {s['instruction']}",
                  f"Done when: {s['done_when']}", f"Prerequisites: {_prereq_text(s['prerequisites'])}"]
    return "\n".join(lines) + "\n"


def render_recipe_text(K: dict) -> str:
    lines = [f"TASK KNOWLEDGE | task: {K['task_type']} | {len(K['steps'])} steps | source: task recipe (text only)",
             "", f"Task: {K['task_type']}.", "", RECIPE_DEPENDENCY_RULE]
    for s in K["steps"]:
        lines += ["", f"Step {s['n']}", f"Instruction: {s['instruction']}",
                  f"Prerequisites: {_prereq_text(s['prerequisites'])}"]
    return "\n".join(lines) + "\n"


def text_sha256(K: dict) -> str:
    return hashlib.sha256(render_text(K).encode("utf-8")).hexdigest()
