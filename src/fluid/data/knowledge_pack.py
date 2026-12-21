"""The task-knowledge text every baseline receives.

The drivers share one rendering of the structured benchmark knowledge.
Every run records `pack_sha256` (the text) and `canonical_sha256` (sha256(K), the
cross-system knowledge identity).

`build(task, sid)` is the only entry point a driver uses: the sealed contract pack
(`build`) or, under explicit unsealed diagnostics, the text
rendered from the bench knowledge file, stamped `sealed = False`. No driver trims or
re-renders the text.

CLI:  python -m fluid.data.knowledge_pack --task coffee [--sid <session>] [--json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

PACK_FORMAT = "knowledge-canonical/1"
PACK_FORMAT_RECIPE = "knowledge-recipe/1"


class KnowledgePackError(RuntimeError):
    """Any source problem: the driver must not start with a degraded pack."""


@dataclass
class KnowledgePack:
    task: str
    pack_text: str
    format: str                       # PACK_FORMAT | PACK_FORMAT_RECIPE
    source_file: str                  # the knowledge file the text was rendered from
    source_sha256: str                # sha256 of that file's bytes
    pack_sha256: str                  # sha256 of the text
    n_steps: int
    canonical_sha256: str             # sha256(K): the cross-system knowledge identity
    sources: dict = field(default_factory=dict)   # {name: {path, sha256}}
    sealed: bool = False              # True only when loaded from the input contract
    session: str | None = None        # per-session knowledge: the session the pack belongs to

    def as_dict(self) -> dict:
        return asdict(self)

    def meta(self) -> dict:
        """Everything except the (large) pack text, for run logs."""
        d = self.as_dict()
        d.pop("pack_text")
        return d


def build(task: str, sid: str | None = None) -> KnowledgePack:
    """The pack a driver receives: the sealed knowledge text of the input contract (identical bytes
    for every system) or, without a contract (trial runs), the text rendered from the bench file,
    stamped `sealed = False`. `sid` selects the per-session knowledge of a dataset that keeps one
    file per session (HoloAssist); every session of a WTaG task gets the same pack."""
    from fluid.data.input_contract import load_contract
    doc = load_contract(required=False)
    if doc is None:
        return pack_from_bench(task, sid)
    return _sealed_pack(doc, task, sid)


def _sealed_pack(doc, task, sid):
    from fluid.data.input_contract import KNOWLEDGE_SCHEMA, KNOWLEDGE_SCHEMA_RECIPE, knowledge_record, sha_file
    key, rec = knowledge_record(doc, task, sid)
    if rec.get("schema") not in (KNOWLEDGE_SCHEMA, KNOWLEDGE_SCHEMA_RECIPE):
        raise ValueError(f"contract knowledge for {key} is {rec.get('schema')!r}, not {KNOWLEDGE_SCHEMA} / "
                         f"{KNOWLEDGE_SCHEMA_RECIPE}")
    if sha_file(rec["path"]) != rec["sha256"]:
        raise ValueError("canonical knowledge artifact modified")
    K = json.loads(Path(rec["path"]).read_text())
    if K.get("schema") != rec.get("schema"):
        raise ValueError(f"knowledge artifact schema {K.get('schema')!r} != contract record {rec.get('schema')!r}")
    if rec["schema"] == KNOWLEDGE_SCHEMA_RECIPE and (K.get("task"), K.get("session")) != (task, sid):
        raise ValueError(f"recipe knowledge {key} is for {K.get('task')}/{K.get('session')}")
    if K["task"] != task:
        raise ValueError(f"knowledge task mismatch for {key}")
    pack = pack_from_canonical(K, {"knowledge_store": {"path": rec["path"], "sha256": rec["sha256"]}}, sealed=True)
    if pack.canonical_sha256 != rec["canonical_sha256"] or pack.pack_sha256 != rec["text_sha256"]:
        raise ValueError("canonical knowledge or text digest mismatch")
    return pack


def pack_from_canonical(K: dict, sources: dict, *, sealed: bool) -> KnowledgePack:
    """`render_text(K)` with its provenance; `sources` names the knowledge file."""
    from fluid.data.knowledge_canonical import SCHEMA_RECIPE, k_digest, render_text, validate as k_validate
    errs = k_validate(K)
    if errs:
        raise KnowledgePackError(f"{K.get('task')}: invalid task knowledge: " + "; ".join(errs[:4]))
    text = render_text(K)
    store = sources.get("knowledge_store") or {}
    recipe = K.get("schema") == SCHEMA_RECIPE
    pack = KnowledgePack(
        task=K["task"], pack_text=text, format=(PACK_FORMAT_RECIPE if recipe else PACK_FORMAT),
        source_file=store.get("path", ""), source_sha256=store.get("sha256", ""),
        pack_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        n_steps=len(K["steps"]), canonical_sha256=k_digest(K), sources=sources, sealed=sealed,
        session=(K.get("session") if recipe else None))
    validate(pack)
    return pack


def pack_from_file(path, *, sealed: bool) -> KnowledgePack:
    """The pack rendered from one knowledge file."""
    from fluid.data.knowledge_canonical import load, sha_file
    p = Path(path)
    return pack_from_canonical(load(p), {"knowledge_store": {"path": str(p.resolve()), "sha256": sha_file(p)}}, sealed=sealed)


def pack_from_bench(task: str, sid: str | None = None) -> KnowledgePack:
    """The unsealed pack of a bench task / session (diagnostics)."""
    from fluid.data import loader
    if loader.knowledge_is_per_session(task):
        if not sid:
            raise KnowledgePackError(f"{task}: this dataset keeps task knowledge per session; a session id is required")
        path = loader.require_session(task, sid)["knowledge_store"]
    else:
        path = loader.task_knowledge_path(task)
    return pack_from_file(path, sealed=False)


def validate(pack: KnowledgePack) -> None:
    """Fail-loud invariants a driver relies on."""
    if pack.format == PACK_FORMAT:
        if pack.n_steps <= 0 or "Prerequisites:" not in pack.pack_text:
            raise KnowledgePackError(f"{pack.task}: empty canonical pack (n_steps={pack.n_steps})")
        n_lines = sum(1 for ln in pack.pack_text.splitlines() if re.match(r"^Step \d+ — ", ln))
        if n_lines != pack.n_steps:
            raise KnowledgePackError(f"{pack.task}: rendered {n_lines} step blocks for {pack.n_steps} steps")
    elif pack.format == PACK_FORMAT_RECIPE:
        if pack.n_steps <= 0 or "Prerequisites:" not in pack.pack_text:
            raise KnowledgePackError(f"{pack.task}/{pack.session}: empty recipe pack (n_steps={pack.n_steps})")
        n_lines = sum(1 for ln in pack.pack_text.splitlines() if re.match(r"^Step \d+$", ln))
        if n_lines != pack.n_steps:
            raise KnowledgePackError(f"{pack.task}/{pack.session}: rendered {n_lines} step blocks for {pack.n_steps} steps")
        if not pack.session:
            raise KnowledgePackError(f"{pack.task}: recipe pack without a session")
        if "Done when:" in pack.pack_text or "Objects:" in pack.pack_text:
            raise KnowledgePackError(f"{pack.task}/{pack.session}: recipe pack must not carry objects / done-when lines")
    else:
        raise KnowledgePackError(f"pack format {pack.format} not in ({PACK_FORMAT}, {PACK_FORMAT_RECIPE})")
    if not pack.canonical_sha256:
        raise KnowledgePackError(f"{pack.task}: pack without canonical_sha256")
    if not pack.sources.get("knowledge_store", {}).get("sha256"):
        raise KnowledgePackError(f"{pack.task}: missing source provenance for knowledge_store")
    if any(k in pack.sources for k in ("teacher_utterances", "utterances", "session_utterances")):
        raise KnowledgePackError(f"{pack.task}: the knowledge text must not derive from utterances")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render the task-knowledge text of a task or session")
    ap.add_argument("--task", required=True)
    ap.add_argument("--sid", default=None, help="session id (datasets with one knowledge file per session)")
    ap.add_argument("--unsealed", action="store_true", help="render from the bench file (no input contract)")
    ap.add_argument("--json", action="store_true", help="print meta + text as JSON")
    a = ap.parse_args()
    pack = pack_from_bench(a.task, a.sid) if a.unsealed else build(a.task, sid=a.sid)
    if a.json:
        print(json.dumps(pack.as_dict(), indent=1, ensure_ascii=False))
    else:
        print(pack.pack_text)
        print(f"# {pack.format} sealed={pack.sealed} steps={pack.n_steps} sha={pack.pack_sha256[:12]}", file=sys.stderr)


if __name__ == "__main__":
    main()
