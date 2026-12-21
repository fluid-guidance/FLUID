"""Central configuration of the baseline inference driver.

Every machine-specific path is an environment variable with NO default: a driver that
needs a checkout or a checkpoint that is not configured fails in its preflight with the
variable's name. Bench data access goes through `fluid.data.loader` (`FLUID_BENCH_ROOT`);
this module holds output roots, vendor repositories, weights and the ProAssist
threshold pin.

| variable | what it points to |
|---|---|
| FLUID_RUN_OUTPUT | raw run outputs: <root>/<task>/<sid>/ (default ./baseline_outputs) |
| PROASSIST_ROOT | the ProAssist repository (read-only, imported via sys.path, never modified) |
| PROASSIST_CKPT | ProAssist-Model-L4096-I10 directory or cached Hub ID |
| LLAMA31_8B_PATH | Llama-3.1-8B-Instruct (ProAssist base) |
| VLLO_REPO | the videollm-online repository (showlab/videollm-online @ 3da6322) |
| VLLO_CKPT | videollm-online-8b-v1plus LoRA adapter directory |
| LLAMA3_8B_INSTRUCT_PATH | Meta-Llama-3-8B-Instruct (VideoLLM-online base) |
| VLLO_HF_HOME | HF cache the VideoLLM-online process uses (optional; HF_HOME otherwise) |
"""
from __future__ import annotations

import os
import json
from pathlib import Path

from fluid.utils import env as _env
from fluid.utils.io import digest, sha256_file


def _path(var: str) -> Path | None:
    v = _env.get(var)
    return Path(v) if v else None


def require(var: str, what: str) -> Path:
    """The configured path, or a MissingEnvironment error naming the variable."""
    return Path(_env.require(var, what))


# Raw run outputs (git-ignored): <run_root>/<task>/<sid>/
RUN_OUT = Path(os.getenv("FLUID_RUN_OUTPUT") or "baseline_outputs")

# ProAssist (read-only upstream repo; imported via sys.path, never modified)
PROASSIST_CKPT_DEFAULT = _path("PROASSIST_CKPT")
LLAMA31_8B_PATH = _path("LLAMA31_8B_PATH")
# ProAssist formal speak threshold (not_talk_threshold, paper Appendix E.2): the one value
# the ProAssist driver and `fluid baseline verify` read. It was selected on the three WTaG
# demonstration sessions (split teacher_source, never scored) within the range [0.2, 0.5]
# of the ProAssist authors' own ablation, as the value whose talk rate is closest to the
# human instructor's.
PROASSIST_FORMAL_THRESHOLD = 0.2
# The sentence every ProAssist run records next to the value (run_params
# `not_talk_threshold_source`); keep it in step with the value above.
PROASSIST_FORMAL_THRESHOLD_SOURCE = (
    f"theta {PROASSIST_FORMAL_THRESHOLD} (paper Appendix E.2): selected on the three WTaG demonstration sessions "
    "(teacher_source) within the range [0.2, 0.5] of the ProAssist ablation, as the value whose talk rate is "
    "closest to the human instructor's.")


# VideoLLM-online 8B v1+ (showlab/videollm-online @ 3da6322, read-only clone;
# LoRA adapter chenjoya/videollm-online-8b-v1plus on Meta-Llama-3-8B-Instruct +
# google/siglip-large-patch16-384 fetched by upstream into $HF_HOME).
VLLO_CKPT_DEFAULT = _path("VLLO_CKPT")
LLAMA3_8B_INSTRUCT_PATH = _path("LLAMA3_8B_INSTRUCT_PATH")
VLLO_HF_HOME = os.getenv("VLLO_HF_HOME") or os.getenv("HF_HOME")


def use_checkout(variable: str, package: str):
    """Resolve only the selected upstream package, even when another 'models' is installed."""
    import importlib
    import sys

    root = require(variable, f"checkout containing {package}").resolve()
    expected = root / package
    if not expected.is_dir():
        raise ValueError(f"{variable} does not contain {package}: {root}")
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module(package)
        origins = [Path(p).resolve() for p in module.__path__]
        path = getattr(module, "__file__", None)
        if origins != [expected.resolve()] or path and Path(path).resolve().parent != expected.resolve():
            raise ImportError(f"{package} loaded from {origins}, expected {expected}; use a fresh process")
        return module
    finally:
        sys.path.pop(0)


# Reference adapter files checked for this release. These fingerprints identify
# specific artifacts.
MODEL_PINS = {
    "proassist_8b": ("PROASSIST_ROOT", "9d0b2b2994152f9d60690591d25ba47387935d55",
                     "1c3e2191fc1f282afc750d7eb29fb29bd661c00c347cd9236d988c8cddb92df6"),
    "videollm_online_8b": ("VLLO_REPO", "3da6322",
                          "1ed903dd99b85d479e0cf38d48e392d693a7c5f3bf3143e6b535986ae1166849"),
}


def _checkpoint(value, name):
    """Accept a directory or an already provisioned Hub snapshot. Never download at startup."""
    path = Path(value or "").expanduser()
    if value and path.is_dir():
        return str(path.resolve())
    if value and not path.is_absolute() and len(path.parts) == 2 and not str(value).startswith("."):
        from huggingface_hub import snapshot_download
        return snapshot_download(repo_id=str(value), local_files_only=True)
    raise ValueError(f"--{name} must name a local directory or a cached owner/model ID")


def model_identity(args, system):
    """Validate before loading. Fingerprint local files once per driver invocation."""
    from fluid.baselines.common.run_provenance import vendor_identity

    var, revision, expected = MODEL_PINS[system]
    pa = system == "proassist_8b"
    checkout = vendor_identity(require(var, "upstream model checkout"), "mmassist" if pa else "models")
    formal = args.run_purpose == "formal"
    if formal and (checkout["modified"] or not checkout["revision"].startswith(revision)):
        raise ValueError(f"{var} must be a clean Python checkout at {revision}")
    if not pa and VLLO_HF_HOME:
        os.environ["HF_HOME"] = VLLO_HF_HOME
    for name in ("ckpt", "llama"):
        setattr(args, name, _checkpoint(getattr(args, name), name))
    adapter, base = Path(args.ckpt), Path(args.llama)
    spec = json.loads((adapter / "adapter_config.json").read_text())
    cfg = json.loads((base / "config.json").read_text())
    family = "Meta-Llama-3.1-8B-Instruct" if pa else "Meta-Llama-3-8B-Instruct"
    aliases = {family, family.removeprefix("Meta-")} if pa else {family}

    def matches(value):
        if not isinstance(value, str) or not value:
            return False
        path = Path(value)
        if path.is_dir() and path.resolve() == base:
            return True
        return path.name in aliases and (path.is_absolute() or path.parent in (Path("meta-llama"), Path(".")))

    if (spec["peft_type"] != "LORA" or spec["r"] != 128 or spec.get("lora_alpha") != 256
            or spec.get("task_type") != "CAUSAL_LM"
            or spec.get("modules_to_save") != ["mm_projector" if pa else "connector"]
            or spec.get("target_modules") != "model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|lm_head$"
            or not matches(spec["base_model_name_or_path"])
            or cfg["model_type"] != "llama" or cfg["hidden_size"] != 4096
            or cfg["num_hidden_layers"] != 32 or cfg["vocab_size"] != 128256
            or cfg["max_position_embeddings"] != (131072 if pa else 8192)):
        raise ValueError(f"incompatible adapter or base configuration for {system}")
    if pa:
        model_cfg = json.loads((adapter / "config.json").read_text())
        if (not matches(model_cfg.get("llm_pretrained"))
                or any(c.get("_name_or_path") and not matches(c["_name_or_path"]) for c in (cfg, model_cfg))
                or model_cfg.get("chat_formatter_cls", "LLaMA3MultimodalChat") != "LLaMA3MultimodalChat"
                or model_cfg.get("vision_pretrained") != "google/siglip-so400m-patch14-384"
                or any(model_cfg.get(k) != cfg.get(k) for k in (
                    "model_type", "vocab_size", "hidden_size", "num_hidden_layers", "max_position_embeddings",
                    "num_attention_heads", "num_key_value_heads", "intermediate_size"))):
            raise ValueError("incompatible ProAssist multimodal configuration")
    if (adapter / "adapter_model.bin").exists():
        raise ValueError("ambiguous adapter checkpoint, use only safetensors")
    weights = sha256_file(adapter / "adapter_model.safetensors")
    if formal and weights != expected:
        raise ValueError(f"unexpected adapter weights for {system}")
    index = base / "model.safetensors.index.json"
    shards = (set(json.loads(index.read_text())["weight_map"].values())
              if index.exists() else {"model.safetensors"})
    if index.exists() and (base / "model.safetensors").exists():
        raise ValueError("ambiguous base model weights")
    if not shards or any(Path(name).name != name or not (base / name).is_file() for name in shards):
        raise ValueError("missing base model weights")
    files = {f"{role}/{path.name}": sha256_file(path)
             for role, root in (("base", base), ("adapter", adapter))
             for path in sorted(root.glob("*.json"))}
    files.update({f"base/{name}": sha256_file(base / name) for name in sorted(shards)})
    return {"checkout": checkout, "base": family, "adapter_sha256": weights,
            "files_sha256": digest(files)}
