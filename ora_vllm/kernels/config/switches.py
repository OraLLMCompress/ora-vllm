"""Typed environment-variable registry for ``ora-vllm``.

Every switch uses the ``ORA_`` prefix, is validated once at read time, carries a
``visibility`` classification (``"public"``, ``"transport"``, or ``"internal"``),
and declares ``param_set=True`` when changing it alters the traced
``torch.compile`` graph (used to key vLLM's compile cache).
"""

from __future__ import annotations

import dataclasses
import difflib
import logging
import os
import threading
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger("ora_vllm.switches")

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})
_WARNED_LOCK = threading.Lock()
_WARNED_UNKNOWN_ENVS: set[str] = set()
_PLUGIN_ENV_PREFIXES: tuple[str, ...] = (
    "ORA_PREFILL_",
    "ORA_EXL3_",
    "ORA_HOST_",
    "ORA_MOE_",
    "ORA_LMHEAD",
    "ORA_SEGMENT_",
    "ORA_Q8_",
    "ORA_TUNING_",
    "ORA_CACHE_",
    "ORA_GGUF_",
    "ORA_ENGRAM_",
)

Visibility = Literal["public", "transport", "internal"]


@dataclasses.dataclass(frozen=True)
class Switch:
    name: str
    default: Any
    param_set: bool = False
    choices: tuple[str, ...] | None = None
    is_string: bool = False
    is_int: bool = False
    visibility: Visibility = "public"
    cli_flag: str | None = None
    doc: str = ""


REGISTRY: dict[str, Switch] = {}


def _register(sw: Switch) -> Switch:
    if sw.name in REGISTRY:
        raise ValueError(f"duplicate switch {sw.name!r}")
    REGISTRY[sw.name] = sw
    return sw


# Core prefill & numerics switches
_register(Switch(
    "ORA_PREFILL_MODE", "bf16", param_set=True, choices=("bf16", "int8", "auto"),
    visibility="public", cli_flag="--gguf-prefill-mode",
    doc="Dense GGUF exact-wire large-M prefill mode: exact 'bf16' (default), rotated INT8 'int8', or 'auto'.",
))
_register(Switch(
    "ORA_PREFILL_SCRATCH", True, param_set=True,
    visibility="internal",
    doc="Enable bounded temporary scratch (<= 64 MiB weight panel, <= 96 MiB activation/output) during large dense GGUF and EXL3 prefill.",
))
_register(Switch(
    "ORA_EXL3_PREFILL_MODE", "fp32_accum", param_set=True,
    choices=("fp32_accum", "fp16_accum", "auto"),
    visibility="public", cli_flag="--exl3-prefill-mode",
    doc="Dense EXL3 prefill accumulator precision ('fp32_accum' default; 'fp16_accum' or 'auto' for half-rate consumer GPUs).",
))

# Serving & memory offload switches
_register(Switch(
    "ORA_HOST_EMBEDDING", False, param_set=True,
    visibility="public", cli_flag="--host-embedding",
    doc="Keep untied embed_tokens pinned in host RAM via UVA (0 B VRAM).",
))
_register(Switch(
    "ORA_MOE_OFFLOAD", False, param_set=False,
    visibility="public", cli_flag="--offload-experts",
    doc="Pin routed exact-wire MoE expert wires in host RAM via UVA (keeps explicit hot experts on GPU; overridden by ORA_MOE_VRAM_GB).",
))
_register(Switch(
    "ORA_MOE_VRAM_GB", None, param_set=False, is_string=True,
    visibility="public", cli_flag="--moe-vram-gb",
    doc="Per-rank VRAM budget in GiB (or 'auto') for partial routed MoE residency with THP UVA overflow.",
))
_register(Switch(
    "ORA_MOE_HOT_EXPERTS", None, param_set=False, is_string=True,
    visibility="public", cli_flag="--moe-hot-experts",
    doc="Path to a JSON hot-expert profile prioritizing GPU-resident experts for uniform and bucketed MoE.",
))
_register(Switch(
    "ORA_LMHEAD", True, param_set=True,
    visibility="internal",
    doc="Serve quantized GGUF lm_head through exact-wire kernels.",
))
_register(Switch(
    "ORA_SEGMENT_CONCURRENCY", True, param_set=False,
    visibility="internal",
    doc="Fork heterogeneous fused QKV / gate_up segments onto side streams at small M.",
))
_register(Switch(
    "ORA_SEGMENT_CONCURRENCY_MAX_M", None, param_set=False, is_int=True,
    visibility="internal",
    doc="Optional upper M bound for side-stream segment concurrency.",
))
_register(Switch(
    "ORA_Q8_GEMV", True, param_set=False,
    visibility="internal",
    doc="Use wire-native Q8_0 decode GEMV for M <= 8.",
))

# Autotuning & cache switches (explicitly NOT param_set: compiled graphs are tuning-independent)
_register(Switch(
    "ORA_TUNING_FILE", None, param_set=False, is_string=True,
    visibility="public", cli_flag="--tuning-file",
    doc="Path to an ora-vllm kernel tuning JSON artifact (raises if missing).",
))
_register(Switch(
    "ORA_TUNING_USER_CACHE", True, param_set=False,
    visibility="public",
    doc="Auto-read and write per-user tuning cache under ~/.cache/ora-vllm/tuning/.",
))
_register(Switch(
    "ORA_CACHE_DIR", None, param_set=False, is_string=True,
    visibility="public",
    doc="Override root cache directory for compiled launcher, tuning, and packed GGUF artifacts.",
))

# Direct .gguf streaming & Engram switches
_register(Switch(
    "ORA_GGUF_MODEL_PATH", None, param_set=False, is_string=True,
    visibility="transport",
    doc="Path to a raw .gguf file when --model points to an HF base directory (set by `ora-vllm serve`).",
))
_register(Switch(
    "ORA_GGUF_BASE_MODEL", None, param_set=False, is_string=True,
    visibility="transport", cli_flag="--base-model",
    doc="HF base config/tokenizer directory or repo ID for direct .gguf serving (set by `ora-vllm serve`).",
))
_register(Switch(
    "ORA_GGUF_ROPE_LAYOUT", "auto", param_set=False, choices=("auto", "interleaved", "neox"),
    visibility="transport", cli_flag="--rope-layout",
    doc="RoPE row layout override for direct .gguf streaming.",
))
_register(Switch(
    "ORA_GGUF_SKIP_BASE_WEIGHTS", False, param_set=False,
    visibility="transport",
    doc="Skip copying/scanning non-LM base safetensors weights during direct .gguf serving.",
))
_register(Switch(
    "ORA_GGUF_CACHE_DIR", None, param_set=False, is_string=True,
    visibility="transport",
    doc="Override cache root for resolve_or_pack_gguf packed checkpoints (defaults to <cache_root>/gguf_modelopt).",
))
_register(Switch(
    "ORA_GGUF_ENGRAM_PATH", None, param_set=False, is_string=True,
    visibility="public", cli_flag="--engram-path",
    doc="Path to a standalone GGUF Engram table (auto-discovered next to model shards when unset).",
))
_register(Switch(
    "ORA_ENGRAM_QUANT", "auto", param_set=True, choices=("auto", "fp8", "mxfp4"),
    visibility="public", cli_flag="--engram-quant",
    doc="Target host-table quantization for streamed GGUF Engram tables ('auto', 'fp8', or 'mxfp4').",
))


def _raw(name: str) -> str | None:
    val = os.environ.get(name)
    if val is None:
        return None
    stripped = val.strip()
    return stripped if stripped else None


def cache_root() -> Path:
    """Return the root cache directory for ``ora-vllm`` artifacts."""
    raw = opt_str("ORA_CACHE_DIR") or (os.environ.get("XDG_CACHE_HOME", "").strip() or None)
    if raw:
        return Path(raw).expanduser() / "ora-vllm"
    return Path.home() / ".cache" / "ora-vllm"


def switches_by_visibility(visibility: Visibility) -> tuple[Switch, ...]:
    """Return registered switches matching ``visibility`` in registration order."""
    return tuple(sw for sw in REGISTRY.values() if sw.visibility == visibility)


def warn_unknown_ora_env_vars() -> list[str]:
    """Warn once for likely-misspelled ``ora-vllm`` ``ORA_*`` env vars (ignoring host vars like ``ORA_USER``)."""
    unknown: list[str] = []
    registry_keys = tuple(REGISTRY.keys())
    for key in sorted(os.environ):
        if not key.startswith("ORA_") or key.startswith("ORA_TEST_") or key in REGISTRY:
            continue
        matches = difflib.get_close_matches(key, registry_keys, n=1, cutoff=0.6)
        if not matches and not key.startswith(_PLUGIN_ENV_PREFIXES):
            continue
        unknown.append(key)
        with _WARNED_LOCK:
            already = key in _WARNED_UNKNOWN_ENVS
            if not already:
                _WARNED_UNKNOWN_ENVS.add(key)
        if not already:
            if matches:
                logger.warning(
                    "ora-vllm: ignoring unknown environment variable %s (did you mean %s?)",
                    key,
                    matches[0],
                )
            else:
                logger.warning(
                    "ora-vllm: ignoring unknown environment variable %s (not in switches.REGISTRY)",
                    key,
                )
    return unknown


def value(name: str) -> Any:
    """Return the validated typed value of ``name``."""
    sw = REGISTRY[name]
    raw = _raw(name)
    if raw is None:
        return sw.default
    if sw.choices is not None:
        low = raw.lower()
        if low not in sw.choices:
            raise ValueError(f"{name}={raw!r} is invalid; expected one of {sw.choices}")
        return low
    if sw.is_string:
        return raw
    if sw.is_int:
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError(f"{name}={raw!r} must be an integer") from exc
    if isinstance(sw.default, bool):
        low = raw.lower()
        if low in _TRUTHY:
            return True
        if low in _FALSY:
            return False
        raise ValueError(f"{name}={raw!r} must be boolean (0/1/true/false)")
    return raw


def on(name: str) -> bool:
    """Return the boolean state of a bool switch."""
    return bool(value(name))


def choice(name: str) -> str:
    """Return the lower-cased choice value of a choices switch."""
    return str(value(name))


def opt_int(name: str) -> int | None:
    val = value(name)
    return None if val is None else int(val)


def opt_str(name: str) -> str | None:
    val = value(name)
    return None if val is None else str(val)


def resolved_param_set() -> dict[str, Any]:
    """Canonical sorted dict of ALL ``param_set=True`` switches and their resolved values."""
    return {
        sw.name: value(sw.name)
        for sw in sorted(REGISTRY.values(), key=lambda s: s.name)
        if sw.param_set
    }


def non_default_param_set() -> dict[str, Any]:
    """Canonical sorted dict of ``param_set=True`` switches currently set off their default."""
    return {
        sw.name: value(sw.name)
        for sw in sorted(REGISTRY.values(), key=lambda s: s.name)
        if sw.param_set and value(sw.name) != sw.default
    }
