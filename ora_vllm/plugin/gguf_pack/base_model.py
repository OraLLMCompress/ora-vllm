"""Base-model resolution, non-weight asset discovery, and base safetensors slicing."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import torch

from ora_vllm.plugin.gguf_pack.atomic_dir import SENTINEL_FILENAME
from ora_vllm.plugin.gguf_pack.reader import _read_exact_from_handle
from ora_vllm.plugin.safetensors_io import (
    _checked_base_shard_path,
    _is_within_base_scope,
    _read_safetensors_header,
)

_SAFETENSORS_TORCH_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "U16": torch.uint16,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I32": torch.int32,
    "U32": torch.uint32,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "U64": torch.uint64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}

_DENY_EXACT = frozenset({"config.json", "hf_quant_config.json", SENTINEL_FILENAME})
_WEIGHT_SUFFIXES: tuple[str, ...] = (
    ".safetensors",
    ".safetensors.index.json",
    ".bin",
    ".bin.index.json",
    ".pt",
    ".pth",
    ".gguf",
    ".msgpack",
    ".h5",
    ".lock",
)
_HF_IGNORE_WEIGHT_PATTERNS: list[str] = [
    "*.safetensors",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.gguf",
    "*.msgpack",
    "*.h5",
]
_BASE_SAFETENSORS_INDEX_NAMES = (
    "model.safetensors.index.json",
    "consolidated.safetensors.index.json",
)
_BASE_SAFETENSORS_SINGLE_NAMES = ("model.safetensors", "consolidated.safetensors")


def _resolve_base_model_dir(
    base_model: str | Path,
    *,
    need_weights: bool,
    allow_weight_patterns: list[str] | None = None,
    revision: str | None = None,
) -> tuple[Path, bool]:
    """Return ``(base_dir, is_local_dir)``."""
    p = Path(base_model).expanduser()
    if p.is_dir():
        return p.absolute(), True
    from huggingface_hub import snapshot_download

    kwargs: dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision
    if not need_weights:
        kwargs["ignore_patterns"] = list(_HF_IGNORE_WEIGHT_PATTERNS)
    elif allow_weight_patterns is not None:
        kwargs["allow_patterns"] = list(allow_weight_patterns)
    # Caller-provided HF repo ID with optional revision; subsequent shard fetches pin the resolved snapshot commit.
    return Path(snapshot_download(repo_id=str(base_model), **kwargs)).absolute(), False  # nosec B615


def _collect_base_asset_files(base_dir: Path) -> dict[str, Path]:
    """Collect non-weight base files via unified deny-list with symlink scope check."""
    assets: dict[str, Path] = {}
    for p in sorted(base_dir.iterdir()):
        name = p.name
        if name.startswith(".") or name in _DENY_EXACT:
            continue
        if any(name.endswith(suf) for suf in _WEIGHT_SUFFIXES):
            continue
        if not p.is_file():
            continue
        if p.is_symlink() and not _is_within_base_scope(p, base_dir):
            raise ValueError(f"Base asset symlink escapes model directory: {p}")
        assets[name] = p
    return assets


def _resolve_base_safetensors_source(base_dir: Path) -> tuple[Path | None, Path | None]:
    """Return ``(index_path, single_file_path)`` supporting both HF ``model.safetensors*``
    and Mistral native ``consolidated.safetensors*`` layouts."""
    for name in _BASE_SAFETENSORS_INDEX_NAMES:
        cand = base_dir / name
        if cand.is_file():
            return cand, None
    for name in _BASE_SAFETENSORS_SINGLE_NAMES:
        cand = _checked_base_shard_path(base_dir, name)
        if cand.is_file():
            return None, cand
    return None, None


def _needed_base_shard_names(base_dir: Path, prefixes: tuple[str, ...]) -> list[str] | None:
    """Shard filenames holding ``prefixes`` from the base safetensors index, or None."""
    index_path, _ = _resolve_base_safetensors_source(base_dir)
    if index_path is None:
        return None
    idx = json.loads(index_path.read_text(encoding="utf-8"))
    wm = idx.get("weight_map") or {}
    needed = sorted({fname for k, fname in wm.items() if k.startswith(prefixes)})
    for fname in needed:
        _checked_base_shard_path(base_dir, fname)
    return needed


def _locate_base_weight_slices(
    base_dir: Path,
    prefixes: tuple[str, ...],
    *,
    shard_header_stats_out: dict[Path, tuple[int, int, int, int]] | None = None,
) -> dict[str, tuple[Path, int, int, str, tuple[int, ...]]]:
    """Find ``tensor_name -> (shard_path, byte_offset, nbytes, dtype, shape)`` for ``prefixes``."""
    if not prefixes:
        return {}
    index_path, single = _resolve_base_safetensors_source(base_dir)
    if index_path is not None:
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        wm = idx.get("weight_map") or {}
        needed_by_file: dict[Path, list[str]] = {}
        for k, fname in wm.items():
            if k.startswith(prefixes):
                spath = _checked_base_shard_path(base_dir, fname)
                needed_by_file.setdefault(spath, []).append(k)
    elif single is not None:
        needed_by_file = {single: []}
    else:
        return {}

    out: dict[str, tuple[Path, int, int, str, tuple[int, ...]]] = {}
    for spath in sorted(needed_by_file):
        if not spath.is_file():
            raise FileNotFoundError(f"Base weight shard missing: {spath}")
        data_start, hdr, st_sig = _read_safetensors_header(spath)
        file_size = st_sig[2]
        if shard_header_stats_out is not None:
            shard_header_stats_out[spath] = st_sig
        names = needed_by_file[spath] or [
            k for k in hdr if k != "__metadata__" and k.startswith(prefixes)
        ]
        for k in names:
            info = hdr.get(k)
            if not isinstance(info, dict) or "data_offsets" not in info:
                raise ValueError(f"{spath}: missing header entry for {k!r}")
            lo, hi = info["data_offsets"]
            lo_i, hi_i = int(lo), int(hi)
            if lo_i < 0 or hi_i < lo_i or data_start + hi_i > file_size:
                raise ValueError(
                    f"{spath}: invalid data_offsets [{lo_i}, {hi_i}) for {k!r} "
                    f"(file size {file_size})"
                )
            dtype_str = str(info.get("dtype", ""))
            raw_shape = info.get("shape")
            if not isinstance(raw_shape, list):
                raise ValueError(f"{spath}: missing shape for {k!r}")
            shape = tuple(int(d) for d in raw_shape)
            out[k] = (spath, data_start + lo_i, hi_i - lo_i, dtype_str, shape)
    return out


def _read_safetensors_tensor_from_handle(
    fh: Any,
    spath: Path,
    offset: int,
    nbytes: int,
    dtype_str: str,
    shape: tuple[int, ...],
) -> torch.Tensor:
    dt = _SAFETENSORS_TORCH_DTYPES.get(dtype_str)
    if dt is None:
        raise NotImplementedError(f"{spath}: unsupported safetensors dtype {dtype_str!r}")
    expected_bytes = math.prod(shape) * dt.itemsize
    if expected_bytes != nbytes:
        raise ValueError(
            f"{spath}: tensor byte count {nbytes} does not match {dtype_str} shape {shape} "
            f"({expected_bytes} bytes)"
        )
    if nbytes == 0:
        return torch.empty(shape, dtype=dt)
    buf = _read_exact_from_handle(fh, spath, offset, nbytes)
    return torch.frombuffer(buf, dtype=torch.uint8).view(dt).reshape(shape).clone()


def _load_base_config(base_dir: Path) -> tuple[bytes, dict[str, Any]]:
    """Load HF ``config.json`` or normalize Mistral native ``params.json``."""
    config_path = base_dir / "config.json"
    if config_path.is_file():
        raw = config_path.read_bytes()
        return raw, json.loads(raw.decode("utf-8"))
    params_path = base_dir / "params.json"
    if not params_path.is_file():
        raise FileNotFoundError(
            f"Base model is missing config.json and params.json: {base_dir}"
        )
    raw = params_path.read_bytes()
    try:
        from vllm.transformers_utils.config import get_config
    except ImportError:
        # Pure-Python fallback for standalone CPU environments without vLLM installed.
        p = json.loads(raw.decode("utf-8"))
        moe = p.get("moe") or {}
        gdp = p.get("gdp") or {}
        wr = (p.get("residual") or {}).get("wide_residual") or {}
        wr_ret = wr.get("retention") if isinstance(wr.get("retention"), dict) else {}
        pattern = p.get("hybrid_layer_pattern") or ""
        n_blocks = len(re.findall(r"[M*][-E]?", pattern)) if pattern else int(p.get("n_layers", 0))
        tcfg = {
            "model_type": "mistral5",
            "hidden_size": p["dim"],
            "intermediate_size": p["hidden_dim"],
            "num_hidden_layers": n_blocks,
            "num_attention_heads": p["n_heads"],
            "num_key_value_heads": p["n_kv_heads"],
            "head_dim": p["head_dim"],
            "vocab_size": p["vocab_size"],
            "tie_word_embeddings": bool(p.get("tied_embeddings", False)),
            "hybrid_layer_pattern": pattern,
            "n_routed_experts": moe.get("num_experts"),
            "num_experts_per_tok": moe.get("num_experts_per_tok"),
            "n_shared_experts": moe.get("num_shared_experts", 1),
            "use_load_balancing_bias": bool(moe.get("use_load_balancing_bias", True)),
            "moe_intermediate_size": moe.get("expert_hidden_dim"),
            "moe_latent_size": moe.get("expert_latent_dim"),
            "num_residual_streams": wr.get("num_residuals", 3),
            "wide_residual_max_forget": wr_ret.get("max_forget", wr.get("max_forget", 0.1)),
            "linear_num_householder": gdp.get("num_householder", 3),
            "activation_tanh_clamp_scale": p.get("squared_relu_tanh_clamp_scale"),
            "torch_dtype": "bfloat16",
        }
        if isinstance(p.get("mtp"), dict):
            tcfg["mtp_config"] = p["mtp"]
        if p.get("vision_encoder"):
            return raw, {
                "model_type": "pixtral",
                "architectures": ["Mistral5ForConditionalGeneration"],
                "vision_config": p["vision_encoder"],
                "text_config": tcfg,
            }
        tcfg["architectures"] = ["Mistral5ForCausalLM"]
        return raw, tcfg
    cfg_obj = get_config(str(base_dir), trust_remote_code=False, config_format="mistral")
    cfg_dict = cfg_obj.to_dict()
    if not cfg_dict.get("model_type") and getattr(cfg_obj, "model_type", None):
        cfg_dict["model_type"] = cfg_obj.model_type
    return raw, cfg_dict
