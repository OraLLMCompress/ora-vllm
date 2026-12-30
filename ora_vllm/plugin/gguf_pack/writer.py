"""Streaming atomic ModelOpt ``block_quant`` safetensors writer and serving cache."""

from __future__ import annotations

import copy
import ctypes
import errno
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import shutil
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import safetensors.torch
import torch

from ora_vllm.plugin.gguf_pack.arch import (
    ArchLayout,
    RopeLayoutMode,
    TensorPlan,
    permute_rows,
    resolve_arch_layout,
    text_config_of,
    validate_planned_checkpoint,
)
from ora_vllm.plugin.gguf_pack.reader import (
    PACKER_SCHEMA_VERSION,
    GgufArchive,
    _read_exact_from_handle,
    file_stat_sig,
    fingerprint_gguf_inputs,
    iter_expert_slices,
    open_gguf_archive,
    read_tensor_bytes,
)
from ora_vllm.plugin.safetensors_io import (
    _checked_base_shard_path,
    _is_within_base_scope,
    _read_safetensors_header,
)

SENTINEL_FILENAME = ".ora_pack_complete.json"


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

# Linux renameat2(2) syscall numbers for gap-free atomic directory exchange.
_AT_FDCWD = -100
_RENAME_EXCHANGE = 2
_SYS_RENAMEAT2_BY_ARCH: dict[str, int] = {
    "x86_64": 316,
    "aarch64": 276,
}


@dataclass(frozen=True)
class _PreparedPack:
    archive: GgufArchive
    base_dir: Path
    base_config: dict[str, Any]
    layout: ArchLayout
    base_assets: dict[str, Path]
    base_weight_slices: dict[str, tuple[Path, int, int, str, tuple[int, ...]]]
    plans: dict[str, TensorPlan]
    quantized_layers: dict[str, dict[str, str]]
    gguf_embeddings: dict[str, dict[str, Any]]
    fingerprint: str
    shard_stats: dict[Path, tuple[tuple[int, int, int, int], bytes]]
    asset_stats: dict[str, tuple[tuple[int, int, int, int], bytes]]
    base_shard_stats: dict[Path, tuple[tuple[int, int, int, int], bytes]]
    base_config_raw: bytes = b""


def _validate_max_shard_bytes(max_shard_bytes: int) -> int:
    if isinstance(max_shard_bytes, bool) or not isinstance(max_shard_bytes, int):
        raise ValueError(f"max_shard_bytes must be a positive int, got {max_shard_bytes!r}")
    if max_shard_bytes <= 0:
        raise ValueError(f"max_shard_bytes must be positive, got {max_shard_bytes}")
    return max_shard_bytes


class _StreamingSafetensorsWriter:
    """Bounded-RAM sharded safetensors writer.

    Flushes whenever adding the next tensor would push the open shard past
    ``max_shard_bytes``. Oversized single tensors flush any open buffer first
    and are written in their own dedicated shard.
    """

    def __init__(
        self, out_dir: Path, max_shard_bytes: int, *, file_prefix: str = "model"
    ) -> None:
        self.out_dir = Path(out_dir)
        self.max_shard_bytes = _validate_max_shard_bytes(max_shard_bytes)
        self.file_prefix = file_prefix
        self._buf: dict[str, torch.Tensor] = {}
        self._buf_bytes = 0
        self._shards: list[tuple[Path, list[str]]] = []
        self.total_bytes = 0
        self.tensor_count = 0
        self.shard_sizes: dict[str, int] = {}
        self._seen_names: set[str] = set()

    def add(self, name: str, tensor: torch.Tensor) -> None:
        if name in self._seen_names:
            raise ValueError(f"Duplicate output tensor name in safetensors stream: {name!r}")
        self._seen_names.add(name)
        t = tensor.detach().cpu().contiguous()
        nbytes = t.numel() * t.element_size()
        if self._buf and (self._buf_bytes + nbytes > self.max_shard_bytes):
            self._flush()
        self._buf[name] = t
        self._buf_bytes += nbytes
        self.total_bytes += nbytes
        self.tensor_count += 1
        if self._buf_bytes >= self.max_shard_bytes:
            self._flush()

    def _flush(self) -> None:
        if not self._buf:
            return
        idx = len(self._shards) + 1
        tmp_shard = self.out_dir / f".shard-{idx:05d}.safetensors"
        safetensors.torch.save_file(self._buf, str(tmp_shard))
        os.chmod(tmp_shard, _default_file_mode())
        self._shards.append((tmp_shard, list(self._buf.keys())))
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self) -> None:
        self._flush()
        if not self._shards:
            raise ValueError("Cannot finalize empty safetensors checkpoint")
        if len(self._shards) == 1:
            tmp_shard, _keys = self._shards[0]
            single_name = f"{self.file_prefix}.safetensors"
            dst = self.out_dir / single_name
            os.rename(tmp_shard, dst)
            self.shard_sizes[single_name] = dst.stat().st_size
            return

        total = len(self._shards)
        weight_map: dict[str, str] = {}
        for idx, (tmp_shard, keys) in enumerate(self._shards, start=1):
            final_name = f"{self.file_prefix}-{idx:05d}-of-{total:05d}.safetensors"
            dst = self.out_dir / final_name
            os.rename(tmp_shard, dst)
            self.shard_sizes[final_name] = dst.stat().st_size
            for k in keys:
                weight_map[k] = final_name
        index = {
            "metadata": {"total_size": self.total_bytes},
            "weight_map": weight_map,
        }
        (self.out_dir / f"{self.file_prefix}.safetensors.index.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )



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



_BASE_SAFETENSORS_INDEX_NAMES = ("model.safetensors.index.json", "consolidated.safetensors.index.json")
_BASE_SAFETENSORS_SINGLE_NAMES = ("model.safetensors", "consolidated.safetensors")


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


def _dequantize_block_tensor(raw_u8: torch.Tensor, rec: Any) -> torch.Tensor:
    """Dequantize a block-quantized GGUF ``uint8`` tensor to FP32 on CPU."""
    from ora_vllm.kernels.formats.schemas import BLOCK_QUANT_FORMATS

    key = rec.type_name.upper()
    shape = tuple(int(d) for d in rec.shape_hf)
    rows = math.prod(shape[:-1])
    k = shape[-1]
    fmt = BLOCK_QUANT_FORMATS[key]
    return fmt.dequantize({"blocks": raw_u8.contiguous()}, shape=(rows, k)).reshape(shape)


def _transform_fp_tensor(t: torch.Tensor, plan: TensorPlan) -> torch.Tensor | list[tuple[str, torch.Tensor]]:
    out = t
    if plan.fp_offset != 0.0:
        out = out.to(torch.float32) + float(plan.fp_offset)
    if plan.row_perm is not None:
        out = permute_rows(out, plan.row_perm)
    if plan.fp_transform is not None:
        res = plan.fp_transform(out)
        if isinstance(res, list):
            return res
        out = res
    if plan.target_fp_dtype is not None and out.dtype != plan.target_fp_dtype:
        out = out.to(plan.target_fp_dtype)
    return out.contiguous()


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


def _build_sanitized_mistral_params(
    base_dir: Path,
    *,
    raw_params_bytes: bytes,
    is_draft_only: bool,
    quantization_config: dict[str, Any] | None = None,
    head_dtype: str | None = None,
) -> dict[str, Any] | None:
    """Return a cleaned ``params.json`` built from fingerprinted ``raw_params_bytes`` so stock
    vLLM's ``MistralConfigParser`` reconstructs typed configs (e.g. ``Mistral5Config``) with
    Ora's ``quantization_config`` on both root and nested ``text_config``."""
    params_path = base_dir / "params.json"
    if (base_dir / "config.json").is_file() or not params_path.is_file() or not raw_params_bytes:
        return None
    params = json.loads(raw_params_bytes.decode("utf-8"))
    if not isinstance(params, dict):
        return None
    out = copy.deepcopy(params)
    out.pop("quantization", None)
    out.pop("quantization_config", None)
    converted = out.get("converted")
    if isinstance(converted, dict):
        converted = dict(converted)
        converted.pop("PackMxfp4RoutedExperts", None)
        out["converted"] = converted
    if isinstance(quantization_config, dict) and quantization_config:
        # Embedding quantization_config in sanitized params.json ensures stock
        # _remap_mistral_vision_args propagates it into BOTH root config AND nested
        # Mistral5Config text_config (needed by get_mistral5_mtp_config on combined packs).
        out["quantization_config"] = copy.deepcopy(quantization_config)
    if head_dtype is not None:
        out["head_dtype"] = head_dtype
    if is_draft_only:
        # Draft-only packs hold no vision encoder weights; stripping multimodal blocks lets
        # stock MistralConfigParser construct a root text config (e.g. Mistral5Config) that
        # directly inherits config.json's quantization_config and survives get_mistral5_mtp_config.
        out.pop("multimodal", None)
        out.pop("vision_encoder", None)
    return out


def _build_output_config(
    base_config: dict[str, Any],
    *,
    has_output_weight: bool,
    quantized_layers: dict[str, dict[str, str]],
    gguf_embeddings: dict[str, dict[str, Any]],
    is_draft_only: bool = False,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_config)
    if not is_draft_only:
        tied = not has_output_weight
        if "tie_word_embeddings" in cfg or not isinstance(cfg.get("text_config"), dict):
            cfg["tie_word_embeddings"] = tied
        if isinstance(cfg.get("text_config"), dict):
            cfg["text_config"]["tie_word_embeddings"] = tied

    if is_draft_only and not quantized_layers and not gguf_embeddings:
        # Pure floating-point (e.g. BF16) standalone draft archive carries no quant recipe.
        cfg.pop("quantization_config", None)
        if isinstance(cfg.get("text_config"), dict):
            cfg["text_config"].pop("quantization_config", None)
        return cfg

    qcfg: dict[str, Any] = {
        "quant_method": "modelopt",
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": quantized_layers,
        },
    }
    if gguf_embeddings:
        qcfg["gguf_embeddings"] = gguf_embeddings
        if any(k == "lm_head" or k.endswith(".lm_head") for k in gguf_embeddings):
            # Quantized lm_head computes exact FP32-accumulated logits in model dtype;
            # vLLM's LogitsProcessor rejects head_dtype != model dtype on quantized heads.
            if cfg.get("head_dtype") not in (None, "model"):
                cfg["head_dtype"] = "model"
            if isinstance(cfg.get("text_config"), dict) and cfg["text_config"].get("head_dtype") not in (
                None,
                "model",
            ):
                cfg["text_config"]["head_dtype"] = "model"
    cfg["quantization_config"] = qcfg
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"]["quantization_config"] = copy.deepcopy(qcfg)
    return cfg


def _default_dir_mode() -> int:
    prev = os.umask(0)
    os.umask(prev)
    return 0o777 & ~prev


def _default_file_mode() -> int:
    prev = os.umask(0)
    os.umask(prev)
    return 0o666 & ~prev


def _paths_overlap(a: Path, b: Path) -> bool:
    for pa, pb in ((a.absolute(), b.absolute()), (a.resolve(), b.resolve())):
        if pa == pb or pa.is_relative_to(pb) or pb.is_relative_to(pa):
            return True
    return False


def _has_real_sentinel(directory: Path) -> bool:
    sentinel = directory / SENTINEL_FILENAME
    return not sentinel.is_symlink() and sentinel.is_file()


def _validate_out_path(
    out_path: Path,
    *,
    archive: GgufArchive,
    base_dir: Path,
    overwrite: bool,
    allow_unmarked_overwrite: bool,
) -> None:
    if out_path.is_symlink():
        raise ValueError(f"Output path must not be a symlink: {out_path}")
    for shard in archive.shards:
        if _paths_overlap(out_path, shard):
            raise ValueError(
                f"Output directory {out_path} overlaps source GGUF shard {shard}"
            )
    if _paths_overlap(out_path, base_dir):
        raise ValueError(
            f"Output directory {out_path} overlaps base model directory {base_dir}"
        )
    if out_path.exists():
        if not out_path.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {out_path}")
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {out_path} (pass overwrite=True to replace)"
            )
        if not allow_unmarked_overwrite and not _has_real_sentinel(out_path):
            raise ValueError(
                f"Refusing to overwrite {out_path}: missing {SENTINEL_FILENAME} sentinel "
                "(only previously packed directories can be overwritten)"
            )


def _renameat2_exchange(src: Path, dst: Path) -> bool:
    """Atomically exchange two paths via Linux ``renameat2(..., RENAME_EXCHANGE)``."""
    sys_no = _SYS_RENAMEAT2_BY_ARCH.get(platform.machine())
    if sys_no is None:
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    res = libc.syscall(
        ctypes.c_long(sys_no),
        ctypes.c_int(_AT_FDCWD),
        ctypes.c_char_p(os.fsencode(src)),
        ctypes.c_int(_AT_FDCWD),
        ctypes.c_char_p(os.fsencode(dst)),
        ctypes.c_uint(_RENAME_EXCHANGE),
    )
    if res == 0:
        return True
    err = ctypes.get_errno()
    if err in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
        return False
    raise OSError(err, os.strerror(err), str(src), None, str(dst))


def _publish_dir_atomically(
    tmp_dir: Path,
    out_dir: Path,
    *,
    overwrite: bool,
    allow_unmarked_overwrite: bool = False,
) -> None:
    os.chmod(tmp_dir, _default_dir_mode())
    if out_dir.is_symlink():
        raise ValueError(f"Output path cannot be safely overwritten: {out_dir}")
    if not out_dir.exists():
        os.rename(tmp_dir, out_dir)
        return
    if not out_dir.is_dir():
        raise ValueError(f"Output path cannot be safely overwritten: {out_dir}")
    if not overwrite:
        raise FileExistsError(
            f"Output directory already exists: {out_dir} (pass overwrite=True to replace)"
        )
    if not allow_unmarked_overwrite and not _has_real_sentinel(out_dir):
        raise ValueError(
            f"Refusing to overwrite {out_dir}: missing {SENTINEL_FILENAME} sentinel"
        )
    if _renameat2_exchange(tmp_dir, out_dir):
        # tmp_dir now holds the previous out_dir contents; remove it cleanly.
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return
    raise OSError(
        errno.ENOTSUP,
        f"Atomic directory exchange (renameat2 RENAME_EXCHANGE) is not supported for {out_dir}; "
        "remove the old directory explicitly before re-packing",
    )


def _prepare_pack_inputs(
    gguf_path: str | Path,
    base_model: str | Path,
    *,
    rope_layout: RopeLayoutMode,
    skip_base_weights: bool = False,
    revision: str | None = None,
    compute_fingerprint: bool = True,
) -> _PreparedPack:
    archive: GgufArchive = open_gguf_archive(gguf_path)

    base_dir, is_local = _resolve_base_model_dir(
        base_model, need_weights=False, revision=revision
    )
    base_config_bytes, base_config = _load_base_config(base_dir)

    layout: ArchLayout = resolve_arch_layout(archive, base_config, rope_layout=rope_layout)

    effective_skip_base = skip_base_weights or layout.is_draft_only

    # For remote HF repos whose architecture needs copied base weights (e.g. Muse vision),
    # fetch ONLY the referenced shards from the same pinned snapshot revision.
    if not effective_skip_base and not is_local and layout.copy_base_prefixes:
        rev = base_dir.name if base_dir.parent.name == "snapshots" else None
        needed_shards = _needed_base_shard_names(base_dir, layout.copy_base_prefixes)
        if needed_shards:
            missing_remote = [f for f in needed_shards if not (base_dir / f).is_file()]
            if missing_remote:
                base_dir, _ = _resolve_base_model_dir(
                    base_model,
                    need_weights=True,
                    allow_weight_patterns=missing_remote,
                    revision=rev,
                )
        elif _resolve_base_safetensors_source(base_dir) == (None, None):
            base_dir, _ = _resolve_base_model_dir(
                base_model,
                need_weights=True,
                allow_weight_patterns=list(_BASE_SAFETENSORS_SINGLE_NAMES),
                revision=rev,
            )

    base_assets = _collect_base_asset_files(base_dir)
    base_shard_header_stats: dict[Path, tuple[int, int, int, int]] = {}
    base_weight_slices = (
        {}
        if effective_skip_base
        else _locate_base_weight_slices(
            base_dir, layout.copy_base_prefixes, shard_header_stats_out=base_shard_header_stats
        )
    )
    if not effective_skip_base and layout.requires_base_weights():
        if not base_weight_slices:
            raise ValueError(
                f"Base config for {layout.arch_name!r} requires non-LM weights matching "
                f"{layout.copy_base_prefixes}, but none were found in {base_dir}"
            )
        missing_groups = [
            grp
            for grp in layout.required_base_weight_groups
            if not any(k.startswith(grp) for k in base_weight_slices)
        ]
        if missing_groups:
            raise ValueError(
                f"Base model {base_dir} is missing required {layout.arch_name!r} non-LM "
                f"weight groups: {missing_groups}"
            )

    plans: dict[str, TensorPlan] = {
        name: layout.plan_tensor(rec) for name, rec in archive.tensors.items()
    }
    quantized_layers, gguf_embeddings = validate_planned_checkpoint(archive, layout, plans)

    shard_stats: dict[Path, tuple[tuple[int, int, int, int], bytes]] = {}
    asset_stats: dict[str, tuple[tuple[int, int, int, int], bytes]] = {}
    base_shard_stats: dict[Path, tuple[tuple[int, int, int, int], bytes]] = {}
    fingerprint = ""
    if compute_fingerprint:
        fingerprint = fingerprint_gguf_inputs(
            archive,
            base_config_bytes=base_config_bytes,
            base_asset_files=base_assets,
            base_weight_slices=base_weight_slices,
            base_shard_header_stats=base_shard_header_stats,
            rope_layout=rope_layout,
            shard_stats_out=shard_stats,
            asset_stats_out=asset_stats,
            base_shard_stats_out=base_shard_stats,
        )
    return _PreparedPack(
        archive=archive,
        base_dir=base_dir,
        base_config=base_config,
        layout=layout,
        base_assets=base_assets,
        base_weight_slices=base_weight_slices,
        plans=plans,
        quantized_layers=quantized_layers,
        gguf_embeddings=gguf_embeddings,
        fingerprint=fingerprint,
        shard_stats=shard_stats,
        asset_stats=asset_stats,
        base_shard_stats=base_shard_stats,
        base_config_raw=base_config_bytes,
    )


def _verify_open_shard_unchanged(
    shard_path: Path, fh: Any, expected: tuple[tuple[int, int, int, int], bytes]
) -> None:
    expected_stat, expected_digest = expected
    cur_stat = file_stat_sig(os.fstat(fh.fileno()))
    if cur_stat == expected_stat:
        return
    # Re-hash the open descriptor if stat changed (e.g. atomic replace or in-place write).
    fh.seek(0)
    cur_digest = hashlib.file_digest(fh, "sha256").digest()
    if cur_digest != expected_digest:
        raise RuntimeError(
            f"GGUF shard changed between fingerprinting and packing: {shard_path}"
        )


def prepare_gguf_stream(
    gguf_path: str | Path,
    base_model: str | Path,
    *,
    rope_layout: RopeLayoutMode = "auto",
    skip_base_weights: bool = False,
    revision: str | None = None,
    compute_fingerprint: bool = False,
) -> _PreparedPack:
    """Validate and prepare a GGUF + base-model stream shared by ``pack`` and direct ``serve``."""
    return _prepare_pack_inputs(
        gguf_path,
        base_model,
        rope_layout=rope_layout,
        skip_base_weights=skip_base_weights,
        revision=revision,
        compute_fingerprint=compute_fingerprint,
    )


def build_prepared_config(prep: _PreparedPack) -> dict[str, Any]:
    """Return the ModelOpt ``config.json`` dict for ``prep`` (used by both pack and direct serve)."""
    return _build_output_config(
        prep.base_config,
        has_output_weight=prep.archive.has_output_weight,
        quantized_layers=prep.quantized_layers,
        gguf_embeddings=prep.gguf_embeddings,
        is_draft_only=prep.layout.is_draft_only,
    )


def iter_prepared_tensors(
    prep: _PreparedPack,
    *,
    format_counts_out: dict[str, int] | None = None,
    consumer_filter: Callable[[str], bool] | None = None,
    name_filter: Callable[[str], bool] | None = None,
    yielded_names_out: set[str] | None = None,
):
    """Single pure streaming ``(hf_name, tensor)`` iterator shared by ``ora-vllm pack``
    and direct ``OraGGUFModelLoader`` (zero intermediate safetensors on disk)."""
    from ora_vllm.plugin.gguf_pack.engram import advise_file_dontneed

    with ExitStack() as stack:
        handles = {sp: stack.enter_context(sp.open("rb")) for sp in prep.archive.shards}
        for sp, fh in handles.items():
            if sp in prep.shard_stats:
                _verify_open_shard_unchanged(sp, fh, prep.shard_stats[sp])

        for rec_name, rec in prep.archive.tensors.items():
            plan = prep.plans[rec_name]
            fh = handles[rec.shard_path]
            if plan.role == "drop":
                if plan.drop_validator is not None and (
                    consumer_filter is None or consumer_filter(plan.consumer)
                ):
                    plan.drop_validator(read_tensor_bytes(rec, fh=fh))
                continue

            if consumer_filter is not None and not consumer_filter(plan.consumer):
                continue

            if plan.split_experts:
                head, proj = plan.hf_name.removesuffix(".weight").rsplit(".", 1)
                if name_filter is not None and not any(
                    name_filter(f"{head}.{idx}.{proj}.weight")
                    for idx in range(int(rec.shape_hf[0]))
                ):
                    continue
                if format_counts_out is not None:
                    format_counts_out[rec.type_name] = format_counts_out.get(rec.type_name, 0) + 1
                for expert_idx, slice_tensor in iter_expert_slices(rec, fh=fh):
                    out_name = f"{head}.{expert_idx}.{proj}.weight"
                    if name_filter is not None and not name_filter(out_name):
                        continue
                    if rec.is_float:
                        slice_tensor = _transform_fp_tensor(slice_tensor, plan)
                    elif plan.row_perm is not None:
                        slice_tensor = permute_rows(slice_tensor, plan.row_perm)
                    if yielded_names_out is not None:
                        yielded_names_out.add(out_name)
                    yield out_name, slice_tensor
                if rec.nbytes >= 16 * 1024 * 1024:
                    advise_file_dontneed(fh.fileno(), rec.data_offset, rec.nbytes)
                continue

            # Pre-read name filter for direct 1-to-1 tensors (avoids reading unused GBs such as
            # token_embd/output in standalone MTP archives).
            if (
                name_filter is not None
                and plan.fp_transform is None
                and not name_filter(plan.hf_name)
            ):
                continue

            if format_counts_out is not None:
                format_counts_out[rec.type_name] = format_counts_out.get(rec.type_name, 0) + 1

            tensor = read_tensor_bytes(rec, fh=fh)
            if rec.nbytes >= 16 * 1024 * 1024:
                advise_file_dontneed(fh.fileno(), rec.data_offset, rec.nbytes)
            if rec.is_float or plan.dequant_to_fp:
                if not rec.is_float:
                    tensor = _dequantize_block_tensor(tensor, rec)
                res = _transform_fp_tensor(tensor, plan)
                if isinstance(res, list):
                    for out_name, out_t in res:
                        if name_filter is not None and not name_filter(out_name):
                            continue
                        if yielded_names_out is not None:
                            yielded_names_out.add(out_name)
                        yield out_name, out_t
                else:
                    if name_filter is not None and not name_filter(plan.hf_name):
                        continue
                    if yielded_names_out is not None:
                        yielded_names_out.add(plan.hf_name)
                    yield plan.hf_name, res
            else:
                if plan.row_perm is not None:
                    tensor = permute_rows(tensor, plan.row_perm)
                if yielded_names_out is not None:
                    yielded_names_out.add(plan.hf_name)
                yield plan.hf_name, tensor

        for sp, fh in handles.items():
            if sp in prep.shard_stats:
                _verify_open_shard_unchanged(sp, fh, prep.shard_stats[sp])

    if consumer_filter is not None and not consumer_filter("backbone"):
        return

    by_shard: dict[Path, list[tuple[str, int, int, str, tuple[int, ...]]]] = {}
    for tname, (spath, off, nbytes, dtype_str, shape) in prep.base_weight_slices.items():
        if name_filter is not None and not name_filter(tname):
            continue
        by_shard.setdefault(spath, []).append((tname, off, nbytes, dtype_str, shape))
    for spath in sorted(by_shard):
        with spath.open("rb") as bf:
            if spath in prep.base_shard_stats:
                _verify_open_shard_unchanged(spath, bf, prep.base_shard_stats[spath])
            for tname, off, nbytes, dtype_str, shape in sorted(by_shard[spath]):
                if yielded_names_out is not None:
                    yielded_names_out.add(tname)
                yield tname, _read_safetensors_tensor_from_handle(
                    bf, spath, off, nbytes, dtype_str, shape
                )
            if spath in prep.base_shard_stats:
                _verify_open_shard_unchanged(spath, bf, prep.base_shard_stats[spath])


def _reject_engram_pack(prep: _PreparedPack) -> None:
    tcfg = text_config_of(prep.base_config)
    if tcfg.get("engram_layer_ids"):
        raise NotImplementedError(
            "ora-vllm pack does not support checkpoints with Engram tables "
            "(per_layer_token_embd.weight is streamed directly at serve time). "
            "Serve the raw .gguf directly with `ora-vllm serve <model.gguf> --base-model <dir>`."
        )


def _write_prepared_checkpoint(
    out_path: Path,
    prep: _PreparedPack,
    *,
    max_shard_bytes: int,
    rope_layout: RopeLayoutMode,
    overwrite: bool,
    allow_unmarked_overwrite: bool = False,
) -> Path:
    _reject_engram_pack(prep)
    _validate_out_path(
        out_path,
        archive=prep.archive,
        base_dir=prep.base_dir,
        overwrite=overwrite,
        allow_unmarked_overwrite=allow_unmarked_overwrite,
    )
    out_config = _build_output_config(
        prep.base_config,
        has_output_weight=prep.archive.has_output_weight,
        quantized_layers=prep.quantized_layers,
        gguf_embeddings=prep.gguf_embeddings,
        is_draft_only=prep.layout.is_draft_only,
    )
    mistral_params = _build_sanitized_mistral_params(
        prep.base_dir,
        raw_params_bytes=prep.base_config_raw,
        is_draft_only=prep.layout.is_draft_only,
        quantization_config=out_config.get("quantization_config"),
        head_dtype=out_config.get("head_dtype"),
    )
    shard_prefix = "consolidated" if mistral_params is not None else "model"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(dir=str(out_path.parent), prefix=f".{out_path.name}.tmp."))
    try:
        writer = _StreamingSafetensorsWriter(
            tmp_dir, max_shard_bytes=max_shard_bytes, file_prefix=shard_prefix
        )
        format_counts: dict[str, int] = {}
        for tname, tensor in iter_prepared_tensors(prep, format_counts_out=format_counts):
            writer.add(tname, tensor)
        writer.finalize()

        # Copy non-weight base assets (tokenizer, processor, chat template, etc.), verifying
        # every copied file's SHA-256 matches what was fingerprinted.
        for rel_name, src_path in prep.base_assets.items():
            if rel_name == "params.json" and mistral_params is not None:
                continue
            expected_stat, expected_digest = prep.asset_stats[rel_name]
            dst_path = tmp_dir / rel_name
            with src_path.open("rb") as sf_in:
                _verify_open_shard_unchanged(src_path, sf_in, (expected_stat, expected_digest))
                sf_in.seek(0)
                h_copy = hashlib.sha256()
                with dst_path.open("wb") as sf_out:
                    while chunk := sf_in.read(1 << 20):
                        h_copy.update(chunk)
                        sf_out.write(chunk)
            if h_copy.digest() != expected_digest:
                raise RuntimeError(f"Base asset changed during copy: {src_path}")
            os.chmod(dst_path, _default_file_mode())

        if mistral_params is not None:
            (tmp_dir / "params.json").write_text(
                json.dumps(mistral_params, indent=2) + "\n",
                encoding="utf-8",
            )
            os.chmod(tmp_dir / "params.json", _default_file_mode())

        # Write ModelOpt config.json.
        if mistral_params is not None and prep.layout.is_draft_only and isinstance(
            out_config.get("text_config"), dict
        ):
            # Keep config.json flat for Mistral draft-only packs so MistralConfigParser
            # does not copy a stale dict `text_config` / `vision_config` onto Mistral5Config.
            out_config = dict(out_config["text_config"])
        (tmp_dir / "config.json").write_text(
            json.dumps(out_config, indent=2) + "\n",
            encoding="utf-8",
        )

        # Write completion sentinel LAST before atomic directory publish.
        sentinel = {
            "schema_version": PACKER_SCHEMA_VERSION,
            "fingerprint": prep.fingerprint,
            "architecture": prep.layout.arch_name,
            "shards": [p.name for p in prep.archive.shards],
            "rope_layout": rope_layout,
            "format_counts": format_counts,
            "base_weights_copied": len(prep.base_weight_slices),
            "tensors_written": writer.tensor_count,
            "total_weight_bytes": writer.total_bytes,
            "shard_sizes": writer.shard_sizes,
        }
        (tmp_dir / SENTINEL_FILENAME).write_text(
            json.dumps(sentinel, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        _publish_dir_atomically(
            tmp_dir,
            out_path,
            overwrite=overwrite,
            allow_unmarked_overwrite=allow_unmarked_overwrite,
        )
        return out_path
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def pack_gguf_to_modelopt(
    gguf_path: str | Path,
    base_model: str | Path,
    out_dir: str | Path,
    *,
    max_shard_bytes: int = 4_500_000_000,
    rope_layout: RopeLayoutMode = "auto",
    overwrite: bool = False,
) -> Path:
    """Convert a GGUF checkpoint into a ModelOpt ``block_quant`` directory.

    Performs full upfront validation (archive integrity, architecture match,
    required tensors, exact shapes, attention-bias rules, fused-group/MoE
    rules, embedding codecs, and required base weights) before writing any
    output bytes, then stages in a unique sibling temporary directory and
    publishes atomically.
    """
    max_shard_bytes = _validate_max_shard_bytes(max_shard_bytes)
    out_path = Path(out_dir).expanduser().absolute()
    if out_path.is_symlink():
        raise ValueError(f"Output path must not be a symlink: {out_path}")
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output directory already exists: {out_path} (pass overwrite=True to replace)"
        )
    prep = _prepare_pack_inputs(gguf_path, base_model, rope_layout=rope_layout)
    _reject_engram_pack(prep)
    return _write_prepared_checkpoint(
        out_path,
        prep,
        max_shard_bytes=max_shard_bytes,
        rope_layout=rope_layout,
        overwrite=overwrite,
    )


def _sentinel_matches(
    entry_dir: Path, expected_fingerprint: str, *, expect_quantized: bool = True
) -> bool:
    sentinel_path = entry_dir / SENTINEL_FILENAME
    config_path = entry_dir / "config.json"
    if (
        entry_dir.is_symlink()
        or not _has_real_sentinel(entry_dir)
        or config_path.is_symlink()
        or not config_path.is_file()
    ):
        return False
    try:
        data = json.loads(sentinel_path.read_text(encoding="utf-8"))
        cfg_data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict) or not isinstance(cfg_data, dict):
        return False
    has_qcfg = isinstance(cfg_data.get("quantization_config"), dict)
    if expect_quantized and not has_qcfg:
        return False
    if not expect_quantized and has_qcfg:
        return False
    if (
        data.get("schema_version") != PACKER_SCHEMA_VERSION
        or data.get("fingerprint") != expected_fingerprint
    ):
        return False
    shard_sizes = data.get("shard_sizes")
    if not isinstance(shard_sizes, dict) or not shard_sizes:
        return False
    entry_abs = entry_dir.absolute()
    for fname, expected_size in shard_sizes.items():
        if (
            not isinstance(fname, str)
            or not fname
            or not isinstance(expected_size, int)
            or expected_size <= 0
        ):
            return False
        rel = Path(fname)
        if rel.is_absolute() or ".." in rel.parts:
            return False
        spath = (entry_abs / rel).absolute()
        if (
            not spath.is_relative_to(entry_abs)
            or spath.is_symlink()
            or not spath.is_file()
            or not _is_within_base_scope(spath, entry_dir)
        ):
            return False
        try:
            if spath.stat().st_size != expected_size:
                return False
        except OSError:
            return False
    if any(fname.startswith("consolidated") for fname in shard_sizes):
        params_path = entry_dir / "params.json"
        if params_path.is_symlink() or not params_path.is_file():
            return False
    if len(shard_sizes) > 1:
        idx_path = entry_dir / "consolidated.safetensors.index.json"
        if not idx_path.is_file():
            idx_path = entry_dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            return False
        try:
            wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map")
            if not isinstance(wm, dict) or set(wm.values()) != set(shard_sizes):
                return False
        except (OSError, json.JSONDecodeError):
            return False
    return True


def resolve_or_pack_gguf(
    gguf_path: str | Path,
    base_model: str | Path,
    *,
    cache_dir: str | Path | None = None,
    max_shard_bytes: int = 4_500_000_000,
    rope_layout: RopeLayoutMode = "auto",
) -> Path:
    """Resolve a cached ModelOpt checkpoint for ``gguf_path``, packing on cache miss.

    Uses an exclusive ``fcntl.flock`` lock on ``<cache_root>/<fingerprint>.lock``
    so concurrent multi-rank launches serialize cleanly and reuse the same
    atomic cache directory without hashing GGUF shards twice.
    """
    max_shard_bytes = _validate_max_shard_bytes(max_shard_bytes)
    prep = _prepare_pack_inputs(gguf_path, base_model, rope_layout=rope_layout)
    _reject_engram_pack(prep)

    if cache_dir is not None:
        root = Path(cache_dir).expanduser().absolute()
    else:
        from ora_vllm.kernels.config import switches

        env_dir = switches.opt_str("ORA_GGUF_CACHE_DIR")
        root = (
            Path(env_dir).expanduser().absolute()
            if env_dir
            else (switches.cache_root().absolute() / "gguf_modelopt")
        )
    root.mkdir(parents=True, exist_ok=True)
    entry_dir = root / prep.fingerprint
    lock_path = root / f"{prep.fingerprint}.lock"

    with lock_path.open("a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            # Clean any leftover staging dirs from a prior SIGKILL/SIGSTOP crash.
            for stale in root.glob(f".{prep.fingerprint}.tmp.*"):
                if stale.is_dir() and not stale.is_symlink():
                    shutil.rmtree(stale, ignore_errors=True)
            expect_quantized = not (
                prep.layout.is_draft_only
                and not prep.quantized_layers
                and not prep.gguf_embeddings
            )
            if _sentinel_matches(entry_dir, prep.fingerprint, expect_quantized=expect_quantized):
                return entry_dir
            return _write_prepared_checkpoint(
                entry_dir,
                prep,
                max_shard_bytes=max_shard_bytes,
                rope_layout=rope_layout,
                overwrite=True,
                allow_unmarked_overwrite=True,
            )
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
