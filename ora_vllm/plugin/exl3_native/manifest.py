"""Safetensors header manifest scanning and validation for native ExLlamaV3 checkpoints."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from humming import dtypes as h_dtypes
from vllm.config import get_current_vllm_config_or_none
from vllm.transformers_utils.config import get_safetensors_params_metadata

from ora_vllm.kernels.formats.exl3 import CHUNK_K, ROWS, SUPPORTED_K2S, TILE
from ora_vllm.kernels.formats.schemas import Exl3CheckpointSpec
from ora_vllm.plugin.recipe import MOE_W2_PROJS, MOE_W13_PROJS, ExactWireExl3Spec
from ora_vllm.plugin.safetensors_io import (
    _checked_base_shard_path,
    _read_safetensors_header,
)

logger = logging.getLogger("ora_vllm.exl3_native")

EXL3_MARKER_VALUES: dict[str, int] = {
    "mul1": 0x83DCD12D,
    "mcg": 0xCBAC1FED,
}

_MAX_INDEX_JSON_BYTES = 100 * 1024 * 1024  # 100 MiB safety bound for shard index JSON
_INT16_DTYPES = frozenset({"I16"})
_FP16_DTYPES = frozenset({"F16"})
_MARKER_INT_DTYPES = frozenset({"I8", "U8", "I16", "U16", "I32", "U32", "I64", "U64"})
_EXL3_ONLY_SUFFIXES = frozenset({"trellis", "suh", "svh", "mul1", "mcg"})
_EMBED_LEAVES = frozenset({"embed_tokens", "tok_embeddings", "wte", "word_embeddings"})
_BARE_MOE_SUFFIXES = frozenset({"gate_up_proj", "down_proj", "w13", "w2"})
_MOE_EXPERT_PROJS = frozenset((*MOE_W13_PROJS, *MOE_W2_PROJS))
_MOE_EXPERT_LEAF_RE = re.compile(rf"^(\d+)\.({'|'.join((*MOE_W13_PROJS, *MOE_W2_PROJS))})$")


def _norm_dtype(raw: Any) -> str:
    return str(raw).strip().upper()


def _norm_shape(raw: Any, key: str) -> tuple[int, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"EXL3 manifest: tensor {key!r} has non-list shape {raw!r}")
    out: list[int] = []
    for d in raw:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            raise ValueError(f"EXL3 manifest: tensor {key!r} has invalid shape dim {d!r}")
        out.append(int(d))
    return tuple(out)


def _is_embedding_prefix(prefix: str) -> bool:
    leaf = prefix.rsplit(".", 1)[-1]
    return leaf in _EMBED_LEAVES or ".embed_tokens" in prefix


def _is_lm_head_prefix(prefix: str) -> bool:
    return prefix in ("lm_head", "output") or prefix.endswith(".lm_head")


def _b_dtype_for_k2(k2: int) -> tuple[Any, bool]:
    bits = k2 // 2
    half_rate = (k2 & 1) == 1
    b_dtype = getattr(h_dtypes, f"uint{bits}", None)
    if b_dtype is None:
        raise ValueError(f"Unsupported EXL3 bitrate k2={k2}")
    return b_dtype, half_rate


@dataclasses.dataclass(frozen=True)
class NativeExl3TensorSpec:
    """Validated metadata for one native ExLlamaV3 quantized linear/expert tensor group."""

    prefix: str
    k2: int
    codebook: str
    shape_k: int
    shape_n: int
    marker: str | None = None

    @property
    def rate(self) -> float:
        return self.k2 / 2.0

    @property
    def format_label(self) -> str:
        r = self.rate
        r_str = str(int(r)) if float(r).is_integer() else f"{r:g}"
        return f"K{r_str}:{self.codebook}"

    def to_checkpoint_spec(self) -> Exl3CheckpointSpec:
        b_dtype, half_rate = _b_dtype_for_k2(self.k2)
        return Exl3CheckpointSpec(
            b_dtype=b_dtype,
            qtip_codebook=self.codebook,
            qtip_hadamard_block=ROWS,
            qtip_output_hadamard=True,
            qtip_half_rate=half_rate,
            storage_layout="native_trellis",
        )

    def to_layer_spec(self) -> ExactWireExl3Spec:
        return ExactWireExl3Spec(spec=self.to_checkpoint_spec())

    def to_bucket_format_entry(self) -> dict[str, Any]:
        b_dtype, half_rate = _b_dtype_for_k2(self.k2)
        return {
            "use_qtip_trellis": True,
            "b_dtype": f"uint{b_dtype.num_bits}",
            "qtip_codebook": self.codebook,
            "qtip_hadamard_block": ROWS,
            "qtip_output_hadamard": True,
            "qtip_half_rate": half_rate,
            "storage_layout": "native_trellis",
        }


def _active_load_format() -> str:
    vcfg = get_current_vllm_config_or_none()
    lc = getattr(vcfg, "load_config", None) if vcfg is not None else None
    raw = getattr(lc, "load_format", None)
    return str(raw).strip().lower() if raw else "auto"


def _read_local_safetensors_metadata_strict(
    model_path: Path, *, load_format: str | None = None
) -> dict[str, dict[str, Any]]:
    """Read local safetensors headers with bounded header reads, shard-scope checks,
    stock vLLM ``consolidated*.safetensors`` precedence, and duplicate-key rejection."""
    if model_path.is_file():
        if model_path.suffix != ".safetensors":
            raise ValueError(f"Expected a .safetensors file or checkpoint directory, got {model_path}")
        _, raw, _ = _read_safetensors_header(model_path)
        return {k: v for k, v in raw.items() if k != "__metadata__" and isinstance(v, dict)}

    if not model_path.is_dir():
        raise ValueError(f"Checkpoint path does not exist: {model_path}")

    eff_format = (load_format or _active_load_format()).strip().lower()
    consolidated_candidates = sorted(model_path.glob("consolidated*.safetensors"))
    use_mistral = eff_format == "mistral" or (eff_format == "auto" and bool(consolidated_candidates))

    if use_mistral:
        index_name = "consolidated.safetensors.index.json"
        glob_pat = "consolidated*.safetensors"
    else:
        index_name = "model.safetensors.index.json"
        glob_pat = "*.safetensors"

    index_file = _checked_base_shard_path(model_path, index_name)
    expected_keys_by_shard: dict[Path, set[str]] | None = None
    if index_file.is_file():
        idx_size = index_file.stat().st_size
        if idx_size <= 0 or idx_size > _MAX_INDEX_JSON_BYTES:
            raise ValueError(f"{index_file}: invalid index file size {idx_size}")
        idx = json.loads(index_file.read_text(encoding="utf-8"))
        wmap = idx.get("weight_map") if isinstance(idx, dict) else None
        if not isinstance(wmap, dict) or not wmap:
            raise ValueError(f"{index_file}: invalid or empty weight_map")
        expected_keys_by_shard = {}
        shard_paths_set: set[Path] = set()
        for tname, rel in wmap.items():
            if not isinstance(tname, str) or not isinstance(rel, str):
                raise ValueError(f"{index_file}: malformed weight_map entry {tname!r}: {rel!r}")
            sp = _checked_base_shard_path(model_path, rel)
            if not sp.is_file():
                raise ValueError(
                    f"{index_file}: referenced shard {rel!r} is missing from {model_path}"
                )
            shard_paths_set.add(sp)
            expected_keys_by_shard.setdefault(sp, set()).add(tname)
        shard_paths = sorted(shard_paths_set)
    else:
        raw_shards = sorted(model_path.glob(glob_pat))
        shard_paths = [_checked_base_shard_path(model_path, p.name) for p in raw_shards]
        shard_paths = [p for p in shard_paths if p.is_file()]
        if not shard_paths:
            raise ValueError(f"No {glob_pat!r} files found in {model_path}")

    merged: dict[str, dict[str, Any]] = {}
    seen_in: dict[str, str] = {}
    for sp in shard_paths:
        _, raw, _ = _read_safetensors_header(sp)
        shard_keys: set[str] = set()
        for k, v in raw.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            if k in seen_in:
                raise ValueError(
                    f"Duplicate safetensors key {k!r} found in both {seen_in[k]} and {sp.name}"
                )
            seen_in[k] = sp.name
            merged[k] = v
            shard_keys.add(k)
        if expected_keys_by_shard is not None:
            missing_in_shard = sorted(expected_keys_by_shard[sp] - shard_keys)
            if missing_in_shard:
                raise ValueError(
                    f"{sp.name}: missing {len(missing_in_shard)} keys declared in "
                    f"{index_name} (first: {missing_in_shard[:4]})"
                )
    return merged


@dataclasses.dataclass(frozen=True)
class NativeExl3Manifest:
    """Immutable, fail-closed manifest of all native EXL3 and plain weights/biases in a checkpoint."""

    tensors: Mapping[str, NativeExl3TensorSpec]
    digest: str
    plain_weights: frozenset[str] = frozenset()
    plain_biases: frozenset[str] = frozenset()
    plain_bare_keys: frozenset[str] = frozenset()

    @classmethod
    def from_safetensors_metadata(
        cls, params_metadata: Mapping[str, Mapping[str, Any]]
    ) -> "NativeExl3Manifest":
        if not params_metadata:
            raise ValueError("EXL3 checkpoint has empty safetensors metadata")

        by_prefix: dict[str, dict[str, Mapping[str, Any]]] = {}
        plain_bare: set[str] = set()
        for key, info in params_metadata.items():
            if key == "__metadata__" or not isinstance(info, Mapping):
                continue
            prefix, sep, suffix = key.rpartition(".")
            if not sep:
                continue
            by_prefix.setdefault(prefix, {})[suffix] = info
            if suffix in _BARE_MOE_SUFFIXES:
                plain_bare.add(key)

        exl3_prefixes = sorted(p for p, subs in by_prefix.items() if "trellis" in subs)
        if not exl3_prefixes:
            raise ValueError("No EXL3 '.trellis' tensors found in checkpoint safetensors metadata")

        plain_weights_set: set[str] = set()
        plain_biases_set: set[str] = set()
        # Reject stray EXL3-specific suffixes on prefixes that lack a .trellis tensor.
        for pfx, subs in sorted(by_prefix.items()):
            if "bias" in subs:
                plain_biases_set.add(pfx)
            if "trellis" in subs:
                continue
            stray = sorted(_EXL3_ONLY_SUFFIXES.intersection(subs.keys()))
            if stray:
                raise ValueError(
                    f"{pfx}: found EXL3 metadata suffix(es) {stray} without matching '.trellis' tensor"
                )
            if "weight" in subs:
                plain_weights_set.add(pfx)

        parsed: dict[str, NativeExl3TensorSpec] = {}
        hasher = hashlib.sha256()

        for pfx in exl3_prefixes:
            subs = by_prefix[pfx]
            if "weight" in subs:
                raise ValueError(
                    f"{pfx}: conflicting '.weight' and '.trellis' tensors present on the same prefix"
                )
            if "su" in subs or "sv" in subs:
                raise ValueError(
                    f"{pfx}: legacy packed '.su'/'.sv' sign vectors are not supported; "
                    "expected float16 '.suh' and '.svh'"
                )
            if _is_embedding_prefix(pfx):
                raise ValueError(
                    f"{pfx}: quantized EXL3 token embeddings ('.trellis') are not supported"
                )

            tr_info = subs["trellis"]
            tr_dt = _norm_dtype(tr_info.get("dtype", ""))
            if tr_dt not in _INT16_DTYPES:
                raise ValueError(
                    f"{pfx}.trellis: expected int16 dtype, got {tr_info.get('dtype')!r}"
                )
            tr_shape = _norm_shape(tr_info.get("shape"), f"{pfx}.trellis")
            if len(tr_shape) != 3 or any(d <= 0 for d in tr_shape):
                raise ValueError(
                    f"{pfx}.trellis: expected positive 3D shape (K//16, N//16, 8*k2), got {tr_shape}"
                )
            k16, n16, w16 = tr_shape
            if w16 % 8 != 0 or (w16 // 8) not in SUPPORTED_K2S:
                raise ValueError(
                    f"{pfx}.trellis: unsupported last dim {w16} (expected 8*k2 for k2 in {SUPPORTED_K2S})"
                )
            k2 = w16 // 8
            shape_k = k16 * TILE
            shape_n = n16 * TILE
            if shape_k % CHUNK_K != 0 or shape_n % ROWS != 0:
                raise ValueError(
                    f"{pfx}.trellis: EXL3 exact_wire requires K % {CHUNK_K} == 0 and N % {ROWS} == 0, "
                    f"got (N={shape_n}, K={shape_k})"
                )

            for sname, exp_len in (("suh", shape_k), ("svh", shape_n)):
                if sname not in subs:
                    raise ValueError(f"{pfx}: missing required EXL3 Hadamard scale '.{sname}'")
                s_info = subs[sname]
                s_dt = _norm_dtype(s_info.get("dtype", ""))
                if s_dt not in _FP16_DTYPES:
                    raise ValueError(
                        f"{pfx}.{sname}: expected float16 dtype, got {s_info.get('dtype')!r}"
                    )
                s_shape = _norm_shape(s_info.get("shape"), f"{pfx}.{sname}")
                if s_shape != (exp_len,):
                    raise ValueError(
                        f"{pfx}.{sname}: expected shape ({exp_len},), got {s_shape}"
                    )

            has_mul1 = "mul1" in subs
            has_mcg = "mcg" in subs
            if has_mul1 and has_mcg:
                raise ValueError(f"{pfx}: conflicting '.mul1' and '.mcg' codebook markers")
            if has_mul1:
                marker: str | None = "mul1"
                codebook = "mul1"
            elif has_mcg:
                marker = "mcg"
                codebook = "mcg"
            else:
                marker = None
                codebook = "3inst"

            if marker is not None:
                m_info = subs[marker]
                m_dt = _norm_dtype(m_info.get("dtype", ""))
                if m_dt not in _MARKER_INT_DTYPES:
                    raise ValueError(
                        f"{pfx}.{marker}: expected integer scalar marker dtype, got {m_info.get('dtype')!r}"
                    )
                m_shape = _norm_shape(m_info.get("shape"), f"{pfx}.{marker}")
                if math.prod(m_shape) != 1:
                    raise ValueError(
                        f"{pfx}.{marker}: expected 1-element scalar marker, got shape {m_shape}"
                    )

            if (k2 & 1) and codebook != "mul1":
                raise ValueError(
                    f"{pfx}: fractional EXL3 rate {k2 / 2:g} requires '.mul1' codebook marker "
                    f"(resolved codebook={codebook!r})"
                )

            spec = NativeExl3TensorSpec(
                prefix=pfx,
                k2=k2,
                codebook=codebook,
                shape_k=shape_k,
                shape_n=shape_n,
                marker=marker,
            )
            parsed[pfx] = spec
            hasher.update(
                f"exl3|{pfx}|{k2}|{codebook}|{shape_k}|{shape_n}|{marker or ''}\n".encode("utf-8")
            )

        for pfx in sorted(plain_weights_set):
            hasher.update(f"plain|{pfx}\n".encode("utf-8"))
        for pfx in sorted(plain_biases_set):
            hasher.update(f"bias|{pfx}\n".encode("utf-8"))
        for bkey in sorted(plain_bare):
            hasher.update(f"bare|{bkey}\n".encode("utf-8"))

        return cls(
            tensors=parsed,
            digest=hasher.hexdigest(),
            plain_weights=frozenset(plain_weights_set),
            plain_biases=frozenset(plain_biases_set),
            plain_bare_keys=frozenset(plain_bare),
        )

    @classmethod
    def from_model(
        cls,
        model_name: str,
        *,
        revision: str | None = None,
        load_format: str | None = None,
    ) -> "NativeExl3Manifest":
        model_path = Path(model_name)
        if model_path.exists():
            meta = _read_local_safetensors_metadata_strict(model_path, load_format=load_format)
        else:
            meta = get_safetensors_params_metadata(model_name, revision=revision)
        if not meta:
            raise ValueError(
                f"Failed to read safetensors metadata for EXL3 checkpoint {model_name!r}"
            )
        return cls.from_safetensors_metadata(meta)
