"""Streaming atomic ModelOpt ``block_quant`` safetensors writer and serving cache."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
from ora_vllm.plugin.gguf_pack.atomic_dir import (
    SENTINEL_FILENAME,
    _default_file_mode,
    _publish_dir_atomically,
    _sentinel_matches,
    _StreamingSafetensorsWriter,
    _validate_max_shard_bytes,
    _validate_out_path,
)
from ora_vllm.plugin.gguf_pack.base_model import (
    _BASE_SAFETENSORS_SINGLE_NAMES,
    _collect_base_asset_files,
    _load_base_config,
    _locate_base_weight_slices,
    _needed_base_shard_names,
    _read_safetensors_tensor_from_handle,
    _resolve_base_model_dir,
    _resolve_base_safetensors_source,
)
from ora_vllm.plugin.gguf_pack.reader import (
    PACKER_SCHEMA_VERSION,
    GgufArchive,
    _verify_open_shard_unchanged,
    fingerprint_gguf_inputs,
    iter_expert_slices,
    open_gguf_archive,
    read_tensor_bytes,
)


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


def _dequantize_block_tensor(raw_u8: torch.Tensor, rec: Any) -> torch.Tensor:
    """Dequantize a block-quantized GGUF ``uint8`` tensor to FP32 on CPU."""
    from ora_vllm.kernels.formats.schemas import BLOCK_QUANT_FORMATS

    key = rec.type_name.upper()
    shape = tuple(int(d) for d in rec.shape_hf)
    rows = math.prod(shape[:-1])
    k = shape[-1]
    fmt = BLOCK_QUANT_FORMATS[key]
    return fmt.dequantize({"blocks": raw_u8.contiguous()}, shape=(rows, k)).reshape(shape)


def _transform_fp_tensor(
    t: torch.Tensor, plan: TensorPlan
) -> torch.Tensor | list[tuple[str, torch.Tensor]]:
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
