"""Unified dense linear method for ``ora-vllm`` (exact-wire GGUF, exact-wire EXL3,
``Q8_0`` shared-wire + ``DecodeGemvQ8``, ``Q2_0`` upstream humming, and mixed-format
segmented fused linears).
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from vllm import envs
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    StackedColumnParallelLinear,
)
from vllm.model_executor.utils import set_weight_attrs

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.config import switches
from ora_vllm.kernels.exact_wire.dense_ws import resolve_dense_ws_install_mode
from ora_vllm.kernels.exact_wire.native import (
    encode_allow_scratch_mode,
    encode_fmt_id,
    encode_prefill_mode_id,
)
from ora_vllm.kernels.exact_wire.native import (
    ensure_ready as ensure_native_gguf_exact_ready,
)
from ora_vllm.kernels.exact_wire.native import is_ready as is_native_gguf_exact_ready
from ora_vllm.kernels.exact_wire.precompile import precompile_dense_layer
from ora_vllm.kernels.exact_wire.q8_gemv import (
    Q8_GEMV_MAX_M,
    choose_q8_gemv_plan,
    run_decode_gemv_q8,
)
from ora_vllm.kernels.formats.exl3 import (
    is_unit_weight_scale_tensor,
    pack_dense_exl3_exact_wire_from_checkpoint,
)
from ora_vllm.kernels.formats.gguf.exact_wire import (
    CHUNK_K,
    ROWS,
    pack_exact_from_blocks,
    prewarm_format_tables,
)
from ora_vllm.kernels.formats.schemas import (
    KQUANTS,
    pack_kquant_sidecar_to_exact_wire,
)
from ora_vllm.kernels.jit import get_stream_k_locks_numel
from ora_vllm.kernels.ops import (
    exl3_exact_gemm,
    exl3_exact_gemm_out,
    gguf_exact_gemm,
    gguf_exact_gemm_out,
)
from ora_vllm.kernels.ops.routes import (
    exact_wire_mma_sm_supported,
    exl3_exact_prefill_mode,
    gguf_exact_mma_sm_supported,
    gguf_exact_prefill_mode,
)
from ora_vllm.plugin import segments as seg_mod
from ora_vllm.plugin.recipe import (
    ExactWireExl3Spec,
    ExactWireGgufSpec,
    HummingBlockSpec,
    LayerSpec,
    UnquantizedSpec,
)

logger = logging.getLogger("ora_vllm.linear")


def _round_up(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple


def _kquant_sidecar_attrs(
    fmt_name: str, shape_n: int, shape_k: int
) -> dict[str, dict[str, Any]]:
    fmt = KQUANTS[fmt_name.upper()]
    nb = shape_k // 256
    ng = shape_k // fmt.group_size
    attrs: dict[str, dict[str, Any]] = {
        "qweight": {
            "shape": (shape_n, shape_k),
            "dtype": torch.int8 if fmt.symmetric else torch.uint8,
            "extra_attrs": {"output_dim": 0, "input_dim": 1},
        },
        "super_group_scale": {
            "shape": (shape_n, nb),
            "dtype": torch.float16,
            "extra_attrs": {"output_dim": 0, "input_dim": 1},
        },
        "group_scale_quant": {
            "shape": (shape_n, ng),
            "dtype": torch.int8 if fmt.symmetric else torch.uint8,
            "extra_attrs": {"output_dim": 0, "input_dim": 1},
        },
    }
    if not fmt.symmetric:
        attrs["super_group_zero"] = {
            "shape": (shape_n, nb),
            "dtype": torch.float16,
            "extra_attrs": {"output_dim": 0, "input_dim": 1},
        }
        attrs["group_zero_quant"] = {
            "shape": (shape_n, ng),
            "dtype": torch.uint8,
            "extra_attrs": {"output_dim": 0, "input_dim": 1},
        }
    return attrs


def _spec_tensor_attrs(
    spec: LayerSpec, shape_n: int, shape_k: int, params_dtype: torch.dtype
) -> dict[str, dict[str, Any]]:
    if isinstance(spec, ExactWireGgufSpec):
        if spec.source == "kquant_sidecar":
            return _kquant_sidecar_attrs(spec.fmt, shape_n, shape_k)
        return spec.schema.get_tensors_attrs(shape_n, shape_k, params_dtype)
    if isinstance(spec, ExactWireExl3Spec):
        return spec.spec.get_tensors_attrs(shape_n, shape_k, params_dtype)
    if isinstance(spec, HummingBlockSpec):
        return spec.schema.get_tensors_attrs(shape_n, shape_k, params_dtype)
    if isinstance(spec, UnquantizedSpec):
        return {
            "weight": {
                "shape": (shape_n, shape_k),
                "dtype": params_dtype,
                "extra_attrs": {"output_dim": 0, "input_dim": 1},
            }
        }
    raise ValueError(f"OraLinearMethod cannot handle spec {spec!r}")


@dataclasses.dataclass
class _Segment:
    slot: int
    name: str
    spec: LayerSpec
    shape_n: int
    shape_k: int
    shard_ids: tuple[str | int, ...]
    shard_offsets: dict[str | int, tuple[int, int]]  # shard_id -> (row_lo, row_size)
    raw_param_names: tuple[str, ...] = ()
    # Populated during process_weights_after_loading:
    prefill_mode: str = "bf16"
    exl3_prefill_mode: str = "fp32_accum"
    upstream_module: torch.nn.Module | None = None

    @property
    def is_exact_wire(self) -> bool:
        return isinstance(self.spec, (ExactWireGgufSpec, ExactWireExl3Spec))

    @property
    def supports_strided_outputs(self) -> bool:
        return isinstance(self.spec, (ExactWireGgufSpec, ExactWireExl3Spec))

    @property
    def decode_max_m(self) -> int:
        if isinstance(self.spec, (ExactWireGgufSpec, ExactWireExl3Spec)):
            return 8
        if isinstance(self.spec, HummingBlockSpec) and self.spec.block_format == "Q8_0":
            return Q8_GEMV_MAX_M if switches.on("ORA_Q8_GEMV") else 0
        return 0


def _merge_shard_specs(
    shard_ids: list[str | int],
    specs: list[LayerSpec],
    output_partition_sizes: list[int],
    shape_k: int,
    *,
    shared_exl3_groups: tuple[tuple[str | int, ...], ...] = (),
) -> list[_Segment]:
    """Coalesce adjacent shards sharing an identical non-EXL3 ``LayerSpec`` into one segment.

    EXL3 shards are coalesced only when explicitly known to share a single checkpoint tensor
    and ``qtip_su`` sign vector (e.g. ``in_proj_qkv`` shards ``(0, 1, 2)`` of ``in_proj_qkvz``).
    """
    segs: list[_Segment] = []
    for sid, sp, n_part in zip(shard_ids, specs, output_partition_sizes, strict=True):
        can_merge = False
        if segs and segs[-1].spec == sp:
            if not isinstance(sp, ExactWireExl3Spec):
                can_merge = True
            else:
                prev_sids = segs[-1].shard_ids
                can_merge = any(
                    sid in grp and all(ps in grp for ps in prev_sids)
                    for grp in shared_exl3_groups
                )
        if can_merge:
            prev = segs[-1]
            prev.shard_offsets[sid] = (prev.shape_n, int(n_part))
            prev.shard_ids = (*prev.shard_ids, sid)
            prev.shape_n += int(n_part)
        else:
            slot = len(segs)
            segs.append(
                _Segment(
                    slot=slot,
                    name=f"s{slot}",
                    spec=sp,
                    shape_n=int(n_part),
                    shape_k=int(shape_k),
                    shard_ids=(sid,),
                    shard_offsets={sid: (0, int(n_part))},
                )
            )
    return segs


def _layer_shard_ids(layer: torch.nn.Module, num_partitions: int) -> list[str | int]:
    if isinstance(layer, QKVParallelLinear):
        return ["q", "k", "v"][:num_partitions]
    if isinstance(layer, MergedColumnParallelLinear):
        return list(range(num_partitions))
    return [0]


class OraLinearMethod(LinearMethodBase):
    """Unified linear method for homogeneous and mixed-shard dense linears."""

    def __init__(
        self,
        shard_specs: list[tuple[str, LayerSpec]],
        *,
        prefix: str = "",
        track_completeness: bool = False,
        post_load_validator: Callable[[], None] | None = None,
        shared_exl3_groups: tuple[tuple[str | int, ...], ...] = (),
        expected_segment_shapes: dict[tuple[str | int, ...], tuple[int, int]] | None = None,
    ) -> None:
        if envs.VLLM_BATCH_INVARIANT and any(
            isinstance(sp, (ExactWireGgufSpec, ExactWireExl3Spec)) for _, sp in shard_specs
        ):
            raise ValueError(
                f"{prefix}: dense exact_wire does not serve VLLM_BATCH_INVARIANT=1"
            )
        self.prefix = prefix
        self.shard_specs = list(shard_specs)
        self.segments: list[_Segment] = []
        self._dispatch_param_names: list[str] = []
        self._segmented_key: str | None = None
        self._segment_params: list[torch.Tensor] = []
        self._params_dtype: torch.dtype = torch.bfloat16
        self._track_completeness: bool = bool(track_completeness)
        self._strict_tp_shapes: bool = bool(track_completeness)
        self._loaded_shards: set[tuple[int, str, str | int]] = set()
        self._post_load_validator = post_load_validator
        self._shared_exl3_groups: tuple[tuple[str | int, ...], ...] = tuple(shared_exl3_groups)
        self._expected_segment_shapes: dict[tuple[str | int, ...], tuple[int, int]] = dict(
            expected_segment_shapes or {}
        )
        self._is_draft_lm_head: bool = False
        self._processed: bool = False

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        self._params_dtype = params_dtype
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        from ora_vllm.plugin.embedding import _is_backbone_model

        self._is_draft_lm_head = isinstance(layer, ParallelLMHead) and not _is_backbone_model()
        shard_ids = _layer_shard_ids(layer, len(output_partition_sizes))
        specs = [sp for _, sp in self.shard_specs]
        if len(specs) == 1 and len(output_partition_sizes) > 1:
            specs = specs * len(output_partition_sizes)
        if len(specs) != len(output_partition_sizes):
            raise ValueError(
                f"{self.prefix}: {len(specs)} shard specs vs {len(output_partition_sizes)} partitions"
            )
        leaf = self.prefix.rsplit(".", 1)[-1]
        shared_exl3 = self._shared_exl3_groups
        if not shared_exl3 and leaf == "in_proj_qkvz" and len(output_partition_sizes) == 4:
            shared_exl3 = ((0, 1, 2),)
        self.segments = _merge_shard_specs(
            shard_ids,
            specs,
            output_partition_sizes,
            input_size_per_partition,
            shared_exl3_groups=shared_exl3,
        )
        self._loaded_shards.clear()
        is_row = isinstance(layer, RowParallelLinear)
        is_qkv = isinstance(layer, QKVParallelLinear)
        tp_size = _layer_weight_tp_size(layer)
        reps = max(1, int(getattr(layer, "num_kv_head_replicas", 1))) if is_qkv else 1
        if self._expected_segment_shapes:
            for seg in self.segments:
                exp_kn = self._expected_segment_shapes.get(seg.shard_ids)
                if exp_kn is None:
                    continue
                exp_k, exp_n = exp_kn
                if is_row:
                    model_global_n = seg.shape_n
                elif is_qkv:
                    model_global_n = sum(
                        int(seg.shard_offsets[sid][1])
                        * (max(1, tp_size // reps) if sid in ("k", "v") else tp_size)
                        for sid in seg.shard_ids
                    )
                else:
                    model_global_n = seg.shape_n * tp_size
                if (int(input_size), model_global_n) != (exp_k, exp_n):
                    raise ValueError(
                        f"{self.prefix}[shards={seg.shard_ids}]: checkpoint global shape "
                        f"(N={exp_n}, K={exp_k}) does not match layer global shape "
                        f"(N={model_global_n}, K={input_size})"
                    )
                if (
                    tp_size > 1
                    and len(seg.shard_ids) > 1
                    and isinstance(seg.spec, ExactWireExl3Spec)
                    and any(int(seg.shard_offsets[sid][1]) % ROWS != 0 for sid in seg.shard_ids)
                ):
                    part_w = [int(seg.shard_offsets[sid][1]) for sid in seg.shard_ids]
                    raise ValueError(
                        f"{self.prefix}: fused EXL3 segment {seg.shard_ids} at TP={tp_size} "
                        f"requires every local partition width % {ROWS} == 0, got {part_w}"
                    )
        for seg in self.segments:
            if isinstance(seg.spec, ExactWireExl3Spec) and (
                seg.shape_k % CHUNK_K != 0 or seg.shape_n % ROWS != 0
            ):
                raise ValueError(
                    f"{self.prefix}: EXL3 {seg.spec.fmt} requires local K % {CHUNK_K} == 0 and "
                    f"local N % {ROWS} == 0 after TP partitioning, got local (N={seg.shape_n}, K={seg.shape_k})"
                )
        if torch.cuda.is_available():
            sm = Arch.of(torch.cuda.current_device()).sm_version
            for seg in self.segments:
                if isinstance(seg.spec, ExactWireGgufSpec) and not gguf_exact_mma_sm_supported(sm):
                    raise ValueError(
                        f"{self.prefix}: dense GGUF exact_wire does not support sm_{sm} "
                        "(supported: SM80, SM86, SM89, SM90, SM120, SM121)"
                    )
                if isinstance(seg.spec, ExactWireExl3Spec) and not exact_wire_mma_sm_supported(sm):
                    raise ValueError(
                        f"{self.prefix}: dense EXL3 exact_wire does not support sm_{sm} "
                        "(supported: SM80, SM86, SM89, SM90, SM120, SM121)"
                    )
        layer.ora_segments = self.segments
        layer.input_size = input_size
        layer.output_size = output_size
        layer.input_size_per_partition = input_size_per_partition
        layer.output_partition_sizes = list(output_partition_sizes)
        layer.params_dtype = params_dtype

        is_single = len(self.segments) == 1
        loader = self._make_weight_loader(layer, input_size=input_size, output_size=output_size)
        all_names: set[str] = set()

        for seg in self.segments:
            attrs_map = _spec_tensor_attrs(
                seg.spec, seg.shape_n, seg.shape_k, params_dtype
            )
            seg.raw_param_names = tuple(attrs_map.keys())
            all_names.update(attrs_map.keys())
            for pname, meta in attrs_map.items():
                t = torch.empty(meta["shape"], dtype=meta["dtype"])
                p = Parameter(t, requires_grad=False)
                wa = dict(meta.get("extra_attrs", {}))
                wa.update(extra_weight_attrs)
                wa["weight_loader"] = loader
                wa["ora_param_name"] = pname
                set_weight_attrs(p, wa)
                attr_name = pname if is_single else f"{seg.name}_{pname}"
                setattr(layer, attr_name, p)

        # For multi-segment layers, expose zero-size dispatch parameters under checkpoint names
        # (weight, qweight, qtip_su, ...) so vLLM's model.load_weights finds them!
        if not is_single:
            self._dispatch_param_names = sorted(all_names)
            for pname in self._dispatch_param_names:
                p = Parameter(torch.empty(0, dtype=params_dtype), requires_grad=False)
                set_weight_attrs(p, {"weight_loader": loader, "ora_param_name": pname})
                setattr(layer, pname, p)
        if not hasattr(layer, "weight"):
            # Some vLLM model code inspects layer.weight.dtype / device even on Q6_K sidecars.
            # Give independently quantized draft ParallelLMHead a distinct 0-element shape (0, 1)
            # so stock eagle/utils.py:_should_share (torch.equal) never replaces an owned head.
            probe_shape = (0, 1) if self._is_draft_lm_head else (0,)
            p = Parameter(torch.empty(probe_shape, dtype=params_dtype), requires_grad=False)
            set_weight_attrs(p, {"weight_loader": loader, "ora_param_name": "weight"})
            layer.weight = p

    def _make_weight_loader(
        self, layer: torch.nn.Module, *, input_size: int, output_size: int
    ):
        is_row = isinstance(layer, RowParallelLinear)
        is_qkv = isinstance(layer, QKVParallelLinear)
        is_single = len(self.segments) == 1
        sid_to_seg: dict[str | int, _Segment] = {}
        for seg in self.segments:
            for sid in seg.shard_ids:
                sid_to_seg[sid] = seg

        def _load_one_shard(
            pname: str,
            loaded_weight: torch.Tensor,
            shard_id: str | int,
        ) -> None:
            if shard_id not in sid_to_seg:
                raise ValueError(
                    f"{self.prefix}: unexpected shard_id {shard_id!r} for {pname!r}"
                )
            seg = sid_to_seg[shard_id]
            target_attr = pname if is_single else f"{seg.name}_{pname}"
            target = getattr(layer, target_attr, None)
            if target is None:
                raise ValueError(
                    f"{self.prefix}: segment {seg.name} ({seg.spec}) has no parameter {pname!r}"
                )
            w = _preprocess_shard_tensor(seg.spec, pname, loaded_weight)
            row_lo, row_sz = seg.shard_offsets[shard_id]
            out_dim = getattr(target, "output_dim", None)
            in_dim = getattr(target, "input_dim", None)

            if out_dim is not None:
                # Scale row_lo/row_sz when output_dim is packed (EXL3 weight: cols = N * rate / 2)
                scale_num = int(target.data.shape[out_dim])
                scale_den = seg.shape_n
                local_lo = (row_lo * scale_num) // scale_den
                local_sz = (row_sz * scale_num) // scale_den
                w = _tp_slice_shard(
                    layer,
                    w,
                    dim=out_dim,
                    shard_size=local_sz,
                    is_qkv=is_qkv,
                    shard_id=shard_id,
                    strict_global=self._strict_tp_shapes,
                )
                dst = target.data.narrow(out_dim, local_lo, local_sz)
                if dst.shape != w.shape:
                    raise ValueError(
                        f"{self.prefix}.{pname}[shard={shard_id}]: "
                        f"expected {tuple(dst.shape)}, got {tuple(w.shape)}"
                    )
                if self._track_completeness and (seg.slot, pname, shard_id) in self._loaded_shards:
                    raise ValueError(
                        f"{self.prefix}: duplicate load for {pname!r} shard={shard_id!r}"
                    )
                dst.copy_(w)
            elif in_dim is not None:
                # E.g. qtip_su (1D along input_dim)
                w = _tp_slice_tensor(
                    layer,
                    target,
                    w,
                    is_row=is_row,
                    is_qkv=False,
                    shard_id=None,
                    strict_global=self._strict_tp_shapes,
                )
                if target.data.shape != w.shape:
                    raise ValueError(
                        f"{self.prefix}.{pname}[shard={shard_id}]: "
                        f"expected {tuple(target.data.shape)}, got {tuple(w.shape)}"
                    )
                if self._track_completeness and (seg.slot, pname, shard_id) in self._loaded_shards:
                    raise ValueError(
                        f"{self.prefix}: duplicate load for {pname!r} shard={shard_id!r}"
                    )
                target.data.copy_(w)
            else:
                if self._track_completeness and (seg.slot, pname, shard_id) in self._loaded_shards:
                    raise ValueError(
                        f"{self.prefix}: duplicate load for {pname!r} shard={shard_id!r}"
                    )
                target.data.copy_(w)
            if self._track_completeness:
                self._loaded_shards.add((seg.slot, pname, shard_id))

        def weight_loader(
            param: Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: str | int | tuple[str | int, ...] | None = None,
        ) -> None:
            pname = getattr(param, "ora_param_name", None)
            if pname is None:
                # Fallback by scanning layer parameter name
                for k, v in layer.named_parameters():
                    if v is param:
                        pname = k.split("_", 1)[1] if (not is_single and "_" in k) else k
                        break
            assert pname is not None

            # Whole-layer fused load (single segment or unsharded weight)
            if loaded_shard_id is None:
                if not is_single:
                    raise ValueError(
                        f"{self.prefix}: multi-segment layer received weight {pname!r} without shard_id"
                    )
                seg = self.segments[0]
                target = getattr(layer, pname)
                w = _preprocess_shard_tensor(seg.spec, pname, loaded_weight)
                tp_size = _layer_weight_tp_size(layer)
                out_dim = getattr(target, "output_dim", None)
                if tp_size > 1 and len(seg.shard_ids) > 1 and out_dim is not None:
                    # Split fused whole tensor by logical shard first, then TP-slice each shard
                    # (preserving per-projection layout and QKV KV-head replication).
                    part_sizes = [seg.shard_offsets[s][1] for s in seg.shard_ids]
                    if is_qkv:
                        reps = max(1, int(getattr(layer, "num_kv_head_replicas", 1)))
                        full_parts = [
                            (p * (tp_size // reps)) if s in ("k", "v") else (p * tp_size)
                            for s, p in zip(seg.shard_ids, part_sizes, strict=True)
                        ]
                    else:
                        full_parts = [p * tp_size for p in part_sizes]
                    total_full = sum(full_parts)
                    w_dim = int(w.shape[out_dim])
                    scale_num = int(target.data.shape[out_dim])
                    scale_den = seg.shape_n
                    if (total_full * scale_num) % scale_den != 0:
                        raise ValueError(
                            f"{self.prefix}.{pname}: incompatible fused output dim scaling "
                            f"(total_full={total_full}, scale={scale_num}/{scale_den})"
                        )
                    expected_w_dim = (total_full * scale_num) // scale_den
                    if w_dim != expected_w_dim:
                        raise ValueError(
                            f"{self.prefix}.{pname}: fused global dim {out_dim} is {w_dim}, "
                            f"expected {expected_w_dim} (tp_size={tp_size})"
                        )
                    cursor = 0
                    for s, fp in zip(seg.shard_ids, full_parts, strict=True):
                        slice_sz = (fp * scale_num) // scale_den
                        _load_one_shard(pname, w.narrow(out_dim, cursor, slice_sz), s)
                        cursor += slice_sz
                    return
                w = _tp_slice_tensor(
                    layer,
                    target,
                    w,
                    is_row=is_row,
                    is_qkv=False,
                    shard_id=None,
                    strict_global=self._strict_tp_shapes,
                )
                if target.data.shape != w.shape:
                    raise ValueError(
                        f"{self.prefix}.{pname}: expected {tuple(target.data.shape)}, got {tuple(w.shape)}"
                    )
                if self._track_completeness and any(
                    (seg.slot, pname, sid) in self._loaded_shards for sid in seg.shard_ids
                ):
                    raise ValueError(f"{self.prefix}: duplicate whole-layer load for {pname!r}")
                target.data.copy_(w)
                if self._track_completeness:
                    for sid in seg.shard_ids:
                        self._loaded_shards.add((seg.slot, pname, sid))
                return

            # Tuple shard_id (e.g. Qwen3.5/Qwen4 `in_proj_qkv` -> shard_id=(0, 1, 2))
            if isinstance(loaded_shard_id, tuple):
                sids = loaded_shard_id
                for s in sids:
                    if s not in sid_to_seg:
                        raise ValueError(
                            f"{self.prefix}: unexpected shard_id {s!r} in {sids!r} for {pname!r}"
                        )
                first_seg = sid_to_seg[sids[0]]
                first_target = getattr(layer, pname if is_single else f"{first_seg.name}_{pname}", None)
                out_dim = getattr(first_target, "output_dim", None) if first_target is not None else None
                if out_dim is not None:
                    part_sizes = [sid_to_seg[s].shard_offsets[s][1] for s in sids]
                    total_part = sum(part_sizes)
                    full_w = _preprocess_shard_tensor(first_seg.spec, pname, loaded_weight)
                    w_dim = int(full_w.shape[out_dim])
                    cursor = 0
                    for s, p_sz in zip(sids, part_sizes, strict=True):
                        slice_sz = (w_dim * p_sz) // total_part
                        _load_one_shard(pname, full_w.narrow(out_dim, cursor, slice_sz), s)
                        cursor += slice_sz
                else:
                    for s in sids:
                        _load_one_shard(pname, loaded_weight, s)
                return

            _load_one_shard(pname, loaded_weight, loaded_shard_id)

        return weight_loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self._processed:
            return
        if self._post_load_validator is not None:
            self._post_load_validator()
        if self._track_completeness:
            missing = [
                f"{seg.name}.{pname}[shard={sid}]"
                for seg in self.segments
                for pname in seg.raw_param_names
                for sid in seg.shard_ids
                if (seg.slot, pname, sid) not in self._loaded_shards
            ]
            if isinstance(layer, StackedColumnParallelLinear) and hasattr(
                layer, "loaded_shard_ids"
            ):
                bias = getattr(layer, "bias", None)
                if (
                    isinstance(bias, torch.Tensor)
                    and bias.numel() > 0
                    and "bias" not in layer.loaded_shard_ids
                ):
                    missing.append("bias")
                missing.extend(layer.pop_missing_shards())
            if missing:
                raise ValueError(
                    f"{self.prefix}: missing {len(missing)} required dense tensors before packing "
                    f"(first: {missing[:4]})"
                )
        from humming import dtypes
        from humming.layer import HummingMethod
        from humming.schema.humming import HummingInputSchema

        is_single = len(self.segments) == 1
        locks_numel = get_stream_k_locks_numel()
        has_exact_gguf = False
        precompile_fmts: set[str] = set()
        dev: torch.device | None = None

        for seg in self.segments:
            pfx = "" if is_single else f"{seg.name}_"
            raw: dict[str, torch.Tensor] = {}
            for pname in seg.raw_param_names:
                attr = f"{pfx}{pname}"
                p = getattr(layer, attr)
                raw[pname] = p.data
                if dev is None and p.is_cuda:
                    dev = p.device

            seg_dev = next((t.device for t in raw.values() if t.is_cuda), next(iter(raw.values())).device)
            if dev is None:
                dev = seg_dev

            if isinstance(seg.spec, ExactWireGgufSpec):
                has_exact_gguf = True
                if seg.shape_k % CHUNK_K != 0:
                    raise ValueError(
                        f"{self.prefix}: {seg.spec.fmt} requires K % {CHUNK_K} == 0, got K={seg.shape_k}"
                    )
                req_mode = gguf_exact_prefill_mode()
                if seg.spec.source == "kquant_sidecar":
                    wire, dscale = pack_kquant_sidecar_to_exact_wire(seg.spec.fmt, raw)
                else:
                    wire_n = _round_up(seg.shape_n, ROWS)
                    w_raw = raw["weight"].reshape(seg.shape_n, -1).contiguous()
                    if wire_n != seg.shape_n:
                        pad = torch.zeros(
                            (wire_n - seg.shape_n, w_raw.shape[1]),
                            dtype=w_raw.dtype,
                            device=w_raw.device,
                        )
                        w_raw = torch.cat([w_raw, pad], dim=0)
                    wire, dscale = pack_exact_from_blocks(w_raw, seg.spec.fmt, wire_n, seg.shape_k)
                seg.prefill_mode = resolve_dense_ws_install_mode(
                    req_mode, seg.spec.fmt, seg.shape_n, seg.shape_k, wire.device
                )
                for pname in seg.raw_param_names:
                    delattr(layer, f"{pfx}{pname}")
                setattr(layer, f"{pfx}ora_wire", Parameter(wire, requires_grad=False))
                if dscale is not None:
                    setattr(layer, f"{pfx}ora_dscale", Parameter(dscale, requires_grad=False))
                layer.register_buffer(
                    f"{pfx}ora_locks",
                    torch.zeros((locks_numel,), dtype=torch.int32, device=wire.device),
                )
                precompile_fmts.add(seg.spec.fmt)
                precompile_dense_layer(
                    _DensePrecompileMeta(
                        fmt=seg.spec.fmt,
                        shape_n=int(wire.shape[0]) * ROWS,
                        wire_n=int(wire.shape[0]) * ROWS,
                        valid_n=seg.shape_n,
                        shape_k=seg.shape_k,
                        prefill_mode=seg.prefill_mode,
                        has_bias=getattr(layer, "bias", None) is not None,
                    ),
                    wire.device,
                )

            elif isinstance(seg.spec, ExactWireExl3Spec):
                # Keep "auto" unresolved in the traced graph so VllmConfig's ora_param_set
                # compile-cache key stays consistent across GPUs; dense_exl3 resolves "auto" per device.
                seg.exl3_prefill_mode = exl3_exact_prefill_mode()
                ws_t = raw.get("weight_scale")
                if ws_t is not None and not is_unit_weight_scale_tensor(ws_t):
                    raise ValueError(
                        f"{self.prefix}: EXL3 {seg.spec.fmt} carries non-unit weight_scale "
                        f"(max_abs_err={(ws_t.float() - 1.0).abs().max().item():.4e})"
                    )
                wire, su, sv = pack_dense_exl3_exact_wire_from_checkpoint(
                    seg.spec.spec, raw, seg.shape_n, seg.shape_k
                )
                for pname in seg.raw_param_names:
                    delattr(layer, f"{pfx}{pname}")
                setattr(layer, f"{pfx}ora_wire", Parameter(wire, requires_grad=False))
                setattr(layer, f"{pfx}ora_su", Parameter(su, requires_grad=False))
                if sv is not None:
                    setattr(layer, f"{pfx}ora_sv", Parameter(sv, requires_grad=False))
                layer.register_buffer(
                    f"{pfx}ora_locks",
                    torch.zeros((locks_numel,), dtype=torch.int32, device=wire.device),
                )
                precompile_dense_layer(
                    _DensePrecompileMeta(
                        fmt=seg.spec.fmt,
                        shape_n=seg.shape_n,
                        wire_n=seg.shape_n,
                        valid_n=seg.shape_n,
                        shape_k=seg.shape_k,
                        prefill_mode="bf16",
                        has_bias=getattr(layer, "bias", None) is not None,
                        exl3_exact=seg.spec.fmt,
                        exl3_exact_prefill_mode=seg.exl3_prefill_mode,
                    ),
                    wire.device,
                )

            elif isinstance(seg.spec, HummingBlockSpec):
                h_ws, h_tensors = seg.spec.schema.convert_humming(
                    raw, [seg.shape_n], [seg.shape_k], self._params_dtype
                )
                a_dt = dtypes.bfloat16 if self._params_dtype == torch.bfloat16 else dtypes.float16
                in_s = HummingInputSchema(a_dtype=a_dt)
                sub = torch.nn.Module()
                sub.weight = Parameter(h_tensors["weight"], requires_grad=False)
                sub.weight_scale = Parameter(h_tensors["weight_scale"], requires_grad=False)
                if "zero_point" in h_tensors:
                    sub.zero_point = Parameter(h_tensors["zero_point"], requires_grad=False)
                sub.register_buffer(
                    "locks",
                    torch.zeros((locks_numel,), dtype=torch.int32, device=sub.weight.device),
                )
                HummingMethod.prepare_layer_meta(
                    sub,
                    shape_n=seg.shape_n,
                    shape_k=seg.shape_k,
                    weight_schema=h_ws,
                    input_schema=in_s,
                    torch_dtype=self._params_dtype,
                )
                HummingMethod.transform_humming_layer(sub)
                for pname in seg.raw_param_names:
                    delattr(layer, f"{pfx}{pname}")
                setattr(layer, f"{pfx}ora_humming", sub)
                seg.upstream_module = sub

            elif isinstance(seg.spec, UnquantizedSpec):
                pass

        # Clean up multi-segment dispatch placeholders (keep dummy `weight` for vLLM probes)
        for pname in self._dispatch_param_names:
            if pname != "weight" and hasattr(layer, pname):
                delattr(layer, pname)
        if not hasattr(layer, "weight"):
            # Expose a lightweight 0-element Parameter matching params_dtype/device for vLLM probes.
            # Preserve distinct (0, 1) probe shape on quantized draft ParallelLMHead (see create_weights).
            probe_shape = (0, 1) if self._is_draft_lm_head else (0,)
            layer.weight = Parameter(
                torch.empty(probe_shape, dtype=self._params_dtype, device=dev or "cpu"),
                requires_grad=False,
            )

        if precompile_fmts and dev is not None and dev.type == "cuda":
            prewarm_format_tables(tuple(sorted(precompile_fmts)), dev)
        if has_exact_gguf and dev is not None and dev.type == "cuda":
            ensure_native_gguf_exact_ready()

        # Register multi-segment layers AND single-segment Q8_0 layers under the opaque
        # ora_vllm::segmented_gemm custom op so torch.compile never freezes the M <= 8
        # decode GEMV branch at trace time.
        needs_opaque = len(self.segments) > 1 or (
            len(self.segments) == 1
            and isinstance(self.segments[0].spec, HummingBlockSpec)
            and self.segments[0].spec.block_format == "Q8_0"
        )
        if needs_opaque:
            self._segmented_key = seg_mod.register_layer(layer, self)
            self._segment_params = [
                p for n, p in layer.named_parameters() if n != "weight" and p.numel() > 0
            ]
        self._processed = True

    def forward_segment(
        self,
        layer: torch.nn.Module,
        flat_x: torch.Tensor,
        seg: _Segment,
        *,
        outputs: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        forked: bool = False,
    ) -> torch.Tensor:
        is_single = len(self.segments) == 1
        pfx = "" if is_single else f"{seg.name}_"

        if isinstance(seg.spec, ExactWireGgufSpec):
            wire = getattr(layer, f"{pfx}ora_wire")
            dscale = getattr(layer, f"{pfx}ora_dscale", None)
            locks = getattr(layer, f"{pfx}ora_locks")
            if is_native_gguf_exact_ready() and flat_x.is_cuda:
                fmt_id = encode_fmt_id(seg.spec.fmt)
                pm_id = encode_prefill_mode_id(seg.prefill_mode)
                sc_id = encode_allow_scratch_mode(None)
                if outputs is not None:
                    torch.ops.ora_vllm.launch_gguf_exact_dense.out(
                        flat_x,
                        wire,
                        dscale,
                        bias,
                        locks,
                        fmt_id,
                        pm_id,
                        sc_id,
                        seg.shape_n,
                        seg.slot,
                        outputs,
                    )
                    return outputs
                return torch.ops.ora_vllm.launch_gguf_exact_dense.default(
                    flat_x,
                    wire,
                    dscale,
                    bias,
                    locks,
                    fmt_id,
                    pm_id,
                    sc_id,
                    seg.shape_n,
                    seg.slot,
                )
            if outputs is not None:
                gguf_exact_gemm_out(
                    flat_x,
                    wire,
                    dscale,
                    outputs,
                    workspace_slot=seg.slot,
                    bias=bias,
                    fmt=seg.spec.fmt,
                    engine="mma",
                    valid_n=seg.shape_n,
                    prefill_mode=seg.prefill_mode,
                    locks=locks,
                )
                return outputs
            return gguf_exact_gemm(
                flat_x,
                wire,
                dscale,
                workspace_slot=seg.slot,
                bias=bias,
                fmt=seg.spec.fmt,
                engine="mma",
                valid_n=seg.shape_n,
                prefill_mode=seg.prefill_mode,
                locks=locks,
            )

        if isinstance(seg.spec, ExactWireExl3Spec):
            wire = getattr(layer, f"{pfx}ora_wire")
            su = getattr(layer, f"{pfx}ora_su")
            sv = getattr(layer, f"{pfx}ora_sv", None)
            locks = getattr(layer, f"{pfx}ora_locks")
            if outputs is not None:
                exl3_exact_gemm_out(
                    flat_x,
                    wire,
                    su,
                    sv,
                    outputs,
                    workspace_slot=seg.slot,
                    bias=bias,
                    fmt=seg.spec.fmt,
                    locks=locks,
                    prefill_mode=seg.exl3_prefill_mode,
                )
                return outputs
            return exl3_exact_gemm(
                flat_x,
                wire,
                su,
                sv,
                workspace_slot=seg.slot,
                bias=bias,
                fmt=seg.spec.fmt,
                locks=locks,
                prefill_mode=seg.exl3_prefill_mode,
            )

        if isinstance(seg.spec, HummingBlockSpec):
            from humming.layer import HummingMethod

            sub = seg.upstream_module or getattr(layer, f"{pfx}ora_humming")
            m = int(flat_x.shape[0])
            use_q8 = (
                seg.spec.block_format == "Q8_0"
                and switches.on("ORA_Q8_GEMV")
                and 1 <= m <= Q8_GEMV_MAX_M
                and seg.shape_n % 64 == 0
                and flat_x.is_cuda
                and flat_x.dtype == torch.bfloat16
                and sub.weight_scale.dtype == torch.bfloat16
            )
            carveout = None
            if use_q8:
                arch = Arch.of(flat_x.device)
                if choose_q8_gemv_plan(seg.shape_n, seg.shape_k, m, arch.sm_version, arch.num_sms) is None:
                    use_q8 = False
                else:
                    carveout = arch.ora_policy.q8_decode_gemv_carveout_percent
                    # On SM89, forked mixed QKV benefits from 32% carveout on Q8 GEMV
                    if forked and arch.sm_version == 89:
                        carveout = 32
            if use_q8:
                y = run_decode_gemv_q8(
                    flat_x,
                    sub.weight,
                    sub.weight_scale,
                    slot=seg.slot,
                    carveout_percent=carveout,
                    shape_n=seg.shape_n,
                )
            else:
                # Always pass contiguous activations to unmodified upstream HummingMethod
                y = HummingMethod.forward_layer(sub, flat_x)
            if bias is not None:
                y = y + bias
            return y

        if isinstance(seg.spec, UnquantizedSpec):
            w = getattr(layer, f"{pfx}weight")
            return F.linear(flat_x, w, bias)

        raise ValueError(f"Unsupported segment spec {seg.spec!r}")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._segmented_key is not None:
            return seg_mod.segmented_gemm(
                x.contiguous(),
                self._segment_params,
                self._segmented_key,
                bias,
            )
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        seg = self.segments[0]
        seg_bias = None if bias is None else bias.contiguous()
        y = self.forward_segment(layer, flat, seg, outputs=None, bias=seg_bias, forked=False)
        return y.reshape(*x.shape[:-1], seg.shape_n)


@dataclasses.dataclass(frozen=True)
class _DensePrecompileMeta:
    fmt: str
    shape_n: int
    wire_n: int
    valid_n: int
    shape_k: int
    prefill_mode: str
    has_bias: bool
    exl3_exact: str | None = None
    exl3_exact_prefill_mode: str | None = None
    gguf_exact: str = ""
    gguf_exact_engine: str = "mma"
    gguf_exact_prefill_mode: str | None = None
    gguf_exact_allow_scratch: bool | None = None
    pad_shape_n: int = 0

    def __post_init__(self) -> None:
        if self.exl3_exact is None:
            object.__setattr__(self, "gguf_exact", self.fmt)
            object.__setattr__(
                self,
                "gguf_exact_prefill_mode",
                self.prefill_mode if self.prefill_mode != "bf16" else None,
            )
            object.__setattr__(self, "pad_shape_n", self.wire_n - self.valid_n)


def _preprocess_shard_tensor(
    spec: LayerSpec, pname: str, tensor: torch.Tensor
) -> torch.Tensor:
    if isinstance(spec, (ExactWireGgufSpec, HummingBlockSpec)) and pname == "weight":
        if tensor.dtype != torch.uint8:
            raise ValueError(
                f"{spec}: expected uint8 superblock weight, got {tensor.dtype}"
            )
        if tensor.ndim == 3:
            return tensor.reshape(tensor.shape[0], -1).contiguous()
    if isinstance(spec, ExactWireExl3Spec) and pname == "weight_scale":
        if not is_unit_weight_scale_tensor(tensor):
            raise ValueError(
                f"{spec}: EXL3 {spec.fmt} carries non-unit weight_scale "
                f"(max_abs_err={(tensor.float() - 1.0).abs().max().item():.4e})"
            )
    return tensor.contiguous()


def _layer_weight_tp_size(layer: torch.nn.Module) -> int:
    """Return tensor-parallel shard count for a linear's weights (1 for ReplicatedLinear)."""
    if isinstance(layer, ReplicatedLinear):
        return 1
    return int(getattr(layer, "tp_size", 1))


def _tp_slice_shard(
    layer: torch.nn.Module,
    w: torch.Tensor,
    *,
    dim: int,
    shard_size: int,
    is_qkv: bool,
    shard_id: str | int,
    strict_global: bool = False,
) -> torch.Tensor:
    tp_size = _layer_weight_tp_size(layer)
    if tp_size <= 1:
        return w
    tp_rank = int(getattr(layer, "tp_rank", 0))
    if is_qkv and shard_id in ("k", "v"):
        reps = max(1, int(getattr(layer, "num_kv_head_replicas", 1)))
        effective_tp = max(1, tp_size // reps)
        tp_rank = tp_rank // reps
    else:
        effective_tp = tp_size
    expected_global = shard_size * effective_tp
    got_dim = int(w.shape[dim])
    if strict_global:
        if got_dim != expected_global:
            raise ValueError(
                f"{getattr(layer, 'prefix', '')}: TP global dim {dim} for shard {shard_id!r} is "
                f"{got_dim}, expected {expected_global} (effective_tp={effective_tp}, local={shard_size})"
            )
        if effective_tp <= 1:
            return w
    elif got_dim == shard_size:
        return w
    elif got_dim != expected_global:
        raise ValueError(
            f"{getattr(layer, 'prefix', '')}: TP global dim {dim} for shard {shard_id!r} is "
            f"{got_dim}, expected {expected_global} (effective_tp={effective_tp}, local={shard_size})"
        )
    return w.narrow(dim, tp_rank * shard_size, shard_size).contiguous()


def _tp_slice_tensor(
    layer: torch.nn.Module,
    target: Parameter,
    w: torch.Tensor,
    *,
    is_row: bool,
    is_qkv: bool,
    shard_id: str | int | None,
    strict_global: bool = False,
) -> torch.Tensor:
    del is_qkv, shard_id
    tp_size = _layer_weight_tp_size(layer)
    if tp_size <= 1:
        return w
    tp_rank = int(getattr(layer, "tp_rank", 0))
    dim = getattr(target, "input_dim", None) if is_row else getattr(target, "output_dim", None)
    if dim is None:
        return w
    shard_size = int(target.data.shape[dim])
    expected_global = shard_size * tp_size
    got_dim = int(w.shape[dim])
    if strict_global:
        if got_dim != expected_global:
            raise ValueError(
                f"{getattr(layer, 'prefix', '')}: TP global dim {dim} is {got_dim}, "
                f"expected {expected_global} (tp_size={tp_size}, local={shard_size})"
            )
    elif got_dim == shard_size:
        return w
    elif got_dim != expected_global:
        raise ValueError(
            f"{getattr(layer, 'prefix', '')}: TP global dim {dim} is {got_dim}, "
            f"expected {expected_global} (tp_size={tp_size}, local={shard_size})"
        )
    return w.narrow(dim, tp_rank * shard_size, shard_size).contiguous()
