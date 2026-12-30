"""Uniform and mixed-(w13, w2) exact_wire GGUF and EXL3 FusedMoE method."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from torch.nn.parameter import Parameter
from vllm import envs
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.utils import set_weight_attrs

from ora_vllm.kernels.exact_wire.common import MAX_ROUTE_EXPERTS
from ora_vllm.kernels.exact_wire.moe import (
    Exl3ExactMoeExperts,
    GgufExactMoeExperts,
)
from ora_vllm.kernels.exact_wire.precompile import precompile_moe_layer
from ora_vllm.kernels.formats.exl3 import (
    pack_moe_exl3_exact_wire_from_checkpoint,
    verify_shared_su_gate_up,
)
from ora_vllm.kernels.formats.gguf.exact_wire import (
    CHUNK_K,
    pack_moe_exact_wire_from_checkpoint,
)
from ora_vllm.kernels.formats.schemas import (
    Exl3CheckpointSpec,
    ModeloptBlockQuantWeightSchema,
)
from ora_vllm.kernels.ops.routes import exact_wire_mma_sm_supported
from ora_vllm.plugin.moe.budget import (
    MoeVramBudget,
    load_hot_expert_profile,
    moe_cpu_staging_enabled,
)
from ora_vllm.plugin.moe.common import (
    _FLOAT_DTYPES,
    _alloc_raw_moe_param,
    _current_arch,
    _ora_moe_activation_name,
    _schema_of,
    logger,
)
from ora_vllm.plugin.moe.workspace import (
    _estimate_max_moe_workspace_bytes,
    _moe_sublayer_wire_and_meta_bytes,
    borrow_exact_wire_workspace,
    exact_wire_workspace_nbytes,
)
from ora_vllm.plugin.recipe import ExactWireExl3Spec, ExactWireGgufSpec, LayerSpec
from ora_vllm.plugin.uva import (
    PackedMoeWire,
    contributing_moe_wire_keys,
    effective_load_device,
    pack_moe_exact_wire_chunked,
    resolve_moe_wire_offload,
    uva_available,
    uva_wire_summary,
)


class ExactWireExpertsModular(mk.FusedMoEExpertsModular):
    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        layer: torch.nn.Module,
    ) -> None:
        super().__init__(moe_config, quant_config)
        self.experts = layer.exact_wire_experts
        self.is_exl3 = isinstance(self.experts, Exl3ExactMoeExperts)
        self.topk = int(moe_config.experts_per_token)

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        arch = _current_arch()
        return arch is not None and exact_wire_mma_sm_supported(arch.sm_version)

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return _ora_moe_activation_name(activation) is not None

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return moe_parallel_config.ep_size == 1

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def moe_problem_size(self, a1, w1, w2, topk_ids) -> tuple[int, int, int, int, int]:
        e = self.experts
        return e.num_experts, int(a1.size(0)), e.inter, e.hidden, int(topk_ids.size(1))

    def workspace_shapes(
        self, M, N, K, topk, global_num_experts, local_num_experts, expert_tokens_meta, activation
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        scratch, _ = exact_wire_workspace_nbytes(
            self.experts, m=int(M), topk=int(topk), is_exl3=self.is_exl3
        )
        elem = self.moe_config.in_dtype.itemsize
        return (0,), (-(-scratch // elem),), (int(M), int(K))

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ) -> None:
        if apply_router_weight_on_input:
            raise NotImplementedError("exact_wire MoE does not support apply_router_weight_on_input")
        m = int(hidden_states.size(0))
        if m == 0:
            return
        ws = borrow_exact_wire_workspace(
            self.experts, m=m, topk=self.topk, is_exl3=self.is_exl3, workspace2=workspace2
        )
        self.experts(
            hidden_states,
            topk_ids.to(torch.int32).contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            outputs=output,
            workspace=ws,
        )


class OraExactWireMoEMethod(FusedMoEMethodBase):
    """Exact-wire MoE method for uniform or mixed-(w13, w2) GGUF and EXL3 experts."""

    supports_fused_w13_plane: bool = True
    requires_device_loading: bool = False

    def __init__(
        self,
        sublayer_specs: dict[str, LayerSpec],
        moe: FusedMoEConfig,
        *,
        prefix: str = "",
        moe_vram_budget: MoeVramBudget | None = None,
        track_completeness: bool = False,
        post_load_validator: Callable[[], None] | None = None,
    ) -> None:
        if envs.VLLM_BATCH_INVARIANT:
            raise ValueError(f"{prefix}: exact_wire MoE does not serve VLLM_BATCH_INVARIANT=1")
        parallel = moe.moe_parallel_config
        if (
            parallel.ep_size != 1
            or parallel.dp_size != 1
            or getattr(parallel, "pcp_size", 1) != 1
        ):
            raise ValueError(
                f"{prefix}: exact_wire MoE requires EP=1, DP=1, PCP=1 "
                f"(got ep_size={parallel.ep_size}, dp_size={parallel.dp_size}, "
                f"pcp_size={getattr(parallel, 'pcp_size', 1)})"
            )
        act_name = _ora_moe_activation_name(moe.activation)
        if moe.has_bias or act_name is None:
            raise ValueError(
                f"{prefix}: exact_wire MoE requires bias-free SiLU or CLAMPED_RELU2_NO_MUL experts "
                f"(got has_bias={moe.has_bias}, activation={moe.activation})"
            )
        super().__init__(moe)
        self.prefix = prefix
        self.activation_name = act_name
        self.is_gated = act_name == "silu"
        self.sublayer_specs = dict(sublayer_specs)
        s13, s2 = sublayer_specs["w13"], sublayer_specs["w2"]
        if isinstance(s13, ExactWireGgufSpec) and isinstance(s2, ExactWireGgufSpec):
            self.family = "gguf"
            self.fmt_13, self.fmt_2 = s13.fmt, s2.fmt
            if moe.in_dtype != torch.bfloat16:
                raise ValueError(f"{prefix}: GGUF exact_wire MoE requires bf16, got {moe.in_dtype}")
        elif isinstance(s13, ExactWireExl3Spec) and isinstance(s2, ExactWireExl3Spec):
            self.family = "exl3"
            self.fmt_13, self.fmt_2 = s13.fmt, s2.fmt
            if moe.in_dtype not in (torch.float16, torch.bfloat16):
                raise ValueError(f"{prefix}: EXL3 exact_wire MoE requires fp16/bf16, got {moe.in_dtype}")
        else:
            raise ValueError(f"{prefix}: mismatched MoE sublayer specs w13={s13!r}, w2={s2!r}")
        self.schemas = {"w13": _schema_of(s13), "w2": _schema_of(s2)}
        self.moe_vram_budget = (
            moe_vram_budget if moe_vram_budget is not None else MoeVramBudget.for_current_engine()
        )
        from ora_vllm.plugin.embedding import _is_backbone_model

        self._budget_consumer: str = "backbone" if _is_backbone_model() else "draft"
        self.moe_kernel: mk.FusedMoEKernel | None = None
        self._track_completeness: bool = bool(track_completeness)
        self._loaded_moe_shards: set[tuple[str, str, int, str]] = set()
        self._post_load_validator = post_load_validator
        self._processed = False

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        arch = _current_arch()
        if (
            arch is None
            or not exact_wire_mma_sm_supported(arch.sm_version)
            or not (1 <= num_experts <= MAX_ROUTE_EXPERTS)
            or hidden_size % CHUNK_K != 0
            or intermediate_size_per_partition % CHUNK_K != 0
        ):
            raise ValueError(
                f"{self.prefix}: exact_wire MoE requires SM80..SM121 (excluding SM10x/SM11x), "
                f"1..{MAX_ROUTE_EXPERTS} experts, and H/I multiples of {CHUNK_K} "
                f"(got sm={None if arch is None else arch.sm_version}, E={num_experts}, H={hidden_size}, I={intermediate_size_per_partition})"
            )
        layer.num_experts = num_experts
        layer.hidden_size = hidden_size
        layer.intermediate_size_per_partition = intermediate_size_per_partition
        layer.params_dtype = params_dtype
        base_loader = extra_weight_attrs.pop("weight_loader")
        wrapped_loader = self._wrap_loader(layer, base_loader)

        layer.ora_sublayer_configs = {}
        self._loaded_moe_shards.clear()
        w13_shape_n = (
            2 * intermediate_size_per_partition if self.is_gated else intermediate_size_per_partition
        )
        probe_dev = torch.empty(0, dtype=params_dtype).device
        direct_uva = (
            (self.moe_vram_budget is not None or moe_cpu_staging_enabled())
            and probe_dev.type == "cuda"
            and uva_available()
        )
        layer_meta_bytes = 0
        layer_staged_bytes = 0
        layer_packed_wire_bytes = 0
        for sub, (shape_n, shape_k) in (
            ("w13", (w13_shape_n, hidden_size)),
            ("w2", (hidden_size, intermediate_size_per_partition)),
        ):
            schema = self.schemas[sub]
            sub_bpe, sub_meta = _moe_sublayer_wire_and_meta_bytes(
                self.family, schema, shape_n, shape_k, num_experts
            )
            layer_meta_bytes += sub_meta
            layer_packed_wire_bytes += num_experts * sub_bpe
            attrs = schema.get_tensors_attrs(
                shape_n=shape_n,
                shape_k=shape_k,
                param_dtype=params_dtype,
                num_experts=num_experts,
                has_bias=False,
            )
            layer.ora_sublayer_configs[sub] = {
                "shape_n": shape_n,
                "shape_k": shape_k,
                "tensors_attrs": attrs,
            }
            for pname, meta in attrs.items():
                if direct_uva and pname == "weight":
                    layer_staged_bytes += int(math.prod(meta["shape"]) * meta["dtype"].itemsize)
                p = _alloc_raw_moe_param(meta, direct_uva=direct_uva, pname=pname)
                wa = dict(meta.get("extra_attrs", {}))
                if "scale_type" in wa:
                    wa["quant_method"] = wa["scale_type"]
                wa.update(extra_weight_attrs)
                wa["weight_loader"] = wrapped_loader
                wa["param_name"] = pname
                set_weight_attrs(p, wa)
                setattr(layer, f"{sub}_{pname}", p)
        if self.moe_vram_budget is not None:
            self.moe_vram_budget.begin_consumer(self._budget_consumer)
            ws_est = _estimate_max_moe_workspace_bytes(
                family=self.family,
                hidden=hidden_size,
                inter=intermediate_size_per_partition,
                topk=int(self.moe.experts_per_token),
                num_experts=num_experts,
                act_dtype=self.moe.in_dtype,
                activation=self.activation_name,
            )
            self.moe_vram_budget.register_layer_requirements(
                meta_bytes=layer_meta_bytes,
                max_workspace_bytes=ws_est,
                staged_host_bytes=layer_staged_bytes,
                packed_uva_bytes=layer_packed_wire_bytes,
            )

    def _wrap_loader(self, layer: torch.nn.Module, base_loader):
        tp_size = int(getattr(self.moe, "tp_size", 1))
        tp_rank = int(getattr(self.moe, "tp_rank", 0))
        loaded_qtip_su: dict[int, set[str]] = {}

        def _record_loaded(sub: str, pname: str, loc: int, sids: tuple[str, ...], weight_name: str) -> None:
            if not self._track_completeness:
                return
            for sid in sids:
                key = (sub, pname, loc, sid)
                if key in self._loaded_moe_shards:
                    raise ValueError(f"{self.prefix}: duplicate MoE tensor load for {weight_name!r}")
                self._loaded_moe_shards.add(key)

        def new_loader(
            param: Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int | None = None,
            return_success: bool = False,
            allow_full_load: bool = False,
        ):
            pname = getattr(param, "param_name", None)
            sub = "w2" if shard_id == "w2" else "w13"
            schema = self.schemas[sub]

            if pname == "weight" and loaded_weight.dtype in _FLOAT_DTYPES:
                raise ValueError(
                    f"{weight_name}: exact_wire MoE rejects unquantized float weight ({loaded_weight.dtype})"
                )
            if loaded_weight.dtype != param.dtype:
                raise ValueError(
                    f"{weight_name}: dtype mismatch for {pname!r}: expected {param.dtype}, got {loaded_weight.dtype}"
                )

            # Full stacked 3D/4D ModelOpt tensor across all experts
            if (
                allow_full_load
                and expert_id is None
                and isinstance(schema, ModeloptBlockQuantWeightSchema)
                and pname == "weight"
            ):
                w = schema.process_loaded_weight(loaded_weight, pname, is_stacked_moe=True)
                if w.shape != param.data.shape and tp_size > 1:
                    if shard_id == "w13":
                        if self.is_gated:
                            # Slice gate half and up half per TP rank
                            half = w.shape[1] // 2
                            local_half = param.data.shape[1] // 2
                            g = w[:, tp_rank * local_half : (tp_rank + 1) * local_half, :]
                            u = w[:, half + tp_rank * local_half : half + (tp_rank + 1) * local_half, :]
                            w = torch.cat([g, u], dim=1)
                        else:
                            local_n = param.data.shape[1]
                            w = w[:, tp_rank * local_n : (tp_rank + 1) * local_n, :]
                    else:
                        local_k = param.data.shape[2]
                        w = w[:, :, tp_rank * local_k : (tp_rank + 1) * local_k]
                if w.shape != param.data.shape:
                    raise ValueError(
                        f"{weight_name}: stacked MoE shape {tuple(w.shape)} != expected {tuple(param.data.shape)}"
                    )
                rec_sids = (
                    ("w1", "w3")
                    if (shard_id == "w13" and self.is_gated)
                    else (("w2",) if shard_id == "w2" else ("w1",))
                )
                for loc_i in range(int(layer.num_experts)):
                    _record_loaded(sub, pname, loc_i, rec_sids, weight_name)
                cpu_backing = getattr(param, "_ora_uva_cpu_backing", None)
                if cpu_backing is not None and w.device.type == "cpu":
                    cpu_backing.copy_(w)
                else:
                    param.data.copy_(w)
                return True if return_success else None

            # Per-expert full-plane w13 (or non-gated w1)
            if (shard_id == "w13" or (shard_id == "w1" and not self.is_gated)) and expert_id is not None:
                loc = layer._map_global_expert_id_to_local_expert_id(expert_id)
                if loc == -1:
                    return False if return_success else None
                w = schema.process_loaded_weight(loaded_weight, pname or "")
                out_dim = getattr(param, "output_dim", None)
                if tp_size > 1 and out_dim is not None:
                    out_dim = int(out_dim)
                    if 0 <= out_dim < w.ndim:
                        if self.is_gated:
                            local_half = param.data[loc].shape[out_dim] // 2
                            expected_global = local_half * 2 * tp_size
                            if int(w.shape[out_dim]) != expected_global:
                                raise ValueError(
                                    f"{weight_name}: full-plane {shard_id} global dim {out_dim} is "
                                    f"{int(w.shape[out_dim])}, expected {expected_global} (tp_size={tp_size})"
                                )
                            half = int(w.shape[out_dim]) // 2
                            g = w.narrow(out_dim, tp_rank * local_half, local_half)
                            u = w.narrow(out_dim, half + tp_rank * local_half, local_half)
                            w = torch.cat([g, u], dim=out_dim)
                        else:
                            local_n = int(param.data[loc].shape[out_dim])
                            expected_global = local_n * tp_size
                            if int(w.shape[out_dim]) != expected_global:
                                raise ValueError(
                                    f"{weight_name}: {shard_id} global dim {out_dim} is "
                                    f"{int(w.shape[out_dim])}, expected {expected_global} (tp_size={tp_size})"
                                )
                            w = w.narrow(out_dim, tp_rank * local_n, local_n)
                if param.data[loc].shape != w.shape:
                    raise ValueError(
                        f"{weight_name}: full-plane {shard_id} shape {tuple(w.shape)} != {tuple(param.data[loc].shape)}"
                    )
                cpu_backing = getattr(param, "_ora_uva_cpu_backing", None)
                if cpu_backing is not None and w.device.type == "cpu":
                    cpu_backing[loc].copy_(w)
                else:
                    param.data[loc].copy_(w)
                rec_sids = ("w1", "w3") if (shard_id == "w13" and self.is_gated) else ("w1",)
                _record_loaded(sub, pname or "", loc, rec_sids, weight_name)
                return True if return_success else None

            if pname in ("qtip_su", "qtip_sv") and expert_id is not None:
                loc = layer._map_global_expert_id_to_local_expert_id(expert_id)
                if loc == -1:
                    return False if return_success else None
                w = loaded_weight.contiguous()
                if shard_id in ("w1", "w3") and pname == "qtip_su":
                    prior = loaded_qtip_su.setdefault(loc, set())
                    if w.shape != param.data[loc].shape:
                        raise ValueError(
                            f"{weight_name}: qtip_su shape {tuple(w.shape)} != {tuple(param.data[loc].shape)}"
                        )
                    if prior:
                        verify_shared_su_gate_up(param.data[loc], w.to(param.device), expert_id=expert_id)
                    else:
                        param.data[loc].copy_(w)
                    prior.add(shard_id)
                elif shard_id in ("w1", "w3") and pname == "qtip_sv":
                    half = param.data.shape[1] // 2
                    if tp_size > 1:
                        expected_global = half * tp_size
                        if int(w.shape[0]) != expected_global:
                            raise ValueError(
                                f"{weight_name}: qtip_sv global len {int(w.shape[0])} != {expected_global} "
                                f"(tp_size={tp_size}, local={half})"
                            )
                        w = w.narrow(0, tp_rank * half, half)
                    off = 0 if shard_id == "w1" else half
                    dst_sv = param.data[loc, off : off + half]
                    if w.shape != dst_sv.shape:
                        raise ValueError(
                            f"{weight_name}: qtip_sv shape {tuple(w.shape)} != {tuple(dst_sv.shape)}"
                        )
                    dst_sv.copy_(w)
                elif shard_id == "w2" and pname == "qtip_su":
                    local = param.data.shape[1]
                    if tp_size > 1:
                        expected_global = local * tp_size
                        if int(w.shape[0]) != expected_global:
                            raise ValueError(
                                f"{weight_name}: qtip_su global len {int(w.shape[0])} != {expected_global} "
                                f"(tp_size={tp_size}, local={local})"
                            )
                        w = w.narrow(0, tp_rank * local, local)
                    if w.shape != param.data[loc].shape:
                        raise ValueError(
                            f"{weight_name}: qtip_su shape {tuple(w.shape)} != {tuple(param.data[loc].shape)}"
                        )
                    param.data[loc].copy_(w)
                else:
                    if w.shape != param.data[loc].shape:
                        raise ValueError(
                            f"{weight_name}: {pname} shape {tuple(w.shape)} != {tuple(param.data[loc].shape)}"
                        )
                    param.data[loc].copy_(w)
                _record_loaded(sub, pname, loc, (shard_id,), weight_name)
                return True if return_success else None

            # Native EXL3 per-expert 3D int16 trellis (K//16, N//16, 8*k2): slice output_dim=1 for
            # gated w1/w3 and input_dim=0 for w2, writing directly into host CPU backing when staged.
            if (
                isinstance(schema, Exl3CheckpointSpec)
                and schema.storage_layout == "native_trellis"
                and pname == "weight"
                and expert_id is not None
                and shard_id in ("w1", "w3", "w2")
            ):
                loc = layer._map_global_expert_id_to_local_expert_id(expert_id)
                if loc == -1:
                    return False if return_success else None
                w = schema.process_loaded_weight(loaded_weight, pname)
                if w.ndim != 3:
                    raise ValueError(
                        f"{weight_name}: native EXL3 expert trellis must be 3D, got {tuple(w.shape)}"
                    )
                cpu_backing = getattr(param, "_ora_uva_cpu_backing", None)
                target_arr = (
                    cpu_backing if (cpu_backing is not None and w.device.type == "cpu") else param.data
                )
                if shard_id in ("w1", "w3"):
                    half_n16 = target_arr.shape[2] // 2
                    if tp_size > 1:
                        expected_global = half_n16 * tp_size
                        if int(w.shape[1]) != expected_global:
                            raise ValueError(
                                f"{weight_name}: expert {expert_id} {shard_id} global dim 1 is "
                                f"{int(w.shape[1])}, expected {expected_global} (tp_size={tp_size})"
                            )
                        w = w.narrow(1, tp_rank * half_n16, half_n16)
                    off = 0 if shard_id == "w1" else half_n16
                    dst = target_arr[loc, :, off : off + half_n16, :]
                else:
                    local_k16 = target_arr.shape[1]
                    if tp_size > 1:
                        expected_global = local_k16 * tp_size
                        if int(w.shape[0]) != expected_global:
                            raise ValueError(
                                f"{weight_name}: expert {expert_id} {shard_id} global dim 0 is "
                                f"{int(w.shape[0])}, expected {expected_global} (tp_size={tp_size})"
                            )
                        w = w.narrow(0, tp_rank * local_k16, local_k16)
                    dst = target_arr[loc]
                if w.shape != dst.shape:
                    raise ValueError(
                        f"{weight_name}: expert {expert_id} {shard_id} shape {tuple(w.shape)} != {tuple(dst.shape)}"
                    )
                _record_loaded(sub, pname, loc, (shard_id,), weight_name)
                dst.copy_(w)
                return True if return_success else None

            # Ordinary per-expert shard (w1, w3, w2): write directly to host CPU backing when UVA-offloaded
            # to avoid tens of thousands of tiny PCIe roundtrips (e.g. 384 experts x 40 layers = 46k shards).
            if pname is not None:
                loaded_weight = schema.process_loaded_weight(loaded_weight, pname)
            cpu_backing = getattr(param, "_ora_uva_cpu_backing", None)
            if (
                cpu_backing is not None
                and loaded_weight.device.type == "cpu"
                and expert_id is not None
                and isinstance(schema, ModeloptBlockQuantWeightSchema)
                and pname == "weight"
                and shard_id in ("w1", "w3", "w2")
            ):
                loc = layer._map_global_expert_id_to_local_expert_id(expert_id)
                if loc == -1:
                    return False if return_success else None
                w = loaded_weight
                if shard_id in ("w1", "w3"):
                    half = cpu_backing.shape[1] // 2
                    if tp_size > 1:
                        w = w[tp_rank * half : (tp_rank + 1) * half]
                    off = 0 if shard_id == "w1" else half
                    dst = cpu_backing[loc, off : off + half]
                else:
                    local_k = cpu_backing.shape[2]
                    if tp_size > 1:
                        w = w[:, tp_rank * local_k : (tp_rank + 1) * local_k]
                    dst = cpu_backing[loc]
                if w.shape != dst.shape:
                    raise ValueError(
                        f"{weight_name}: expert {expert_id} {shard_id} shape {tuple(w.shape)} != {tuple(dst.shape)}"
                    )
                _record_loaded(sub, pname, loc, (shard_id,), weight_name)
                dst.copy_(w)
                return True if return_success else None
            extra_kw = {"allow_full_load": True} if allow_full_load else {}
            rec_locs: list[int] = []
            rec_sids_del: tuple[str, ...] = ()
            if self._track_completeness and pname is not None:
                if expert_id is not None:
                    loc = layer._map_global_expert_id_to_local_expert_id(expert_id)
                    if loc != -1:
                        rec_locs = [loc]
                        rec_sids_del = (
                            ("w1", "w3")
                            if (shard_id == "w13" and self.is_gated)
                            else (shard_id,)
                        )
                elif allow_full_load:
                    rec_locs = list(range(int(layer.num_experts)))
                    rec_sids_del = (
                        ("w1", "w3")
                        if (shard_id == "w13" and self.is_gated)
                        else (("w2",) if shard_id == "w2" else ("w1",))
                    )
                for loc_i in rec_locs:
                    for sid_i in rec_sids_del:
                        if (sub, pname, loc_i, sid_i) in self._loaded_moe_shards:
                            raise ValueError(
                                f"{self.prefix}: duplicate MoE tensor load for {weight_name!r}"
                            )
            res = base_loader(
                param,
                loaded_weight,
                weight_name,
                shard_id=shard_id,
                expert_id=expert_id,
                return_success=return_success or self._track_completeness,
                **extra_kw,
            )
            if self._track_completeness and pname is not None and res is not False:
                for loc_i in rec_locs:
                    _record_loaded(sub, pname, loc_i, rec_sids_del, weight_name)
            return res if return_success else None

        return new_loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self._processed:
            return
        if self._post_load_validator is not None:
            self._post_load_validator()
        if self._track_completeness:
            exp_sids = {"w13": ("w1", "w3") if self.is_gated else ("w1",), "w2": ("w2",)}
            missing = [
                f"{sub}.{loc}.{sid}.{tn}"
                for sub in ("w13", "w2")
                for tn in layer.ora_sublayer_configs[sub]["tensors_attrs"]
                for loc in range(int(layer.num_experts))
                for sid in exp_sids[sub]
                if (sub, tn, loc, sid) not in self._loaded_moe_shards
            ]
            if missing:
                raise ValueError(
                    f"{self.prefix}: missing {len(missing)} required MoE tensors before packing "
                    f"(first: {missing[:4]})"
                )
        act_cfg = ApplyMoEActivationConfig.from_configs(self.moe, FUSED_MOE_UNQUANTIZED_CONFIG)
        if self.activation_name == "clamped_relu2":
            raw_limit = getattr(act_cfg, "activation_clamped_relu2_limit", None)
            if raw_limit is None or not math.isfinite(float(raw_limit)) or float(raw_limit) <= 0.0:
                raise ValueError(
                    f"{self.prefix}: CLAMPED_RELU2_NO_MUL requires finite positive "
                    f"activation_clamped_relu2_limit (got {raw_limit!r})"
                )
            clamp_limit = float(raw_limit)
        else:
            clamp_limit = 0.0 if act_cfg.clamp_limit is None else float(act_cfg.clamp_limit)

        packed: dict[str, PackedMoeWire] = getattr(layer, "_ora_packed_planes", None) or {}
        layer._ora_packed_planes = packed
        hot_profile = load_hot_expert_profile()
        budget = self.moe_vram_budget
        is_pure_offload = budget is None or (budget.spec == 0.0 and budget._allow_hot_override)
        hot_experts: tuple[int, ...] | frozenset[int] | None = None
        if hot_profile is not None:
            hot_experts = (
                hot_profile.explicit_hot_for_layer(self.prefix, layer.num_experts)
                if is_pure_offload
                else hot_profile.ranked_for_layer(self.prefix, layer.num_experts)
            )

        # Compute exact layer-wide per-expert wire & metadata bytes across both planes so
        # budgeted placement picks ONE aligned GPU/UVA expert set for (w13, w2).
        total_bpe = 0
        total_meta = 0
        for sub in ("w13", "w2"):
            cfg = layer.ora_sublayer_configs[sub]
            bpe, meta_b = _moe_sublayer_wire_and_meta_bytes(
                self.family, self.schemas[sub], cfg["shape_n"], cfg["shape_k"], layer.num_experts
            )
            total_bpe += bpe
            total_meta += meta_b

        resolved_dev = effective_load_device(self.moe.device)
        fallback_cuda = (
            resolved_dev
            if (resolved_dev is not None and resolved_dev.type == "cuda")
            else torch.device("cuda", torch.cuda.current_device())
        )

        budget = self.moe_vram_budget
        planned_gpu_experts: tuple[int, ...] | None = None
        if budget is not None:
            budget.begin_consumer(self._budget_consumer)
            if not hasattr(layer, "_ora_planned_gpu_experts"):
                # Validate raw params exist on expected device before planning.
                for sub in ("w13", "w2"):
                    if sub in packed:
                        continue
                    cfg = layer.ora_sublayer_configs[sub]
                    raw_p = {tn: getattr(layer, f"{sub}_{tn}") for tn in cfg["tensors_attrs"]}
                    contrib = contributing_moe_wire_keys(self.schemas[sub], raw_p, self.family)
                    resolve_moe_wire_offload(
                        raw_p, contrib, label=f"{self.prefix} {sub}", expected_device=self.moe.device
                    )
                layer._ora_planned_gpu_experts = budget.plan_layer_experts(
                    num_experts=int(layer.num_experts),
                    bytes_per_expert=total_bpe,
                    meta_bytes=total_meta,
                    device=fallback_cuda,
                    hot_experts=hot_experts,
                )
            planned_gpu_experts = layer._ora_planned_gpu_experts

        for sub in ("w13", "w2"):
            if sub in packed:
                continue
            cfg = layer.ora_sublayer_configs[sub]
            schema = self.schemas[sub]
            raw_params = {tn: getattr(layer, f"{sub}_{tn}") for tn in cfg["tensors_attrs"]}
            raw_tensors = {tn: p.data for tn, p in raw_params.items()}
            for tn, p in raw_params.items():
                backing = getattr(p, "_ora_uva_cpu_backing", None)
                if backing is not None:
                    raw_tensors[tn]._ora_uva_cpu_backing = backing
            target_dev = raw_params["weight"].device
            if target_dev.type == "cpu":
                target_dev = fallback_cuda

            if budget is not None:
                res = pack_moe_exact_wire_chunked(
                    family=self.family,
                    schema=schema,
                    raw_tensors=raw_tensors,
                    shape_n=cfg["shape_n"],
                    shape_k=cfg["shape_k"],
                    device=target_dev,
                    gpu_experts=planned_gpu_experts,
                )
            else:
                contrib = contributing_moe_wire_keys(schema, raw_params, self.family)
                should_offload = resolve_moe_wire_offload(
                    raw_params,
                    contrib,
                    label=f"{self.prefix} {sub}",
                    expected_device=self.moe.device,
                )
                if should_offload:
                    off_gpu: tuple[int, ...] | None = ()
                    if hot_experts is not None:
                        hs = tuple(sorted(e for e in hot_experts if 0 <= e < layer.num_experts))
                        off_gpu = None if len(hs) >= layer.num_experts else hs
                    res = pack_moe_exact_wire_chunked(
                        family=self.family,
                        schema=schema,
                        raw_tensors=raw_tensors,
                        shape_n=cfg["shape_n"],
                        shape_k=cfg["shape_k"],
                        device=target_dev,
                        gpu_experts=off_gpu,
                    )
                elif self.family == "exl3":
                    wire, su, sv = pack_moe_exl3_exact_wire_from_checkpoint(
                        schema, raw_tensors, cfg["shape_n"], cfg["shape_k"], validate_unit_scale=True
                    )
                    res = PackedMoeWire(wire=wire, su=su, sv=sv)
                else:
                    wire, dscale = pack_moe_exact_wire_from_checkpoint(
                        schema, raw_tensors, cfg["shape_n"], cfg["shape_k"]
                    )
                    res = PackedMoeWire(wire=wire, dscale=dscale)
            packed[sub] = res
            for tn in cfg["tensors_attrs"]:
                delattr(layer, f"{sub}_{tn}")
            del raw_params, raw_tensors
            if target_dev.type == "cuda":
                torch.cuda.empty_cache()

        p13 = packed["w13"]
        p2 = packed["w2"]
        if self.family == "gguf":
            experts: torch.nn.Module = GgufExactMoeExperts(
                fmt_13=self.fmt_13,
                fmt_2=self.fmt_2,
                wire13=p13.wire,
                dscale13=p13.dscale,
                wire2=p2.wire,
                dscale2=p2.dscale,
                hidden=int(layer.hidden_size),
                inter=int(layer.intermediate_size_per_partition),
                num_experts=int(layer.num_experts),
                clamp_limit=clamp_limit,
                activation=self.activation_name,  # type: ignore[arg-type]
                wire13_uva=p13.wire_uva,
                wire13_gpu_experts=p13.gpu_experts,
                wire2_uva=p2.wire_uva,
                wire2_gpu_experts=p2.gpu_experts,
            )
            experts.prewarm_tables()
        else:
            experts = Exl3ExactMoeExperts(
                fmt_13=self.fmt_13,
                fmt_2=self.fmt_2,
                wire13=p13.wire,
                su13=p13.su,
                sv13=p13.sv,
                wire2=p2.wire,
                su2=p2.su,
                sv2=p2.sv,
                hidden=int(layer.hidden_size),
                inter=int(layer.intermediate_size_per_partition),
                num_experts=int(layer.num_experts),
                act_dtype=self.moe.in_dtype,
                clamp_limit=clamp_limit,
                activation=self.activation_name,  # type: ignore[arg-type]
                wire13_uva=p13.wire_uva,
                wire13_gpu_experts=p13.gpu_experts,
                wire2_uva=p2.wire_uva,
                wire2_gpu_experts=p2.gpu_experts,
            )
        dev = next(experts.buffers()).device
        precompile_moe_layer(experts, int(self.moe.experts_per_token), dev)

        layer.exact_wire_experts = experts
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        self.moe_kernel = self._build_fused_moe_kernel(layer)
        # Commit budget accounting strictly after kernel construction succeeds so retries never double-count.
        self._processed = True
        for attr in ("_ora_packed_planes", "_ora_planned_gpu_experts"):
            if hasattr(layer, attr):
                delattr(layer, attr)
        if budget is not None:
            budget.begin_consumer(self._budget_consumer)
            n_gpu = (
                int(layer.num_experts)
                if planned_gpu_experts is None
                else len(planned_gpu_experts)
            )
            n_uva = int(layer.num_experts) - n_gpu
            budget.record_layer(
                num_experts=int(layer.num_experts),
                n_gpu=n_gpu,
                gpu_wire_bytes=n_gpu * total_bpe,
                uva_wire_bytes=n_uva * total_bpe,
                meta_bytes=total_meta,
            )
            logger.info(
                "ora-vllm: %s MoE placement: %d/%d experts in VRAM (%.1f MiB), %d in UVA (%.1f MiB) "
                "[cum VRAM=%.2f GiB, UVA=%.2f GiB]",
                self.prefix,
                n_gpu,
                int(layer.num_experts),
                (n_gpu * total_bpe) / (1024 * 1024),
                n_uva,
                (n_uva * total_bpe) / (1024 * 1024),
                budget.gpu_wire_bytes_placed / (1024**3),
                budget.uva_wire_bytes_placed / (1024**3),
            )
        else:
            uva_cnt, uva_b = uva_wire_summary(experts)
            if uva_cnt > 0:
                logger.info(
                    "ora-vllm: %s pinned %d uniform MoE wires to UVA (%.1f MiB)",
                    self.prefix,
                    uva_cnt,
                    uva_b / (1024 * 1024),
                )

    def _build_fused_moe_kernel(self, layer: torch.nn.Module) -> Any:
        return mk.FusedMoEKernel(
            MoEPrepareAndFinalizeNoDPEPModular(),
            ExactWireExpertsModular(self.moe, FUSED_MOE_UNQUANTIZED_CONFIG, layer),
        )

    def get_fused_moe_quant_config(self, layer: torch.nn.Module) -> FusedMoEQuantConfig | None:
        return FUSED_MOE_UNQUANTIZED_CONFIG

    @torch.no_grad()
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: Any = None,
    ) -> torch.Tensor:
        if int(topk_ids.shape[0]) == 0:
            return torch.empty((0, layer.hidden_size), dtype=x.dtype, device=x.device)
        assert self.moe_kernel is not None
        ew = layer.exact_wire_experts
        # Stock vLLM FusedMoEKernel derives local_num_experts from w1.shape[0]; passing the
        # full-length pointer table on split layers preserves shape[0] == layer.num_experts.
        return self.moe_kernel.apply(
            hidden_states=x,
            w1=ew.wire13_ptrs if ew.wire13_ptrs is not None else ew.wire13,
            w2=ew.wire2_ptrs if ew.wire2_ptrs is not None else ew.wire2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=self.moe.activation,
            global_num_experts=layer.num_experts,
            expert_map=getattr(layer, "expert_map", None),
            apply_router_weight_on_input=getattr(layer, "apply_router_weight_on_input", False),
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )
