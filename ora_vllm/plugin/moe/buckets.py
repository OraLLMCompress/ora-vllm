"""Heterogeneous per-expert format-bucket exact_wire FusedMoE method."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import torch
from torch.nn.parameter import Parameter
from vllm import envs
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.activation import ApplyMoEActivationConfig, MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
)
from vllm.model_executor.utils import set_weight_attrs

from ora_vllm.kernels.exact_wire.common import MAX_ROUTE_EXPERTS
from ora_vllm.kernels.exact_wire.moe import (
    ExactWireBucketedMoe,
    ExactWireBucketSpec,
)
from ora_vllm.kernels.exact_wire.precompile import precompile_moe_layer
from ora_vllm.kernels.formats.exl3 import (
    pack_moe_exl3_exact_wire_from_checkpoint,
)
from ora_vllm.kernels.formats.gguf.exact_wire import (
    CHUNK_K,
    pack_moe_exact_wire_from_checkpoint,
)
from ora_vllm.kernels.ops.routes import exact_wire_mma_sm_supported
from ora_vllm.plugin.moe.bucket_recipe import Bucket, plan_buckets
from ora_vllm.plugin.moe.budget import (
    MoeVramBudget,
    load_hot_expert_profile,
    moe_cpu_staging_enabled,
)
from ora_vllm.plugin.moe.common import (
    _BUCKET_PROJ_ALIASES,
    _EXPERT_TENSOR,
    PROJECTIONS,
    _alloc_raw_moe_param,
    _current_arch,
    _schema_of,
    logger,
)
from ora_vllm.plugin.moe.workspace import (
    _estimate_max_moe_workspace_bytes,
    _moe_sublayer_wire_and_meta_bytes,
    borrow_exact_wire_workspace,
)
from ora_vllm.plugin.recipe import (
    ExactWireExl3Spec,
    ExactWireGgufSpec,
    LayerSpec,
    spec_from_block_entry,
)
from ora_vllm.plugin.uva import (
    contributing_moe_wire_keys,
    effective_load_device,
    pack_moe_exact_wire_chunked,
    resolve_moe_wire_offload,
    uva_available,
    uva_wire_summary,
)


class OraExpertBucketsMoEMethod(FusedMoEMethodBase):
    """Heterogeneous per-(projection, format) bucketed exact-wire MoE (TP>=1, EP=DP=PCP=1)."""

    requires_device_loading: bool = False

    def __init__(
        self,
        moe: FusedMoEConfig,
        prefix: str,
        entry: dict[str, Any],
        *,
        moe_vram_budget: MoeVramBudget | None = None,
        post_load_validator: Callable[[], None] | None = None,
    ) -> None:
        parallel = moe.moe_parallel_config
        if (
            parallel.ep_size != 1
            or parallel.dp_size != 1
            or getattr(parallel, "pcp_size", 1) != 1
        ):
            raise ValueError(
                f"{prefix}: per-expert format buckets require EP=1, DP=1, PCP=1 "
                f"(got ep_size={parallel.ep_size}, dp_size={parallel.dp_size}, "
                f"pcp_size={getattr(parallel, 'pcp_size', 1)})"
            )
        if moe.has_bias or moe.activation != MoEActivation.SILU:
            raise ValueError(f"{prefix}: bucketed MoE requires bias-free SiLU experts")
        if envs.VLLM_BATCH_INVARIANT:
            raise ValueError(f"{prefix}: bucketed MoE does not serve VLLM_BATCH_INVARIANT=1")
        super().__init__(moe)
        self.prefix = prefix
        self.buckets = plan_buckets(entry, moe.num_experts)
        self._where: dict[tuple[int, str], tuple[Bucket, int]] = {
            (e, b.projection): (b, i) for b in self.buckets for i, e in enumerate(b.experts)
        }
        used = sorted({b.format_name for b in self.buckets})
        self.specs: dict[str, LayerSpec] = {}
        fams: set[str] = set()
        for nm in used:
            sp = spec_from_block_entry(entry["formats"][nm])
            if isinstance(sp, ExactWireExl3Spec):
                fams.add("exl3")
            elif isinstance(sp, ExactWireGgufSpec):
                fams.add("gguf")
            else:
                raise ValueError(f"{prefix}: unsupported bucket format {nm!r} -> {sp!r}")
            self.specs[nm] = sp
        if len(fams) != 1:
            raise ValueError(f"{prefix}: cannot mix families {sorted(fams)} in one bucketed MoE")
        self.family = next(iter(fams))
        self.schemas = {nm: _schema_of(sp) for nm, sp in self.specs.items()}
        self.moe_vram_budget = (
            moe_vram_budget if moe_vram_budget is not None else MoeVramBudget.for_current_engine()
        )
        from ora_vllm.plugin.embedding import _is_backbone_model

        self._budget_consumer: str = "backbone" if _is_backbone_model() else "draft"
        self._act_dtype: torch.dtype | None = None
        self._post_load_validator = post_load_validator
        self._dispatch_param_names: list[str] = []
        self.supports_pre_processed_weights = False
        self.processed = False

    @property
    def is_monolithic(self) -> bool:
        return False

    @property
    def supports_eplb(self) -> bool:
        return False

    def get_fused_moe_quant_config(self, layer: torch.nn.Module):
        return None

    def _shape(self, projection: str) -> tuple[int, int]:
        if projection == "down_proj":
            return self.hidden_size, self.intermediate_size
        return self.intermediate_size, self.hidden_size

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
                f"{self.prefix}: bucketed MoE requires SM80..SM121 (excluding SM10x/SM11x), "
                f"1..{MAX_ROUTE_EXPERTS} experts, H/I % {CHUNK_K} == 0 "
                f"(got sm={None if arch is None else arch.sm_version})"
            )
        self._act_dtype = params_dtype
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size_per_partition)
        layer.num_experts = num_experts
        layer.sublayer_configs = {}
        self.loaded_slices: set[tuple[str, int]] = set()
        probe_dev = torch.empty(0, dtype=params_dtype).device
        direct_uva = (
            (self.moe_vram_budget is not None or moe_cpu_staging_enabled())
            and probe_dev.type == "cuda"
            and uva_available()
        )
        layer_meta_bytes = 0
        layer_staged_bytes = 0
        layer_packed_wire_bytes = 0
        w13_pnames: dict[str, torch.dtype] = {}
        w2_pnames: dict[str, torch.dtype] = {}
        for bucket in self.buckets:
            shape_n, shape_k = self._shape(bucket.projection)
            schema = self.schemas[bucket.format_name]
            b_bpe, b_meta = _moe_sublayer_wire_and_meta_bytes(
                self.family, schema, shape_n, shape_k, len(bucket.experts), is_bucketed=True
            )
            layer_meta_bytes += b_meta
            layer_packed_wire_bytes += len(bucket.experts) * b_bpe
            attrs = schema.get_tensors_attrs(
                shape_n=shape_n,
                shape_k=shape_k,
                param_dtype=params_dtype,
                num_experts=len(bucket.experts),
                has_bias=False,
            )
            layer.sublayer_configs[bucket.sublayer] = {
                "shape_n": shape_n,
                "shape_k": shape_k,
                "tensors_attrs": attrs,
            }
            sub_pnames = w2_pnames if bucket.projection == "down_proj" else w13_pnames
            for pname, meta in attrs.items():
                sub_pnames.setdefault(pname, meta["dtype"])
                if direct_uva and pname == "weight":
                    layer_staged_bytes += int(math.prod(meta["shape"]) * meta["dtype"].itemsize)
                p = _alloc_raw_moe_param(meta, direct_uva=direct_uva, pname=pname)
                wa = dict(meta.get("extra_attrs", {}))
                wa.update({k: v for k, v in extra_weight_attrs.items() if k != "weight_loader"})
                set_weight_attrs(p, wa)
                setattr(layer, f"{bucket.sublayer}_{pname}", p)

        # Expose zero-size stock w13_*/w2_* dispatch parameters so models that index
        # named_parameters() directly (e.g. DeepSeekV2, GLM4, MiMo) route cleanly into buckets.
        dispatch_loader = self._make_dispatch_loader(layer)
        self._dispatch_param_names = []
        for sub, pmap in (("w13", w13_pnames), ("w2", w2_pnames)):
            for pname, pdtype in sorted(pmap.items()):
                dname = f"{sub}_{pname}"
                dp = Parameter(torch.empty(0, dtype=pdtype), requires_grad=False)
                set_weight_attrs(dp, {"weight_loader": dispatch_loader, "param_name": pname})
                setattr(layer, dname, dp)
                self._dispatch_param_names.append(dname)

        if self.moe_vram_budget is not None:
            self.moe_vram_budget.begin_consumer(self._budget_consumer)
            ws_est = _estimate_max_moe_workspace_bytes(
                family=self.family,
                hidden=hidden_size,
                inter=intermediate_size_per_partition,
                topk=int(self.moe.experts_per_token),
                num_experts=num_experts,
                act_dtype=params_dtype,
                is_bucketed=True,
            )
            self.moe_vram_budget.register_layer_requirements(
                meta_bytes=layer_meta_bytes,
                max_workspace_bytes=ws_est,
                staged_host_bytes=layer_staged_bytes,
                packed_uva_bytes=layer_packed_wire_bytes,
            )

    def _load_one_expert_tensor(
        self,
        layer: torch.nn.Module,
        *,
        expert: int,
        projection: str,
        pname: str,
        loaded: torch.Tensor,
        weight_name: str,
    ) -> str:
        canon_proj = _BUCKET_PROJ_ALIASES.get(projection)
        if canon_proj is None or (expert, canon_proj) not in self._where:
            raise ValueError(
                f"{self.prefix}: expert {expert} projection {projection!r} out of range for {weight_name!r}"
            )
        bucket, local = self._where[(expert, canon_proj)]
        attr = f"{bucket.sublayer}_{pname}"
        param = getattr(layer, attr, None)
        if param is None:
            raise ValueError(f"{self.prefix}: {weight_name!r} has no param in {bucket.format_name!r}")
        if (attr, local) in self.loaded_slices:
            raise ValueError(f"{self.prefix}: duplicate expert tensor {weight_name!r}")
        loaded = self.schemas[bucket.format_name].process_loaded_weight(loaded, pname)
        cpu_backing = getattr(param, "_ora_uva_cpu_backing", None)
        dst = (
            cpu_backing[local]
            if (cpu_backing is not None and loaded.device.type == "cpu")
            else param.data[local]
        )
        tp_size = int(getattr(self.moe, "tp_size", 1))
        if tp_size > 1:
            tp_rank = int(getattr(self.moe, "tp_rank", 0))
            slice_dim = (
                getattr(param, "input_dim", None)
                if canon_proj == "down_proj"
                else getattr(param, "output_dim", None)
            )
            if slice_dim is not None:
                slice_dim = int(slice_dim)
                if slice_dim < 0 or slice_dim >= loaded.ndim:
                    raise ValueError(
                        f"{self.prefix}: {weight_name!r} shape {tuple(loaded.shape)} cannot slice dim {slice_dim}"
                    )
                local_sz = int(dst.shape[slice_dim])
                expected_global = local_sz * tp_size
                if int(loaded.shape[slice_dim]) != expected_global:
                    raise ValueError(
                        f"{self.prefix}: {weight_name!r} global dim {slice_dim} is "
                        f"{int(loaded.shape[slice_dim])}, expected {expected_global} "
                        f"(tp_size={tp_size}, local={local_sz})"
                    )
                loaded = loaded.narrow(slice_dim, tp_rank * local_sz, local_sz).contiguous()
        if dst.shape != loaded.shape or dst.dtype != loaded.dtype:
            raise ValueError(
                f"{self.prefix}: {weight_name!r} is {tuple(loaded.shape)} {loaded.dtype}, "
                f"expected {tuple(dst.shape)} {dst.dtype}"
            )
        dst.copy_(loaded)
        self.loaded_slices.add((attr, local))
        return attr

    def _make_dispatch_loader(self, layer: torch.nn.Module):
        def _dispatch(
            param: Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int | None = None,
            return_success: bool = False,
            **_: Any,
        ):
            if expert_id is None:
                raise ValueError(
                    f"{self.prefix}: bucketed MoE dispatch loader requires expert_id for {weight_name!r}"
                )
            pname = getattr(param, "param_name", None)
            if not pname:
                raise ValueError(f"{self.prefix}: dispatch parameter missing param_name for {weight_name!r}")
            self._load_one_expert_tensor(
                layer,
                expert=int(expert_id),
                projection=str(shard_id),
                pname=str(pname),
                loaded=loaded_weight,
                weight_name=weight_name,
            )
            return True if return_success else None

        return _dispatch

    def load_expert_weights(
        self, layer: torch.nn.Module, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[str]:
        for weight_name, loaded in weights:
            m = _EXPERT_TENSOR.search(weight_name)
            if m is None:
                raise ValueError(f"{self.prefix}: unexpected bucket expert key {weight_name!r}")
            yield self._load_one_expert_tensor(
                layer,
                expert=int(m[1]),
                projection=m[2],
                pname=m[3],
                loaded=loaded,
                weight_name=weight_name,
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.processed:
            return
        if self._post_load_validator is not None:
            self._post_load_validator()
        missing = [
            f"{e}.{b.projection}.{tn}"
            for b in self.buckets
            for tn in layer.sublayer_configs[b.sublayer]["tensors_attrs"]
            for loc, e in enumerate(b.experts)
            if (f"{b.sublayer}_{tn}", loc) not in self.loaded_slices
        ]
        if missing:
            raise ValueError(f"{self.prefix}: missing {len(missing)} expert tensors (first: {missing[:4]})")

        act_cfg = ApplyMoEActivationConfig.from_configs(self.moe, FUSED_MOE_UNQUANTIZED_CONFIG)
        clamp_limit = 0.0 if act_cfg.clamp_limit is None else float(act_cfg.clamp_limit)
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

        packed_buckets: dict[str, list[ExactWireBucketSpec]] = (
            getattr(layer, "_ora_packed_buckets", None) or {}
        )
        layer._ora_packed_buckets = packed_buckets

        resolved_dev = effective_load_device(self.moe.device)
        fallback_cuda = (
            resolved_dev
            if (resolved_dev is not None and resolved_dev.type == "cuda")
            else torch.device("cuda", torch.cuda.current_device())
        )

        per_expert_bytes = [0] * int(layer.num_experts)
        total_meta = 0
        for b in self.buckets:
            cfg = layer.sublayer_configs[b.sublayer]
            bpe, b_meta = _moe_sublayer_wire_and_meta_bytes(
                self.family,
                self.schemas[b.format_name],
                int(cfg["shape_n"]),
                int(cfg["shape_k"]),
                len(b.experts),
                is_bucketed=True,
            )
            total_meta += b_meta
            for e in b.experts:
                per_expert_bytes[e] += bpe

        offload_by_sub: dict[str, bool] = {}
        for b in self.buckets:
            if b.sublayer in packed_buckets:
                continue
            cfg = layer.sublayer_configs[b.sublayer]
            raw_p = {tn: getattr(layer, f"{b.sublayer}_{tn}") for tn in cfg["tensors_attrs"]}
            contrib = contributing_moe_wire_keys(self.schemas[b.format_name], raw_p, self.family)
            offload_by_sub[b.sublayer] = resolve_moe_wire_offload(
                raw_p, contrib, label=f"{self.prefix} {b.sublayer}", expected_device=self.moe.device
            )

        planned_gpu_set: frozenset[int] | None = None
        if budget is not None:
            budget.begin_consumer(self._budget_consumer)
            if not hasattr(layer, "_ora_planned_gpu_experts"):
                layer._ora_planned_gpu_experts = budget.plan_layer_experts(
                    num_experts=int(layer.num_experts),
                    bytes_per_expert=per_expert_bytes,
                    meta_bytes=total_meta,
                    device=fallback_cuda,
                    hot_experts=hot_experts,
                )
            planned_raw = layer._ora_planned_gpu_experts
            if planned_raw is not None:
                planned_gpu_set = frozenset(planned_raw)

        specs_by_proj: dict[str, list[ExactWireBucketSpec]] = {p: [] for p in PROJECTIONS}
        for b in self.buckets:
            if b.sublayer in packed_buckets:
                specs_by_proj[b.projection].extend(packed_buckets[b.sublayer])
                continue
            cfg = layer.sublayer_configs[b.sublayer]
            shape_n, shape_k = int(cfg["shape_n"]), int(cfg["shape_k"])
            schema = self.schemas[b.format_name]
            fmt_label = self.specs[b.format_name].fmt  # type: ignore[union-attr]
            raw_p = {tn: getattr(layer, f"{b.sublayer}_{tn}") for tn in cfg["tensors_attrs"]}
            tensors = {tn: p.data for tn, p in raw_p.items()}
            for tn, p in raw_p.items():
                backing = getattr(p, "_ora_uva_cpu_backing", None)
                if backing is not None:
                    tensors[tn]._ora_uva_cpu_backing = backing
            if budget is not None:
                if planned_gpu_set is None:
                    local_gpu: tuple[int, ...] | None = None
                elif not planned_gpu_set:
                    local_gpu = ()
                else:
                    loc_ids = tuple(loc for loc, gid in enumerate(b.experts) if gid in planned_gpu_set)
                    local_gpu = None if len(loc_ids) == len(b.experts) else loc_ids
                first_dev = next(iter(tensors.values())).device
                target_dev = fallback_cuda if first_dev.type == "cpu" else first_dev
                res = pack_moe_exact_wire_chunked(
                    family=self.family,
                    schema=schema,
                    raw_tensors=tensors,
                    shape_n=shape_n,
                    shape_k=shape_k,
                    device=target_dev,
                    gpu_experts=local_gpu,
                )
                built_specs = [
                    ExactWireBucketSpec(
                        fmt_name=fmt_label,
                        experts=b.experts,
                        wire=res.wire,
                        dscale=res.dscale,
                        su=res.su,
                        sv=res.sv,
                        wire_uva=res.wire_uva,
                        gpu_experts=res.gpu_experts,
                    )
                ]
            else:
                should_offload = offload_by_sub[b.sublayer]
                first_dev = next(iter(tensors.values())).device
                target_dev = fallback_cuda if first_dev.type == "cpu" else first_dev
                if should_offload:
                    if hot_experts is not None:
                        hot_set = frozenset(hot_experts)
                        loc_ids = tuple(loc for loc, gid in enumerate(b.experts) if gid in hot_set)
                        local_gpu = None if len(loc_ids) == len(b.experts) else loc_ids
                    else:
                        local_gpu = ()
                    res = pack_moe_exact_wire_chunked(
                        family=self.family,
                        schema=schema,
                        raw_tensors=tensors,
                        shape_n=shape_n,
                        shape_k=shape_k,
                        device=target_dev,
                        gpu_experts=local_gpu,
                    )
                    built_specs = [
                        ExactWireBucketSpec(
                            fmt_name=fmt_label,
                            experts=b.experts,
                            wire=res.wire,
                            dscale=res.dscale,
                            su=res.su,
                            sv=res.sv,
                            wire_uva=res.wire_uva,
                            gpu_experts=res.gpu_experts,
                        )
                    ]
                else:
                    gpu_sub = {
                        tn: (t.to(target_dev, non_blocking=False) if t.device != target_dev else t)
                        for tn, t in tensors.items()
                    }
                    if self.family == "exl3":
                        wire, su, sv = pack_moe_exl3_exact_wire_from_checkpoint(
                            schema, gpu_sub, shape_n, shape_k, validate_unit_scale=True
                        )
                        built_specs = [
                            ExactWireBucketSpec(fmt_name=fmt_label, experts=b.experts, wire=wire, su=su, sv=sv)
                        ]
                    else:
                        wire, ds = pack_moe_exact_wire_from_checkpoint(schema, gpu_sub, shape_n, shape_k)
                        built_specs = [
                            ExactWireBucketSpec(fmt_name=fmt_label, experts=b.experts, wire=wire, dscale=ds)
                        ]
                    del gpu_sub
            packed_buckets[b.sublayer] = built_specs
            specs_by_proj[b.projection].extend(built_specs)
            for tn in cfg["tensors_attrs"]:
                delattr(layer, f"{b.sublayer}_{tn}")
            del raw_p, tensors
            if fallback_cuda.type == "cuda":
                torch.cuda.empty_cache()

        assert self._act_dtype is not None
        experts = ExactWireBucketedMoe(
            family=self.family,
            gate_buckets=specs_by_proj["gate_proj"],
            up_buckets=specs_by_proj["up_proj"],
            down_buckets=specs_by_proj["down_proj"],
            hidden=self.hidden_size,
            inter=self.intermediate_size,
            num_experts=layer.num_experts,
            act_dtype=self._act_dtype,
            clamp_limit=clamp_limit,
        )
        experts.prewarm_tables()
        dev = next(experts.buffers()).device
        precompile_moe_layer(experts, int(self.moe.experts_per_token), dev)
        layer.exact_wire_buckets = experts
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        for dname in self._dispatch_param_names:
            if hasattr(layer, dname):
                delattr(layer, dname)
        self._dispatch_param_names.clear()
        self.processed = True
        for attr in ("_ora_packed_buckets", "_ora_planned_gpu_experts"):
            if hasattr(layer, attr):
                delattr(layer, attr)
        if budget is not None:
            budget.begin_consumer(self._budget_consumer)
            gpu_e = (
                set(range(int(layer.num_experts)))
                if planned_gpu_set is None
                else set(planned_gpu_set)
            )
            gpu_b = sum(per_expert_bytes[e] for e in gpu_e)
            uva_b = sum(per_expert_bytes[e] for e in range(int(layer.num_experts)) if e not in gpu_e)
            budget.record_layer(
                num_experts=int(layer.num_experts),
                n_gpu=len(gpu_e),
                gpu_wire_bytes=gpu_b,
                uva_wire_bytes=uva_b,
                meta_bytes=total_meta,
            )
            logger.info(
                "ora-vllm: %s bucketed MoE placement: %d/%d experts in VRAM (%.1f MiB), %d in UVA (%.1f MiB)",
                self.prefix,
                len(gpu_e),
                int(layer.num_experts),
                gpu_b / (1024 * 1024),
                int(layer.num_experts) - len(gpu_e),
                uva_b / (1024 * 1024),
            )
        else:
            uva_cnt, uva_b = uva_wire_summary(experts)
            if uva_cnt > 0:
                logger.info(
                    "ora-vllm: %s pinned %d bucket wires to UVA (%.1f MiB)",
                    self.prefix,
                    uva_cnt,
                    uva_b / (1024 * 1024),
                )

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
        if getattr(layer, "apply_router_weight_on_input", False):
            raise NotImplementedError(
                f"{self.prefix}: bucketed exact_wire MoE does not support apply_router_weight_on_input"
            )
        num_tokens, top_k = topk_ids.shape
        if num_tokens == 0:
            return torch.empty((0, self.hidden_size), dtype=x.dtype, device=x.device)
        experts = layer.exact_wire_buckets
        x2 = x.reshape(num_tokens, self.hidden_size)
        if x2.dtype != experts.act_dtype:
            x2 = x2.to(experts.act_dtype)
        ws = borrow_exact_wire_workspace(
            experts, m=num_tokens, topk=top_k, is_exl3=(experts.family == "exl3")
        )
        out = experts(
            x2.contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            workspace=ws,
        )
        return out.to(x.dtype) if out.dtype != x.dtype else out
