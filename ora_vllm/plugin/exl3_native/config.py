"""vLLM ``QuantizationConfig`` and checkpoint weight mapper for native ExLlamaV3."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import (
    LinearBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import WeightsMapper

from ora_vllm.plugin.embedding import (
    _HostUnquantizedEmbeddingMethod,
    _is_backbone_model,
    _LazyDraftVocabMethod,
    _should_use_lazy_draft_vocab,
    host_embedding_enabled,
)
from ora_vllm.plugin.exl3_native.manifest import (
    _MOE_EXPERT_LEAF_RE,
    EXL3_MARKER_VALUES,
    NativeExl3Manifest,
    NativeExl3TensorSpec,
    _active_load_format,
    _is_embedding_prefix,
    _is_lm_head_prefix,
)
from ora_vllm.plugin.linear import OraLinearMethod, _layer_shard_ids
from ora_vllm.plugin.moe import (
    _BUCKET_PROJ_ALIASES,
    OraExactWireMoEMethod,
    OraExpertBucketsMoEMethod,
    _ora_moe_activation_name,
)
from ora_vllm.plugin.moe.budget import MoeVramBudget, resolve_moe_vram_budget
from ora_vllm.plugin.quant_config import _prepare_runtime_once
from ora_vllm.plugin.recipe import (
    LayerSpec,
    UnquantizedSpec,
    _fused_partition_keys,
    _is_excluded,
    active_mappers,
    effective_exclusions,
    forward_map_exclusions,
    get_modelopt_exclusions,
    prefix_variants,
)


def _hf_config_ties_embeddings(hf_config: Any) -> bool:
    if hf_config is None:
        return False
    outer = getattr(hf_config, "tie_word_embeddings", None)
    if outer is not None:
        return bool(outer)
    text_cfg = getattr(hf_config, "text_config", None)
    return bool(getattr(text_cfg, "tie_word_embeddings", False))


def _validate_marker_tensor_value(name: str, marker_kind: str, tensor: torch.Tensor) -> None:
    if (
        tensor.is_floating_point()
        or tensor.is_complex()
        or tensor.dtype == torch.bool
        or int(tensor.numel()) != 1
    ):
        raise ValueError(
            f"{name}: EXL3 codebook marker '.{marker_kind}' must be a 1-element integer tensor, "
            f"got dtype={tensor.dtype}, shape={tuple(tensor.shape)}"
        )
    raw = int(tensor.reshape(-1)[0].item())
    expected_u32 = EXL3_MARKER_VALUES[marker_kind]
    expected_i32 = expected_u32 - (1 << 32)
    if raw not in (expected_u32, expected_i32):
        raise ValueError(
            f"{name}: invalid EXL3 '.{marker_kind}' marker payload {raw:#x} "
            f"(expected {expected_u32:#010x} or signed {expected_i32})"
        )


def _validate_dense_layer_global_shape(
    prefix: str, layer: LinearBase, entry: NativeExl3TensorSpec
) -> None:
    if hasattr(layer, "input_size") and hasattr(layer, "output_size"):
        exp_k = int(layer.input_size)
        exp_n = int(layer.output_size)
        if (entry.shape_k, entry.shape_n) != (exp_k, exp_n):
            raise ValueError(
                f"{prefix}: native EXL3 trellis shape (N={entry.shape_n}, K={entry.shape_k}) "
                f"does not match layer global shape (N={exp_n}, K={exp_k})"
            )


def _fused_layer_expected_global_n(
    layer: LinearBase, part_keys: list[tuple[str, str]]
) -> dict[str, int] | None:
    if isinstance(layer, QKVParallelLinear):
        if not (
            hasattr(layer, "total_num_heads")
            and hasattr(layer, "total_num_kv_heads")
            and hasattr(layer, "head_size")
        ):
            return None
        hs = int(layer.head_size)
        v_hs = int(getattr(layer, "v_head_size", hs))
        return {
            "q": int(layer.total_num_heads) * hs,
            "k": int(layer.total_num_kv_heads) * hs,
            "v": int(layer.total_num_kv_heads) * v_hs,
        }
    if isinstance(layer, MergedColumnParallelLinear):
        out_sizes = getattr(layer, "output_sizes", None)
        if out_sizes is None or len(out_sizes) < len(part_keys):
            return None
        return {
            sid: int(sz) for (sid, _), sz in zip(part_keys, out_sizes[: len(part_keys)], strict=True)
        }
    return None


class OraExl3Config(QuantizationConfig):
    """vLLM ``QuantizationConfig`` for native ExLlamaV3 safetensors (``quant_method="exl3"``)."""

    def __init__(
        self,
        full_config: dict[str, Any] | None = None,
        *,
        manifest: NativeExl3Manifest | None = None,
    ) -> None:
        super().__init__()
        self.full_config: dict[str, Any] = dict(full_config or {})
        self._manifest: NativeExl3Manifest | None = manifest
        self._model_name: str | None = None
        self._revision: str | None = None
        self._manifest_load_format: str = "auto"
        self._ties_embeddings: bool = False
        self._verified_markers: set[str] = set()
        self._moe_vram_budget: MoeVramBudget | None = None
        self.packed_modules_mapping: dict[str, list[str]] = {}
        self.exclude_modules: list[str] = list(get_modelopt_exclusions(self.full_config))
        self._vllm_mappers: list[Any] = []
        self.hf_to_vllm_mapper: Any = None
        self._index_key: tuple[int, tuple[int, ...]] | None = None
        self._mapped_tensors: dict[str, NativeExl3TensorSpec] = {}
        self._mapped_plain_weights: frozenset[str] = frozenset()
        self._mapped_plain_biases: frozenset[str] = frozenset()
        self._mapped_plain_bare_keys: frozenset[str] = frozenset()
        self._weight_only_renames: dict[str, str] = {}

    def __repr__(self) -> str:
        n = 0 if self._manifest is None else len(self._manifest.tensors)
        return f"OraExl3Config(tensors={n})"

    @classmethod
    def get_name(cls) -> str:
        return "exl3"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "OraExl3Config":
        return cls(full_config=config)

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        del hf_config
        if (
            isinstance(hf_quant_cfg, dict)
            and str(hf_quant_cfg.get("quant_method", "")).strip().lower() == "exl3"
            and user_quant in (None, "exl3")
        ):
            return "exl3"
        return None

    def _resolve_moe_vram_budget(self) -> MoeVramBudget | None:
        return resolve_moe_vram_budget(self)

    def apply_vllm_mapper(self, hf_to_vllm_mapper: Any) -> None:
        if hf_to_vllm_mapper is not None:
            self._vllm_mappers.append(hf_to_vllm_mapper)
            self.hf_to_vllm_mapper = hf_to_vllm_mapper
            if isinstance(self.exclude_modules, list) and self.exclude_modules:
                self.exclude_modules = forward_map_exclusions(
                    self.exclude_modules, hf_to_vllm_mapper
                )
        self._index_key = None

    def _check_tied_lm_head(self, manifest: NativeExl3Manifest) -> None:
        if self._ties_embeddings:
            lm_heads = [p for p in manifest.tensors if _is_lm_head_prefix(p)]
            if lm_heads:
                raise ValueError(
                    f"Checkpoint has quantized EXL3 LM head {lm_heads[0]!r} with "
                    "tie_word_embeddings=true; untie embeddings or use an unquantized lm_head"
                )

    def maybe_update_config(
        self,
        model_name: str,
        hf_config: Any = None,
        revision: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._revision = revision
        self._ties_embeddings = _hf_config_ties_embeddings(hf_config)
        if self._manifest is None:
            fmt = _active_load_format()
            self._manifest = NativeExl3Manifest.from_model(
                model_name, revision=revision, load_format=fmt
            )
            self._manifest_load_format = fmt
            self._index_key = None
        self._check_tied_lm_head(self._manifest)

    def compile_cache_factors(self) -> dict[str, object]:
        if self._manifest is None:
            return {}
        return {"exl3_manifest_digest": self._require_manifest().digest}

    def has_native_exl3_lm_head(
        self, prefix: str, num_embeddings_padded: int, embedding_dim: int
    ) -> bool:
        if self._manifest is None:
            return False
        manifest = self._require_manifest()
        entry = self._lookup_exl3(prefix, manifest)
        return (
            entry is not None
            and entry.shape_n == int(num_embeddings_padded)
            and entry.shape_k == int(embedding_dim)
        )

    def validate_unquantized_embedding_present(self, prefix: str = "") -> None:
        if self._manifest is None:
            return
        manifest = self._require_manifest()
        self._ensure_mapped_index(manifest)
        if prefix:
            if self._lookup_exl3(prefix, manifest) is not None:
                raise ValueError(f"{prefix}: quantized EXL3 token embeddings are not supported")
            if not self._has_plain_weight(prefix, manifest):
                raise ValueError(
                    f"{prefix}: missing unquantized '.weight' for VocabParallelEmbedding"
                )
            return
        if not any(_is_embedding_prefix(p) for p in self._mapped_plain_weights):
            raise ValueError(
                "EXL3 checkpoint is missing required unquantized token embedding '.weight'"
            )

    def _require_manifest(self) -> NativeExl3Manifest:
        if self._manifest is None:
            raise RuntimeError(
                "OraExl3Config manifest is not initialized; maybe_update_config() must run first"
            )
        # During VllmConfig construction, maybe_update_config() runs before set_current_vllm_config(),
        # so an explicit --load-format hf/mistral only becomes visible once VllmConfig is active.
        cur_fmt = _active_load_format()
        if (
            self._model_name is not None
            and cur_fmt != self._manifest_load_format
            and Path(self._model_name).is_dir()
        ):
            self._manifest = NativeExl3Manifest.from_model(
                self._model_name, revision=self._revision, load_format=cur_fmt
            )
            self._manifest_load_format = cur_fmt
            self._index_key = None
            self._check_tied_lm_head(self._manifest)
        return self._manifest

    def _ensure_mapped_index(self, manifest: NativeExl3Manifest) -> None:
        mappers = active_mappers(self)
        key = (id(manifest), tuple(id(m) for m in mappers))
        if self._index_key == key:
            return
        if not mappers:
            self._mapped_tensors = dict(manifest.tensors)
            self._mapped_plain_weights = manifest.plain_weights
            self._mapped_plain_biases = manifest.plain_biases
            self._mapped_plain_bare_keys = manifest.plain_bare_keys
            self._weight_only_renames = {}
            self._index_key = key
            return

        map_fns: list[Callable[[str], str | None]] = []
        for mapper in mappers:
            rm = mapper.get_rename_mapper() if hasattr(mapper, "get_rename_mapper") else mapper
            fn = getattr(rm, "map_name", None) or getattr(rm, "_map_name", None)
            if callable(fn):
                map_fns.append(fn)
        if not map_fns:
            self._mapped_tensors = dict(manifest.tensors)
            self._mapped_plain_weights = manifest.plain_weights
            self._mapped_plain_biases = manifest.plain_biases
            self._mapped_plain_bare_keys = manifest.plain_bare_keys
            self._weight_only_renames = {}
            self._index_key = key
            return

        def _apply_seq(name: str) -> str | None:
            cur: str | None = name
            for fn in map_fns:
                if cur is None:
                    return None
                cur = fn(cur)
            return cur

        mapped_t: dict[str, NativeExl3TensorSpec] = {}
        weight_only: dict[str, str] = {}
        for raw_pfx, spec in manifest.tensors.items():
            mw = _apply_seq(f"{raw_pfx}.weight")
            if mw is None or not mw.endswith(".weight"):
                continue
            vpfx = mw[: -len(".weight")]
            if vpfx in mapped_t and mapped_t[vpfx].prefix != raw_pfx:
                raise ValueError(
                    f"EXL3 manifest: conflicting mapped vLLM prefix {vpfx!r} from "
                    f"{mapped_t[vpfx].prefix!r} and {raw_pfx!r}"
                )
            mapped_t[vpfx] = spec
            if _apply_seq(f"{raw_pfx}.qtip_su") != f"{vpfx}.qtip_su":
                weight_only[raw_pfx] = vpfx

        mapped_p: set[str] = set()
        for raw_pfx in manifest.plain_weights:
            mw = _apply_seq(f"{raw_pfx}.weight")
            if mw is not None and mw.endswith(".weight"):
                mapped_p.add(mw[: -len(".weight")])

        mapped_bias: set[str] = set()
        for raw_pfx in manifest.plain_biases:
            mb = _apply_seq(f"{raw_pfx}.bias")
            if mb is not None and mb.endswith(".bias"):
                mapped_bias.add(mb[: -len(".bias")])

        mapped_b: set[str] = set()
        for raw_key in manifest.plain_bare_keys:
            mk = _apply_seq(raw_key)
            if mk is not None:
                mapped_b.add(mk)

        self._mapped_tensors = mapped_t
        self._mapped_plain_weights = frozenset(mapped_p)
        self._mapped_plain_biases = frozenset(mapped_bias)
        self._mapped_plain_bare_keys = frozenset(mapped_b)
        self._weight_only_renames = weight_only
        self._index_key = key

    def _lookup_exl3(self, prefix: str, manifest: NativeExl3Manifest) -> NativeExl3TensorSpec | None:
        self._ensure_mapped_index(manifest)
        hit = self._mapped_tensors.get(prefix)
        if hit is not None:
            return hit
        for cand in prefix_variants(prefix, None):
            hit = self._mapped_tensors.get(cand)
            if hit is not None:
                return hit
        return None

    def _has_plain_weight(self, prefix: str, manifest: NativeExl3Manifest) -> bool:
        self._ensure_mapped_index(manifest)
        if prefix in self._mapped_plain_weights:
            return True
        return any(cand in self._mapped_plain_weights for cand in prefix_variants(prefix, None))

    def _has_plain_bias(self, prefix: str, manifest: NativeExl3Manifest) -> bool:
        self._ensure_mapped_index(manifest)
        if prefix in self._mapped_plain_biases:
            return True
        return any(cand in self._mapped_plain_biases for cand in prefix_variants(prefix, None))

    def _marker_validator(
        self, entries: Sequence[NativeExl3TensorSpec]
    ) -> Callable[[], None] | None:
        required = tuple(dict.fromkeys((e.prefix, e.marker) for e in entries if e.marker is not None))
        if not required:
            return None

        def _check() -> None:
            missing = [f"{pfx}.{mk}" for pfx, mk in required if pfx not in self._verified_markers]
            if missing:
                raise ValueError(
                    f"EXL3 codebook marker(s) were declared in safetensors headers but never loaded "
                    f"and validated (first: {missing[:4]})"
                )
            for pfx, _ in required:
                self._verified_markers.discard(pfx)

        return _check

    def _transform_native_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        manifest = self._require_manifest()
        self._ensure_mapped_index(manifest)
        stream_seen: set[str] = set()
        try:
            for name, tensor in weights:
                prefix, sep, suffix = name.rpartition(".")
                if sep and suffix == "g_idx":
                    continue
                if sep and suffix in EXL3_MARKER_VALUES:
                    spec = manifest.tensors.get(prefix) or self._lookup_exl3(prefix, manifest)
                    if spec is None:
                        raise ValueError(
                            f"{name}: unexpected EXL3 codebook marker '.{suffix}' not present in manifest"
                        )
                    if spec.marker != suffix:
                        raise ValueError(
                            f"{name}: EXL3 codebook marker '.{suffix}' does not match manifest marker "
                            f"{spec.marker!r} for {spec.prefix!r}"
                        )
                    _validate_marker_tensor_value(name, suffix, tensor)
                    if spec.prefix in stream_seen:
                        raise ValueError(
                            f"{name}: duplicate EXL3 codebook marker '.{suffix}' for {spec.prefix!r}"
                        )
                    stream_seen.add(spec.prefix)
                    self._verified_markers.add(spec.prefix)
                    continue
                if sep and suffix in ("su", "sv"):
                    if (
                        manifest.tensors.get(prefix) is not None
                        or self._lookup_exl3(prefix, manifest) is not None
                    ):
                        raise ValueError(
                            f"{name}: legacy packed '.{suffix}' sign vector is not supported; "
                            "expected float16 '.suh'/'.svh'"
                        )
                if sep and suffix == "trellis":
                    yield f"{prefix}.weight", tensor
                    continue
                if sep and suffix in ("suh", "svh"):
                    new_sfx = "qtip_su" if suffix == "suh" else "qtip_sv"
                    out_pfx = self._weight_only_renames.get(prefix, prefix)
                    yield f"{out_pfx}.{new_sfx}", tensor
                    continue
                yield name, tensor
        except BaseException:
            # Roll back partial receipts from a failed/aborted stream so a subsequent empty
            # stream cannot pass validation and a valid retry does not trip duplicate checks.
            for pfx in stream_seen:
                self._verified_markers.discard(pfx)
            raise

    def get_checkpoint_weight_mapper(self) -> WeightsMapper:  # type: ignore[override]
        return WeightsMapper(weights_transforms=[self._transform_native_weights])

    def _has_complete_plain_moe_weights(
        self, prefix: str, num_experts: int, act_name: str | None, manifest: NativeExl3Manifest
    ) -> bool:
        self._ensure_mapped_index(manifest)
        req_sets: tuple[tuple[str, ...], ...] = (
            (
                ("gate_proj", "up_proj", "down_proj"),
                ("w1", "w3", "w2"),
                ("gate_up_proj", "down_proj"),
                ("w13", "w2"),
            )
            if act_name != "clamped_relu2"
            else (("w1", "w2"),)
        )
        stacked_pairs = (
            (("gate_up_proj", "down_proj"), ("w13", "w2"))
            if act_name != "clamped_relu2"
            else (("w1", "w2"),)
        )
        for cand in prefix_variants(prefix, None):
            # Stacked all-expert unquantized tensors
            for p13, p2 in stacked_pairs:
                k13, k2 = f"{cand}.{p13}", f"{cand}.{p2}"
                if (k13 in self._mapped_plain_weights and k2 in self._mapped_plain_weights) or (
                    k13 in self._mapped_plain_bare_keys and k2 in self._mapped_plain_bare_keys
                ):
                    return True
            # Complete per-expert unquantized tensors across all experts [0..num_experts)
            for req in req_sets:
                if all(
                    f"{cand}.{e}.{proj}" in self._mapped_plain_weights
                    for e in range(num_experts)
                    for proj in req
                ):
                    return True
        return False

    def _resolve_moe_method(
        self, layer: RoutedExperts, prefix: str, manifest: NativeExl3Manifest
    ) -> QuantizeMethodBase | None:
        self._ensure_mapped_index(manifest)
        moe_cfg = layer.moe_config
        num_experts = int(moe_cfg.num_experts)
        act_name = _ora_moe_activation_name(moe_cfg.activation)
        matched_by_exp: dict[int, dict[str, NativeExl3TensorSpec]] = {}
        matched_base: str | None = None

        for cand in prefix_variants(prefix, None):
            pfx_dot = f"{cand}."
            found: dict[int, dict[str, NativeExl3TensorSpec]] = {}
            for key, spec in self._mapped_tensors.items():
                if not key.startswith(pfx_dot):
                    continue
                tail = key[len(pfx_dot) :]
                m = _MOE_EXPERT_LEAF_RE.match(tail)
                if m is None:
                    continue
                e_idx, proj = int(m.group(1)), m.group(2)
                if proj in ("gate_up_proj", "w13"):
                    raise ValueError(
                        f"{prefix}: fused per-expert native EXL3 '{proj}.trellis' is not supported"
                    )
                found.setdefault(e_idx, {})[proj] = spec
            if found:
                matched_by_exp = found
                matched_base = cand
                break

        if not matched_by_exp:
            if self._has_complete_plain_moe_weights(prefix, num_experts, act_name, manifest):
                return None
            raise ValueError(
                f"{prefix}: missing complete native EXL3 '.trellis' or unquantized '.weight' coverage "
                f"for {num_experts} MoE experts"
            )

        if getattr(layer, "apply_router_weight_on_input", False):
            raise ValueError(
                f"{prefix}: native EXL3 MoE does not support apply_router_weight_on_input=True"
            )

        out_of_range = sorted(e for e in matched_by_exp if e < 0 or e >= num_experts)
        if out_of_range:
            raise ValueError(
                f"{prefix}: native EXL3 MoE expert index out of [0, {num_experts}): {out_of_range[:4]}"
            )

        if act_name is None:
            raise ValueError(
                f"{prefix}: native EXL3 MoE requires SiLU or CLAMPED_RELU2_NO_MUL "
                f"(got {moe_cfg.activation})"
            )

        exp_h = int(moe_cfg.hidden_dim)
        exp_i = int(moe_cfg.intermediate_size)

        if act_name == "silu":
            # Normalize both canonical (gate_proj/up_proj/down_proj) and Mixtral (w1/w3/w2) spellings
            # and route all gated native EXL3 MoE through OraExpertBucketsMoEMethod (independent suh,
            # mixed-rate or uniform, TP>=1, EP=DP=PCP=1).
            norm_by_exp: dict[int, dict[str, NativeExl3TensorSpec]] = {}
            for e_idx, proj_map in matched_by_exp.items():
                dst_map: dict[str, NativeExl3TensorSpec] = {}
                for raw_proj, sp in proj_map.items():
                    canon = _BUCKET_PROJ_ALIASES.get(raw_proj)
                    if canon is None:
                        raise ValueError(
                            f"{prefix}: unexpected native EXL3 SiLU MoE projection {raw_proj!r}"
                        )
                    if canon in dst_map:
                        raise ValueError(
                            f"{prefix}: expert {e_idx} has conflicting alias projections for {canon!r}"
                        )
                    dst_map[canon] = sp
                norm_by_exp[e_idx] = dst_map

            req_projs = ("gate_proj", "up_proj", "down_proj")
            missing = [
                f"{matched_base}.{e}.{proj}"
                for e in range(num_experts)
                for proj in req_projs
                if proj not in norm_by_exp.get(e, {})
            ]
            if missing:
                raise ValueError(
                    f"{prefix}: incomplete native EXL3 MoE coverage ({len(missing)} missing expert "
                    f"projections, first: {missing[:4]})"
                )

            all_entries: list[NativeExl3TensorSpec] = []
            formats_cfg: dict[str, dict[str, Any]] = {}
            entry: dict[str, Any] = {"formats": formats_cfg}
            for proj in req_projs:
                want_k, want_n = (exp_i, exp_h) if proj == "down_proj" else (exp_h, exp_i)
                names: list[str] = []
                for e in range(num_experts):
                    sp = norm_by_exp[e][proj]
                    if (sp.shape_k, sp.shape_n) != (want_k, want_n):
                        raise ValueError(
                            f"{prefix}: expert {e} {proj} trellis shape (N={sp.shape_n}, K={sp.shape_k}) "
                            f"does not match MoE global shape (N={want_n}, K={want_k})"
                        )
                    all_entries.append(sp)
                    lbl = sp.format_label
                    if lbl not in formats_cfg:
                        formats_cfg[lbl] = sp.to_bucket_format_entry()
                    names.append(lbl)
                entry[proj] = names

            return OraExpertBucketsMoEMethod(
                moe_cfg,
                prefix,
                entry,
                moe_vram_budget=self._resolve_moe_vram_budget(),
                post_load_validator=self._marker_validator(all_entries),
            )

        # Non-gated clamped_relu2 path (w1 / w2 uniform native EXL3 MoE)
        all_projs = {p for d in matched_by_exp.values() for p in d}
        if not all_projs.issubset({"w1", "w2"}):
            raise ValueError(
                f"{prefix}: clamped_relu2 native EXL3 MoE expects ('w1', 'w2'), got {sorted(all_projs)}"
            )
        missing = [
            f"{matched_base}.{e}.{proj}"
            for e in range(num_experts)
            for proj in ("w1", "w2")
            if proj not in matched_by_exp.get(e, {})
        ]
        if missing:
            raise ValueError(
                f"{prefix}: incomplete native EXL3 MoE coverage ({len(missing)} missing expert "
                f"projections, first: {missing[:4]})"
            )
        all_entries = []
        for e in range(num_experts):
            for proj, want_k, want_n in (("w1", exp_h, exp_i), ("w2", exp_i, exp_h)):
                sp = matched_by_exp[e][proj]
                if (sp.shape_k, sp.shape_n) != (want_k, want_n):
                    raise ValueError(
                        f"{prefix}: expert {e} {proj} trellis shape (N={sp.shape_n}, K={sp.shape_k}) "
                        f"does not match MoE global shape (N={want_n}, K={want_k})"
                    )
                all_entries.append(sp)
        w1_labels = {matched_by_exp[e]["w1"].format_label for e in range(num_experts)}
        w2_labels = {matched_by_exp[e]["w2"].format_label for e in range(num_experts)}
        if len(w1_labels) != 1 or len(w2_labels) != 1:
            raise ValueError(
                f"{prefix}: mixed-rate clamped_relu2 native EXL3 MoE "
                f"(w1={sorted(w1_labels)}, w2={sorted(w2_labels)}) is not supported"
            )
        return OraExactWireMoEMethod(
            {
                "w13": matched_by_exp[0]["w1"].to_layer_spec(),
                "w2": matched_by_exp[0]["w2"].to_layer_spec(),
            },
            moe_cfg,
            prefix=prefix,
            moe_vram_budget=self._resolve_moe_vram_budget(),
            track_completeness=True,
            post_load_validator=self._marker_validator(all_entries),
        )

    def _resolve_dense_method(
        self, layer: LinearBase, prefix: str, manifest: NativeExl3Manifest
    ) -> QuantizeMethodBase:
        part_keys = _fused_partition_keys(
            prefix, layer, getattr(self, "packed_modules_mapping", None)
        )
        parent = prefix.rsplit(".", 1)[0] if "." in prefix else ""
        leaf = prefix.rsplit(".", 1)[-1]
        needs_bias = bool(getattr(layer, "has_bias", False))

        if part_keys is None:
            entry = self._lookup_exl3(prefix, manifest)
            if entry is None:
                if self._has_plain_weight(prefix, manifest):
                    if needs_bias and not self._has_plain_bias(prefix, manifest):
                        raise ValueError(f"{prefix}: missing required '.bias' tensor in checkpoint")
                    return UnquantizedLinearMethod()
                raise ValueError(
                    f"{prefix}: missing checkpoint weight (neither native EXL3 '.trellis' nor '.weight' found)"
                )
            if leaf == "kv_b_proj":
                raise ValueError(
                    f"{prefix}: quantized native EXL3 MLA 'kv_b_proj.trellis' is not supported "
                    "(stock vLLM MLA retains dequantized W_UK/W_UV copies alongside compressed weights); "
                    "keep kv_b_proj unquantized as '.weight'"
                )
            if needs_bias and not self._has_plain_bias(prefix, manifest):
                raise ValueError(f"{prefix}: missing required '.bias' tensor in checkpoint")
            _validate_dense_layer_global_shape(prefix, layer, entry)
            return OraLinearMethod(
                [(leaf, entry.to_layer_spec())],
                prefix=prefix,
                track_completeness=True,
                post_load_validator=self._marker_validator((entry,)),
                expected_segment_shapes={(0,): (entry.shape_k, entry.shape_n)},
            )

        alt_map: dict[str, str] = {}
        if part_keys == [("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")]:
            alt_map = {"q": "wq", "k": "wk", "v": "wv"}
        elif part_keys == [("0", "gate_proj"), ("1", "up_proj")]:
            alt_map = {"0": "w1", "1": "w3"}

        def _cand_prefixes(sid: str, hf_leaf: str) -> list[str]:
            cands = [
                f"{prefix}.{sid}",
                f"{parent}.{hf_leaf}" if parent and not hf_leaf.isdigit() else f"{prefix}.{hf_leaf}",
            ]
            alt_lf = alt_map.get(sid)
            if alt_lf:
                cands.append(f"{parent}.{alt_lf}" if parent else alt_lf)
            return cands

        def _lookup_part(sid: str, hf_leaf: str) -> NativeExl3TensorSpec | None:
            for cand in _cand_prefixes(sid, hf_leaf):
                hit = self._lookup_exl3(cand, manifest)
                if hit is not None:
                    return hit
            return None

        def _has_plain_part(sid: str, hf_leaf: str) -> bool:
            return any(self._has_plain_weight(cand, manifest) for cand in _cand_prefixes(sid, hf_leaf))

        def _has_bias_part(sid: str, hf_leaf: str) -> bool:
            return any(self._has_plain_bias(cand, manifest) for cand in _cand_prefixes(sid, hf_leaf))

        found_parts: list[tuple[str, str, NativeExl3TensorSpec | None]] = [
            (sid, hf_leaf, _lookup_part(sid, hf_leaf)) for sid, hf_leaf in part_keys
        ]
        layer_sids = _layer_shard_ids(layer, len(part_keys))
        part_global_n = _fused_layer_expected_global_n(layer, part_keys)

        if all(sp is None for _, _, sp in found_parts):
            whole = self._lookup_exl3(prefix, manifest)
            if whole is not None:
                if needs_bias and not self._has_plain_bias(prefix, manifest):
                    raise ValueError(f"{prefix}: missing required fused '.bias' tensor in checkpoint")
                if part_global_n is not None and hasattr(layer, "input_size"):
                    want_k = int(layer.input_size)
                    want_n = sum(part_global_n.values())
                    if (whole.shape_k, whole.shape_n) != (want_k, want_n):
                        raise ValueError(
                            f"{prefix}: whole-fused EXL3 trellis shape (N={whole.shape_n}, K={whole.shape_k}) "
                            f"does not match layer global shape (N={want_n}, K={want_k})"
                        )
                grp = tuple(layer_sids)
                return OraLinearMethod(
                    [(sid, whole.to_layer_spec()) for sid, _ in part_keys],
                    prefix=prefix,
                    track_completeness=True,
                    post_load_validator=self._marker_validator((whole,)),
                    shared_exl3_groups=(grp,),
                    expected_segment_shapes={grp: (whole.shape_k, whole.shape_n)},
                )
            has_whole_plain = self._has_plain_weight(prefix, manifest)
            if has_whole_plain or all(_has_plain_part(sid, hf_leaf) for sid, hf_leaf in part_keys):
                if needs_bias and not (
                    self._has_plain_bias(prefix, manifest)
                    or all(_has_bias_part(sid, hf_leaf) for sid, hf_leaf in part_keys)
                ):
                    raise ValueError(f"{prefix}: missing required '.bias' tensor(s) in checkpoint")
                return UnquantizedLinearMethod()
            missing_parts = [
                f"{sid}({hf_leaf})"
                for sid, hf_leaf in part_keys
                if not _has_plain_part(sid, hf_leaf)
            ]
            raise ValueError(
                f"{prefix}: missing checkpoint weights for fused linear partitions {missing_parts}"
            )

        # Group logical partitions by shared physical EXL3 tensor prefix (e.g. Qwen3.5 in_proj_qkv
        # supplying shards (0, 1, 2) of in_proj_qkvz) so width validation and segment merging match
        # physical checkpoint tensors rather than individual logical slices.
        phys_groups: dict[str, list[tuple[str | int, str, NativeExl3TensorSpec]]] = {}
        matched_entries: list[NativeExl3TensorSpec] = []
        shard_specs: list[tuple[str, LayerSpec]] = []
        for lsid, (sid, hf_leaf, sp) in zip(layer_sids, found_parts, strict=True):
            if needs_bias and not (
                self._has_plain_bias(prefix, manifest) or _has_bias_part(sid, hf_leaf)
            ):
                raise ValueError(
                    f"{prefix}: missing required '.bias' for fused partition {sid!r} ({hf_leaf!r})"
                )
            if sp is not None:
                phys_groups.setdefault(sp.prefix, []).append((lsid, sid, sp))
                matched_entries.append(sp)
                shard_specs.append((sid, sp.to_layer_spec()))
            elif _has_plain_part(sid, hf_leaf):
                shard_specs.append((sid, UnquantizedSpec()))
            else:
                raise ValueError(
                    f"{prefix}: missing checkpoint weight for fused partition {sid!r} ({hf_leaf!r})"
                )

        shared_groups: list[tuple[str | int, ...]] = []
        expected_seg_shapes: dict[tuple[str | int, ...], tuple[int, int]] = {}
        for _phys_pfx, items in phys_groups.items():
            sp = items[0][2]
            grp_lsids = tuple(it[0] for it in items)
            if len(grp_lsids) > 1:
                shared_groups.append(grp_lsids)
            if part_global_n is not None and hasattr(layer, "input_size"):
                want_k = int(layer.input_size)
                want_n = sum(part_global_n[it[1]] for it in items)
                if (sp.shape_k, sp.shape_n) != (want_k, want_n):
                    raise ValueError(
                        f"{prefix}[shards={grp_lsids}]: native EXL3 trellis shape "
                        f"(N={sp.shape_n}, K={sp.shape_k}) does not match combined global shape "
                        f"(N={want_n}, K={want_k})"
                    )
            expected_seg_shapes[grp_lsids] = (sp.shape_k, sp.shape_n)

        return OraLinearMethod(
            shard_specs,
            prefix=prefix,
            track_completeness=True,
            post_load_validator=self._marker_validator(matched_entries),
            shared_exl3_groups=tuple(shared_groups),
            expected_segment_shapes=expected_seg_shapes,
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        _prepare_runtime_once()
        manifest = self._require_manifest()

        is_backbone = _is_backbone_model()
        exclusions = effective_exclusions(self) or ()
        if exclusions and _is_excluded(prefix, exclusions, active_mappers(self)):
            if isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
            if isinstance(layer, (VocabParallelEmbedding, ParallelLMHead)):
                if not is_backbone and _should_use_lazy_draft_vocab(ora_managed=True):
                    return _LazyDraftVocabMethod(prefix=prefix)
                if (
                    is_backbone
                    and isinstance(layer, VocabParallelEmbedding)
                    and not isinstance(layer, ParallelLMHead)
                    and host_embedding_enabled()
                ):
                    return _HostUnquantizedEmbeddingMethod()
            return None

        if isinstance(layer, ParallelLMHead):
            entry = self._lookup_exl3(prefix, manifest)
            needs_bias = bool(getattr(layer, "has_bias", False))
            if entry is None:
                if self._has_plain_weight(prefix, manifest) or self._ties_embeddings:
                    if needs_bias and not self._has_plain_bias(prefix, manifest):
                        raise ValueError(f"{prefix}: missing required '.bias' for ParallelLMHead")
                    return (
                        None
                        if is_backbone or not _should_use_lazy_draft_vocab(ora_managed=True)
                        else _LazyDraftVocabMethod(prefix=prefix)
                    )
                if not is_backbone:
                    return (
                        _LazyDraftVocabMethod(prefix=prefix)
                        if _should_use_lazy_draft_vocab(ora_managed=True)
                        else None
                    )
                raise ValueError(
                    f"{prefix}: missing both native EXL3 '.trellis' and unquantized '.weight' "
                    "for untied ParallelLMHead"
                )
            if needs_bias and not self._has_plain_bias(prefix, manifest):
                raise ValueError(f"{prefix}: missing required '.bias' for ParallelLMHead")
            vocab_padded = int(getattr(layer, "num_embeddings_padded", 0))
            embed_dim = int(getattr(layer, "embedding_dim", 0))
            if vocab_padded != entry.shape_n or embed_dim != entry.shape_k:
                raise ValueError(
                    f"{prefix}: native EXL3 lm_head trellis shape (N={entry.shape_n}, K={entry.shape_k}) "
                    f"does not match ParallelLMHead (num_embeddings_padded={vocab_padded}, "
                    f"embedding_dim={embed_dim})"
                )
            return OraLinearMethod(
                [(prefix.rsplit(".", 1)[-1], entry.to_layer_spec())],
                prefix=prefix,
                track_completeness=True,
                post_load_validator=self._marker_validator((entry,)),
                expected_segment_shapes={(0,): (entry.shape_k, entry.shape_n)},
            )

        if isinstance(layer, VocabParallelEmbedding):
            if not is_backbone:
                return (
                    _LazyDraftVocabMethod(prefix=prefix)
                    if _should_use_lazy_draft_vocab(ora_managed=True)
                    else None
                )
            self.validate_unquantized_embedding_present(prefix)
            if host_embedding_enabled():
                return _HostUnquantizedEmbeddingMethod()
            return None

        if isinstance(layer, RoutedExperts):
            return self._resolve_moe_method(layer, prefix, manifest)

        if isinstance(layer, LinearBase):
            return self._resolve_dense_method(layer, prefix, manifest)

        return None
