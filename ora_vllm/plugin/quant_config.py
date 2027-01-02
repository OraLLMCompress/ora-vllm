"""vLLM ``QuantizationConfig`` registrations for ``ora-vllm``.

- ``OraConfig`` (registered under ``"ora"``): serves Ora exact-wire EXL3 / GGUF
  checkpoints (``quant_method="ora"``, ``ora_format_version=1``) with strict
  weight-completeness tracking for Ora-quantized layers, early safetensors
  vision-encoder header verification, and post-load weight/stacked-shard checks
  on unquantized vision ``LinearBase`` layers (stock ``DefaultModelLoader`` does
  not track ``quant_config=None`` towers, non-``LinearBase`` vision modules, or
  absent biases on non-stacked linears).
- ``OraHummingConfig`` (registered under ``"humming"``): handles Ora EXL3 and
  GGUF exact-wire checkpoints (dense, bucketed MoE, uniform/mixed MoE, GGUF
  embeddings/lm_head) and delegates any pure upstream ``humming`` layer straight
  to unmodified stock ``HummingConfig.get_quant_method``.
- ``OraModelOptMixedConfig`` (registered under ``"modelopt_mixed"``): claims
  ModelOpt ``MIXED_PRECISION`` checkpoints carrying Ora GGUF ``block_quant``
  recipes or ``gguf_embeddings`` (including direct ``ora_gguf`` streams) and
  delegates pure vendor ModelOpt FP8/NVFP4/W4A16_NVFP4/MXFP8 checkpoints
  unchanged to stock ``ModelOptMixedPrecisionConfig``.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import (
    LinearBase,
    StackedColumnParallelLinear,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.humming import HummingConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptMixedPrecisionConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.transformers_utils.config import get_safetensors_params_metadata

from ora_vllm.kernels.exact_wire import precompile
from ora_vllm.plugin.compat import maybe_install_sm89_dsa_compat
from ora_vllm.plugin.compile_cache import key_compile_cache
from ora_vllm.plugin.embedding import (
    OraGGUFEmbeddingMethod,
    _HostUnquantizedEmbeddingMethod,
    _is_backbone_model,
    _LazyDraftVocabMethod,
    _should_use_lazy_draft_vocab,
    host_embedding_enabled,
    modelopt_gguf_embedding_spec,
    resolve_gguf_embedding_spec,
)
from ora_vllm.plugin.linear import OraLinearMethod
from ora_vllm.plugin.lm_head import OraExl3LMHeadMethod, resolve_lm_head_trellis_spec
from ora_vllm.plugin.moe import (
    OraExactWireMoEMethod,
    OraExpertBucketsMoEMethod,
    expert_formats_entry,
)
from ora_vllm.plugin.moe.budget import MoeVramBudget, resolve_moe_vram_budget
from ora_vllm.plugin.recipe import (
    ExactWireExl3Spec,
    ExactWireGgufSpec,
    HummingBlockSpec,
    UnquantizedSpec,
    UpstreamHummingSpec,
    _is_excluded,
    active_mappers,
    canonical_block_quant_format,
    effective_exclusions,
    forward_map_exclusions,
    forward_map_quantized_layers,
    get_modelopt_exclusions,
    get_modelopt_quantized_layers,
    has_vision_encoder_weights,
    is_modelopt_gguf_config,
    is_vision_prefix,
    prefix_variants,
    resolve_dense_specs,
    resolve_moe_sublayer_specs,
)
from ora_vllm.plugin.safetensors_io import read_local_safetensors_metadata_strict

logger = logging.getLogger("ora_vllm.quant_config")


def _prepare_runtime_once() -> None:
    key_compile_cache()
    vcfg = get_current_vllm_config_or_none()
    if vcfg is not None:
        maybe_install_sm89_dsa_compat(vcfg)
        mc = getattr(vcfg, "model_config", None)
        sc = getattr(vcfg, "scheduler_config", None)
        if mc is not None and sc is not None:
            precompile.enable(int(sc.max_num_batched_tokens), mc.dtype)


def _resolve_ora_quant_method(
    full_config: dict[str, Any],
    layer: torch.nn.Module,
    prefix: str,
    *,
    is_modelopt: bool,
    hf_to_vllm_mapper: Any = None,
    packed_modules_mapping: dict[str, list[str]] | None = None,
    moe_vram_budget: MoeVramBudget | None = None,
    track_completeness: bool = False,
    quantized_layers_override: Mapping[str, Any] | None = None,
    exclusions_override: Sequence[str] | None = None,
    allow_upstream_humming: bool = True,
) -> tuple[bool, QuantizeMethodBase | None]:
    """Return ``(handled, method_or_None)`` for Ora-owned GGUF/EXL3 layers."""
    _prepare_runtime_once()

    # 1. Embeddings & LM heads (VocabParallelEmbedding / ParallelLMHead)
    exclusions = (
        tuple(exclusions_override)
        if exclusions_override is not None
        else get_modelopt_exclusions(full_config)
    )
    if isinstance(layer, (VocabParallelEmbedding, ParallelLMHead)):
        is_backbone = _is_backbone_model()
        vocab_excluded = _is_excluded(prefix, exclusions, hf_to_vllm_mapper)
        if not vocab_excluded:
            if isinstance(layer, ParallelLMHead):
                trellis = resolve_lm_head_trellis_spec(full_config, prefix, hf_to_vllm_mapper)
                if trellis is not None:
                    return True, OraExl3LMHeadMethod(trellis, prefix=prefix)
            spec = resolve_gguf_embedding_spec(full_config, prefix)
            if spec is not None:
                return True, OraGGUFEmbeddingMethod(
                    spec, prefix=prefix, track_completeness=track_completeness
                )
            if is_modelopt:
                ql = (
                    quantized_layers_override
                    if quantized_layers_override is not None
                    else get_modelopt_quantized_layers(full_config)
                )
                for cand in prefix_variants(prefix, hf_to_vllm_mapper):
                    if cand in ql:
                        fmt = canonical_block_quant_format(ql[cand])
                        if fmt is not None:
                            vocab = int(getattr(layer, "org_vocab_size", getattr(layer, "num_embeddings", 0)))
                            hidden = int(getattr(layer, "embedding_dim", 0))
                            return True, OraGGUFEmbeddingMethod(
                                modelopt_gguf_embedding_spec(fmt, vocab, hidden),
                                prefix=prefix,
                                track_completeness=track_completeness,
                            )
        if not is_backbone and _should_use_lazy_draft_vocab(ora_managed=True):
            return True, _LazyDraftVocabMethod(prefix=prefix)
        if (
            is_backbone
            and isinstance(layer, VocabParallelEmbedding)
            and not isinstance(layer, ParallelLMHead)
            and host_embedding_enabled()
        ):
            return True, _HostUnquantizedEmbeddingMethod()
        return False, None

    # 2. Routed MoE experts
    if isinstance(layer, RoutedExperts):
        if _is_excluded(prefix, exclusions, hf_to_vllm_mapper):
            return False, None
        bucket_entry = expert_formats_entry(full_config, prefix, hf_to_vllm_mapper)
        if bucket_entry is not None:
            return True, OraExpertBucketsMoEMethod(
                layer.moe_config, prefix, bucket_entry, moe_vram_budget=moe_vram_budget
            )
        sub_specs = resolve_moe_sublayer_specs(
            full_config,
            prefix,
            is_modelopt=is_modelopt,
            hf_to_vllm_mapper=hf_to_vllm_mapper,
            quantized_layers_override=quantized_layers_override,
            exclusions_override=exclusions_override,
        )
        if sub_specs is None:
            return False, None
        s13, s2 = sub_specs["w13"], sub_specs["w2"]
        if isinstance(s13, (ExactWireGgufSpec, ExactWireExl3Spec)) and isinstance(
            s2, (ExactWireGgufSpec, ExactWireExl3Spec)
        ):
            return True, OraExactWireMoEMethod(
                sub_specs,
                layer.moe_config,
                prefix=prefix,
                moe_vram_budget=moe_vram_budget,
                track_completeness=track_completeness,
            )
        if isinstance(s13, UpstreamHummingSpec) and isinstance(s2, UpstreamHummingSpec):
            if not allow_upstream_humming:
                raise ValueError(
                    f"{prefix}: quant_method='ora' does not support upstream humming MoE specs "
                    f"(w13={s13.raw_config!r}, w2={s2.raw_config!r})"
                )
            return False, None
        raise ValueError(
            f"{prefix}: unsupported MoE quantization specs w13={s13!r}, w2={s2!r} "
            "(exact-wire MoE supports the 16 GGUF exact-wire formats and EXL3; Q8_0/Q2_0 MoE is unsupported)"
        )

    # 3. Dense linears
    if isinstance(layer, LinearBase):
        shard_specs = resolve_dense_specs(
            full_config,
            layer,
            prefix,
            is_modelopt=is_modelopt,
            hf_to_vllm_mapper=hf_to_vllm_mapper,
            packed_modules_mapping=packed_modules_mapping,
            quantized_layers_override=quantized_layers_override,
            exclusions_override=exclusions_override,
        )
        if shard_specs is None:
            return False, None
        specs = [sp for _, sp in shard_specs]
        if all(isinstance(sp, UnquantizedSpec) for sp in specs):
            return True, UnquantizedLinearMethod()
        if all(isinstance(sp, UpstreamHummingSpec) for sp in specs):
            if not allow_upstream_humming:
                raise ValueError(
                    f"{prefix}: quant_method='ora' does not support upstream humming linear spec "
                    "(only Ora exact-wire GGUF/EXL3, Q8_0/Q2_0 block_quant, and unquantized layers are supported)"
                )
            return False, None
        if all(
            isinstance(sp, (ExactWireGgufSpec, ExactWireExl3Spec, HummingBlockSpec, UnquantizedSpec))
            for sp in specs
        ):
            return True, OraLinearMethod(
                shard_specs, prefix=prefix, track_completeness=track_completeness
            )
        raise ValueError(
            f"{prefix}: unsupported mixed shard specs {[type(sp).__name__ for sp in specs]}"
        )

    return False, None


def _normalize_mtp_prefix_keys(mapping: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize ``model.mtp.`` keys to ``mtp.`` so stock MTP remappers (e.g. Qwen4Exp)
    shift checkpoint-relative indices while ``prefix_variants`` still matches both spellings."""
    out: dict[str, Any] = {}
    for k, v in mapping.items():
        canon = k[len("model.") :] if k.startswith("model.mtp.") else k
        if canon not in out:
            out[canon] = v
        elif k not in out:
            out[k] = v
    return out


def _normalize_mtp_exclusions(exclusions: list[str]) -> list[str]:
    out: list[str] = []
    for pat in exclusions:
        canon = pat[len("model.") :] if pat.startswith("model.mtp.") else pat
        if canon not in out:
            out.append(canon)
    return out


class OraHummingConfig(HummingConfig):
    """Drop-in ``"humming"`` config adding EXL3 and GGUF exact-wire support while preserving
    stock upstream ``humming-kernels`` layers unchanged."""

    def __init__(self, full_config: dict[str, Any] | None = None):
        super().__init__(full_config=full_config)
        # Keep packed_modules_mapping per-instance so target and draft configs never mutate
        # upstream HummingConfig's shared class dictionary.
        self.packed_modules_mapping: dict[str, list[str]] = dict(
            getattr(self, "packed_modules_mapping", None) or {}
        )
        self.exclude_modules: list[str] = _normalize_mtp_exclusions(
            list(get_modelopt_exclusions(self.full_config))
        )
        self._vllm_mappers: list[Any] = []
        # Resolved lazily under the worker's active VllmConfig so target configs created during
        # VllmConfig.__post_init__ share the same combined per-engine budget as speculative drafts.
        self._moe_vram_budget: MoeVramBudget | None = None

    def _resolve_moe_vram_budget(self) -> MoeVramBudget | None:
        return resolve_moe_vram_budget(self)

    @classmethod
    def get_name(cls) -> str:
        return "humming"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "OraHummingConfig":
        if is_modelopt_gguf_config(config):
            return _OraModelOptGgufRuntimeConfig(config, name="humming")
        return cls(full_config=config)

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if isinstance(hf_quant_cfg, dict):
            qm = str(hf_quant_cfg.get("quant_method", "")).strip().lower()
            if qm == "ora":
                return None
            if qm == "humming":
                return "humming"
            if user_quant in (None, "humming", "modelopt", "modelopt_mixed") and is_modelopt_gguf_config(
                hf_quant_cfg
            ):
                return "humming"
        return super().override_quantization_method(hf_quant_cfg, user_quant, hf_config)

    def has_ora_exl3_lm_head(self, prefix: str, org_vocab_size: int, embedding_dim: int) -> bool:
        trellis = resolve_lm_head_trellis_spec(
            self.full_config, prefix, active_mappers(self)
        )
        return (
            trellis is not None
            and trellis.logical_vocab_size == int(org_vocab_size)
            and trellis.hidden_size == int(embedding_dim)
        )

    def apply_vllm_mapper(self, hf_to_vllm_mapper: Any) -> None:
        if hf_to_vllm_mapper is not None:
            self._vllm_mappers.append(hf_to_vllm_mapper)
            self.hf_to_vllm_mapper = hf_to_vllm_mapper
            if isinstance(self.exclude_modules, list) and self.exclude_modules:
                self.exclude_modules = _normalize_mtp_exclusions(
                    forward_map_exclusions(self.exclude_modules, hf_to_vllm_mapper)
                )
        if hasattr(super(), "apply_vllm_mapper"):
            super().apply_vllm_mapper(hf_to_vllm_mapper)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        handled, method = _resolve_ora_quant_method(
            self.full_config,
            layer,
            prefix,
            is_modelopt=False,
            hf_to_vllm_mapper=active_mappers(self),
            packed_modules_mapping=self.packed_modules_mapping,
            moe_vram_budget=self._resolve_moe_vram_budget(),
            track_completeness=not _is_backbone_model(),
            exclusions_override=effective_exclusions(self),
        )
        if handled:
            return method
        return super().get_quant_method(layer, prefix)


def _checkpoint_tensor_names(
    model_ref: str, *, revision: str | None = None, load_format: str | None = None
) -> set[str]:
    """Return verified tensor names in the loader's selected safetensors shards."""
    model_path = Path(model_ref)
    if model_path.exists():
        if (
            model_path.is_dir()
            and not any(model_path.glob("*.safetensors"))
            and not (model_path / "model.safetensors.index.json").is_file()
            and not (model_path / "consolidated.safetensors.index.json").is_file()
        ):
            return set()
        meta = read_local_safetensors_metadata_strict(
            model_path,
            load_format=load_format or "auto",
            allow_external_symlinks=True,
        )
        return set(meta.keys())
    meta = get_safetensors_params_metadata(model_ref, revision=revision)
    if not isinstance(meta, dict):
        return set()
    return {k for k in meta if k != "__metadata__" and isinstance(k, str)}


@register_weight_loader_v2_supported_method
class _TrackedUnquantizedLinearMethod(UnquantizedLinearMethod):
    """Unquantized vision linear method that verifies post-load weight and stacked-shard delivery.

    Checks ``weight`` delivery on every routed vision ``LinearBase`` and verifies both
    weight and bias shards on ``StackedColumnParallelLinear`` layers (including rejecting
    completely unloaded stacked biases). Under stock ``DefaultModelLoader``, non-stacked
    biases, non-``LinearBase`` vision modules, and ``quant_config=None`` towers remain
    outside ``QuantizationConfig`` visibility.
    """

    def __init__(self, *, prefix: str) -> None:
        super().__init__()
        self.prefix = prefix
        self._weight_loaded = False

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
        orig_loader = extra_weight_attrs.pop("weight_loader")

        @functools.wraps(orig_loader)
        def _tracked_loader(*args: Any, **kwargs: Any) -> Any:
            res = orig_loader(*args, **kwargs)
            self._weight_loaded = True
            return res

        extra_weight_attrs["weight_loader"] = _tracked_loader
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight_loaded = self._weight_loaded
        self._weight_loaded = False
        missing_shards: list[str] = []
        if isinstance(layer, StackedColumnParallelLinear):
            bias = getattr(layer, "bias", None)
            if (
                isinstance(bias, torch.Tensor)
                and bias.numel() > 0
                and "bias" not in layer.loaded_shard_ids
            ):
                missing_shards.append("bias")
            missing_shards.extend(layer.pop_missing_shards())
        weight = getattr(layer, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.numel() > 0 and not weight_loaded:
            raise RuntimeError(
                f"Ora multimodal checkpoint did not load required vision weight "
                f"'{self.prefix}.weight'; pass --language-model-only for text-only serving."
            )
        if missing_shards:
            raise RuntimeError(
                f"Ora multimodal checkpoint did not load required vision shards "
                f"{missing_shards} for {self.prefix!r}; pass --language-model-only "
                "for text-only serving."
            )
        super().process_weights_after_loading(layer)


class OraConfig(OraHummingConfig):
    """Registered ``quant_method="ora"`` config for Ora exact-wire EXL3 / GGUF checkpoints."""

    def __init__(self, full_config: dict[str, Any] | None = None):
        super().__init__(full_config=full_config)
        self._vision_checked = False

    @classmethod
    def get_name(cls) -> str:
        return "ora"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "OraConfig":
        if not isinstance(config, dict):
            raise ValueError(f"ora quantization_config must be a dict, got {type(config).__name__}")
        ver = config.get("ora_format_version")
        if ver is not None and (isinstance(ver, bool) or ver != 1):
            raise ValueError(
                f"Unsupported ora_format_version={ver!r}; this ora-vllm build supports version 1"
            )
        return cls(full_config=config)

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        del hf_config
        if (
            isinstance(hf_quant_cfg, dict)
            and str(hf_quant_cfg.get("quant_method", "")).strip().lower() == "ora"
            and user_quant in (None, "ora")
        ):
            return "ora"
        return None

    def _validate_multimodal_weights_once(self) -> None:
        # Text-only speculative drafts must neither fail on backbone vision checks nor
        # satisfy `_vision_checked` on behalf of the target backbone.
        if not _is_backbone_model():
            return
        if self._vision_checked:
            return
        vcfg = get_current_vllm_config_or_none()
        mc = getattr(vcfg, "model_config", None) if vcfg is not None else None
        if mc is None or not getattr(mc, "is_multimodal_model", False):
            self._vision_checked = True
            return
        lc = getattr(vcfg, "load_config", None) if vcfg is not None else None
        load_format = str(getattr(lc, "load_format", "") or "").strip().lower() or None
        hf_cfg = getattr(mc, "hf_config", None)
        vision_field: str | None = None
        if hf_cfg is not None:
            if getattr(hf_cfg, "vision_config", None) is not None:
                vision_field = "vision_config"
            elif int(getattr(hf_cfg, "vision_n_layers", 0) or 0) > 0:
                vision_field = "vision_n_layers"
        if vision_field is None:
            self._vision_checked = True
            return
        mm_cfg = getattr(mc, "multimodal_config", None)
        if mm_cfg is not None:
            if getattr(mm_cfg, "language_model_only", False):
                self._vision_checked = True
                return
            get_lim = getattr(mm_cfg, "get_limit_per_prompt", None)
            if callable(get_lim):
                vision_mods: tuple[str, ...] = ("image", "video")
                try:
                    from vllm.multimodal import MULTIMODAL_REGISTRY

                    supported = MULTIMODAL_REGISTRY.get_processing_info(
                        mc
                    ).get_supported_mm_limits()
                    matched = tuple(m for m in ("image", "video") if m in supported)
                    if matched:
                        vision_mods = matched
                except Exception:
                    pass
                if all(get_lim(m) == 0 for m in vision_mods):
                    self._vision_checked = True
                    return
        model_ref = getattr(mc, "model", None)
        if not isinstance(model_ref, (str, Path)) or not str(model_ref):
            raise ValueError(
                f"Ora checkpoint declares {vision_field}, but model_config.model is unavailable to "
                "verify vision encoder weights; pass --language-model-only for text-only serving."
            )
        tensor_names = _checkpoint_tensor_names(
            str(model_ref),
            revision=getattr(mc, "revision", None),
            load_format=load_format,
        )
        if not tensor_names:
            raise ValueError(
                f"Ora checkpoint {model_ref} declares {vision_field}, but no safetensors tensor "
                "metadata could be verified; pass --language-model-only for text-only serving."
            )
        if not has_vision_encoder_weights(tensor_names):
            raise ValueError(
                f"Ora checkpoint {model_ref} declares {vision_field} but contains no vision encoder "
                "weights in its safetensors shards; pass --language-model-only for text-only serving."
            )
        self._vision_checked = True

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        self._validate_multimodal_weights_once()
        mappers = active_mappers(self)
        handled, method = _resolve_ora_quant_method(
            self.full_config,
            layer,
            prefix,
            is_modelopt=False,
            hf_to_vllm_mapper=mappers,
            packed_modules_mapping=self.packed_modules_mapping,
            moe_vram_budget=self._resolve_moe_vram_budget(),
            track_completeness=True,
            exclusions_override=effective_exclusions(self),
            allow_upstream_humming=False,
        )
        is_backbone_vision_linear = (
            _is_backbone_model()
            and isinstance(layer, LinearBase)
            and any(is_vision_prefix(c) for c in prefix_variants(prefix, mappers))
        )
        if handled:
            if is_backbone_vision_linear and isinstance(method, UnquantizedLinearMethod):
                return _TrackedUnquantizedLinearMethod(prefix=prefix)
            return method
        if isinstance(layer, LinearBase):
            if is_backbone_vision_linear:
                return _TrackedUnquantizedLinearMethod(prefix=prefix)
            return UnquantizedLinearMethod()
        return None


class OraModelOptMixedConfig(ModelOptMixedPrecisionConfig):
    """``modelopt_mixed`` config yielding Ora GGUF ``block_quant`` recipes to
    ``OraHummingConfig`` while deferring pure vendor ModelOpt FP8/NVFP4/W4A16_NVFP4/MXFP8
    checkpoints unchanged to stock vLLM."""

    @classmethod
    def get_name(cls) -> str:
        return "modelopt_mixed"

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if user_quant in (None, "humming", "modelopt", "modelopt_mixed") and is_modelopt_gguf_config(
            hf_quant_cfg
        ):
            return None
        return super().override_quantization_method(hf_quant_cfg, user_quant, hf_config)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ModelOptMixedPrecisionConfig":
        if is_modelopt_gguf_config(config):
            return _OraModelOptGgufRuntimeConfig(config, name="modelopt_mixed")
        return super().from_config(config)


class _OraModelOptGgufRuntimeConfig(OraHummingConfig):
    """Runtime config instance for ModelOpt GGUF ``MIXED_PRECISION`` checkpoints."""

    def __init__(self, full_config: dict[str, Any], *, name: str = "humming"):
        super().__init__(full_config=full_config)
        self._runtime_name = name
        self.quantized_layers: dict[str, Any] = _normalize_mtp_prefix_keys(
            dict(get_modelopt_quantized_layers(full_config))
        )

    @classmethod
    def get_name(cls) -> str:
        return "humming"

    def apply_vllm_mapper(self, hf_to_vllm_mapper: Any) -> None:
        super().apply_vllm_mapper(hf_to_vllm_mapper)
        if hf_to_vllm_mapper is not None and isinstance(self.quantized_layers, dict) and self.quantized_layers:
            self.quantized_layers = _normalize_mtp_prefix_keys(
                forward_map_quantized_layers(self.quantized_layers, hf_to_vllm_mapper)
            )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        handled, method = _resolve_ora_quant_method(
            self.full_config,
            layer,
            prefix,
            is_modelopt=True,
            hf_to_vllm_mapper=active_mappers(self),
            packed_modules_mapping=self.packed_modules_mapping,
            moe_vram_budget=self._resolve_moe_vram_budget(),
            track_completeness=not _is_backbone_model(),
            quantized_layers_override=self.quantized_layers,
            exclusions_override=effective_exclusions(self),
        )
        if handled:
            return method
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        return None
