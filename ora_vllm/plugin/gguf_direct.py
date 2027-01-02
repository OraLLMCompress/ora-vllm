"""Direct zero-copy raw ``.gguf`` serving through public vLLM registries.

Registers:
- ``@register_config_parser("ora_gguf")`` -> ``OraGGUFConfigParser``
- ``@register_model_loader("ora_gguf")`` -> ``OraGGUFModelLoader``

Both reuse the single ``prepare_gguf_stream`` / ``build_prepared_config`` /
``iter_prepared_tensors`` pipeline shared with ``ora-vllm pack``, so raw
``.gguf`` files serve directly into ``exact_wire`` kernels with zero
intermediate safetensors disk copy and zero ``EngineArgs`` monkey-patching.
"""

from __future__ import annotations

import copy
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, PreTrainedConfig
from vllm.config import ModelConfig, VllmConfig, replace
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.transformers_utils.config import ConfigParserBase, register_config_parser

from ora_vllm.kernels.config import switches
from ora_vllm.plugin.gguf_pack.engram import (
    resolve_engram_embed_quant,
    resolve_engram_record,
    stream_load_engram_tables,
)
from ora_vllm.plugin.gguf_pack.writer import (
    build_prepared_config,
    iter_prepared_tensors,
    prepare_gguf_stream,
)
from ora_vllm.plugin.moe.budget import moe_cpu_staging_enabled
from ora_vllm.plugin.recipe import _normalize_model_ref, _same_model_ref

logger = logging.getLogger("ora_vllm.gguf_direct")

ENV_GGUF_BASE_MODEL = "ORA_GGUF_BASE_MODEL"
ENV_GGUF_MODEL_PATH = "ORA_GGUF_MODEL_PATH"
ENV_GGUF_ROPE_LAYOUT = "ORA_GGUF_ROPE_LAYOUT"
ENV_GGUF_SKIP_BASE_WEIGHTS = "ORA_GGUF_SKIP_BASE_WEIGHTS"


def _is_gguf_file_ref(model: str | Path) -> bool:
    """Return True when ``model`` names a ``.gguf`` file path (and not an existing directory)."""
    p = Path(str(model))
    return p.suffix.lower() == ".gguf" and not p.is_dir()


def _is_target_gguf_model(
    model: str | Path, *, revision: str | None = None
) -> bool:
    """Return True when ``model`` refers to the direct ``.gguf`` target rather than
    a separate non-GGUF auxiliary/draft model that inherited ``config_format="ora_gguf"``."""
    if _is_gguf_file_ref(model):
        return True
    gguf_env = switches.opt_str(ENV_GGUF_MODEL_PATH) or ""
    if not gguf_env:
        return False
    # vLLM's EngineArgs resolves offline snapshots only for the target (making `model` an existing
    # local path), whereas SpeculativeConfig passes draft repo IDs with their own revision.
    base_rev = revision if os.path.exists(str(model).strip()) else None
    base_env = switches.opt_str(ENV_GGUF_BASE_MODEL) or ""
    if base_env:
        return _same_model_ref(model, base_env, a_revision=revision, b_revision=base_rev)
    gguf_parent = Path(gguf_env).parent
    if (gguf_parent / "config.json").is_file() or (gguf_parent / "params.json").is_file():
        return _same_model_ref(model, gguf_parent, a_revision=revision, b_revision=base_rev)
    raise ValueError(
        f"ora_gguf with {ENV_GGUF_MODEL_PATH}={gguf_env!r} requires "
        f"{ENV_GGUF_BASE_MODEL}=<hf-base-dir-or-id> when the .gguf has no sibling "
        "config.json/params.json (or launch via `ora-vllm serve model.gguf --base-model <dir>`)"
    )


def _parse_standard_config(
    model: str | Path,
    *,
    trust_remote_code: bool,
    revision: str | None = None,
    code_revision: str | None = None,
    **kwargs: Any,
) -> tuple[dict[str, Any], PreTrainedConfig]:
    """Delegate a non-GGUF model (such as a speculative drafter) to vLLM's standard parser."""
    from vllm.transformers_utils.config import (
        HF_CONFIG_NAME,
        MISTRAL_CONFIG_NAME,
        file_or_path_exists,
        get_config_parser,
        is_mistral_model_repo,
    )

    if is_mistral_model_repo(
        model_name_or_path=str(model), revision=revision
    ) and file_or_path_exists(
        model=model, config_name=MISTRAL_CONFIG_NAME, revision=revision
    ):
        fmt = "mistral"
    elif file_or_path_exists(model, HF_CONFIG_NAME, revision=revision):
        fmt = "hf"
    else:
        raise ValueError(
            f"Could not detect config format for non-GGUF model {model!r}: "
            f"expected {HF_CONFIG_NAME} or {MISTRAL_CONFIG_NAME} (with consolidated weights)."
        )
    logger.info(
        "ora-vllm: delegating non-GGUF model %s to standard %r config parser",
        model,
        fmt,
    )
    cfg_dict, hf_cfg = get_config_parser(fmt).parse(
        model,
        trust_remote_code=trust_remote_code,
        revision=revision,
        code_revision=code_revision,
        **kwargs,
    )
    # Packed Mistral-format multimodal checkpoints place Ora's quantization_config on root
    # via config.json defaults; mirror it onto text_config so embedded MTP deep-copies keep it.
    root_qcfg = getattr(hf_cfg, "quantization_config", None)
    text_cfg = getattr(hf_cfg, "text_config", None)
    if isinstance(root_qcfg, dict) and text_cfg is not None:
        from ora_vllm.plugin.recipe import is_modelopt_gguf_config

        qm = str(root_qcfg.get("quant_method", "")).strip().lower()
        if qm in ("ora", "humming", "exl3") or is_modelopt_gguf_config(root_qcfg):
            if isinstance(text_cfg, dict) and not text_cfg.get("quantization_config"):
                text_cfg["quantization_config"] = copy.deepcopy(root_qcfg)
            elif not isinstance(text_cfg, dict) and not getattr(text_cfg, "quantization_config", None):
                text_cfg.quantization_config = copy.deepcopy(root_qcfg)
    return cfg_dict, hf_cfg


def _should_delegate_to_default_loader(model_config: ModelConfig) -> bool:
    """Return True only for separate non-GGUF draft models that inherited ``load_format="ora_gguf"``."""
    hf_cfg = getattr(model_config, "hf_config", None)
    if getattr(hf_cfg, "_ora_gguf_path", None):
        return False
    model = getattr(model_config, "model", None)
    if model is not None and _is_gguf_file_ref(model):
        return False
    return getattr(model_config, "runner", None) == "draft"


def _resolve_gguf_and_base(
    model: str | Path, *, revision: str | None = None
) -> tuple[Path, str]:
    p = Path(model)
    if _is_gguf_file_ref(model):
        if not p.is_file():
            raise FileNotFoundError(f"ora_gguf file not found: {p}")
        base = switches.opt_str(ENV_GGUF_BASE_MODEL) or ""
        if not base:
            if (p.parent / "config.json").is_file() or (p.parent / "params.json").is_file():
                base = str(p.parent)
            else:
                raise ValueError(
                    f"ora_gguf direct serving of {p} requires {ENV_GGUF_BASE_MODEL}=<hf-base-dir-or-id> "
                    "(or launch via `ora-vllm serve model.gguf --base-model <dir>`)"
                )
        return p, _normalize_model_ref(base, revision=revision)

    gguf_env = switches.opt_str(ENV_GGUF_MODEL_PATH) or ""
    if gguf_env and Path(gguf_env).is_file():
        base = switches.opt_str(ENV_GGUF_BASE_MODEL) or str(model)
        return Path(gguf_env), _normalize_model_ref(base, revision=revision)
    raise ValueError(
        f"ora_gguf expects a .gguf path (got {model!r}); set {ENV_GGUF_MODEL_PATH} when "
        "using an HF base directory as --model"
    )


def _skip_base_weights_enabled(model_config: Any = None) -> bool:
    if switches.on(ENV_GGUF_SKIP_BASE_WEIGHTS):
        return True
    if model_config is not None:
        mm_cfg = getattr(model_config, "multimodal_config", None)
        if getattr(model_config, "is_multimodal_model", False) is False:
            return True
        if mm_cfg is not None:
            if getattr(mm_cfg, "language_model_only", False):
                return True
            if getattr(mm_cfg, "limit_per_prompt", None) == {"image": 0}:
                return True
    return False


def _moe_staging_host_bytes(prep: Any) -> int:
    if not moe_cpu_staging_enabled():
        return 0
    return sum(
        rec.nbytes
        for name, rec in prep.archive.tensors.items()
        if prep.plans[name].split_experts or prep.plans[name].stacked_experts
    )


def _sync_tie_word_embeddings(hf_cfg: Any, tied: bool) -> None:
    """Keep ``tie_word_embeddings`` aligned with the GGUF archive across root and text configs."""
    hf_cfg.tie_word_embeddings = tied
    text_cfg = getattr(hf_cfg, "text_config", None)
    if isinstance(text_cfg, dict):
        text_cfg["tie_word_embeddings"] = tied
    elif text_cfg is not None:
        text_cfg.tie_word_embeddings = tied


@register_config_parser("ora_gguf")
class OraGGUFConfigParser(ConfigParserBase):
    """Build an in-memory ``PreTrainedConfig`` with ModelOpt GGUF ``quantization_config``
    directly from a raw ``.gguf`` archive + HF base config."""

    def parse(
        self,
        model: str | Path,
        trust_remote_code: bool,
        revision: str | None = None,
        code_revision: str | None = None,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], PreTrainedConfig]:
        if not _is_target_gguf_model(model, revision=revision):
            return _parse_standard_config(
                model,
                trust_remote_code=trust_remote_code,
                revision=revision,
                code_revision=code_revision,
                **kwargs,
            )
        gguf_path, base_model = _resolve_gguf_and_base(model, revision=revision)
        rope_layout = switches.choice(ENV_GGUF_ROPE_LAYOUT)
        skip_base = _skip_base_weights_enabled()
        prep = prepare_gguf_stream(
            gguf_path,
            base_model,
            rope_layout=rope_layout,  # type: ignore[arg-type]
            skip_base_weights=skip_base,
            revision=revision,
            compute_fingerprint=False,
        )
        cfg_dict = build_prepared_config(prep)
        # Ensure stock weight_utils sees embedded quantized_layers at top level too
        qcfg = cfg_dict.get("quantization_config")
        engram_rec = (
            None
            if prep.layout.is_draft_only
            else resolve_engram_record(prep.archive.tensors, prep.archive.shards, prep.base_config)
        )
        engram_quant: str | None = None
        if engram_rec is not None:
            engram_quant = resolve_engram_embed_quant(
                total_rows=int(engram_rec.shape_hf[0]),
                dim=int(engram_rec.shape_hf[1]),
                extra_host_bytes=_moe_staging_host_bytes(prep),
            )
        if isinstance(qcfg, dict):
            nested = qcfg.get("quantization")
            if isinstance(nested, dict) and isinstance(nested.get("quantized_layers"), dict):
                qcfg["quantized_layers"] = nested["quantized_layers"]
            if engram_quant is not None:
                qcfg["engram_embed_quant"] = engram_quant
                qcfg["engram_embed_block_size"] = 32
                qcfg["engram_embed_scale_dtype"] = "ue8m0"

        # Construct the exact PreTrainedConfig subclass from the base directory (using vLLM's
        # get_config so vLLM-registered architectures like deepseek_v41 and Mistral params.json
        # both resolve cleanly), then attach our in-memory ModelOpt GGUF quantization_config.
        from vllm.transformers_utils.config import get_config

        if (prep.base_dir / "config.json").is_file():
            try:
                hf_cfg = get_config(
                    str(prep.base_dir),
                    trust_remote_code=trust_remote_code,
                    revision=revision,
                    code_revision=code_revision,
                    config_format="hf",
                )
            except (ValueError, KeyError, OSError):
                hf_cfg = AutoConfig.from_pretrained(
                    str(prep.base_dir),
                    trust_remote_code=trust_remote_code,
                    revision=revision,
                    code_revision=code_revision,
                )
        elif (prep.base_dir / "params.json").is_file():
            hf_cfg = get_config(
                str(prep.base_dir),
                trust_remote_code=trust_remote_code,
                revision=revision,
                code_revision=code_revision,
                config_format="mistral",
            )
        else:
            raise FileNotFoundError(
                f"Base model directory {prep.base_dir} is missing config.json and params.json"
            )
        if qcfg is not None:
            hf_cfg.quantization_config = qcfg
        elif hasattr(hf_cfg, "quantization_config"):
            hf_cfg.quantization_config = None
        gguf_tied: bool | None = None
        if not prep.layout.is_draft_only:
            gguf_tied = not prep.archive.has_output_weight
            _sync_tie_word_embeddings(hf_cfg, gguf_tied)
        if "head_dtype" in cfg_dict and cfg_dict["head_dtype"] == "model":
            hf_cfg.head_dtype = "model"
        # Stash resolved paths on both root and text_config so vLLM draft config overrides
        # (such as get_mistral5_mtp_config deep-copying hf_cfg.text_config) preserve them.
        text_cfg = getattr(hf_cfg, "text_config", None)
        if text_cfg is not None:
            if isinstance(text_cfg, dict):
                if qcfg is not None:
                    text_cfg["quantization_config"] = qcfg
                else:
                    text_cfg.pop("quantization_config", None)
            else:
                if qcfg is not None:
                    text_cfg.quantization_config = qcfg
                elif hasattr(text_cfg, "quantization_config"):
                    text_cfg.quantization_config = None
                if (
                    "text_config" in cfg_dict
                    and cfg_dict["text_config"].get("head_dtype") == "model"
                ):
                    text_cfg.head_dtype = "model"
        for target_cfg in (hf_cfg, text_cfg):
            if target_cfg is None or isinstance(target_cfg, dict):
                continue
            target_cfg._ora_gguf_path = str(gguf_path)
            target_cfg._ora_base_dir = str(prep.base_dir)
            target_cfg._ora_rope_layout = rope_layout
            if gguf_tied is not None:
                target_cfg._ora_gguf_tie_word_embeddings = gguf_tied
        if engram_rec is not None and engram_quant is not None:
            hf_cfg._ora_engram_path = str(engram_rec.shard_path)
            hf_cfg._ora_engram_quant = engram_quant
        return cfg_dict, hf_cfg


def _build_model_name_filter(model: torch.nn.Module) -> Callable[[str], bool] | None:
    """Combine stock vLLM model tensor acceptance/rejection predicates into a pre-read filter."""
    used_fn = getattr(model, "is_checkpoint_tensor_used", None)
    unused_fn = getattr(model, "is_unused_checkpoint_weight", None)
    has_used = callable(used_fn)
    has_unused = callable(unused_fn)
    if not has_used and not has_unused:
        return None

    def _keep(name: str) -> bool:
        if has_used and not used_fn(name):
            return False
        if has_unused and unused_fn(name):
            return False
        return True

    return _keep


_VOCAB_SHARING_MODEL_TAGS = frozenset({"eagle_head", "dflash_head", "dspark_head"})


def _is_mtp_draft_model(model: torch.nn.Module, hf_cfg: Any) -> bool:
    cls_name = type(model).__name__.lower()
    if "mtp" in cls_name:
        return True
    mt = str(getattr(hf_cfg, "model_type", "") or "").lower()
    return "mtp" in mt


def _draft_vocab_sharing_slots(model: torch.nn.Module) -> set[str]:
    """Return exact module paths replaced by vLLM's target-vocab sharing loaders.

    Uses ``vllm.compilation.backends.model_tag`` as the sole discriminator so standalone
    AR drafters (``"draft_model"``) and unknown routes receive zero implicit exemptions:
    - ``"eagle_head"``: ``model.embed_tokens``, ``lm_head``, and ``model.layers.<k>.shared_head.head``
    - ``"dflash_head"``: ``model.embed_tokens`` and ``lm_head`` (also honoring ``config.has_own_lm_head``)
    - ``"dspark_head"``: ``model.embed_tokens`` and ``lm_head`` (honoring vocab-size guards;
      never exempts auxiliary heads such as ``markov_w2``)
    """
    from vllm.compilation import backends as vllm_backends
    from vllm.config import get_current_vllm_config_or_none

    model_tag = getattr(vllm_backends, "model_tag", None)
    if model_tag not in _VOCAB_SHARING_MODEL_TAGS:
        return set()

    shares_embed = not bool(getattr(model, "has_own_embed_tokens", False))
    has_own_head = bool(getattr(model, "has_own_lm_head", False))
    if model_tag == "dflash_head":
        has_own_head = has_own_head or bool(
            getattr(getattr(model, "config", None), "has_own_lm_head", False)
        )
    shares_head = not has_own_head

    # Mirror dspark/utils.py vocab-size guards strictly for DSpark; require positive
    # target/draft vocab-size evidence before exempting DSpark vocab placeholders.
    if model_tag == "dspark_head" and (shares_embed or shares_head):
        vcfg = get_current_vllm_config_or_none()
        spec_cfg = getattr(vcfg, "speculative_config", None) if vcfg is not None else None
        draft_mc = getattr(spec_cfg, "draft_model_config", None) if spec_cfg is not None else None
        target_mc = getattr(vcfg, "model_config", None) if vcfg is not None else None
        get_t_vocab = getattr(target_mc, "get_vocab_size", None)
        get_d_vocab = getattr(draft_mc, "get_vocab_size", None)
        if not (callable(get_t_vocab) and callable(get_d_vocab)):
            shares_embed = False
            shares_head = False
        else:
            target_vocab = int(get_t_vocab())
            draft_vocab = int(get_d_vocab())
            draft_hf = getattr(draft_mc, "hf_config", None)
            draft_out_vocab = int(getattr(draft_hf, "draft_vocab_size", None) or draft_vocab)
            if draft_vocab > target_vocab:
                shares_embed = False
            if draft_out_vocab != target_vocab:
                shares_head = False

    slot_paths: set[str] = set()
    draft_inner = getattr(model, "model", None)
    if shares_embed and isinstance(draft_inner, torch.nn.Module):
        if isinstance(getattr(draft_inner, "embed_tokens", None), torch.nn.Module):
            slot_paths.add("model.embed_tokens")

    if shares_head:
        if isinstance(getattr(model, "lm_head", None), torch.nn.Module):
            slot_paths.add("lm_head")
        if model_tag == "eagle_head" and isinstance(draft_inner, torch.nn.Module):
            layers = getattr(draft_inner, "layers", None)
            layer_pairs: Any = ()
            if isinstance(layers, torch.nn.ModuleDict):
                layer_pairs = layers.items()
            elif isinstance(layers, torch.nn.ModuleList):
                layer_pairs = enumerate(layers)
            for key, layer in layer_pairs:
                sh = getattr(layer, "shared_head", None)
                if isinstance(getattr(sh, "head", None), torch.nn.Module):
                    slot_paths.add(f"model.layers.{key}.shared_head.head")

    return slot_paths


def _find_unloaded_plain_params(
    model: torch.nn.Module,
    loaded: set[str] | None,
    *,
    shared_slot_paths: set[str] | frozenset[str] = frozenset(),
    name_predicate: Callable[[str], bool] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Return ``(required_names, missing_params, missing_shards)`` for non-exempt parameters.

    Traverses with ``remove_duplicate=False`` so aliased modules and parameters are judged per
    slot and matched by ``Parameter`` identity, and drains vLLM's native
    ``StackedColumnParallelLinear.pop_missing_shards()`` receipts to detect partially loaded
    fused weights and biases. ``OraLinearMethod`` validates only tensors tagged with
    ``ora_param_name`` (ordinary biases stay required); Ora MoE methods enforce
    ``has_bias=False`` and validate all expert shards when tracking is enabled.
    """
    from vllm.model_executor.layers.linear import StackedColumnParallelLinear

    from ora_vllm.plugin.linear import OraLinearMethod
    from ora_vllm.plugin.moe import OraExactWireMoEMethod, OraExpertBucketsMoEMethod

    name_to_pid: dict[str, int] = {}
    required_name_by_pid: dict[int, str] = {}
    missing_shards: list[str] = []
    seen_stacked_mods: set[int] = set()

    for mod_path, mod in model.named_modules(remove_duplicate=False):
        qm = getattr(mod, "quant_method", None)
        is_ora_linear = isinstance(qm, OraLinearMethod) and bool(
            getattr(qm, "_track_completeness", False)
        )
        is_ora_moe = isinstance(qm, OraExpertBucketsMoEMethod) or (
            isinstance(qm, OraExactWireMoEMethod)
            and bool(getattr(qm, "_track_completeness", False))
        )
        is_shared_slot = mod_path in shared_slot_paths
        if (
            not is_shared_slot
            and id(mod) not in seen_stacked_mods
            and isinstance(mod, StackedColumnParallelLinear)
            and hasattr(mod, "loaded_shard_ids")
        ):
            tracked_params = list(mod.loaded_shard_ids.keys())
            if name_predicate is None or any(
                name_predicate(f"{mod_path}.{p}" if mod_path else p)
                for p in tracked_params
            ):
                seen_stacked_mods.add(id(mod))
                for shard_name in mod.pop_missing_shards():
                    full_shard = f"{mod_path}.{shard_name}" if mod_path else shard_name
                    if name_predicate is None or name_predicate(full_shard):
                        missing_shards.append(full_shard)
        for pname, param in mod.named_parameters(recurse=False, remove_duplicate=False):
            full_name = f"{mod_path}.{pname}" if mod_path else pname
            pid = id(param)
            name_to_pid[full_name] = pid
            if name_predicate is not None and not name_predicate(full_name):
                continue
            is_ora_managed = is_ora_moe or (
                is_ora_linear and getattr(param, "ora_param_name", None) is not None
            )
            if not (is_ora_managed or is_shared_slot):
                required_name_by_pid.setdefault(pid, full_name)

    required_names = sorted(required_name_by_pid.values())
    missing_shards.sort()
    if loaded is None:
        return required_names, required_names, missing_shards

    loaded_pids = {name_to_pid[name] for name in loaded if name in name_to_pid}
    missing = sorted(
        name for pid, name in required_name_by_pid.items() if pid not in loaded_pids
    )
    return required_names, missing, missing_shards


def _verify_draft_runtime_completeness(
    model: torch.nn.Module,
    loaded: set[str] | None,
    *,
    gguf_path: str | Path,
) -> None:
    """Confirm every non-placeholder runtime parameter and stacked shard on a GGUF draft loaded."""
    shared_slot_paths = _draft_vocab_sharing_slots(model)
    required_names, missing_plain, missing_shards = _find_unloaded_plain_params(
        model, loaded, shared_slot_paths=shared_slot_paths
    )
    if missing_shards:
        raise RuntimeError(
            f"Direct GGUF draft loader left {len(missing_shards)} stacked parameter shard(s) "
            f"unloaded from {gguf_path}: {missing_shards[:6]}"
        )
    if loaded is None:
        if required_names:
            raise RuntimeError(
                f"Direct GGUF draft loader {type(model).__name__}.load_weights() returned None "
                f"with {len(required_names)} unverified parameters for {gguf_path}"
            )
        return
    if missing_plain:
        raise RuntimeError(
            f"Direct GGUF draft loader left {len(missing_plain)} runtime parameters unloaded "
            f"from {gguf_path}: {missing_plain[:6]}"
        )


def _matches_any_prefix(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name.startswith(p) or f".{p}" in name for p in prefixes)


def _verify_base_weight_completeness(
    model: torch.nn.Module,
    loaded: set[str] | None,
    *,
    layout: Any,
    yielded_names: set[str] | None = None,
    base_weight_names: set[str] | None = None,
) -> None:
    """Confirm locally materialized non-LM (e.g. vision) groups, params, and stacked shards loaded."""
    all_prefixes: list[str] = list(layout.copy_base_prefixes)
    for grp in layout.required_base_weight_groups:
        all_prefixes.extend(grp)
    prefix_tuple = tuple(dict.fromkeys(all_prefixes))
    if not prefix_tuple:
        return
    required_names, missing_params, missing_shards = _find_unloaded_plain_params(
        model,
        loaded,
        name_predicate=lambda name: _matches_any_prefix(name, prefix_tuple),
    )
    if not required_names:
        # Later pipeline-parallel ranks stub non-LM towers with StageMissingLayer.
        return
    if missing_shards:
        raise RuntimeError(
            f"Direct GGUF loader left {len(missing_shards)} required non-LM stacked shard(s) "
            f"unloaded in {type(model).__name__}: {missing_shards[:6]}"
        )
    materialized_groups = [
        grp
        for grp in layout.required_base_weight_groups
        if any(_matches_any_prefix(p, grp) for p in required_names)
    ]
    if loaded is None:
        if materialized_groups:
            raise RuntimeError(
                f"Direct GGUF loader {type(model).__name__}.load_weights() returned None "
                f"with {len(required_names)} unverified non-LM parameters "
                f"(required groups: {materialized_groups})"
            )
        if base_weight_names is not None and yielded_names is not None:
            missing_streamed = sorted(base_weight_names - yielded_names)
            if missing_streamed:
                raise RuntimeError(
                    f"Direct GGUF loader {type(model).__name__}.load_weights() returned None "
                    f"and did not stream {len(missing_streamed)} base non-LM tensor(s): "
                    f"{missing_streamed[:6]}"
                )
        logger.warning(
            "Direct GGUF loader %s.load_weights() returned None; completeness not verified "
            "(checked stacked-shard receipts on loaded params%s for %d non-LM parameters)",
            type(model).__name__,
            (
                f" and {len(base_weight_names)} streamed base tensors"
                if base_weight_names is not None and yielded_names is not None
                else ""
            ),
            len(required_names),
        )
        return
    missing_groups = [
        grp
        for grp in materialized_groups
        if not any(_matches_any_prefix(k, grp) for k in loaded)
    ]
    if missing_groups:
        raise RuntimeError(
            f"Direct GGUF loader did not load required non-LM weight groups "
            f"{missing_groups} into {type(model).__name__}"
        )
    if missing_params:
        raise RuntimeError(
            f"Direct GGUF loader left {len(missing_params)} required non-LM runtime parameters "
            f"unloaded in {type(model).__name__}: {missing_params[:6]}"
        )


@register_model_loader("ora_gguf")
class OraGGUFModelLoader(BaseModelLoader):
    """Stream raw ``.gguf`` superblock tensors directly into ``model.load_weights(...)``."""

    def _default_loader(self) -> DefaultModelLoader:
        return DefaultModelLoader(replace(self.load_config, load_format="auto"))

    def create_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ) -> torch.nn.Module:
        is_delegated = _should_delegate_to_default_loader(model_config)
        if not is_delegated:
            hf_cfg = model_config.hf_config
            stashed_tied = getattr(hf_cfg, "_ora_gguf_tie_word_embeddings", None)
            if stashed_tied is not None:
                _sync_tie_word_embeddings(hf_cfg, bool(stashed_tied))
                if getattr(model_config, "word_embeddings_untied_by_checkpoint", False):
                    model_config.word_embeddings_untied_by_checkpoint = False
        if getattr(model_config, "runner", None) == "draft" and not is_delegated:
            # Isolate draft quantization state before initialize_model() runs so stock MTP
            # classes reading vllm_config.quant_config directly receive the draft's own config
            # while retaining target model_config metadata (e.g. backbone layer count).
            draft_qc = VllmConfig.get_quantization_config(model_config, self.load_config)
            draft_vcfg = copy.copy(vllm_config)
            draft_vcfg.quant_config = draft_qc
            return super().create_model(
                vllm_config=draft_vcfg, model_config=model_config, prefix=prefix
            )
        return super().create_model(
            vllm_config=vllm_config, model_config=model_config, prefix=prefix
        )

    def download_model(self, model_config: ModelConfig) -> None:
        if _should_delegate_to_default_loader(model_config):
            logger.info(
                "ora-vllm: delegating non-GGUF draft model %s download to DefaultModelLoader",
                model_config.model,
            )
            self._default_loader().download_model(model_config)
            return None
        # Local .gguf + base config already validated in OraGGUFConfigParser.parse
        return None

    def load_weights(self, model: torch.nn.Module, model_config: ModelConfig) -> None:
        if _should_delegate_to_default_loader(model_config):
            logger.info(
                "ora-vllm: delegating non-GGUF draft model %s weight loading to DefaultModelLoader",
                model_config.model,
            )
            self._default_loader().load_weights(model, model_config)
            return
        hf_cfg = model_config.hf_config
        stashed_gguf = getattr(hf_cfg, "_ora_gguf_path", None)
        if not stashed_gguf:
            raise ValueError(
                f"ora_gguf loader received non-draft model {model_config.model!r} without an "
                "ora_gguf-parsed config (_ora_gguf_path). Verify ORA_GGUF_MODEL_PATH and "
                "ORA_GGUF_BASE_MODEL match --model (and --hf-config-path if set), or launch "
                "via `ora-vllm serve <model.gguf> --base-model <dir>`."
            )
        gguf_path: str | Path = stashed_gguf
        base_model: str = (
            getattr(hf_cfg, "_ora_base_dir", None)
            or switches.opt_str(ENV_GGUF_BASE_MODEL)
            or str(model_config.model)
        )
        rope_layout = (
            getattr(hf_cfg, "_ora_rope_layout", None)
            or switches.choice(ENV_GGUF_ROPE_LAYOUT)
        )
        is_draft = getattr(model_config, "runner", None) == "draft"
        skip_base = True if is_draft else _skip_base_weights_enabled(model_config)
        prep = prepare_gguf_stream(
            gguf_path,
            base_model,
            rope_layout=rope_layout,
            skip_base_weights=skip_base,
            revision=getattr(model_config, "revision", None),
            compute_fingerprint=False,
        )
        if not is_draft and prep.layout.is_draft_only:
            raise ValueError(
                f"GGUF archive {gguf_path} is a draft-only archive and cannot be loaded as the target model."
            )

        stream_draft_consumer = False
        if is_draft:
            if prep.layout.has_draft_tensors:
                stream_draft_consumer = True
                expected_draft_layers = int(getattr(hf_cfg, "num_hidden_layers", 0) or 0)
                if (
                    expected_draft_layers > 0
                    and prep.layout.nextn_predict_layers < expected_draft_layers
                ):
                    raise ValueError(
                        f"GGUF archive {gguf_path} provides {prep.layout.nextn_predict_layers} "
                        f"draft layer(s), but {type(model).__name__} requires "
                        f"{expected_draft_layers} layer(s)"
                    )
            else:
                # Reject backbone-only archives for embedded MTP or MTP draft architectures,
                # while permitting standalone full-model .gguf drafters (e.g. small AR/EAGLE LMs).
                target_gguf_env = switches.opt_str(ENV_GGUF_MODEL_PATH) or ""
                is_same_as_target = bool(
                    target_gguf_env and _same_model_ref(gguf_path, target_gguf_env)
                )
                if is_same_as_target or _is_mtp_draft_model(model, hf_cfg):
                    raise ValueError(
                        f"GGUF archive {gguf_path} contains no MTP/draft tensors "
                        f"(archive_kind={prep.layout.archive_kind!r}); specify a standalone MTP .gguf "
                        "in --speculative-config 'model' or serve a combined backbone+MTP archive."
                    )

        consumer_filter: Callable[[str], bool] = (
            (lambda c: c in ("draft", "shared"))
            if stream_draft_consumer
            else (lambda c: c in ("backbone", "shared"))
        )
        name_filter = _build_model_name_filter(model)
        if stream_draft_consumer and name_filter is not None:
            rejected_required = sorted(
                prep.plans[name].hf_name
                for name in prep.layout.required_draft_tensor_names()
                if name in prep.plans
                and prep.plans[name].role != "drop"
                and not name_filter(prep.plans[name].hf_name)
            )
            if rejected_required:
                raise RuntimeError(
                    f"Draft model {type(model).__name__} rejected required draft tensor(s) from "
                    f"{gguf_path}: {rejected_required[:6]}"
                )
        yielded_names: set[str] = set()
        logger.info(
            "ora-vllm: streaming %s tensors directly from %s (archive_kind=%s, skip_base_weights=%s)",
            "draft" if is_draft else "target",
            gguf_path,
            prep.layout.archive_kind,
            skip_base,
        )
        loaded = model.load_weights(
            iter_prepared_tensors(
                prep,
                consumer_filter=consumer_filter,
                name_filter=name_filter,
                yielded_names_out=yielded_names,
            )
        )
        if is_draft:
            if stream_draft_consumer:
                expected_draft_hf = {
                    prep.plans[name].hf_name
                    for name in prep.layout.required_draft_tensor_names()
                    if name in prep.plans and prep.plans[name].role != "drop"
                }
                missing_draft = sorted(expected_draft_hf - yielded_names)
                if missing_draft:
                    raise RuntimeError(
                        f"Direct GGUF draft loader did not stream required draft tensors from "
                        f"{gguf_path}: {missing_draft[:6]}"
                    )
            _verify_draft_runtime_completeness(model, loaded, gguf_path=gguf_path)
            return

        if not skip_base and prep.layout.requires_base_weights() and prep.base_weight_slices:
            _verify_base_weight_completeness(
                model,
                loaded,
                layout=prep.layout,
                yielded_names=yielded_names,
                base_weight_names=set(prep.base_weight_slices),
            )
        engram_rec = resolve_engram_record(
            prep.archive.tensors,
            prep.archive.shards,
            prep.base_config,
            engram_path_override=getattr(hf_cfg, "_ora_engram_path", None),
        )
        if engram_rec is not None:
            qcfg = getattr(hf_cfg, "quantization_config", None) or {}
            engram_quant = (
                getattr(hf_cfg, "_ora_engram_quant", None)
                or qcfg.get("engram_embed_quant")
                or resolve_engram_embed_quant(
                    total_rows=int(engram_rec.shape_hf[0]),
                    dim=int(engram_rec.shape_hf[1]),
                    extra_host_bytes=_moe_staging_host_bytes(prep),
                )
            )
            stream_load_engram_tables(
                model,
                engram_rec,
                prep.base_config,
                target_quant=str(engram_quant),
            )
