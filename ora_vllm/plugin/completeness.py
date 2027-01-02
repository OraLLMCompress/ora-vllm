"""Runtime parameter and stacked-shard completeness verification for ``ora-vllm``.

Centralizes:
- ``collect_missing_stacked_shards``: shared ``StackedColumnParallelLinear`` check
  for both unloaded stacked biases and missing partial weight/bias shards.
- ``_find_unloaded_plain_params``, ``_verify_draft_runtime_completeness``, and
  ``_verify_base_weight_completeness``: direct GGUF runtime parameter and stacked-shard
  verifiers for speculative drafts and multimodal base weights.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from vllm.model_executor.layers.linear import StackedColumnParallelLinear

_VOCAB_SHARING_MODEL_TAGS = frozenset({"eagle_head", "dflash_head", "dspark_head"})


def collect_missing_stacked_shards(layer: torch.nn.Module) -> list[str]:
    """Drain and return missing bias or partial shard names for a stacked linear layer."""
    if not isinstance(layer, StackedColumnParallelLinear):
        return []
    missing: list[str] = []
    bias = getattr(layer, "bias", None)
    if (
        isinstance(bias, torch.Tensor)
        and bias.numel() > 0
        and "bias" not in layer.loaded_shard_ids
    ):
        missing.append("bias")
    missing.extend(layer.pop_missing_shards())
    return missing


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
    # Local imports avoid a circular dependency with ora_vllm.plugin.linear.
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
        # Emit under the direct-GGUF loader's logger name.
        logging.getLogger("ora_vllm.gguf_direct").warning(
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
