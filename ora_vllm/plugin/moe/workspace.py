"""vLLM workspace borrowing and MoE memory-budget estimation helpers."""

from __future__ import annotations

import weakref
from collections import OrderedDict
from typing import Any

import torch
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

from ora_vllm.kernels.exact_wire.moe import (
    DEFAULT_BUCKETED_EXL3_DIRECT_MAX_M,
    DEFAULT_DIRECT_MAX_M,
    DEFAULT_EXL3_DIRECT_MAX_M,
    DEFAULT_PREFILL_MIN_M,
    Exl3ExactMoeWorkspace,
    GgufExactMoeWorkspace,
    max_pass_tokens,
)
from ora_vllm.kernels.formats.exl3 import resolve_checkpoint_exl3_exact_wire_spec
from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K, ROWS, get_exact_wire_spec
from ora_vllm.kernels.formats.schemas import Exl3CheckpointSpec, ModeloptBlockQuantWeightSchema
from ora_vllm.plugin.moe.common import EXL3_WORDS_KEY, WORDS_KEY

_VIEWS_MAX = 256
_VIEWS_BY_MANAGER: weakref.WeakKeyDictionary[Any, OrderedDict] = weakref.WeakKeyDictionary()


def exact_wire_workspace_nbytes(
    experts: Any, *, m: int, topk: int, is_exl3: bool
) -> tuple[int, int]:
    if is_exl3:
        return Exl3ExactMoeWorkspace.nbytes(
            hidden=int(experts.hidden),
            inter=int(experts.inter),
            topk=int(topk),
            e_local=int(experts.num_experts),
            max_tokens=int(m),
            act_dtype=experts.act_dtype,
            shared_su13=bool(getattr(experts, "shared_su13", False)),
            direct_max_m=int(experts.direct_max_m),
            prefill_min_m=int(experts.prefill_min_m),
            activation=getattr(experts, "activation", "silu"),
        )
    return GgufExactMoeWorkspace.nbytes(
        hidden=int(experts.hidden),
        inter=int(experts.inter),
        topk=int(topk),
        e_local=int(experts.num_experts),
        max_tokens=int(m),
        direct_max_m=int(experts.direct_max_m),
        prefill_min_m=int(experts.prefill_min_m),
        activation=getattr(experts, "activation", "silu"),
    )


def borrow_exact_wire_workspace(
    experts: Any,
    *,
    m: int,
    topk: int,
    is_exl3: bool,
    workspace2: torch.Tensor | None = None,
):
    if workspace2 is None and not is_workspace_manager_initialized():
        return None
    scratch_bytes, words_bytes = exact_wire_workspace_nbytes(
        experts, m=m, topk=topk, is_exl3=is_exl3
    )
    manager = current_workspace_manager()
    if is_exl3:
        shared_su13 = bool(getattr(experts, "shared_su13", False))
        act_name = str(getattr(experts, "activation", "silu"))
        words_key = (
            EXL3_WORDS_KEY,
            experts.hidden,
            experts.inter,
            topk,
            experts.num_experts,
            experts.direct_max_m,
            str(experts.act_dtype),
            act_name,
        )
        shape = (
            "exl3",
            str(experts.act_dtype),
            act_name,
            shared_su13,
            experts.hidden,
            experts.inter,
            topk,
            experts.num_experts,
            m,
            experts.direct_max_m,
            experts.prefill_min_m,
        )
    else:
        shared_su13 = False
        act_name = str(getattr(experts, "activation", "silu"))
        words_key = (
            WORDS_KEY,
            experts.hidden,
            experts.inter,
            topk,
            experts.num_experts,
            experts.direct_max_m,
            act_name,
        )
        shape = (
            "gguf",
            act_name,
            experts.hidden,
            experts.inter,
            topk,
            experts.num_experts,
            m,
            experts.direct_max_m,
            experts.prefill_min_m,
        )
    words = manager.get_persistent(words_key, (words_bytes,), torch.uint8, zero_init=True)
    if workspace2 is None:
        (scratch,) = manager.get_simultaneous(((scratch_bytes,), torch.uint8))
    else:
        scratch = workspace2.view(torch.uint8).reshape(-1)[:scratch_bytes]

    def _make_ws():
        if is_exl3:
            return Exl3ExactMoeWorkspace.over(
                scratch,
                words,
                hidden=experts.hidden,
                inter=experts.inter,
                topk=topk,
                e_local=experts.num_experts,
                max_tokens=m,
                act_dtype=experts.act_dtype,
                shared_su13=shared_su13,
                direct_max_m=experts.direct_max_m,
                prefill_min_m=experts.prefill_min_m,
                activation=getattr(experts, "activation", "silu"),
            )
        return GgufExactMoeWorkspace.over(
            scratch,
            words,
            hidden=experts.hidden,
            inter=experts.inter,
            topk=topk,
            e_local=experts.num_experts,
            max_tokens=m,
            direct_max_m=experts.direct_max_m,
            prefill_min_m=experts.prefill_min_m,
            activation=getattr(experts, "activation", "silu"),
        )

    if not manager.is_locked():
        _VIEWS_BY_MANAGER.pop(manager, None)
        return _make_ws()
    mgr_views = _VIEWS_BY_MANAGER.setdefault(manager, OrderedDict())
    s_ptr = scratch.untyped_storage().data_ptr()
    w_ptr = words.untyped_storage().data_ptr()
    key = (scratch.data_ptr(), s_ptr, words.data_ptr(), w_ptr, *shape)
    ws = mgr_views.get(key)
    if ws is None:
        ws = mgr_views[key] = _make_ws()
        if len(mgr_views) > _VIEWS_MAX:
            mgr_views.popitem(last=False)
    else:
        mgr_views.move_to_end(key)
    return ws


def _moe_sublayer_wire_and_meta_bytes(
    family: str,
    schema: ModeloptBlockQuantWeightSchema | Exl3CheckpointSpec,
    shape_n: int,
    shape_k: int,
    num_experts: int,
    *,
    is_bucketed: bool = False,
) -> tuple[int, int]:
    """Return ``(wire_bytes_per_expert, total_gpu_meta_bytes_for_all_experts)``."""
    if family == "gguf":
        assert isinstance(schema, ModeloptBlockQuantWeightSchema)
        sp = get_exact_wire_spec(schema.block_format)
        bpe = (shape_n // ROWS) * (shape_k // CHUNK_K) * (sp.words * ROWS) * 4
        meta = (num_experts * shape_n * (shape_k // CHUNK_K) * 2) if sp.has_dscale else 0
        return bpe, meta
    ex_spec = resolve_checkpoint_exl3_exact_wire_spec(schema)
    if ex_spec is None:
        raise ValueError(f"Unsupported EXL3 MoE schema {schema!r}")
    bpe = (shape_n // ROWS) * (shape_k // CHUNK_K) * (512 * ex_spec.k2) * 4
    # Bucketed multi-rate EXL3 retains both canonical per-bucket su/sv and derived global
    # su/sv caches plus per-expert int64 wire_ptrs (8 B) and uint8 fmt_slots (1 B).
    aux_copies = 2 if is_bucketed else 1
    table_bytes = (num_experts * 9) if is_bucketed else 0
    meta = aux_copies * num_experts * (shape_k + shape_n) * 2 + table_bytes
    return bpe, meta


def _estimate_max_moe_workspace_bytes(
    *,
    family: str,
    hidden: int,
    inter: int,
    topk: int,
    num_experts: int,
    act_dtype: torch.dtype,
    activation: str = "silu",
    is_bucketed: bool = False,
) -> int:
    """Estimate peak MoE workspace bytes for the active vLLM scheduler token cap."""
    max_tokens = 2048
    try:
        from vllm.config import get_current_vllm_config_or_none

        vcfg = get_current_vllm_config_or_none()
        sc = getattr(vcfg, "scheduler_config", None)
        if sc is not None and getattr(sc, "max_num_batched_tokens", None):
            max_tokens = int(sc.max_num_batched_tokens)
    except Exception:
        pass
    pass_m = min(max_tokens, max_pass_tokens(topk, num_experts))
    if family == "exl3":
        dm = DEFAULT_BUCKETED_EXL3_DIRECT_MAX_M if is_bucketed else DEFAULT_EXL3_DIRECT_MAX_M
        sc_b, w_b = Exl3ExactMoeWorkspace.nbytes(
            hidden=hidden, inter=inter, topk=topk, e_local=num_experts, max_tokens=pass_m,
            act_dtype=act_dtype, shared_su13=False, direct_max_m=dm, prefill_min_m=DEFAULT_PREFILL_MIN_M,
            activation=activation,  # type: ignore[arg-type]
        )
    else:
        sc_b, w_b = GgufExactMoeWorkspace.nbytes(
            hidden=hidden, inter=inter, topk=topk, e_local=num_experts, max_tokens=pass_m,
            direct_max_m=DEFAULT_DIRECT_MAX_M, prefill_min_m=DEFAULT_PREFILL_MIN_M, activation=activation,  # type: ignore[arg-type]
        )
    return int(sc_b + w_b)
