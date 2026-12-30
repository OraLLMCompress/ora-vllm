"""Tuning cell descriptors and default grid constants for ``ora-vllm tune --quick``."""

from __future__ import annotations

import dataclasses

import torch

DEFAULT_M_GRID: tuple[int, ...] = (1, 4, 8, 16, 64, 128, 256)


MMA_TOL = 0.015


@dataclasses.dataclass(frozen=True)
class TuneCell:
    family: str  # "gguf" or "exl3"
    fmt: str
    shape_n: int
    shape_k: int
    act_dtype: torch.dtype = torch.bfloat16
    allow_scratch: bool | None = None


@dataclasses.dataclass(frozen=True)
class MoeDecodeTuneCell:
    """Option B direct MoE decode tuning cell (uniform or per-bucket projection)."""

    family: str  # "gguf" or "exl3"
    fmt: str
    shape_n: int
    shape_k: int
    topk: int
    act_kind: int = 0  # 0=none (w13/gate/up), 1=silu*mul (w2), 2=clamped_relu2 (w2)
    fuse_finalize: bool = False
    act_dtype: torch.dtype = torch.bfloat16
    e_local: int = 0  # actual bucket expert count when is_bucketed=True (0 for uniform)
    num_experts: int = 0
    is_bucketed: bool = False


@dataclasses.dataclass(frozen=True)
class MoePassTuneCell:
    """Grouped / prefill MoE pass tuning cell (``M > direct_max_m``)."""

    family: str  # "gguf" or "exl3"
    fmt_13: str
    fmt_2: str
    hidden: int
    inter: int
    e_local: int
    topk: int
    activation: str = "silu"
    act_dtype: torch.dtype = torch.bfloat16
    shared_su13: bool = False


AnyTuneCell = TuneCell | MoeDecodeTuneCell | MoePassTuneCell
