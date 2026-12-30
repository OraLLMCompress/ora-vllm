"""The hardware axis as a value: :class:`Arch`.

Humming serves SM75, SM80 / 86 / 87 / 89, SM90 (and the H20 variant),
SM100, SM120 and SM121 through one axis. The per-arch knowledge lives in the
``DeviceHeuristics`` subclasses (launch tables, route
crossovers, GEMV bands) and in the tuning store keyed by ``sm_version``.
What was missing is the *handle*: something a caller resolves once — from
the card a tensor sits on, or symbolically for a card this process does not
have — and passes down, so no member of a format module has an implicit
"current card" default.

``Arch`` is that handle: the ``sm_version`` (the store's and the tables'
key), the heuristics class (the tables themselves) and, when resolved from
a card, its name. It is hashable and cheap; ``Arch.of(device)`` is cached
per device index.

The activation floors — from which SM an activation dtype is *produced*
by the input quantizer and *consumed* by the MMA mainloops — are two
tables here, :data:`ACTIVATION_QUANT_MIN_SM` and :data:`ACTIVATION_MMA_MIN_SM`,
that were four copies (``tune.process_input``, ``kernel.humming.check_dtype``,
``schema.base.get_fallback_input_dtype``, ``utils.test``). They differ on
purpose: the quantizer emits the fp4 / e3m4 dtypes from SM100, the
mma.sync mainloops take fp4 / e3m4 A on SM120 only (int4 and int8 are
both from SM75 on both sides). ``Arch.serves_activation(dtype)`` is both floors at once —
what a family module's ``served_schemes(arch)`` asks.

Nothing in ``ora_vllm format specs`` takes, stores or names an arch: ``Format``,
``Scheme`` and ``State`` are the kernel-independent reference; which of
them a card serves is this side's ``served_schemes(arch)``.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING

import torch
from humming import dtypes

if TYPE_CHECKING:
    from humming.tune.base import DeviceHeuristics


# From which SM the input quantizer (``tune.process_input``) emits an
# activation dtype; a dtype not in the table is not a quantizer output.
ACTIVATION_QUANT_MIN_SM: dict[dtypes.DataType, int] = {
    dtypes.int4: 75,
    dtypes.int8: 75,
    dtypes.float8e4m3: 89,
    dtypes.float8e5m2: 89,
    dtypes.float4e0m3: 100,
    dtypes.float4e2m1: 100,
    dtypes.float8e3m4: 100,
}

# From which SM the MMA mainloops (``kernel.humming.HummingKernel.check_dtype``)
# take an activation dtype as the A operand. int4 A is mma.sync from SM75;
# the fp4 / e3m4 A operands are the SM120 mma.sync shapes. A UMMA (SM10x tensor-core)
# kernel takes them from SM100 (check_dtype lowers its own floors); the
# table, and so ``serves_activation``, stays the mma.sync floor: no SM100
# card has validated the UMMA fp4 / e3m4 routes here.
ACTIVATION_MMA_MIN_SM: dict[dtypes.DataType, int] = {
    dtypes.float16: 75,
    dtypes.bfloat16: 80,
    dtypes.int4: 75,
    dtypes.int8: 75,
    dtypes.float8e4m3: 89,
    dtypes.float8e5m2: 89,
    dtypes.float4e0m3: 120,
    dtypes.float4e2m1: 120,
    dtypes.float8e3m4: 120,
}


# the SM majors whose tensor cores take block-scaled (e8m0 / e4m3 group
# scale) operands through the MX mma path the kernel emits (``MmaType.MXMMA``)
MX_MMA_SM_MAJORS: tuple[int, ...] = (12,)


def has_mx_mma_sm(sm_version: int) -> bool:
    """Whether ``sm_version`` is in a family with the MX-scaled mma path."""
    return int(sm_version) // 10 in MX_MMA_SM_MAJORS


def is_half_rate_fp32_accum(sm_version: int, name: str) -> bool:
    """Whether the card called ``name`` (the driver's device name) runs FP32-accumulated float MMA at half
    the FP16-accumulated and INT8 rate: the GeForce cards of sm_75, sm_86, sm_89 and sm_120. The same rule
    as ``is_half_rate_fp32_accum`` in ``csrc/device_info.cpp``, for a card this process may not have."""
    return int(sm_version) in (75, 86, 89, 120) and "GeForce" in name


def activation_min_sm(dtype: dtypes.DataType) -> int | None:
    """The SM from which ``dtype`` activations are both produced and
    consumed (the larger of the two floors); ``None`` for a dtype that is
    not an activation dtype at all."""
    floors = [t[dtype] for t in (ACTIVATION_QUANT_MIN_SM, ACTIVATION_MMA_MIN_SM) if dtype in t]
    return max(floors) if floors else None


@dataclasses.dataclass(frozen=True)
class Arch:
    """One served architecture: ``sm_version`` + its heuristics tables.

    Resolve it once at a boundary and pass it down:

    * ``Arch.of(device)`` — the card a tensor sits on (the op's
      ``inputs.device``, a layer's parameters); cached per device index.
      ``Arch.of()`` is the current device.
    * ``Arch.for_sm(sm_version)`` — symbolic: the tables of an arch this
      process may not have (the predictor, the per-arch route tests). An
      unknown version takes the nearest tuned tables, as
      ``get_heuristics_class`` does for an attached card.
    """

    sm_version: int
    heuristics: type["DeviceHeuristics"] = dataclasses.field(compare=False, repr=False)
    name: str = ""  # the device name when resolved from a card, "" when symbolic
    num_sms: int | None = None  # SM count of the resolved card/override, None when symbolic

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _of_index(index: int) -> "Arch":
        from humming.device import DeviceInfo
        from humming.tune import get_heuristics_class

        from ora_vllm.kernels.tune import override

        info = DeviceInfo(index)
        sms = int(getattr(info, "sm_count", getattr(info, "num_sms", 0)))
        name = str(getattr(info, "name", getattr(info, "device_name", "")))
        ov_sm = override.sm_override()
        if ov_sm is not None:
            return Arch(int(ov_sm), _nearest_heuristics(int(ov_sm)), name, sms)
        heuristics = get_heuristics_class(index)
        return Arch(int(info.sm_version), heuristics, name, sms)

    @classmethod
    def of(cls, device: int | torch.device | None = None) -> "Arch":
        from humming.device import get_device_index

        return cls._of_index(get_device_index(device))

    @classmethod
    def for_sm(cls, sm_version: int) -> "Arch":
        return cls(int(sm_version), _nearest_heuristics(int(sm_version)))

    @property
    def policy(self) -> "OraArchPolicy":
        return ora_arch_policy(self.sm_version)

    @property
    def sm_major(self) -> int:
        return self.sm_version // 10

    @property
    def has_mx_mma(self) -> bool:
        """The MX-scaled mma path (block-scaled operands) on this arch."""
        return has_mx_mma_sm(self.sm_version)

    @property
    def is_half_rate_fp32_accum(self) -> bool:
        """See :func:`is_half_rate_fp32_accum`; False for a symbolic arch, which has no card name."""
        return is_half_rate_fp32_accum(self.sm_version, self.name)

    def serves_activation(self, dtype: dtypes.DataType) -> bool:
        """Whether this arch both produces (quantizer) and consumes (MMA
        A operand) ``dtype`` activations."""
        floor = activation_min_sm(dtype)
        if floor is None:
            raise ValueError(f"{dtype} is not an activation dtype")
        return self.sm_version >= floor

    @property
    def has_fp8_mma(self) -> bool:
        """fp8 (E4M3) tensor cores: SM89 and later."""
        return self.serves_activation(dtypes.float8e4m3)

    def __str__(self) -> str:
        return f"sm_{self.sm_version}" + (f" ({self.name})" if self.name else "")


# every arch the heuristics tables name; what a per-arch table test sweeps
def known_sm_versions() -> tuple[int, ...]:
    from humming.tune import heuristics_map

    return tuple(sorted(heuristics_map))


@dataclasses.dataclass(frozen=True)
class OraArchPolicy:
    """Per-architecture exact-wire dispatch policy (owned by ora-vllm, zero upstream mutation)."""

    decode_carveout_by_mode: dict[int, int]
    decode_mode2_max_m: int | None
    q8_decode_gemv_carveout_percent: int | None
    dense_scratch_min_m_by_mode: dict[str, int]

    def decode_carveout_for_mode(self, mode: int) -> int | None:
        return self.decode_carveout_by_mode.get(int(mode))

    def dense_scratch_min_m_for_mode(self, mode: str) -> int:
        if mode not in self.dense_scratch_min_m_by_mode:
            valid = ", ".join(repr(k) for k in self.dense_scratch_min_m_by_mode)
            raise ValueError(f"dense_scratch_min_m: mode must be one of ({valid}), got {mode!r}")
        return int(self.dense_scratch_min_m_by_mode[mode])


_POLICY_DEFAULT = OraArchPolicy(
    decode_carveout_by_mode={},
    decode_mode2_max_m=None,
    q8_decode_gemv_carveout_percent=None,
    dense_scratch_min_m_by_mode={"bf16": 1024, "int8": 512, "fp16": 1024},
)
_POLICY_SM89 = OraArchPolicy(
    decode_carveout_by_mode={2: 32},
    decode_mode2_max_m=2,
    q8_decode_gemv_carveout_percent=32,
    dense_scratch_min_m_by_mode={"bf16": 1024, "int8": 256, "fp16": 1024},
)
_POLICY_SM12X = OraArchPolicy(
    decode_carveout_by_mode={},
    decode_mode2_max_m=None,
    q8_decode_gemv_carveout_percent=None,
    dense_scratch_min_m_by_mode={"bf16": 768, "int8": 512, "fp16": 1024},
)


def ora_arch_policy(sm_version: int) -> OraArchPolicy:
    sm = int(sm_version)
    if sm == 89:
        return _POLICY_SM89
    if sm in (120, 121):
        return _POLICY_SM12X
    return _POLICY_DEFAULT


Arch.ora_policy = property(lambda self: ora_arch_policy(self.sm_version))  # type: ignore[attr-defined]


def _nearest_heuristics(sm_version: int) -> type["DeviceHeuristics"]:
    from humming.tune import heuristics_map

    if sm_version in heuristics_map:
        return heuristics_map[sm_version]
    lower = [k for k in heuristics_map if k <= sm_version]
    pick = max(lower) if lower else min(heuristics_map)
    return heuristics_map[pick]
