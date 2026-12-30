"""Padded EXL3 ``ParallelLMHead`` serving with exact 128-row-aligned TP vocab spans."""

from __future__ import annotations

import dataclasses
from typing import Any

import torch
import vllm.envs as envs
from humming import dtypes
from torch.nn.parameter import Parameter
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.utils import set_weight_attrs

from ora_vllm.kernels.exact_wire.precompile import precompile_dense_layer
from ora_vllm.kernels.formats.exl3 import (
    CHUNK_K,
    ROWS,
    _resolve_codebook_name,
    is_unit_weight_scale_tensor,
    pack_dense_exl3_exact_wire_from_checkpoint,
    resolve_exl3_spec,
)
from ora_vllm.kernels.formats.schemas import Exl3CheckpointSpec
from ora_vllm.kernels.jit import get_stream_k_locks_numel
from ora_vllm.kernels.ops import exl3_exact_gemm, exl3_exact_gemm_out
from ora_vllm.plugin.linear import _DensePrecompileMeta
from ora_vllm.plugin.recipe import ExactWireExl3Spec, _resolve_humming_direct

# Bound temporary padded logits allocations during large-M prompt-logprob / warmup calls.
_LM_HEAD_TEMP_CAP_BYTES = 64 * 1024 * 1024


@dataclasses.dataclass(frozen=True)
class AlignedVocabSpan:
    """128-row-aligned physical EXL3 vocab slice covering one TP rank's logical vocab range."""

    phys_lo: int
    phys_hi: int
    local_off: int
    logical_n: int

    @property
    def phys_n(self) -> int:
        return self.phys_hi - self.phys_lo


def compute_aligned_vocab_span(
    logical_start: int,
    logical_end: int,
    padded_n: int,
    *,
    align: int = ROWS,
) -> AlignedVocabSpan:
    """Compute the smallest ``align``-aligned physical span ``[phys_lo, phys_hi)`` covering
    ``[logical_start, logical_end)`` inside a padded vocabulary of ``padded_n`` rows.

    At TP > 1 when a shard boundary falls inside a 128-row EXL3 output-Hadamard block (for
    example ``202048 / 2 = 101024`` with ``101024 % 128 == 32``), adjacent ranks overlap on
    that single 128-row block so both compute the exact output Hadamard before slicing their
    own logical rows.
    """
    if align <= 0 or padded_n <= 0 or padded_n % align != 0:
        raise ValueError(f"padded_n={padded_n} must be a positive multiple of align={align}")
    if logical_start < 0 or logical_end < logical_start or logical_end > padded_n:
        raise ValueError(
            f"Invalid logical vocab range [{logical_start}, {logical_end}) for padded_n={padded_n}"
        )
    if logical_start == logical_end:
        return AlignedVocabSpan(0, 0, 0, 0)
    phys_lo = (logical_start // align) * align
    phys_hi = ((logical_end + align - 1) // align) * align
    if phys_hi > padded_n:
        raise ValueError(
            f"Aligned vocab span [{phys_lo}, {phys_hi}) exceeds padded_n={padded_n}"
        )
    return AlignedVocabSpan(
        phys_lo=phys_lo,
        phys_hi=phys_hi,
        local_off=logical_start - phys_lo,
        logical_n=logical_end - logical_start,
    )


@dataclasses.dataclass(frozen=True)
class LmHeadTrellisSpec:
    logical_vocab_size: int
    padded_vocab_size: int
    padding_rows: int
    hidden_size: int
    exl3_spec: Exl3CheckpointSpec


def _exl3_spec_from_rate_and_codebook(rate: Any, codebook: Any, *, has_codebook: bool) -> Exl3CheckpointSpec:
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise ValueError(f"lm_head_trellis.rate must be numeric, got {rate!r}")
    k2 = round(float(rate) * 2)
    if abs(float(rate) * 2 - k2) > 1e-6 or k2 < 2 or k2 > 16:
        raise ValueError(f"Unsupported lm_head_trellis.rate={rate!r}")
    cb_raw = codebook if has_codebook else "mul1"
    cb_name, cb_err = _resolve_codebook_name(cb_raw)
    if cb_err is not None or cb_name is None:
        raise ValueError(cb_err or f"Unsupported lm_head_trellis.codebook={codebook!r}")
    r_str = f"{k2 // 2}" if (k2 % 2) == 0 else f"{k2 / 2:.1f}"
    # Validate against the canonical EXL3 wire table (rejects unsupported rates/codebooks).
    resolve_exl3_spec(f"K{r_str}:{cb_name}")
    half_rate = (k2 % 2) == 1
    bits = (k2 - 1) // 2 if half_rate else (k2 // 2)
    bd = getattr(dtypes, f"uint{bits}", None)
    if bd is None:
        raise ValueError(f"Unsupported lm_head_trellis.rate={rate!r} (uint{bits})")
    return Exl3CheckpointSpec(
        b_dtype=bd,
        qtip_codebook=cb_name,
        qtip_hadamard_block=128,
        qtip_output_hadamard=True,
        qtip_half_rate=half_rate,
    )


def resolve_lm_head_trellis_spec(
    full_config: dict[str, Any] | None,
    prefix: str,
    hf_to_vllm_mapper: Any = None,
) -> LmHeadTrellisSpec | None:
    """Resolve and validate ``lm_head_trellis`` metadata for a ``ParallelLMHead`` prefix."""
    if not isinstance(full_config, dict) or not prefix:
        return None
    if prefix.rsplit(".", 1)[-1] != "lm_head":
        return None
    raw = full_config.get("lm_head_trellis")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{prefix}: lm_head_trellis must be a JSON object, got {type(raw).__name__}")

    def _req_pos_int(key: str, *, allow_zero: bool = False) -> int:
        val = raw.get(key)
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{prefix}: lm_head_trellis.{key} must be an integer, got {val!r}")
        if (val < 0) if allow_zero else (val <= 0):
            raise ValueError(f"{prefix}: lm_head_trellis.{key} must be {'>= 0' if allow_zero else '> 0'}, got {val}")
        return val

    logical_n = _req_pos_int("logical_vocab_size")
    padded_n = _req_pos_int("padded_vocab_size")
    padding_rows = _req_pos_int("padding_rows", allow_zero=True)
    hidden = _req_pos_int("hidden_size")
    if logical_n + padding_rows != padded_n:
        raise ValueError(
            f"{prefix}: lm_head_trellis mismatch logical_vocab_size({logical_n}) + "
            f"padding_rows({padding_rows}) != padded_vocab_size({padded_n})"
        )
    if padded_n % ROWS != 0:
        raise ValueError(
            f"{prefix}: lm_head_trellis.padded_vocab_size={padded_n} must be a multiple of {ROWS}"
        )
    if hidden % CHUNK_K != 0:
        raise ValueError(
            f"{prefix}: lm_head_trellis.hidden_size={hidden} must be a multiple of {CHUNK_K}"
        )

    explicit_cb: str | None = None
    if "codebook" in raw:
        raw_cb = raw["codebook"]
        cb_name, cb_err = _resolve_codebook_name(raw_cb)
        if cb_err is not None or cb_name is None:
            err_msg = cb_err or f"Unsupported lm_head_trellis.codebook={raw_cb!r}"
            raise ValueError(f"{prefix}: {err_msg}")
        explicit_cb = cb_name

    matched, dyn_spec = _resolve_humming_direct(full_config, prefix, hf_to_vllm_mapper)
    rate_spec = (
        _exl3_spec_from_rate_and_codebook(
            raw["rate"], explicit_cb, has_codebook=(explicit_cb is not None)
        )
        if "rate" in raw
        else None
    )
    if matched:
        if not isinstance(dyn_spec, ExactWireExl3Spec):
            raise ValueError(
                f"{prefix}: lm_head_trellis conflicts with dynamic rule resolving to {dyn_spec!r}"
            )
        if explicit_cb is not None and dyn_spec.spec.qtip_codebook != explicit_cb:
            raise ValueError(
                f"{prefix}: lm_head_trellis.codebook={explicit_cb!r} conflicts with "
                f"dynamic rule codebook {dyn_spec.spec.qtip_codebook!r}"
            )
        if rate_spec is not None and dyn_spec.spec.format_label != rate_spec.format_label:
            raise ValueError(
                f"{prefix}: lm_head_trellis format {rate_spec.format_label!r} conflicts with "
                f"dynamic rule format {dyn_spec.spec.format_label!r}"
            )
        exl3_spec = dyn_spec.spec
    elif rate_spec is not None:
        exl3_spec = rate_spec
    else:
        raise ValueError(f"{prefix}: lm_head_trellis must specify 'rate' or a matching EXL3 dynamic rule")

    if not exl3_spec.qtip_output_hadamard:
        raise ValueError(f"{prefix}: padded EXL3 lm_head requires qtip_output_hadamard=True")

    return LmHeadTrellisSpec(
        logical_vocab_size=logical_n,
        padded_vocab_size=padded_n,
        padding_rows=padding_rows,
        hidden_size=hidden,
        exl3_spec=exl3_spec,
    )


class OraExl3LMHeadMethod(QuantizeMethodBase):
    """Serves a padded exact-wire EXL3 ``ParallelLMHead`` across TP=1..N with exact vocab slicing.

    Pins ``prefill_mode="fp32_accum"`` regardless of ``ORA_EXL3_PREFILL_MODE`` to preserve
    full logit accuracy on vocabulary projections.
    """

    supports_pre_processed_weights = False

    def __init__(self, trellis: LmHeadTrellisSpec, *, prefix: str = "lm_head") -> None:
        if envs.VLLM_BATCH_INVARIANT:
            raise ValueError(f"{prefix}: exact_wire EXL3 lm_head does not serve VLLM_BATCH_INVARIANT=1")
        self.trellis = trellis
        self.exl3_spec = trellis.exl3_spec
        self.prefix = prefix
        self.params_dtype: torch.dtype = torch.bfloat16
        self.span: AlignedVocabSpan | None = None
        self._num_embeddings_per_partition: int = 0
        self._expected_params: tuple[str, ...] = ()
        self._loaded_params: set[str] = set()
        self._processed: bool = False
        from ora_vllm.plugin.embedding import _is_backbone_model, _should_use_lazy_draft_vocab

        self._is_draft: bool = not _is_backbone_model()
        self._lazy_draft_placeholder: bool = _should_use_lazy_draft_vocab(ora_managed=True)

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
        del output_size, extra_weight_attrs
        if getattr(layer, "has_bias", False):
            raise ValueError(f"{self.prefix}: padded EXL3 ParallelLMHead does not support bias")
        if input_size != self.trellis.hidden_size or input_size_per_partition != self.trellis.hidden_size:
            raise ValueError(
                f"{self.prefix}: ParallelLMHead hidden_size=({input_size_per_partition}/{input_size}) "
                f"does not match lm_head_trellis.hidden_size={self.trellis.hidden_size}"
            )
        org_vocab = int(getattr(layer, "org_vocab_size", self.trellis.logical_vocab_size))
        if org_vocab != self.trellis.logical_vocab_size:
            raise ValueError(
                f"{self.prefix}: ParallelLMHead org_vocab_size={org_vocab} does not match "
                f"lm_head_trellis.logical_vocab_size={self.trellis.logical_vocab_size}"
            )
        shard_indices = getattr(layer, "shard_indices", None)
        if shard_indices is not None:
            if int(getattr(shard_indices, "num_added_elements", 0)) > 0:
                raise ValueError(f"{self.prefix}: padded EXL3 ParallelLMHead does not support added vocab tokens")
            start = int(shard_indices.org_vocab_start_index)
            end = int(shard_indices.org_vocab_end_index)
        else:
            start, end = 0, org_vocab

        num_per_part = int(sum(output_partition_sizes))
        span = compute_aligned_vocab_span(start, end, self.trellis.padded_vocab_size, align=ROWS)
        if span.phys_n <= 0:
            raise ValueError(
                f"{self.prefix}: empty logical vocab shard [{start}, {end}) is unsupported for EXL3 ParallelLMHead"
            )
        if num_per_part < span.logical_n:
            raise ValueError(
                f"{self.prefix}: ParallelLMHead partition size {num_per_part} < logical shard {span.logical_n}"
            )

        self.params_dtype = params_dtype
        self.span = span
        self._num_embeddings_per_partition = num_per_part
        self._loaded_params.clear()

        local_attrs = self.exl3_spec.get_tensors_attrs(span.phys_n, input_size, params_dtype)
        global_attrs = self.exl3_spec.get_tensors_attrs(
            self.trellis.padded_vocab_size, input_size, params_dtype
        )
        self._expected_params = tuple(local_attrs.keys())
        k2 = self.exl3_spec.k2

        def _make_loader(
            pname: str,
            local_shape: tuple[int, ...],
            expected_global_shape: tuple[int, ...],
            expected_dtype: torch.dtype,
        ):
            def _load(param: Parameter, loaded_weight: torch.Tensor) -> None:
                if pname in self._loaded_params:
                    raise ValueError(f"{self.prefix}: duplicate load for EXL3 lm_head parameter {pname!r}")
                if tuple(loaded_weight.shape) != expected_global_shape:
                    raise ValueError(
                        f"{self.prefix}.{pname}: checkpoint shape {tuple(loaded_weight.shape)} != "
                        f"expected global shape {expected_global_shape}"
                    )
                if tuple(param.data.shape) != local_shape:
                    param.data = torch.empty(local_shape, dtype=param.data.dtype, device=param.device)
                if pname == "weight":
                    if loaded_weight.dtype != expected_dtype:
                        raise ValueError(
                            f"{self.prefix}.weight: expected {expected_dtype}, got {loaded_weight.dtype}"
                        )
                    col_lo = (span.phys_lo * k2) // 4
                    col_hi = (span.phys_hi * k2) // 4
                    sliced = loaded_weight[:, col_lo:col_hi]
                elif pname in ("weight_scale", "qtip_sv"):
                    if loaded_weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                        raise ValueError(
                            f"{self.prefix}.{pname}: unexpected dtype {loaded_weight.dtype}"
                        )
                    sliced = loaded_weight[span.phys_lo : span.phys_hi]
                    if pname == "weight_scale" and not is_unit_weight_scale_tensor(sliced):
                        raise ValueError(
                            f"{self.prefix}: EXL3 {self.exl3_spec.format_label} lm_head carries non-unit "
                            f"weight_scale (max_abs_err={(sliced.float() - 1.0).abs().max().item():.4e})"
                        )
                    if pname == "qtip_sv" and sliced.dtype != param.data.dtype:
                        if not torch.equal(sliced.to(dtype=param.data.dtype).to(dtype=sliced.dtype), sliced):
                            raise ValueError(
                                f"{self.prefix}.qtip_sv: lossy dtype conversion {sliced.dtype} -> {param.data.dtype}"
                            )
                elif pname == "qtip_su":
                    if loaded_weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                        raise ValueError(
                            f"{self.prefix}.qtip_su: unexpected dtype {loaded_weight.dtype}"
                        )
                    sliced = loaded_weight
                    if sliced.dtype != param.data.dtype:
                        if not torch.equal(sliced.to(dtype=param.data.dtype).to(dtype=sliced.dtype), sliced):
                            raise ValueError(
                                f"{self.prefix}.qtip_su: lossy dtype conversion {sliced.dtype} -> {param.data.dtype}"
                            )
                else:
                    raise ValueError(f"{self.prefix}: unexpected EXL3 lm_head parameter {pname!r}")

                if tuple(sliced.shape) != tuple(param.data.shape):
                    raise ValueError(
                        f"{self.prefix}.{pname}: sliced shape {tuple(sliced.shape)} != "
                        f"local parameter shape {tuple(param.data.shape)}"
                    )
                if sliced.dtype != param.data.dtype:
                    sliced = sliced.to(dtype=param.data.dtype)
                param.data.copy_(sliced.contiguous())
                self._loaded_params.add(pname)

            return _load

        for pname, meta in local_attrs.items():
            local_shape = tuple(meta["shape"])
            init_shape = (0,) if self._lazy_draft_placeholder else local_shape
            p = Parameter(torch.empty(init_shape, dtype=meta["dtype"]), requires_grad=False)
            if self._lazy_draft_placeholder:
                p._ora_lazy_placeholder = True
            g_meta = global_attrs[pname]
            set_weight_attrs(
                p,
                {
                    "weight_loader": _make_loader(
                        pname, local_shape, tuple(g_meta["shape"]), g_meta["dtype"]
                    ),
                },
            )
            layer.register_parameter(pname, p)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self._processed:
            return
        if self._is_draft and not self._loaded_params:
            return
        if getattr(layer, "bias", None) is not None:
            raise ValueError(f"{self.prefix}: padded EXL3 ParallelLMHead does not support bias")
        if self.span is None:
            raise RuntimeError(f"{self.prefix}: create_weights was not called before process_weights_after_loading")
        missing = sorted(set(self._expected_params) - self._loaded_params)
        if missing:
            raise ValueError(
                f"{self.prefix}: incomplete EXL3 ParallelLMHead weights; missing {missing}"
            )

        raw = {pname: getattr(layer, pname).data for pname in self._expected_params}
        ws_t = raw.get("weight_scale")
        if ws_t is not None and not is_unit_weight_scale_tensor(ws_t):
            raise ValueError(
                f"{self.prefix}: EXL3 {self.exl3_spec.format_label} lm_head carries non-unit weight_scale "
                f"(max_abs_err={(ws_t.float() - 1.0).abs().max().item():.4e})"
            )

        wire, su, sv = pack_dense_exl3_exact_wire_from_checkpoint(
            self.exl3_spec, raw, self.span.phys_n, self.trellis.hidden_size
        )
        dev = wire.device
        for pname in self._expected_params:
            delattr(layer, pname)
        layer.ora_lmh_wire = Parameter(wire, requires_grad=False)
        layer.ora_lmh_su = Parameter(su, requires_grad=False)
        if sv is not None:
            layer.ora_lmh_sv = Parameter(sv, requires_grad=False)
        layer.register_buffer(
            "ora_lmh_locks",
            torch.zeros((get_stream_k_locks_numel(),), dtype=torch.int32, device=dev),
        )
        # Keep lightweight 0-element weight param matching params_dtype/device for vLLM probes.
        # Use shape (0, 1) on draft heads vs (0,) on backbone so stock eagle `_should_share`
        # never treats an independently quantized draft LM head as equal to the target head.
        probe_shape = (0, 1) if self._is_draft else (0,)
        layer.weight = Parameter(
            torch.empty(probe_shape, dtype=self.params_dtype, device=dev), requires_grad=False
        )

        precompile_dense_layer(
            _DensePrecompileMeta(
                fmt=self.exl3_spec.format_label,
                shape_n=self.span.phys_n,
                wire_n=self.span.phys_n,
                valid_n=self.span.phys_n,
                shape_k=self.trellis.hidden_size,
                prefill_mode="bf16",
                has_bias=False,
                exl3_exact=self.exl3_spec.format_label,
                exl3_exact_prefill_mode="fp32_accum",
            ),
            dev,
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        self._processed = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is not None:
            raise ValueError(f"{self.prefix}: padded EXL3 ParallelLMHead does not support bias")
        if self.span is None or not self._processed:
            raise RuntimeError(f"{self.prefix}: EXL3 ParallelLMHead called before weights were processed")
        flat = x.reshape(-1, x.shape[-1])
        m = int(flat.shape[0])
        sv = getattr(layer, "ora_lmh_sv", None)
        lo = self.span.local_off
        logical_n = self.span.logical_n
        num_per_part = self._num_embeddings_per_partition

        if lo == 0 and self.span.phys_n == logical_n == num_per_part:
            full_logits = exl3_exact_gemm(
                flat,
                layer.ora_lmh_wire,
                layer.ora_lmh_su,
                sv,
                workspace_slot=0,
                bias=None,
                fmt=self.exl3_spec.format_label,
                locks=layer.ora_lmh_locks,
                prefill_mode="fp32_accum",
            )
            return full_logits.reshape(*x.shape[:-1], num_per_part)

        out = flat.new_empty((m, num_per_part))
        if num_per_part > logical_n:
            out[:, logical_n:].zero_()
        if m == 0:
            return out.reshape(*x.shape[:-1], num_per_part)
        # Budget both the reused padded-logits buffer and EXL3 prefill's FP16 Hadamard input
        # scratch (xh_buf + xh_pow2_buf) inside _LM_HEAD_TEMP_CAP_BYTES (64 MiB), with
        # chunk_m <= 256 (< dense_scratch_min_m on every supported SM).
        row_bytes = self.span.phys_n * flat.element_size() + int(flat.shape[1]) * 2 + 4
        chunk_m = min(256, max(1, _LM_HEAD_TEMP_CAP_BYTES // max(1, row_bytes)))
        first_cm = min(m, chunk_m)
        full_buf = flat.new_empty((first_cm, self.span.phys_n))
        for r0 in range(0, m, chunk_m):
            r1 = min(m, r0 + chunk_m)
            cm = r1 - r0
            chunk_in = flat if (r0 == 0 and r1 == m) else flat[r0:r1]
            full_c = full_buf if cm == first_cm else full_buf[:cm]
            exl3_exact_gemm_out(
                chunk_in,
                layer.ora_lmh_wire,
                layer.ora_lmh_su,
                sv,
                full_c,
                workspace_slot=0,
                bias=None,
                fmt=self.exl3_spec.format_label,
                locks=layer.ora_lmh_locks,
                prefill_mode="fp32_accum",
            )
            out[r0:r1, :logical_n].copy_(full_c[:, lo : lo + logical_n])
        del full_buf
        return out.reshape(*x.shape[:-1], num_per_part)
