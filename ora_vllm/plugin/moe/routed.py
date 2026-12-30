"""OOT ``RoutedExperts`` subclass routing bucketed, full-plane w13, and bare stacked GGUF loads."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts

from ora_vllm.kernels.formats.schemas import ModeloptBlockQuantWeightSchema
from ora_vllm.plugin.compile_cache import key_compile_cache
from ora_vllm.plugin.moe.buckets import OraExpertBucketsMoEMethod
from ora_vllm.plugin.moe.common import (
    _FLOAT_DTYPES,
    _NAMED_EXPERT_RE,
    _PER_EXPERT_W13,
)
from ora_vllm.plugin.moe.uniform import OraExactWireMoEMethod


def _load_fused_w13_plane(
    layer: torch.nn.Module, expert_name: str, loaded_weight: torch.Tensor
) -> str | None:
    m = _PER_EXPERT_W13.search(expert_name)
    if m is None:
        return None
    pname = m.group(2)
    if pname == "weight" and loaded_weight.dtype in _FLOAT_DTYPES:
        return None
    param = getattr(layer, f"w13_{pname}", None)
    if param is None:
        return None
    ok = param.weight_loader(
        param=param,
        loaded_weight=loaded_weight,
        weight_name=expert_name,
        shard_id="w13",
        expert_id=int(m.group(1)),
        return_success=True,
    )
    return f"w13_{pname}" if ok else ""


@RoutedExperts.register_oot
class OraRoutedExperts(RoutedExperts):
    """Out-of-tree ``RoutedExperts`` routing bucketed, full-plane ``w13``, and bare stacked
    ModelOpt GGUF tensors directly into ``OraExactWireMoEMethod`` / ``OraExpertBucketsMoEMethod``.
    """

    def _get_quant_method(self, prefix, quant_config, moe_config):
        key_compile_cache()
        return super()._get_quant_method(prefix, quant_config, moe_config)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        qm = self.quant_method
        if isinstance(qm, OraExpertBucketsMoEMethod):
            yield from qm.load_expert_weights(self, weights)
            return

        if not isinstance(qm, OraExactWireMoEMethod):
            yield from super().load_weights(weights)
            return

        # Route bare stacked 3D/4D ModelOpt GGUF tensors and per-expert full-plane w13
        # tensors directly, streaming all other tensors into stock RoutedExperts without
        # buffering the whole group in host memory.
        handled: list[str] = []
        layer_name = getattr(self, "layer_name", "")

        def _passthrough_stream() -> Iterator[tuple[str, torch.Tensor]]:
            for expert_name, loaded_weight in weights:
                # 1. Bare stacked 3D/4D ModelOpt GGUF weight
                qual = f"{layer_name}.{expert_name}" if layer_name else expert_name
                if (
                    loaded_weight.dtype == torch.uint8
                    and loaded_weight.ndim in (3, 4)
                    and not _NAMED_EXPERT_RE.search(qual)
                ):
                    is_w2 = "down_proj" in expert_name or expert_name in ("w2", "w2.weight")
                    sub = "w2" if is_w2 else "w13"
                    param = getattr(self, f"{sub}_weight", None)
                    if param is not None and isinstance(
                        qm.schemas.get(sub), ModeloptBlockQuantWeightSchema
                    ):
                        ok = param.weight_loader(
                            param=param,
                            loaded_weight=loaded_weight,
                            weight_name=expert_name,
                            shard_id=sub,
                            expert_id=None,
                            return_success=True,
                            allow_full_load=True,
                        )
                        if ok:
                            handled.append(f"{sub}_weight")
                        continue

                # 2. Per-expert jointly-quantized w13 plane
                fused = _load_fused_w13_plane(self, expert_name, loaded_weight)
                if fused is not None:
                    if fused:
                        handled.append(fused)
                    continue

                yield expert_name, loaded_weight

        yield from super().load_weights(_passthrough_stream())
        yield from handled
