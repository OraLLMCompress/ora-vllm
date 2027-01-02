"""Weighted tuning-cell collector with shape validation, dedup, and priority ordering."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ora_vllm.kernels.tune.quick import AnyTuneCell, MoeDecodeTuneCell


class CellCollector:
    """Accumulates eligible tuning cells, deduplicates bucketed keys, and sorts by priority."""

    def __init__(self) -> None:
        self.counts: Counter[AnyTuneCell] = Counter()

    def add(self, cell: AnyTuneCell, weight: int = 1) -> None:
        """Record ``cell`` with ``weight`` when its dimensions satisfy exact-wire alignment."""
        from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K
        from ora_vllm.kernels.tune.quick import (
            MoeDecodeTuneCell,
            MoePassTuneCell,
            TuneCell,
        )

        if isinstance(cell, TuneCell):
            if cell.shape_n > 0 and cell.shape_k > 0 and cell.shape_k % CHUNK_K == 0:
                self.counts[cell] += weight
        elif isinstance(cell, MoeDecodeTuneCell):
            if (
                cell.shape_n > 0
                and cell.shape_n % 128 == 0
                and cell.shape_k > 0
                and cell.shape_k % CHUNK_K == 0
                and cell.topk >= 1
            ):
                self.counts[cell] += weight
        elif isinstance(cell, MoePassTuneCell):
            if (
                cell.hidden > 0
                and cell.hidden % CHUNK_K == 0
                and cell.inter > 0
                and cell.inter % CHUNK_K == 0
                and cell.e_local >= 1
                and cell.topk >= 1
            ):
                self.counts[cell] += weight

    def finalize(self) -> list[AnyTuneCell]:
        """Deduplicate colliding bucketed GGUF MoE keys and return cells in tuning order."""
        from ora_vllm.kernels.tune.quick import MoeDecodeTuneCell, TuneCell
        from ora_vllm.kernels.tune.store import exact_moe_gguf_key

        # Deduplicate bucketed GGUF MoE decode cells by their persistent store key, keeping the
        # highest-weight representative (e_local, num_experts) per key so distinct buckets
        # never collide and overwrite each other during tuning.
        deduped: Counter[AnyTuneCell] = Counter()
        bucket_groups: dict[str, list[tuple[MoeDecodeTuneCell, int]]] = {}
        for cell, freq in self.counts.items():
            if isinstance(cell, MoeDecodeTuneCell) and cell.is_bucketed and cell.family == "gguf":
                skey = exact_moe_gguf_key(
                    cell.fmt,
                    cell.shape_n,
                    cell.shape_k,
                    cell.topk,
                    cell.act_kind,
                    cell.fuse_finalize,
                    e_local=cell.e_local,
                    num_experts=cell.num_experts,
                )
                bucket_groups.setdefault(skey, []).append((cell, freq))
            else:
                deduped[cell] += freq

        for grp in bucket_groups.values():
            total_w = sum(f for _, f in grp)
            rep_cell = max(grp, key=lambda item: (item[1], item[0].e_local, repr(item[0])))[0]
            deduped[rep_cell] = total_w

        def _sort_key(item: tuple[AnyTuneCell, int]) -> tuple[int, int, str]:
            cell, freq = item
            # Tune hottest MoE decode & dense cells first, then grouped/prefill MoE passes.
            tier = 0 if isinstance(cell, MoeDecodeTuneCell) else (1 if isinstance(cell, TuneCell) else 2)
            return (tier, -freq, repr(cell))

        return [cell for cell, _ in sorted(deduped.items(), key=_sort_key)]
