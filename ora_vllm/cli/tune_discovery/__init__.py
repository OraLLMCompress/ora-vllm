"""Checkpoint cell discovery for ``ora-vllm tune``.

Imports ``torch``, ``vllm``, and plugin modules lazily inside discovery functions so
importing ``ora_vllm.cli`` (e.g., for ``ora-vllm --help``) never loads heavy runtimes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ora_vllm.kernels.tune.quick import AnyTuneCell

from ora_vllm.cli.tune_discovery.collector import CellCollector
from ora_vllm.cli.tune_discovery.exl3_contributors import (
    add_humming_exl3_cells,
    add_native_exl3_cells,
)
from ora_vllm.cli.tune_discovery.geometry import DiscoveryGeometry
from ora_vllm.cli.tune_discovery.gguf_contributors import (
    add_bucketed_moe_cells,
    add_gguf_lm_head_cells,
    add_gguf_stream_cells,
    add_modelopt_packed_cells,
)

__all__ = [
    "CellCollector",
    "DiscoveryGeometry",
    "_discover_cells_from_checkpoint",
]


def _load_checkpoint_config(
    ckpt_path: Path, *, base_model: str | None, rope_layout: str
) -> tuple[dict[str, Any], Any]:
    if ckpt_path.is_file() and ckpt_path.suffix.lower() == ".gguf":
        from ora_vllm.plugin.gguf_pack.writer import build_prepared_config, prepare_gguf_stream

        base = base_model
        if base is None:
            parent = ckpt_path.parent
            if (parent / "config.json").is_file() or (parent / "params.json").is_file():
                base = str(parent)
            else:
                raise ValueError(
                    f"--base-model is required when tuning a raw .gguf without sibling "
                    f"config.json/params.json ({ckpt_path})"
                )
        prep = prepare_gguf_stream(
            ckpt_path,
            base,
            rope_layout=rope_layout,  # type: ignore[arg-type]
            skip_base_weights=True,
            compute_fingerprint=False,
        )
        return build_prepared_config(prep), prep
    return json.loads((ckpt_path / "config.json").read_text(encoding="utf-8")), None


def _discover_cells_from_checkpoint(
    ckpt_path: Path,
    *,
    base_model: str | None = None,
    rope_layout: str = "auto",
    tp_size: int = 1,
) -> list[AnyTuneCell]:
    if tp_size < 1:
        raise ValueError(f"tp_size must be >= 1, got {tp_size}")

    cfg, prep = _load_checkpoint_config(
        ckpt_path, base_model=base_model, rope_layout=rope_layout
    )
    geom = DiscoveryGeometry.from_config(cfg)
    collector = CellCollector()
    qcfg = cfg.get("quantization_config") or {}

    if prep is not None:
        add_gguf_stream_cells(collector, geom, prep)
    else:
        add_modelopt_packed_cells(collector, geom, qcfg)
        add_bucketed_moe_cells(collector, geom, qcfg)
        add_humming_exl3_cells(collector, geom, ckpt_path, qcfg, tp_size=tp_size)
        add_native_exl3_cells(collector, geom, ckpt_path, qcfg)
        add_gguf_lm_head_cells(collector, qcfg)

    return collector.finalize()
