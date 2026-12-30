"""``ora-vllm tune`` subcommand."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ora_vllm.cli.tune_discovery import _discover_cells_from_checkpoint


def _cmd_tune(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="ora-vllm tune",
        description="Run CUDA-graphed ABBA --quick kernel autotuning for a checkpoint or shapes.",
        allow_abbrev=False,
    )
    p.add_argument(
        "checkpoint",
        nargs="?",
        default=None,
        help="Packed checkpoint directory or raw .gguf file",
    )
    p.add_argument("--base-model", default=None, help="HF base config directory when tuning a raw .gguf")
    p.add_argument(
        "--rope-layout",
        default="auto",
        choices=("auto", "interleaved", "neox"),
        help="RoPE layout for raw .gguf discovery (default: auto)",
    )
    p.add_argument(
        "--shape",
        action="append",
        default=[],
        help="Explicit spec: gguf:IQ2_XS:4096x6656 or exl3:K2:mul1:202112x6656",
    )
    p.add_argument(
        "--tp",
        "--tensor-parallel-size",
        dest="tp_size",
        type=int,
        default=1,
        help="Target tensor-parallel world size for checkpoint cell discovery (default: 1)",
    )
    p.add_argument("--output", "-o", default=None, help="Output tuning JSON path")
    p.add_argument("--budget", type=float, default=240.0, help="Time budget in seconds (default: 240)")
    p.add_argument("--quick", action="store_true", help="Run quick schedule search (default)")
    p.add_argument("--m-grid", default="1,4,8,16,64,128,256", help="Comma-separated M points")
    p.add_argument("--device", type=int, default=0, help="CUDA device index")
    args = p.parse_args(argv)

    from ora_vllm.kernels.tune.quick import TuneCell, quick_tune_cells

    cells = []
    if args.checkpoint:
        cells.extend(
            _discover_cells_from_checkpoint(
                Path(args.checkpoint),
                base_model=args.base_model,
                rope_layout=args.rope_layout,
                tp_size=args.tp_size,
            )
        )
    for raw in args.shape:
        if ":" not in raw:
            p.error(f"Invalid --shape {raw!r}; expected family:FMT:NxK (e.g. exl3:K2:mul1:202112x6656)")
        fam, rest = raw.split(":", 1)
        if ":" not in rest:
            p.error(f"Invalid --shape {raw!r}; expected family:FMT:NxK (e.g. exl3:K2:mul1:202112x6656)")
        fmt, dims = rest.rsplit(":", 1)
        if "x" not in dims.lower():
            p.error(f"Invalid --shape {raw!r}; expected NxK dimensions, got {dims!r}")
        n_s, k_s = dims.lower().split("x", 1)
        cells.append(TuneCell(fam.lower(), fmt, int(n_s), int(k_s)))
    if not cells:
        p.error("Provide a checkpoint directory/.gguf or at least one --shape family:FMT:NxK")

    m_grid = tuple(int(x.strip()) for x in args.m_grid.split(",") if x.strip())
    _, report = quick_tune_cells(
        cells,
        output=args.output,
        m_grid=m_grid,
        budget_s=args.budget,
        device_index=args.device,
    )
    print(json.dumps(report, indent=2))
    return 0
