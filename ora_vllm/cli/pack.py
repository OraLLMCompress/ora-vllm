"""``ora-vllm pack`` subcommand."""

from __future__ import annotations

import argparse


def _cmd_pack(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="ora-vllm pack",
        description="Pack a GGUF checkpoint + HF base model into a ModelOpt block_quant directory.",
        allow_abbrev=False,
    )
    p.add_argument("gguf", help="Path to the .gguf file (or first split shard)")
    p.add_argument("--base-model", required=True, help="HF base model directory or repo ID")
    p.add_argument("--output", "-o", required=True, help="Output directory")
    p.add_argument(
        "--rope-layout",
        default="auto",
        choices=("auto", "interleaved", "neox"),
        help="RoPE row layout override (default: auto)",
    )
    p.add_argument("--max-shard-gb", type=float, default=4.5, help="Max safetensors shard size in GB")
    p.add_argument("--overwrite", action="store_true", help="Atomically replace an existing output dir")
    args = p.parse_args(argv)

    from ora_vllm.plugin.gguf_pack import pack_gguf_to_modelopt

    out = pack_gguf_to_modelopt(
        args.gguf,
        args.base_model,
        args.output,
        max_shard_bytes=int(args.max_shard_gb * 1_000_000_000),
        rope_layout=args.rope_layout,
        overwrite=args.overwrite,
    )
    print(f"Packed ModelOpt GGUF checkpoint to: {out}")
    return 0
