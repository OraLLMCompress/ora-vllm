"""Command-line interface for ``ora-vllm``: ``pack``, ``serve``, and ``tune``."""

from __future__ import annotations

import sys

from ora_vllm.cli.pack import _cmd_pack
from ora_vllm.cli.serve import _build_serve_parser, _cmd_serve, _is_deepseek41_gguf
from ora_vllm.cli.tune import _cmd_tune
from ora_vllm.cli.tune_discovery import _discover_cells_from_checkpoint

__all__ = [
    "_build_serve_parser",
    "_cmd_pack",
    "_cmd_serve",
    "_cmd_tune",
    "_discover_cells_from_checkpoint",
    "_is_deepseek41_gguf",
    "main",
]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: ora-vllm {pack,serve,tune} [args...]")
        return 0
    sub, rest = argv[0], argv[1:]
    if sub == "pack":
        return _cmd_pack(rest)
    if sub == "serve":
        return _cmd_serve(rest)
    if sub == "tune":
        return _cmd_tune(rest)
    print(f"Unknown ora-vllm subcommand: {sub!r} (expected pack, serve, or tune)", file=sys.stderr)
    return 2
