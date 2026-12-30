"""ora-vllm: Exact-wire GGUF and EXL3 CUDA kernels and stock-vLLM plugin."""

from __future__ import annotations

__version__ = "0.1.1"


def register() -> None:
    """Register the vLLM plugin entry points (called via ``vllm.general_plugins``)."""
    from ora_vllm.plugin.register import register as _register

    _register()


__all__ = ["__version__", "register"]
