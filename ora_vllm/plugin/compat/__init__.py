"""Scoped architecture compatibility shims for unmodified stock vLLM."""

from ora_vllm.plugin.compat.sm89_dsa import maybe_install_sm89_dsa_compat

__all__ = [
    "maybe_install_sm89_dsa_compat",
]
