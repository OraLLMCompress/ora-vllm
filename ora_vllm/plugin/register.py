"""Passive vLLM general-plugin registration entry point (``ora = "ora_vllm:register"``)."""

from __future__ import annotations

import logging

logger = logging.getLogger("ora_vllm.register")
_REGISTERED = False


def register() -> None:
    """Register ``ora-vllm`` quantization configs, OOT layers, and direct GGUF parser/loader."""
    global _REGISTERED
    if _REGISTERED:
        return

    from vllm.model_executor.layers.quantization import register_quantization_config

    from ora_vllm.kernels.config import switches
    from ora_vllm.plugin import embedding as _embedding  # noqa: F401 - @register_oot
    from ora_vllm.plugin import gguf_direct as _gguf_direct  # noqa: F401 - @register_config_parser / loader
    from ora_vllm.plugin import moe as _moe  # noqa: F401 - @register_oot
    from ora_vllm.plugin.compile_cache import maybe_disable_compile_cache_on_register
    from ora_vllm.plugin.exl3_native import OraExl3Config
    from ora_vllm.plugin.quant_config import OraConfig, OraHummingConfig, OraModelOptMixedConfig

    switches.warn_unknown_ora_env_vars()
    maybe_disable_compile_cache_on_register()
    register_quantization_config("exl3")(OraExl3Config)
    register_quantization_config("humming")(OraHummingConfig)
    register_quantization_config("ora")(OraConfig)
    register_quantization_config("modelopt_mixed")(OraModelOptMixedConfig)
    _REGISTERED = True
    logger.info("ora-vllm: registered exl3, humming, ora, modelopt_mixed, and ora_gguf plugin hooks")
