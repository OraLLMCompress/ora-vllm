"""Compile-cache keying for ``ora-vllm`` graph-shaping ``ORA_*`` switches.

Injects the full sorted resolved values of all ``param_set=True`` switches into
``VllmConfig.additional_config["ora_param_set"]`` so vLLM's AOT and Inductor
compile caches stay warm across restarts while never replaying a stale graph
from a different switch setting or upgrade default.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import weakref

import ora_vllm
from ora_vllm.kernels.config import switches
from ora_vllm.kernels.tune import override

logger = logging.getLogger("ora_vllm.compile_cache")

_COMPILE_CACHE_KEY = "ora_param_set"
_KEYED_CONFIGS: dict[int, weakref.ref] = {}


def _is_keyed_config(cfg: object) -> bool:
    ref = _KEYED_CONFIGS.get(id(cfg))
    return ref is not None and ref() is cfg


def _mark_keyed_config(cfg: object) -> None:
    cfg_id = id(cfg)
    try:
        _KEYED_CONFIGS[cfg_id] = weakref.ref(
            cfg, lambda _r, _cid=cfg_id: _KEYED_CONFIGS.pop(_cid, None)
        )
    except TypeError:
        pass


def _quant_config_extra_factors(vllm_config: object | None) -> dict[str, object]:
    if vllm_config is None:
        return {}
    qc = getattr(vllm_config, "quant_config", None)
    fn = getattr(qc, "compile_cache_factors", None)
    if not callable(fn):
        return {}
    raw = fn()
    return dict(raw) if isinstance(raw, dict) else {}


def resolved_param_set_factors(vllm_config: object | None = None) -> dict[str, object]:
    """Canonical sorted mapping of all resolved ``param_set=True`` switches and package version."""
    factors: dict[str, object] = {
        sw.name: switches.value(sw.name)
        for sw in sorted(switches.REGISTRY.values(), key=lambda s: s.name)
        if sw.param_set
    }
    factors["ora_vllm_version"] = ora_vllm.__version__
    sm = os.environ.get(override.ENV_SM, "").strip()
    if sm:
        factors[override.ENV_SM] = sm
        dev = os.environ.get(override.ENV_DEVICE, "").strip()
        if dev:
            factors[override.ENV_DEVICE] = dev
    factors.update(_quant_config_extra_factors(vllm_config))
    return dict(sorted(factors.items()))


def non_default_param_set_factors(vllm_config: object | None = None) -> dict[str, object]:
    """Canonical sorted mapping of non-default ``param_set=True`` switches."""
    factors: dict[str, object] = {
        name: switches.value(name) for name in sorted(switches.non_default_param_set())
    }
    sm = os.environ.get(override.ENV_SM, "").strip()
    if sm:
        factors[override.ENV_SM] = sm
        dev = os.environ.get(override.ENV_DEVICE, "").strip()
        if dev:
            factors[override.ENV_DEVICE] = dev
    factors.update(_quant_config_extra_factors(vllm_config))
    return dict(sorted(factors.items()))


def _format_factors(factors: dict[str, object]) -> str:
    return ", ".join(f"{k}={v}" for k, v in factors.items())


def _disable_compile_cache(
    factors: dict[str, object],
    *,
    reason: str,
    compilation_config: object | None = None,
) -> None:
    formatted = _format_factors(factors)
    raw = os.environ.get("VLLM_DISABLE_COMPILE_CACHE")
    if raw is not None and raw.strip() == "0":
        logger.warning(
            "ora-vllm: VLLM_DISABLE_COMPILE_CACHE=0 overrides compile-cache protection "
            "(%s) while param_set switches %s are non-default",
            reason,
            formatted,
        )
        return
    inductor_cfg = getattr(compilation_config, "inductor_compile_config", None)
    if isinstance(inductor_cfg, dict):
        inductor_cfg["force_disable_caches"] = True
    if raw is None:
        os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
        logger.warning(
            "ora-vllm: disabling torch.compile cache (%s) because %s changes the traced graph",
            reason,
            formatted,
        )


def _vllm_supports_compile_cache_keying() -> bool:
    try:
        from vllm.config.vllm import VllmConfig
    except ImportError:
        return False
    if not callable(getattr(VllmConfig, "compile_factors", None)):
        return False
    if dataclasses.is_dataclass(VllmConfig):
        return any(f.name == "additional_config" for f in dataclasses.fields(VllmConfig))
    return hasattr(VllmConfig, "additional_config")


def key_compile_cache(vllm_config: object | None = None) -> bool:
    """Key vLLM's compile caches on resolved ``param_set`` switches."""
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return False

    resolved = resolved_param_set_factors(vllm_config)
    non_default = non_default_param_set_factors(vllm_config)
    cc = getattr(vllm_config, "compilation_config", None)
    extra = getattr(vllm_config, "additional_config", None)

    def _maybe_fallback(reason: str) -> bool:
        stale = (
            type(extra) is dict
            and _COMPILE_CACHE_KEY in extra
            and extra[_COMPILE_CACHE_KEY] != resolved
        )
        if non_default or stale:
            _disable_compile_cache(
                non_default or {"default": True}, reason=reason, compilation_config=cc
            )
        return False

    if getattr(cc, "compile_mm_encoder", False):
        return _maybe_fallback("compile_mm_encoder=True shares unkeyed encoder cache")
    if not callable(getattr(vllm_config, "compile_factors", None)):
        return _maybe_fallback("VllmConfig lacks compile_factors()")
    if type(extra) is not dict:
        return _maybe_fallback(
            f"VllmConfig.additional_config is {type(extra).__name__}, not plain dict"
        )
    if _is_keyed_config(vllm_config) and extra.get(_COMPILE_CACHE_KEY) == resolved:
        return True
    if getattr(cc, "cache_dir", None):
        if _COMPILE_CACHE_KEY in extra and extra[_COMPILE_CACHE_KEY] != resolved:
            vllm_config.additional_config = {**extra, _COMPILE_CACHE_KEY: resolved}
            _disable_compile_cache(
                non_default or {"default": True},
                reason="stale ora_param_set with pinned compilation_config.cache_dir",
                compilation_config=cc,
            )
            return False
        return _maybe_fallback("explicit compilation_config.cache_dir bypasses hash keying")

    vllm_config.additional_config = {**extra, _COMPILE_CACHE_KEY: resolved}
    _mark_keyed_config(vllm_config)
    if non_default:
        logger.info("ora-vllm: keyed vLLM compile cache on %s", _format_factors(non_default))
    return True


def maybe_disable_compile_cache_on_register() -> None:
    """Startup guard called by ``register()`` for vLLM builds lacking ``compile_factors()``."""
    factors = non_default_param_set_factors()
    if not factors or _vllm_supports_compile_cache_keying():
        return
    _disable_compile_cache(
        factors, reason="installed vLLM lacks VllmConfig.compile_factors / additional_config"
    )
