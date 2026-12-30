"""Lean tuning artifact store for ``ora-vllm`` exact-wire kernels.

Stores tuned per-shape schedules for dense GGUF exact-wire, dense EXL3
exact-wire, dense EXL3 FP16-accum, and ``ws_i8`` W8A8 panel GEMMs.
Exposes ``cache_generation()`` so native C++ and Python plan caches invalidate
atomically whenever a tuning file is loaded or cleared.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from ora_vllm.kernels.config import switches

logger = logging.getLogger("ora_vllm.tune.store")
SCHEMA_VERSION = 1
_LOCK = threading.RLock()
_GENERATION = 0
_ACTIVE_STORE: "TuningStore | None" = None
_USER_CACHE_STORES: dict[tuple[int, int], "TuningStore"] = {}


def cache_generation() -> int:
    return _GENERATION


def bump_cache_generation() -> int:
    global _GENERATION
    with _LOCK:
        _GENERATION += 1
        return _GENERATION


def exact_dense_key(fmt_name: str, wire_n: int, shape_k: int) -> str:
    return f"gguf_exact|{fmt_name.upper()}|n{int(wire_n)}|k{int(shape_k)}"


def exact_exl3_key(fmt_name: str, shape_n: int, shape_k: int, act_dtype: Any) -> str:
    tag = str(act_dtype).replace("torch.", "")
    return f"exl3_exact|{fmt_name}|{tag}|n{int(shape_n)}|k{int(shape_k)}"


def bucket_expert_band(e_local: int, num_experts: int) -> int:
    """Idempotent power-of-two expert-count band (< ``num_experts``; 0 means full-layer band)."""
    if e_local <= 0 or num_experts <= 0 or e_local >= num_experts:
        return 0
    band = 1 << (int(e_local) - 1).bit_length()
    return 0 if band >= int(num_experts) else band


def exact_moe_gguf_key(
    fmt_name: str,
    shape_n: int,
    shape_k: int,
    topk: int,
    act_kind: int = 0,
    fuse_finalize: bool = False,
    *,
    e_local: int = 0,
    num_experts: int = 0,
) -> str:
    base = (
        f"gguf_moe|{fmt_name.upper()}|n{int(shape_n)}|k{int(shape_k)}"
        f"|tk{int(topk)}|a{int(act_kind)}|ff{int(bool(fuse_finalize))}"
    )
    if e_local > 0 and num_experts > 0:
        band = bucket_expert_band(e_local, num_experts)
        eff_band = band if band > 0 else int(num_experts)
        return f"{base}|eb{eff_band}of{int(num_experts)}"
    return base


def exact_moe_exl3_key(
    fmt_name: str,
    shape_n: int,
    shape_k: int,
    topk: int,
    act_dtype: Any,
    act_mul: bool = False,
    fuse_finalize: bool = False,
    *,
    act_kind: int = -1,
) -> str:
    tag = str(act_dtype).replace("torch.", "")
    from ora_vllm.kernels.exact_wire.exl3_kernels import _resolve_exl3_act_kind

    eff_ak = _resolve_exl3_act_kind(act_mul, act_kind)
    return (
        f"exl3_moe|{fmt_name}|{tag}|n{int(shape_n)}|k{int(shape_k)}"
        f"|tk{int(topk)}|am{eff_ak}|ff{int(bool(fuse_finalize))}"
    )


def exact_moe_pass_key(
    family: str,
    fmt_13: str,
    fmt_2: str,
    hidden: int,
    inter: int,
    e_local: int,
    topk: int,
    activation: str = "silu",
    act_dtype: Any = "bfloat16",
) -> str:
    tag = str(act_dtype).replace("torch.", "")
    f13 = fmt_13.upper() if family.lower() == "gguf" else str(fmt_13)
    f2 = fmt_2.upper() if family.lower() == "gguf" else str(fmt_2)
    return (
        f"{family.lower()}_moe_pass|{f13}|{f2}|{tag}"
        f"|h{int(hidden)}|i{int(inter)}|e{int(e_local)}|tk{int(topk)}|{activation}"
    )


def user_cache_dir() -> Path:
    return switches.cache_root() / "tuning"


def default_user_cache_path(
    arch: Any = None,
    *,
    sm_version: int | None = None,
    sm_count: int | None = None,
) -> Path:
    """Default per-GPU tuning cache path (strictly keyed by SM version and positive SM count)."""
    sm = int(arch.sm_version) if arch is not None else int(sm_version)  # type: ignore[arg-type]
    sms = getattr(arch, "num_sms", None) if arch is not None else sm_count
    if not sms or int(sms) <= 0:
        raise ValueError(f"default_user_cache_path requires positive sm_count, got {sms!r}")
    return user_cache_dir() / f"sm{sm}_sms{int(sms)}_quick.json"


class TuningStore:
    """In-memory map of ``(sm_version, key) -> sorted list of (m, knobs_dict)``."""

    def __init__(self, entries: dict[str, Any] | None = None, *, source: str | None = None) -> None:
        self._entries: dict[str, dict[str, list[tuple[int, dict[str, Any]]]]] = {}
        self.source = source
        if entries:
            for sm_str, by_key in entries.items():
                if not isinstance(by_key, dict):
                    continue
                bucket: dict[str, list[tuple[int, dict[str, Any]]]] = {}
                for k, rows in by_key.items():
                    if not isinstance(rows, list):
                        continue
                    by_m: dict[int, dict[str, Any]] = {}
                    for r in rows:
                        if not isinstance(r, (list, tuple)) or len(r) != 2:
                            continue
                        raw_m, raw_kb = r[0], r[1]
                        if (
                            isinstance(raw_m, bool)
                            or not isinstance(raw_m, int)
                            or raw_m <= 0
                            or not isinstance(raw_kb, dict)
                        ):
                            logger.warning("ora-vllm: skipping malformed tuning row for %s: %r", k, r)
                            continue
                        if raw_m in by_m:
                            raise ValueError(f"Duplicate tuning M={raw_m} for sm={sm_str} key={k!r}")
                        by_m[raw_m] = dict(raw_kb)
                    if by_m:
                        bucket[str(k)] = sorted(by_m.items(), key=lambda item: item[0])
                if bucket:
                    self._entries[str(sm_str)] = bucket

    def exact_dense_version(self) -> int:
        return cache_generation()

    def has_exact_dense(self) -> bool:
        return bool(self._entries)

    def get_exact_dense(self, sm_version: int, key: str, m: int) -> dict[str, Any] | None:
        rows = self._entries.get(str(int(sm_version)), {}).get(key)
        if not rows:
            return None
        for tuned_m, knobs in rows:
            if tuned_m == m:
                return knobs
            if tuned_m > m:
                return None
        return None

    def next_exact_dense(self, sm_version: int, key: str, m: int) -> tuple[int, dict[str, Any]] | None:
        rows = self._entries.get(str(int(sm_version)), {}).get(key)
        if not rows:
            return None
        for tuned_m, knobs in rows:
            if tuned_m >= m:
                return tuned_m, knobs
        return None

    def exact_dense_rows(
        self, sm_version: int, key: str, max_m: int | None = None
    ) -> tuple[int, ...]:
        rows = self._entries.get(str(int(sm_version)), {}).get(key)
        if not rows:
            return ()
        if max_m is None:
            return tuple(tuned_m for tuned_m, _ in rows)
        return tuple(tuned_m for tuned_m, _ in rows if tuned_m <= int(max_m))

    def exact_dense_m_values(self, sm_version: int, key: str) -> tuple[int, ...]:
        return self.exact_dense_rows(sm_version, key)

    def put_exact_dense(self, sm_version: int, key: str, m: int, knobs: dict[str, Any]) -> None:
        sm_s = str(int(sm_version))
        bucket = self._entries.setdefault(sm_s, {})
        existing = {tm: kb for tm, kb in bucket.get(key, ())}
        existing[int(m)] = dict(knobs)
        bucket[key] = sorted(existing.items(), key=lambda item: item[0])
        bump_cache_generation()

    def merge_from(self, other: "TuningStore") -> None:
        changed = False
        for sm_s, by_k in other._entries.items():
            bucket = self._entries.setdefault(sm_s, {})
            for key, rows in by_k.items():
                existing = {tm: kb for tm, kb in bucket.get(key, ())}
                for tm, kb in rows:
                    existing[int(tm)] = dict(kb)
                    changed = True
                bucket[key] = sorted(existing.items(), key=lambda item: item[0])
        if changed:
            bump_cache_generation()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "entries": {
                sm: {k: [[m, kb] for m, kb in rows] for k, rows in by_k.items()}
                for sm, by_k in self._entries.items()
            },
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_name, out)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return out

    @classmethod
    def load(cls, path: str | Path) -> "TuningStore":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Tuning file {p} must contain a JSON object")
        raw_ver = data.get("schema_version", SCHEMA_VERSION)
        if isinstance(raw_ver, bool) or not isinstance(raw_ver, int) or raw_ver < 1 or raw_ver > SCHEMA_VERSION:
            raise ValueError(
                f"Tuning file {p} has unsupported schema_version={raw_ver!r} (supported: 1..{SCHEMA_VERSION})"
            )
        entries = data.get("entries", {})
        if not isinstance(entries, dict):
            raise ValueError(f"Tuning file {p} 'entries' must be a JSON object")
        return cls(entries, source=str(p))


def _resolve_device_sm_key(
    *,
    sm_version: int | None = None,
    sm_count: int | None = None,
    device_index: int | None = None,
) -> tuple[int, int] | None:
    if sm_version is not None:
        if not sm_count or int(sm_count) <= 0:
            return None
        return (int(sm_version), int(sm_count))
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        from ora_vllm.kernels.arch import Arch

        dev = torch.cuda.current_device() if device_index is None else int(device_index)
        arch = Arch.of(dev)
        if not arch.num_sms or int(arch.num_sms) <= 0:
            return None
        return (int(arch.sm_version), int(arch.num_sms))
    except Exception:
        return None


def get_store(
    *,
    sm_version: int | None = None,
    sm_count: int | None = None,
    device_index: int | None = None,
) -> TuningStore:
    global _ACTIVE_STORE
    with _LOCK:
        if _ACTIVE_STORE is not None:
            return _ACTIVE_STORE
        tf = switches.opt_str("ORA_TUNING_FILE")
        if tf:
            p = Path(tf).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"ORA_TUNING_FILE={tf!r} does not exist")
            _ACTIVE_STORE = TuningStore.load(p)
            return _ACTIVE_STORE
        if switches.on("ORA_TUNING_USER_CACHE"):
            key = _resolve_device_sm_key(
                sm_version=sm_version, sm_count=sm_count, device_index=device_index
            )
            if key is not None:
                store = _USER_CACHE_STORES.get(key)
                if store is None:
                    cand = default_user_cache_path(sm_version=key[0], sm_count=key[1])
                    store = TuningStore.load(cand) if cand.is_file() else TuningStore()
                    _USER_CACHE_STORES[key] = store
                return store
        return TuningStore()


def set_store(store: TuningStore | None) -> None:
    global _ACTIVE_STORE
    with _LOCK:
        _ACTIVE_STORE = store
        _USER_CACHE_STORES.clear()
        bump_cache_generation()
    try:
        from ora_vllm.kernels.exact_wire.native import clear_native_dense_plans

        clear_native_dense_plans()
    except Exception:
        pass


def load_tuning_file(path: str | Path) -> TuningStore:
    store = TuningStore.load(path)
    set_store(store)
    return store


def reset_store() -> None:
    set_store(None)
