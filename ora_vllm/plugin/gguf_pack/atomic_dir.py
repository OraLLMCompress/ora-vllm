"""Sharded safetensors writer, sentinel verification, and atomic directory publication."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import platform
import shutil
from pathlib import Path

import safetensors.torch
import torch

from ora_vllm.plugin.gguf_pack.reader import (
    PACKER_SCHEMA_VERSION,
    GgufArchive,
)
from ora_vllm.plugin.safetensors_io import _is_within_base_scope

SENTINEL_FILENAME = ".ora_pack_complete.json"

# Linux renameat2(2) syscall numbers for gap-free atomic directory exchange.
_AT_FDCWD = -100
_RENAME_EXCHANGE = 2
_SYS_RENAMEAT2_BY_ARCH: dict[str, int] = {
    "x86_64": 316,
    "aarch64": 276,
}


def _validate_max_shard_bytes(max_shard_bytes: int) -> int:
    if isinstance(max_shard_bytes, bool) or not isinstance(max_shard_bytes, int):
        raise ValueError(f"max_shard_bytes must be a positive int, got {max_shard_bytes!r}")
    if max_shard_bytes <= 0:
        raise ValueError(f"max_shard_bytes must be positive, got {max_shard_bytes}")
    return max_shard_bytes


def _default_dir_mode() -> int:
    prev = os.umask(0)
    os.umask(prev)
    return 0o777 & ~prev


def _default_file_mode() -> int:
    prev = os.umask(0)
    os.umask(prev)
    return 0o666 & ~prev


class _StreamingSafetensorsWriter:
    """Bounded-RAM sharded safetensors writer.

    Flushes whenever adding the next tensor would push the open shard past
    ``max_shard_bytes``. Oversized single tensors flush any open buffer first
    and are written in their own dedicated shard.
    """

    def __init__(
        self, out_dir: Path, max_shard_bytes: int, *, file_prefix: str = "model"
    ) -> None:
        self.out_dir = Path(out_dir)
        self.max_shard_bytes = _validate_max_shard_bytes(max_shard_bytes)
        self.file_prefix = file_prefix
        self._buf: dict[str, torch.Tensor] = {}
        self._buf_bytes = 0
        self._shards: list[tuple[Path, list[str]]] = []
        self.total_bytes = 0
        self.tensor_count = 0
        self.shard_sizes: dict[str, int] = {}
        self._seen_names: set[str] = set()

    def add(self, name: str, tensor: torch.Tensor) -> None:
        if name in self._seen_names:
            raise ValueError(f"Duplicate output tensor name in safetensors stream: {name!r}")
        self._seen_names.add(name)
        t = tensor.detach().cpu().contiguous()
        nbytes = t.numel() * t.element_size()
        if self._buf and (self._buf_bytes + nbytes > self.max_shard_bytes):
            self._flush()
        self._buf[name] = t
        self._buf_bytes += nbytes
        self.total_bytes += nbytes
        self.tensor_count += 1
        if self._buf_bytes >= self.max_shard_bytes:
            self._flush()

    def _flush(self) -> None:
        if not self._buf:
            return
        idx = len(self._shards) + 1
        tmp_shard = self.out_dir / f".shard-{idx:05d}.safetensors"
        safetensors.torch.save_file(self._buf, str(tmp_shard))
        os.chmod(tmp_shard, _default_file_mode())
        self._shards.append((tmp_shard, list(self._buf.keys())))
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self) -> None:
        self._flush()
        if not self._shards:
            raise ValueError("Cannot finalize empty safetensors checkpoint")
        if len(self._shards) == 1:
            tmp_shard, _keys = self._shards[0]
            single_name = f"{self.file_prefix}.safetensors"
            dst = self.out_dir / single_name
            os.rename(tmp_shard, dst)
            self.shard_sizes[single_name] = dst.stat().st_size
            return

        total = len(self._shards)
        weight_map: dict[str, str] = {}
        for idx, (tmp_shard, keys) in enumerate(self._shards, start=1):
            final_name = f"{self.file_prefix}-{idx:05d}-of-{total:05d}.safetensors"
            dst = self.out_dir / final_name
            os.rename(tmp_shard, dst)
            self.shard_sizes[final_name] = dst.stat().st_size
            for k in keys:
                weight_map[k] = final_name
        index = {
            "metadata": {"total_size": self.total_bytes},
            "weight_map": weight_map,
        }
        (self.out_dir / f"{self.file_prefix}.safetensors.index.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def _paths_overlap(a: Path, b: Path) -> bool:
    for pa, pb in ((a.absolute(), b.absolute()), (a.resolve(), b.resolve())):
        if pa == pb or pa.is_relative_to(pb) or pb.is_relative_to(pa):
            return True
    return False


def _has_real_sentinel(directory: Path) -> bool:
    sentinel = directory / SENTINEL_FILENAME
    return not sentinel.is_symlink() and sentinel.is_file()


def _validate_out_path(
    out_path: Path,
    *,
    archive: GgufArchive,
    base_dir: Path,
    overwrite: bool,
    allow_unmarked_overwrite: bool,
) -> None:
    if out_path.is_symlink():
        raise ValueError(f"Output path must not be a symlink: {out_path}")
    for shard in archive.shards:
        if _paths_overlap(out_path, shard):
            raise ValueError(
                f"Output directory {out_path} overlaps source GGUF shard {shard}"
            )
    if _paths_overlap(out_path, base_dir):
        raise ValueError(
            f"Output directory {out_path} overlaps base model directory {base_dir}"
        )
    if out_path.exists():
        if not out_path.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {out_path}")
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {out_path} (pass overwrite=True to replace)"
            )
        if not allow_unmarked_overwrite and not _has_real_sentinel(out_path):
            raise ValueError(
                f"Refusing to overwrite {out_path}: missing {SENTINEL_FILENAME} sentinel "
                "(only previously packed directories can be overwritten)"
            )


def _renameat2_exchange(src: Path, dst: Path) -> bool:
    """Atomically exchange two paths via Linux ``renameat2(..., RENAME_EXCHANGE)``."""
    sys_no = _SYS_RENAMEAT2_BY_ARCH.get(platform.machine())
    if sys_no is None:
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    res = libc.syscall(
        ctypes.c_long(sys_no),
        ctypes.c_int(_AT_FDCWD),
        ctypes.c_char_p(os.fsencode(src)),
        ctypes.c_int(_AT_FDCWD),
        ctypes.c_char_p(os.fsencode(dst)),
        ctypes.c_uint(_RENAME_EXCHANGE),
    )
    if res == 0:
        return True
    err = ctypes.get_errno()
    if err in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
        return False
    raise OSError(err, os.strerror(err), str(src), None, str(dst))


def _publish_dir_atomically(
    tmp_dir: Path,
    out_dir: Path,
    *,
    overwrite: bool,
    allow_unmarked_overwrite: bool = False,
) -> None:
    os.chmod(tmp_dir, _default_dir_mode())
    if out_dir.is_symlink():
        raise ValueError(f"Output path cannot be safely overwritten: {out_dir}")
    if not out_dir.exists():
        os.rename(tmp_dir, out_dir)
        return
    if not out_dir.is_dir():
        raise ValueError(f"Output path cannot be safely overwritten: {out_dir}")
    if not overwrite:
        raise FileExistsError(
            f"Output directory already exists: {out_dir} (pass overwrite=True to replace)"
        )
    if not allow_unmarked_overwrite and not _has_real_sentinel(out_dir):
        raise ValueError(
            f"Refusing to overwrite {out_dir}: missing {SENTINEL_FILENAME} sentinel"
        )
    if _renameat2_exchange(tmp_dir, out_dir):
        # tmp_dir now holds the previous out_dir contents; remove it cleanly.
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return
    raise OSError(
        errno.ENOTSUP,
        f"Atomic directory exchange (renameat2 RENAME_EXCHANGE) is not supported for {out_dir}; "
        "remove the old directory explicitly before re-packing",
    )


def _sentinel_matches(
    entry_dir: Path, expected_fingerprint: str, *, expect_quantized: bool = True
) -> bool:
    sentinel_path = entry_dir / SENTINEL_FILENAME
    config_path = entry_dir / "config.json"
    if (
        entry_dir.is_symlink()
        or not _has_real_sentinel(entry_dir)
        or config_path.is_symlink()
        or not config_path.is_file()
    ):
        return False
    try:
        data = json.loads(sentinel_path.read_text(encoding="utf-8"))
        cfg_data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict) or not isinstance(cfg_data, dict):
        return False
    has_qcfg = isinstance(cfg_data.get("quantization_config"), dict)
    if expect_quantized and not has_qcfg:
        return False
    if not expect_quantized and has_qcfg:
        return False
    if (
        data.get("schema_version") != PACKER_SCHEMA_VERSION
        or data.get("fingerprint") != expected_fingerprint
    ):
        return False
    shard_sizes = data.get("shard_sizes")
    if not isinstance(shard_sizes, dict) or not shard_sizes:
        return False
    entry_abs = entry_dir.absolute()
    for fname, expected_size in shard_sizes.items():
        if (
            not isinstance(fname, str)
            or not fname
            or not isinstance(expected_size, int)
            or expected_size <= 0
        ):
            return False
        rel = Path(fname)
        if rel.is_absolute() or ".." in rel.parts:
            return False
        spath = (entry_abs / rel).absolute()
        if (
            not spath.is_relative_to(entry_abs)
            or spath.is_symlink()
            or not spath.is_file()
            or not _is_within_base_scope(spath, entry_dir)
        ):
            return False
        try:
            if spath.stat().st_size != expected_size:
                return False
        except OSError:
            return False
    if any(fname.startswith("consolidated") for fname in shard_sizes):
        params_path = entry_dir / "params.json"
        if params_path.is_symlink() or not params_path.is_file():
            return False
    if len(shard_sizes) > 1:
        idx_path = entry_dir / "consolidated.safetensors.index.json"
        if not idx_path.is_file():
            idx_path = entry_dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            return False
        try:
            wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map")
            if not isinstance(wm, dict) or set(wm.values()) != set(shard_sizes):
                return False
        except (OSError, json.JSONDecodeError):
            return False
    return True
