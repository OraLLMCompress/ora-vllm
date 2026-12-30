"""Bounded safetensors header reading and symlink-safe shard path checks."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024


def file_stat_sig(st: os.stat_result) -> tuple[int, int, int, int]:
    """Stable inode/size/mtime signature for TOCTOU verification on an open fd."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)

def _is_within_base_scope(candidate: Path, base_dir: Path) -> bool:
    """Allow files inside ``base_dir`` or the per-repo and shared blob stores of the HF cache."""
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return False
    base_resolved = base_dir.resolve()
    if resolved.is_relative_to(base_resolved):
        return True
    # HuggingFace snapshot symlinks: <hub>/<repo_cache>/snapshots/<rev>/<file> -> ../../blobs/<digest>,
    # which can itself link to the store shared by all repos, <hub>/blobs/<prefix>/<digest>.
    if base_dir.parent.name == "snapshots":
        repo_cache = base_dir.parent.parent
        return any(
            resolved.is_relative_to(blobs_dir.resolve())
            for blobs_dir in (repo_cache / "blobs", repo_cache.parent / "blobs")
        )
    return False


def _read_safetensors_header(
    path: Path,
) -> tuple[int, dict[str, Any], tuple[int, int, int, int]]:
    with path.open("rb") as f:
        st = os.fstat(f.fileno())
        st_sig = file_stat_sig(st)
        file_size = st.st_size
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        if hdr_len == 0 or hdr_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + hdr_len > file_size:
            raise ValueError(
                f"{path}: invalid safetensors header length {hdr_len} (file size {file_size})"
            )
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"{path}: truncated safetensors header")
        if file_stat_sig(os.fstat(f.fileno())) != st_sig:
            raise RuntimeError(f"Base weight shard changed while reading header: {path}")
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"{path}: safetensors header is not a JSON object")
    return 8 + hdr_len, hdr, st_sig


def _checked_base_shard_path(base_dir: Path, fname: str) -> Path:
    if not isinstance(fname, str) or not fname:
        raise ValueError(f"Invalid shard filename in safetensors index: {fname!r}")
    rel = Path(fname)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Safetensors index shard escapes base directory: {fname!r}")
    candidate = (base_dir / rel).absolute()
    if not candidate.is_relative_to(base_dir.absolute()):
        raise ValueError(f"Safetensors index shard escapes base directory: {fname!r}")
    if candidate.exists() or candidate.is_symlink():
        if not _is_within_base_scope(candidate, base_dir):
            raise ValueError(f"Safetensors shard escapes base directory: {candidate}")
    return candidate
