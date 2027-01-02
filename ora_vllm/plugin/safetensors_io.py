"""Bounded safetensors header reading and symlink-safe shard path checks."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
_MAX_INDEX_JSON_BYTES = 100 * 1024 * 1024  # 100 MiB safety bound for shard index JSON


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
    if base_resolved.parent.name == "snapshots":
        repo_cache = base_resolved.parent.parent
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


def _checked_base_shard_path(
    base_dir: Path, fname: str, *, allow_external_symlinks: bool = False
) -> Path:
    if not isinstance(fname, str) or not fname:
        raise ValueError(f"Invalid shard filename in safetensors index: {fname!r}")
    rel = Path(fname)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Safetensors index shard escapes base directory: {fname!r}")
    candidate = (base_dir / rel).absolute()
    if not candidate.is_relative_to(base_dir.absolute()):
        raise ValueError(f"Safetensors index shard escapes base directory: {fname!r}")
    if not allow_external_symlinks and (candidate.exists() or candidate.is_symlink()):
        if not _is_within_base_scope(candidate, base_dir):
            raise ValueError(f"Safetensors shard escapes base directory: {candidate}")
    return candidate


def read_local_safetensors_metadata_strict(
    model_path: Path,
    *,
    load_format: str = "auto",
    allow_external_symlinks: bool = False,
) -> dict[str, dict[str, Any]]:
    """Read local safetensors headers with bounded header reads, shard-scope checks,
    stock vLLM ``consolidated*.safetensors`` precedence, index verification, and
    duplicate-key rejection."""
    if model_path.is_file():
        if model_path.suffix != ".safetensors":
            raise ValueError(
                f"Expected a .safetensors file or checkpoint directory, got {model_path}"
            )
        _, raw, _ = _read_safetensors_header(model_path)
        return {k: v for k, v in raw.items() if k != "__metadata__" and isinstance(v, dict)}

    if not model_path.is_dir():
        raise ValueError(f"Checkpoint path does not exist: {model_path}")

    eff_format = (load_format or "auto").strip().lower()
    consolidated_candidates = sorted(model_path.glob("consolidated*.safetensors"))
    use_mistral = eff_format == "mistral" or (
        eff_format == "auto" and bool(consolidated_candidates)
    )

    if use_mistral:
        index_name = "consolidated.safetensors.index.json"
        glob_pat = "consolidated*.safetensors"
    else:
        index_name = "model.safetensors.index.json"
        glob_pat = "*.safetensors"

    index_file = _checked_base_shard_path(
        model_path, index_name, allow_external_symlinks=allow_external_symlinks
    )
    expected_keys_by_shard: dict[Path, set[str]] | None = None
    if index_file.is_file():
        idx_size = index_file.stat().st_size
        if idx_size <= 0 or idx_size > _MAX_INDEX_JSON_BYTES:
            raise ValueError(f"{index_file}: invalid index file size {idx_size}")
        idx = json.loads(index_file.read_text(encoding="utf-8"))
        wmap = idx.get("weight_map") if isinstance(idx, dict) else None
        if not isinstance(wmap, dict) or not wmap:
            raise ValueError(f"{index_file}: invalid or empty weight_map")
        expected_keys_by_shard = {}
        shard_paths_set: set[Path] = set()
        for tname, rel in wmap.items():
            if not isinstance(tname, str) or not isinstance(rel, str):
                raise ValueError(f"{index_file}: malformed weight_map entry {tname!r}: {rel!r}")
            sp = _checked_base_shard_path(
                model_path, rel, allow_external_symlinks=allow_external_symlinks
            )
            if not sp.is_file():
                raise ValueError(
                    f"{index_file}: referenced shard {rel!r} is missing from {model_path}"
                )
            shard_paths_set.add(sp)
            expected_keys_by_shard.setdefault(sp, set()).add(tname)
        shard_paths = sorted(shard_paths_set)
    else:
        raw_shards = sorted(model_path.glob(glob_pat))
        shard_paths = [
            _checked_base_shard_path(
                model_path, p.name, allow_external_symlinks=allow_external_symlinks
            )
            for p in raw_shards
        ]
        shard_paths = [p for p in shard_paths if p.is_file()]
        if not shard_paths:
            raise ValueError(f"No {glob_pat!r} files found in {model_path}")

    merged: dict[str, dict[str, Any]] = {}
    seen_in: dict[str, str] = {}
    for sp in shard_paths:
        _, raw, _ = _read_safetensors_header(sp)
        shard_keys: set[str] = set()
        for k, v in raw.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            if k in seen_in:
                raise ValueError(
                    f"Duplicate safetensors key {k!r} found in both {seen_in[k]} and {sp.name}"
                )
            seen_in[k] = sp.name
            merged[k] = v
            shard_keys.add(k)
        if expected_keys_by_shard is not None:
            missing_in_shard = sorted(expected_keys_by_shard[sp] - shard_keys)
            if missing_in_shard:
                raise ValueError(
                    f"{sp.name}: missing {len(missing_in_shard)} keys declared in "
                    f"{index_name} (first: {missing_in_shard[:4]})"
                )
    return merged
