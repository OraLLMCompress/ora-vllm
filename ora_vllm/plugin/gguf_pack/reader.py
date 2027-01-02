"""GGUF v2/v3 header reader, split-shard union discovery, and streaming I/O.

Subclasses ``gguf.GGUFReader`` overriding only ``_build_tensors`` so header
parsing, KV decoding, version checking, endianness detection, and per-shard
``general.alignment`` stay delegated to ``gguf-py`` while tensor type dispatch
uses ``ora_vllm.kernels.formats._specs``
(supporting newer GGML type IDs such as ``Q2_0 = 42`` that older ``gguf-py``
enums reject).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import torch
from gguf import GGUFEndian, GGUFReader

from ora_vllm.kernels.formats._specs import GGUF_FORMATS, MXFP4
from ora_vllm.kernels.formats.schemas import BLOCK_QUANT_FORMATS, format_block_size
from ora_vllm.plugin.safetensors_io import file_stat_sig

PACKER_SCHEMA_VERSION = 2

_SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


@dataclass(frozen=True)
class GgmlTypeSpec:
    """Wire geometry for one GGML tensor type ID."""

    type_id: int
    name: str
    block_size: int
    block_bytes: int
    is_float: bool = False
    is_block_quant: bool = False


def _build_ggml_type_info() -> dict[int, GgmlTypeSpec]:
    info: dict[int, GgmlTypeSpec] = {
        0: GgmlTypeSpec(0, "F32", 1, 4, is_float=True),
        1: GgmlTypeSpec(1, "F16", 1, 2, is_float=True),
        30: GgmlTypeSpec(30, "BF16", 1, 2, is_float=True),
    }
    for label, fmt in (*GGUF_FORMATS.items(), ("MXFP4", MXFP4)):
        tid = int(fmt.ggml_type)
        info[tid] = GgmlTypeSpec(
            type_id=tid,
            name=label,
            block_size=format_block_size(fmt),
            block_bytes=int(fmt.block_bytes),
            is_float=False,
            is_block_quant=(label in BLOCK_QUANT_FORMATS),
        )
    return info


GGML_TYPE_INFO: dict[int, GgmlTypeSpec] = _build_ggml_type_info()

_FLOAT_TORCH_DTYPE: dict[int, torch.dtype] = {
    0: torch.float32,
    1: torch.float16,
    30: torch.bfloat16,
}


@dataclass(frozen=True)
class GgufTensorRecord:
    """Header descriptor for one tensor inside a GGUF shard."""

    name: str
    shape_hf: tuple[int, ...]
    ggml_type: int
    shard_path: Path
    data_offset: int
    nbytes: int

    @property
    def type_spec(self) -> GgmlTypeSpec:
        return GGML_TYPE_INFO[self.ggml_type]

    @property
    def type_name(self) -> str:
        return self.type_spec.name

    @property
    def is_float(self) -> bool:
        return self.type_spec.is_float

    @property
    def is_block_quant(self) -> bool:
        return self.type_spec.is_block_quant


@dataclass(frozen=True)
class GgufArchive:
    """Union view over a single GGUF file or validated split-shard GGUF set."""

    shards: tuple[Path, ...]
    metadata: dict[str, Any]
    tensors: dict[str, GgufTensorRecord]
    shard_header_stats: dict[Path, tuple[int, int, int, int]] | None = None

    @property
    def architecture(self) -> str:
        arch = self.metadata.get("general.architecture")
        if not isinstance(arch, str) or not arch:
            raise ValueError("GGUF archive is missing 'general.architecture' metadata")
        return arch

    @property
    def has_output_weight(self) -> bool:
        return "output.weight" in self.tensors


def _strip_trailing_ones(dims_gguf: tuple[int, ...]) -> tuple[int, ...]:
    """Strip trailing singleton dimensions (e.g. ``[6656, 202048, 1, 1] -> (6656, 202048)``)."""
    out = list(dims_gguf)
    while len(out) > 1 and out[-1] == 1:
        out.pop()
    return tuple(out)


class _OraGGUFReader(GGUFReader):
    """Narrow ``GGUFReader`` subclass that builds ``GgufTensorRecord``s via ``ora_vllm format specs``."""

    def __init__(self, path: Path) -> None:
        self._shard_path = Path(path)
        self.records: list[GgufTensorRecord] = []
        with self._shard_path.open("rb") as f:
            st_before = os.fstat(f.fileno())
            self.header_stat = file_stat_sig(st_before)
            self._file_size = st_before.st_size
            super().__init__(f, mode="r")  # type: ignore[arg-type]
            self.metadata = _extract_metadata(self)
            if file_stat_sig(os.fstat(f.fileno())) != self.header_stat:
                raise RuntimeError(f"GGUF shard changed while parsing header: {self._shard_path}")

    def _build_tensors(self, start_offs: int, fields: list[Any]) -> None:
        if self.endianess != GGUFEndian.LITTLE:
            raise ValueError(f"{self._shard_path}: big-endian GGUF files are not supported")
        records: list[GgufTensorRecord] = []
        seen_names: set[str] = set()
        for field in fields:
            _name_len, name_data, _n_dims, dims_arr, raw_dtype, offset_arr = field.parts
            name = bytes(name_data).decode("utf-8")
            if name in seen_names:
                raise ValueError(f"{self._shard_path}: duplicate tensor {name!r}")
            seen_names.add(name)

            raw_dims = tuple(int(x) for x in dims_arr.tolist())
            if not raw_dims or any(d <= 0 for d in raw_dims):
                raise ValueError(f"{self._shard_path}: tensor {name!r} has invalid dims {raw_dims}")
            dims_gguf = _strip_trailing_ones(raw_dims)
            tid = int(raw_dtype[0])
            spec = GGML_TYPE_INFO.get(tid)
            if spec is None:
                raise NotImplementedError(
                    f"{self._shard_path}: tensor {name!r} uses unsupported GGML type id {tid}"
                )
            if dims_gguf[0] % spec.block_size != 0:
                raise ValueError(
                    f"{self._shard_path}: tensor {name!r} inner dim {dims_gguf[0]} is not a "
                    f"multiple of {spec.name} block_size {spec.block_size}"
                )
            n_elems = math.prod(dims_gguf)
            nbytes = (n_elems // spec.block_size) * spec.block_bytes
            rel_off = int(offset_arr[0])
            if rel_off < 0:
                raise ValueError(f"{self._shard_path}: tensor {name!r} has negative offset {rel_off}")
            data_offset = int(start_offs) + rel_off
            if data_offset + nbytes > self._file_size:
                raise ValueError(
                    f"{self._shard_path}: tensor {name!r} range [{data_offset}, "
                    f"{data_offset + nbytes}) exceeds file size {self._file_size}"
                )
            records.append(
                GgufTensorRecord(
                    name=name,
                    shape_hf=tuple(reversed(dims_gguf)),
                    ggml_type=tid,
                    shard_path=self._shard_path,
                    data_offset=data_offset,
                    nbytes=nbytes,
                )
            )

        # Reject overlapping physical byte ranges inside a shard.
        ordered = sorted(records, key=lambda r: (r.data_offset, r.nbytes))
        for prev, curr in zip(ordered, ordered[1:], strict=False):
            if prev.data_offset + prev.nbytes > curr.data_offset:
                raise ValueError(
                    f"{self._shard_path}: overlapping tensor ranges between "
                    f"{prev.name!r} [{prev.data_offset}, {prev.data_offset + prev.nbytes}) "
                    f"and {curr.name!r} [{curr.data_offset}, {curr.data_offset + curr.nbytes})"
                )

        self.records = records
        self.tensors = []


def _extract_metadata(reader: _OraGGUFReader) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for key, field in reader.fields.items():
        if key.startswith("tokenizer."):
            continue
        meta[key] = field.contents()
    return meta


def discover_gguf_shards(path: str | Path) -> tuple[Path, ...]:
    """Resolve a ``.gguf`` file, split shard, or directory to an ordered shard tuple.

    Uses ``.absolute()`` rather than ``.resolve()`` so HuggingFace cache
    symlinks (``model-00001-of-00004.gguf -> ../../blobs/<hash>``) keep their
    split shard filenames.
    """
    target = Path(path).expanduser().absolute()
    if not target.exists():
        raise FileNotFoundError(f"GGUF path does not exist: {target}")

    if target.is_dir():
        gguf_files = sorted(p for p in target.iterdir() if p.is_file() and p.suffix == ".gguf")
        if not gguf_files:
            raise FileNotFoundError(f"No .gguf files found in directory: {target}")
        split_sets: dict[tuple[str, str], list[Path]] = {}
        singles: list[Path] = []
        for p in gguf_files:
            m = _SPLIT_RE.match(p.name)
            if m:
                split_sets.setdefault((m.group(1), m.group(3)), []).append(p)
            else:
                singles.append(p)
        if len(split_sets) + len(singles) != 1:
            raise ValueError(
                f"Directory {target} contains multiple GGUF checkpoints; pass an explicit .gguf file"
            )
        target = singles[0] if singles else next(iter(split_sets.values()))[0]

    m = _SPLIT_RE.match(target.name)
    if not m:
        return (target,)

    stem, idx_str, total_str = m.groups()
    idx_num = int(idx_str)
    total = int(total_str)
    if total <= 0 or idx_num < 1 or idx_num > total:
        raise ValueError(
            f"Invalid split index {idx_num}/{total} in filename {target.name!r}"
        )
    shards = tuple(
        target.parent / f"{stem}-{i + 1:05d}-of-{total_str}.gguf" for i in range(total)
    )
    missing = [str(p) for p in shards if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete split GGUF set; missing shards: {missing}")
    return shards


def open_gguf_archive(path: str | Path) -> GgufArchive:
    """Open a single or multi-shard GGUF archive and validate split invariants."""
    shards = discover_gguf_shards(path)
    tensors: dict[str, GgufTensorRecord] = {}
    primary_meta: dict[str, Any] = {}
    declared_total_tensors: int | None = None
    shard_header_stats: dict[Path, tuple[int, int, int, int]] = {}

    for expected_no, shard_path in enumerate(shards):
        reader = _OraGGUFReader(shard_path)
        shard_header_stats[shard_path] = reader.header_stat
        meta = reader.metadata
        if expected_no == 0:
            primary_meta = meta

        if len(shards) > 1:
            split_no = meta.get("split.no")
            split_count = meta.get("split.count")
            if split_no is not None and int(split_no) != expected_no:
                raise ValueError(
                    f"{shard_path}: split.no={split_no} does not match expected index {expected_no}"
                )
            if split_count is not None and int(split_count) != len(shards):
                raise ValueError(
                    f"{shard_path}: split.count={split_count} does not match shard count {len(shards)}"
                )
            st_count = meta.get("split.tensors.count")
            if st_count is not None:
                if declared_total_tensors is None:
                    declared_total_tensors = int(st_count)
                elif int(st_count) != declared_total_tensors:
                    raise ValueError(
                        f"{shard_path}: split.tensors.count={st_count} disagrees with "
                        f"shard 0 ({declared_total_tensors})"
                    )
        else:
            split_count = meta.get("split.count")
            if split_count is not None and int(split_count) > 1:
                raise ValueError(
                    f"{shard_path}: declares split.count={split_count} but filename is not "
                    "a split shard (*-00001-of-0000N.gguf)"
                )

        for rec in reader.records:
            if rec.name in tensors:
                raise ValueError(
                    f"Duplicate tensor {rec.name!r} across GGUF shards "
                    f"({tensors[rec.name].shard_path.name} and {shard_path.name})"
                )
            tensors[rec.name] = rec

    if declared_total_tensors is not None and len(tensors) != declared_total_tensors:
        raise ValueError(
            f"Split GGUF union has {len(tensors)} tensors, but split.tensors.count "
            f"declares {declared_total_tensors}"
        )

    return GgufArchive(
        shards=shards,
        metadata=primary_meta,
        tensors=tensors,
        shard_header_stats=shard_header_stats,
    )


def _read_exact_from_handle(fh: BinaryIO, path: Path, offset: int, nbytes: int) -> bytearray:
    buf = bytearray(nbytes)
    fh.seek(offset)
    view = memoryview(buf)
    read_total = 0
    while read_total < nbytes:
        n = fh.readinto(view[read_total:])
        if not n:
            raise ValueError(f"{path}: unexpected EOF reading {nbytes} bytes at offset {offset}")
        read_total += n
    return buf


def _read_exact(path: Path, offset: int, nbytes: int) -> bytearray:
    with path.open("rb") as f:
        return _read_exact_from_handle(f, path, offset, nbytes)


def _bytes_to_tensor(buf: bytearray, ggml_type: int, shape_hf: tuple[int, ...]) -> torch.Tensor:
    spec = GGML_TYPE_INFO[ggml_type]
    if spec.is_float:
        dtype = _FLOAT_TORCH_DTYPE[ggml_type]
        raw = torch.frombuffer(buf, dtype=torch.uint8)
        return raw.view(dtype).reshape(shape_hf).clone()
    if len(shape_hf) < 1:
        raise ValueError(f"Quantized tensor must be >=1-D, got {shape_hf}")
    row_bytes = (shape_hf[-1] // spec.block_size) * spec.block_bytes
    byte_shape = (*shape_hf[:-1], row_bytes)
    return torch.frombuffer(buf, dtype=torch.uint8).reshape(byte_shape).clone()


def read_tensor_bytes(rec: GgufTensorRecord, *, fh: BinaryIO | None = None) -> torch.Tensor:
    """Read a full tensor from its GGUF shard as raw ``uint8`` blocks or typed FP."""
    if fh is not None:
        buf = _read_exact_from_handle(fh, rec.shard_path, rec.data_offset, rec.nbytes)
    else:
        buf = _read_exact(rec.shard_path, rec.data_offset, rec.nbytes)
    return _bytes_to_tensor(buf, rec.ggml_type, rec.shape_hf)


def iter_expert_slices(
    rec: GgufTensorRecord, *, fh: BinaryIO | None = None
) -> Iterator[tuple[int, torch.Tensor]]:
    """Stream one 2-D expert slice at a time from a 3-D ``(E, N, K)`` GGUF tensor."""
    if len(rec.shape_hf) != 3:
        raise ValueError(
            f"iter_expert_slices requires a 3-D tensor (E, N, K); {rec.name!r} has {rec.shape_hf}"
        )
    num_experts, shape_n, shape_k = rec.shape_hf
    spec = rec.type_spec
    expert_nbytes = (shape_n * shape_k // spec.block_size) * spec.block_bytes
    if expert_nbytes * num_experts != rec.nbytes:
        raise ValueError(
            f"{rec.name!r}: expected nbytes {expert_nbytes * num_experts}, got {rec.nbytes}"
        )

    def _yield_from(handle: BinaryIO) -> Iterator[tuple[int, torch.Tensor]]:
        for e in range(num_experts):
            buf = _read_exact_from_handle(
                handle, rec.shard_path, rec.data_offset + e * expert_nbytes, expert_nbytes
            )
            yield e, _bytes_to_tensor(buf, rec.ggml_type, (shape_n, shape_k))

    if fh is not None:
        yield from _yield_from(fh)
    else:
        with rec.shard_path.open("rb") as f:
            yield from _yield_from(f)


def _hash_handle_range(
    digest: Any, f: BinaryIO, path: Path, offset: int, nbytes: int, chunk_bytes: int = 4 << 20
) -> None:
    f.seek(offset)
    remaining = nbytes
    while remaining > 0:
        data = f.read(min(remaining, chunk_bytes))
        if not data:
            raise ValueError(
                f"{path}: unexpected EOF hashing {nbytes} bytes at offset {offset}"
            )
        digest.update(data)
        remaining -= len(data)


def fingerprint_gguf_inputs(
    archive: GgufArchive,
    *,
    base_config_bytes: bytes,
    base_asset_files: Mapping[str, Path],
    base_weight_slices: Mapping[str, tuple[Path, int, int, str, tuple[int, ...]]] | None = None,
    base_shard_header_stats: Mapping[Path, tuple[int, int, int, int]] | None = None,
    rope_layout: str,
    shard_stats_out: dict[Path, tuple[tuple[int, int, int, int], bytes]] | None = None,
    asset_stats_out: dict[str, tuple[tuple[int, int, int, int], bytes]] | None = None,
    base_shard_stats_out: dict[Path, tuple[tuple[int, int, int, int], bytes]] | None = None,
) -> str:
    """Compute a full-payload deterministic SHA-256 cache key for a pack run.

    Covers every GGUF shard's complete payload bytes, ``PACKER_SCHEMA_VERSION``,
    ``rope_layout``, base ``config.json`` bytes, every copied non-weight base
    asset, and every copied base weight tensor's dtype, shape, and byte slice.
    """
    h = hashlib.sha256()
    h.update(f"ora-gguf-pack-v{PACKER_SCHEMA_VERSION}\0".encode())
    h.update(f"rope_layout={rope_layout}\0".encode())
    h.update(f"config.json:{len(base_config_bytes)}\0".encode())
    h.update(base_config_bytes)

    h.update(f"shards:{len(archive.shards)}\0".encode())
    for idx, shard_path in enumerate(archive.shards):
        with shard_path.open("rb") as f:
            st = os.fstat(f.fileno())
            st_sig = file_stat_sig(st)
            if (
                archive.shard_header_stats is not None
                and shard_path in archive.shard_header_stats
                and st_sig != archive.shard_header_stats[shard_path]
            ):
                raise RuntimeError(
                    f"GGUF shard changed between header parsing and fingerprinting: {shard_path}"
                )
            digest_bytes = hashlib.file_digest(f, "sha256").digest()
            if file_stat_sig(os.fstat(f.fileno())) != st_sig:
                raise RuntimeError(f"GGUF shard changed while hashing: {shard_path}")
        if shard_stats_out is not None:
            shard_stats_out[shard_path] = (st_sig, digest_bytes)
        h.update(f"shard:{idx}:{st.st_size}\0".encode())
        h.update(digest_bytes)

    h.update(f"assets:{len(base_asset_files)}\0".encode())
    for rel_name in sorted(base_asset_files):
        apath = base_asset_files[rel_name]
        with apath.open("rb") as f:
            st = os.fstat(f.fileno())
            st_sig = file_stat_sig(st)
            adigest = hashlib.file_digest(f, "sha256").digest()
            if file_stat_sig(os.fstat(f.fileno())) != st_sig:
                raise RuntimeError(f"Base asset changed while hashing: {apath}")
        if asset_stats_out is not None:
            asset_stats_out[rel_name] = (st_sig, adigest)
        h.update(f"asset:{rel_name}:{st.st_size}\0".encode())
        h.update(adigest)

    slices = base_weight_slices or {}
    h.update(f"base_weights:{len(slices)}\0".encode())
    by_shard: dict[Path, list[tuple[str, int, int, str, tuple[int, ...]]]] = {}
    for tname in sorted(slices):
        spath, off, nbytes, dtype_str, shape = slices[tname]
        by_shard.setdefault(spath, []).append((tname, off, nbytes, dtype_str, shape))

    for spath in sorted(by_shard):
        with spath.open("rb") as bf:
            bst = os.fstat(bf.fileno())
            bst_sig = file_stat_sig(bst)
            if (
                base_shard_header_stats is not None
                and spath in base_shard_header_stats
                and bst_sig != base_shard_header_stats[spath]
            ):
                raise RuntimeError(
                    f"Base weight shard changed between header parsing and fingerprinting: {spath}"
                )
            bdigest = hashlib.file_digest(bf, "sha256").digest()
            for tname, off, nbytes, dtype_str, shape in by_shard[spath]:
                h.update(f"bw:{tname}:{dtype_str}:{list(shape)}:{nbytes}\0".encode())
                _hash_handle_range(h, bf, spath, off, nbytes)
            if file_stat_sig(os.fstat(bf.fileno())) != bst_sig:
                raise RuntimeError(f"Base weight shard changed while hashing: {spath}")
        if base_shard_stats_out is not None:
            base_shard_stats_out[spath] = (bst_sig, bdigest)

    return h.hexdigest()


def _verify_open_shard_unchanged(
    shard_path: Path, fh: Any, expected: tuple[tuple[int, int, int, int], bytes]
) -> None:
    expected_stat, expected_digest = expected
    cur_stat = file_stat_sig(os.fstat(fh.fileno()))
    if cur_stat == expected_stat:
        return
    # Re-hash the open descriptor if stat changed (e.g. atomic replace or in-place write).
    fh.seek(0)
    cur_digest = hashlib.file_digest(fh, "sha256").digest()
    if cur_digest != expected_digest:
        raise RuntimeError(
            f"GGUF shard changed between fingerprinting and packing: {shard_path}"
        )
