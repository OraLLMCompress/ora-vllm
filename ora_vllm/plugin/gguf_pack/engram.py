"""Streaming GPU-accelerated GGUF Engram table loader for DeepSeek-V4.1.

Converts the concatenated ``per_layer_token_embd.weight`` GGUF tensor (typically
``IQ4_NL``, 110.6 GB across 768M rows) in bounded ~19 MiB chunks directly into
vLLM's ``ParallelEngramEmbedding`` pinned host storage (``fp8`` E4M3 or packed
``mxfp4`` E2M1 with ``ue8m0`` per-32 scales), keeping transient conversion VRAM
under 512 MiB for both FP8 and MXFP4.
"""

from __future__ import annotations

import concurrent.futures
import inspect
import logging
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from ora_vllm.kernels.config import switches
from ora_vllm.kernels.formats._specs.gguf_specs import KVALUES_IQ4NL
from ora_vllm.kernels.formats.schemas import BLOCK_QUANT_FORMATS
from ora_vllm.plugin.gguf_pack.arch import text_config_of
from ora_vllm.plugin.gguf_pack.reader import GgufTensorRecord, _OraGGUFReader
from ora_vllm.plugin.uva import available_host_ram_bytes as _available_host_ram_bytes

logger = logging.getLogger("ora_vllm.engram")

ENGRAM_TENSOR_NAME = "per_layer_token_embd.weight"
_ENGRAM_BLOCK_SIZE = 32
# 131k rows * 256 * 4 B = 128 MiB FP32 intermediate -> <= 384 MiB peak even for MXFP4.
_DEFAULT_CHUNK_ROWS = 131_072
_FP8_E4M3_MAX = 448.0
_MXFP4_E2M1_MAX = 6.0


def advise_file_dontneed(fd: int, offset: int, nbytes: int) -> None:
    """Hint Linux page cache to drop streamed checkpoint pages so host RAM stays bounded."""
    if nbytes > 0 and hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, offset, nbytes, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def vllm_supports_mxfp4_engram() -> bool:
    """Return True if the installed vLLM ``ParallelEngramEmbedding`` accepts ``packed_fp4``."""
    try:
        from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding

        return "packed_fp4" in inspect.signature(ParallelEngramEmbedding.__init__).parameters
    except Exception:  # noqa: BLE001
        return False


def resolve_engram_embed_quant(
    mode: str | None = None,
    *,
    total_rows: int = 0,
    dim: int = 256,
    available_ram_bytes: int | None = None,
    extra_host_bytes: int = 0,
    supports_mxfp4: bool | None = None,
) -> str:
    """Resolve ``ORA_ENGRAM_QUANT`` (``auto`` / ``fp8`` / ``mxfp4``) to ``"fp8"`` or ``"mxfp4"``."""
    choice = (mode or switches.choice("ORA_ENGRAM_QUANT")).strip().lower()
    can_mxfp4 = vllm_supports_mxfp4_engram() if supports_mxfp4 is None else bool(supports_mxfp4)
    if choice == "fp8":
        return "fp8"
    if choice == "mxfp4":
        if not can_mxfp4:
            raise RuntimeError(
                "ORA_ENGRAM_QUANT='mxfp4' requires a vLLM build whose ParallelEngramEmbedding "
                "supports packed_fp4; set ORA_ENGRAM_QUANT=fp8 or upgrade vLLM."
            )
        return "mxfp4"
    if choice != "auto":
        raise ValueError(f"Unsupported ORA_ENGRAM_QUANT={choice!r}; expected 'auto', 'fp8', or 'mxfp4'")
    avail = _available_host_ram_bytes() if available_ram_bytes is None else int(available_ram_bytes)
    if total_rows <= 0:
        return "fp8"
    fp8_bytes = int(total_rows) * (int(dim) + int(dim) // _ENGRAM_BLOCK_SIZE)
    mxfp4_bytes = int(total_rows) * (int(dim) // 2 + int(dim) // _ENGRAM_BLOCK_SIZE)
    extra = max(0, int(extra_host_bytes))
    # Account for streaming read-ahead + conversion chunk buffers (capped at 1 GiB for real tables).
    convert_scratch = min(1024**3, mxfp4_bytes // 8)
    # Require >= 96 GiB host headroom beyond the FP8 table + any host-staged/offloaded MoE wires.
    headroom = 96 * (1024**3) + extra + convert_scratch
    if avail >= fp8_bytes + headroom:
        chosen = "fp8"
    elif can_mxfp4:
        if avail < mxfp4_bytes + extra + convert_scratch:
            raise RuntimeError(
                f"Insufficient host RAM for MXFP4 Engram table ({mxfp4_bytes / (1024**3):.1f} GiB + "
                f"{extra / (1024**3):.1f} GiB host-staged MoE + {convert_scratch / (1024**3):.2f} GiB scratch "
                f"> {avail / (1024**3):.1f} GiB MemAvailable)."
            )
        chosen = "mxfp4"
    elif avail >= fp8_bytes + extra + convert_scratch:
        logger.warning(
            "ora-vllm: host MemAvailable (%.1f GiB) is tight for FP8 Engram (%.1f GiB + %.1f GiB "
            "host-staged MoE), and installed vLLM lacks MXFP4 Engram support; using 'fp8'",
            avail / (1024**3),
            fp8_bytes / (1024**3),
            extra / (1024**3),
        )
        chosen = "fp8"
    else:
        raise RuntimeError(
            f"Insufficient host RAM for FP8 Engram table ({fp8_bytes / (1024**3):.1f} GiB + "
            f"{extra / (1024**3):.1f} GiB host-staged MoE > {avail / (1024**3):.1f} GiB MemAvailable), "
            "and installed vLLM does not support packed_fp4 ('mxfp4') Engram tables."
        )
    logger.info(
        "ora-vllm: auto-selected Engram host quantization %r (fp8=%.1f GiB, mxfp4=%.1f GiB, "
        "host_staged_moe=%.1f GiB, host MemAvailable=%.1f GiB)",
        chosen,
        fp8_bytes / (1024**3),
        mxfp4_bytes / (1024**3),
        extra / (1024**3),
        avail / (1024**3),
    )
    return chosen


def resolve_engram_record(
    archive_tensors: Mapping[str, GgufTensorRecord],
    shard_paths: tuple[Path, ...],
    base_config: Mapping[str, Any],
    *,
    engram_path_override: str | Path | None = None,
) -> GgufTensorRecord | None:
    """Locate and validate ``per_layer_token_embd.weight`` for models with ``engram_layer_ids``.

    Search order:
    1. Embedded inside the main GGUF archive (``archive_tensors``).
    2. Explicit ``engram_path_override`` or ``ORA_GGUF_ENGRAM_PATH``.
    3. Sibling ``*.gguf`` files in the main shard directory (preferring names with ``engram``).
    """
    tcfg = text_config_of(base_config)
    layer_ids = tcfg.get("engram_layer_ids")
    if not layer_ids:
        return None
    num_embeddings = [int(x) for x in (tcfg.get("engram_num_embeddings") or ())]
    head_dim = int(tcfg.get("engram_head_dim", 256))
    expected_rows = sum(num_embeddings)

    rec: GgufTensorRecord | None = archive_tensors.get(ENGRAM_TENSOR_NAME)
    if rec is None:
        explicit = engram_path_override or switches.opt_str("ORA_GGUF_ENGRAM_PATH")
        if explicit:
            ep = Path(explicit).expanduser().absolute()
            if not ep.is_file():
                raise FileNotFoundError(f"Engram GGUF file not found: {ep}")
            rd = _OraGGUFReader(ep)
            by_name = {r.name: r for r in rd.records}
            rec = by_name.get(ENGRAM_TENSOR_NAME)
            if rec is None:
                raise ValueError(
                    f"Engram GGUF {ep} does not contain {ENGRAM_TENSOR_NAME!r} "
                    f"(found: {sorted(by_name)})"
                )
        elif shard_paths:
            shard_set = {p.absolute() for p in shard_paths}
            parent = shard_paths[0].parent
            siblings = [
                p
                for p in sorted(parent.iterdir())
                if p.is_file() and p.suffix.lower() == ".gguf" and p.absolute() not in shard_set
            ]
            # Check files with "engram" in their name first to avoid scanning unrelated checkpoints.
            siblings.sort(key=lambda p: (0 if "engram" in p.name.lower() else 1, p.name))
            matches: list[GgufTensorRecord] = []
            for cand in siblings:
                try:
                    rd = _OraGGUFReader(cand)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("ora-vllm: skipping unreadable sibling GGUF %s: %s", cand, exc)
                    continue
                for r in rd.records:
                    if r.name == ENGRAM_TENSOR_NAME:
                        matches.append(r)
                        break
            if len(matches) == 1:
                rec = matches[0]
            elif len(matches) > 1:
                paths = [str(m.shard_path) for m in matches]
                raise ValueError(
                    f"Multiple sibling GGUF files contain {ENGRAM_TENSOR_NAME!r}: {paths}. "
                    "Set ORA_GGUF_ENGRAM_PATH=<path> to choose one."
                )

    if rec is None:
        raise FileNotFoundError(
            f"DeepSeek-V4.1 requires Engram table {ENGRAM_TENSOR_NAME!r} "
            f"({expected_rows}x{head_dim}), but neither the main GGUF archive nor any sibling "
            ".gguf file contains it. Place the *-Engram-*.gguf file alongside the model shards "
            "or set ORA_GGUF_ENGRAM_PATH=<path>."
        )

    if len(rec.shape_hf) != 2 or rec.shape_hf != (expected_rows, head_dim):
        raise ValueError(
            f"Engram table {rec.shard_path} ({ENGRAM_TENSOR_NAME}) has shape {rec.shape_hf}, "
            f"expected ({expected_rows}, {head_dim}) from engram_num_embeddings={num_embeddings}"
        )
    if head_dim % _ENGRAM_BLOCK_SIZE != 0:
        raise ValueError(f"engram_head_dim={head_dim} must be a multiple of {_ENGRAM_BLOCK_SIZE}")
    return rec


_IQ4NL_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _iq4nl_lut(device: torch.device) -> torch.Tensor:
    lut = _IQ4NL_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(KVALUES_IQ4NL, dtype=torch.float32, device=device)
        _IQ4NL_LUT_CACHE[device] = lut
    return lut


def _dequant_engram_rows_f32(
    raw_u8: torch.Tensor, type_name: str, rows: int, dim: int
) -> torch.Tensor:
    """Dequantize ``(rows, row_bytes)`` uint8 GGUF Engram chunk to ``(rows, dim)`` float32."""
    key = type_name.upper()
    if key == "F32":
        return raw_u8.contiguous().view(torch.float32).reshape(rows, dim)
    if key == "F16":
        return raw_u8.contiguous().view(torch.float16).reshape(rows, dim).float()
    if key == "BF16":
        return raw_u8.contiguous().view(torch.bfloat16).reshape(rows, dim).float()
    if key == "IQ4_NL":
        nb = dim // 32
        b = raw_u8.reshape(rows, nb, 18)
        d = b[..., :2].contiguous().view(torch.float16).float()  # (rows, nb, 1)
        qs = b[..., 2:]
        lut = _iq4nl_lut(raw_u8.device)
        lo = lut[(qs & 0x0F).to(torch.int64)]
        hi = lut[(qs >> 4).to(torch.int64)]
        return (torch.cat([lo, hi], dim=-1) * d).reshape(rows, dim)
    fmt = BLOCK_QUANT_FORMATS[key]
    return fmt.dequantize({"blocks": raw_u8.contiguous()}, shape=(rows, dim)).float()


def convert_gguf_engram_chunk(
    raw_u8: torch.Tensor,
    type_name: str,
    dim: int,
    target_quant: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert raw GGUF Engram rows ``(rows, row_bytes)`` into ``(weight, weight_scale_inv)``.

    Matches vLLM's ``_engram_lookup_kernel`` (``vllm/models/deepseek_v41/common/engram.py``):
    - ``weight_scale_inv``: ``(rows, dim // 32)`` ``uint8`` UE8M0 exponent byte
      (``scale = bitcast_f32(byte << 23)``, with ``0 -> 0.0`` and ``1..254 -> 2^(byte - 127)``).
    - ``target_quant == "fp8"``: ``weight`` is ``(rows, dim)`` ``float8_e4m3fn``.
    - ``target_quant == "mxfp4"``: ``weight`` is ``(rows, dim // 2)`` ``uint8`` packed E2M1
      (even column in low nibble, odd column in high nibble).
    """
    rows = int(raw_u8.shape[0])
    w = _dequant_engram_rows_f32(raw_u8, type_name, rows, dim)
    w_blk = w.reshape(rows, dim // _ENGRAM_BLOCK_SIZE, _ENGRAM_BLOCK_SIZE)
    amax = w_blk.abs().amax(dim=-1)  # (rows, n_blk)
    nonzero = amax > 0.0

    max_val = _FP8_E4M3_MAX if target_quant == "fp8" else _MXFP4_E2M1_MAX
    ratio = (amax / max_val).clamp(min=2.0**-126)
    exp_i32 = (torch.ceil(torch.log2(ratio)).to(torch.int32) + 127).clamp(1, 254)
    scale_u8 = torch.where(nonzero, exp_i32, torch.zeros_like(exp_i32)).to(torch.uint8)

    # Exact power-of-two inverse scale 2^(127 - e) via IEEE-754 exponent bitcast (zero for zero blocks).
    inv_exp = torch.where(nonzero, (254 - exp_i32).clamp(1, 254), torch.zeros_like(exp_i32))
    inv_scale = (inv_exp << 23).view(torch.float32)
    scaled = w_blk * inv_scale.unsqueeze(-1)

    if target_quant == "fp8":
        q_fp8 = scaled.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).reshape(rows, dim)
        return q_fp8, scale_u8

    if target_quant == "mxfp4":
        abs_s = scaled.abs()
        idx = (
            (abs_s >= 0.25).to(torch.uint8)
            + (abs_s >= 0.75).to(torch.uint8)
            + (abs_s >= 1.25).to(torch.uint8)
            + (abs_s >= 1.75).to(torch.uint8)
            + (abs_s >= 2.5).to(torch.uint8)
            + (abs_s >= 3.5).to(torch.uint8)
            + (abs_s >= 5.0).to(torch.uint8)
        )
        sign = ((scaled < 0.0) & (idx > 0)).to(torch.uint8) << 3
        nib = (sign | idx).reshape(rows, dim)
        packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()
        return packed, scale_u8

    raise ValueError(f"Unsupported target_quant={target_quant!r}")


def _find_engram_modules(model: torch.nn.Module) -> list[tuple[int, torch.nn.Module]]:
    """Return ``[(layer_hash_index, engram_module), ...]`` for all local Engram layers."""
    found: list[tuple[int, torch.nn.Module]] = []
    for mod in model.modules():
        if hasattr(mod, "layer_hash_index") and hasattr(mod, "embed_tokens"):
            emb = mod.embed_tokens
            if hasattr(emb, "weight") and hasattr(emb, "weight_scale_inv"):
                found.append((int(mod.layer_hash_index), mod))
    found.sort(key=lambda pair: pair[0])
    return found


def stream_load_engram_tables(
    model: torch.nn.Module,
    engram_rec: GgufTensorRecord,
    base_config: Mapping[str, Any],
    *,
    target_quant: str,
    chunk_rows: int = _DEFAULT_CHUNK_ROWS,
) -> None:
    """Stream-convert ``engram_rec`` directly into each local ``ParallelEngramEmbedding`` table."""
    engram_mods = _find_engram_modules(model)
    if not engram_mods:
        return

    tcfg = text_config_of(base_config)
    num_embeddings = [int(x) for x in tcfg["engram_num_embeddings"]]
    dim = int(tcfg["engram_head_dim"])
    spec = engram_rec.type_spec
    row_bytes = (dim // spec.block_size) * spec.block_bytes
    if engram_rec.nbytes != sum(num_embeddings) * row_bytes:
        raise ValueError(
            f"Engram byte size mismatch: {engram_rec.nbytes} != {sum(num_embeddings) * row_bytes}"
        )

    # Cumulative row offset of each Engram layer inside per_layer_token_embd.weight
    layer_offsets: list[int] = []
    acc = 0
    for count in num_embeddings:
        layer_offsets.append(acc)
        acc += count

    compute_dev = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )

    t0 = time.perf_counter()
    total_loaded_rows = 0
    for hash_idx, engram_mod in engram_mods:
        emb = engram_mod.embed_tokens
        shared = getattr(emb, "_shared_memory", None)
        is_writer = shared is None or shared.group.rank_in_group == 0

        writer_error: str | None = None
        if is_writer:
            try:
                w_param = emb.weight
                s_param = emb.weight_scale_inv
                vocab_start = int(getattr(w_param, "engram_vocab_start", 0))
                part_rows = int(w_param.shape[0])
                expected_w_dtype = torch.uint8 if target_quant == "mxfp4" else torch.float8_e4m3fn
                if w_param.dtype != expected_w_dtype:
                    raise ValueError(
                        f"Engram layer {hash_idx}: weight dtype {w_param.dtype} != expected "
                        f"{expected_w_dtype} for target_quant={target_quant!r}"
                    )
                global_start = layer_offsets[hash_idx] + vocab_start
                file_start = engram_rec.data_offset + global_start * row_bytes

                def _read_chunk(
                    fh_obj: Any, off_rows: int, n_rows: int, f_start: int = file_start
                ) -> tuple[int, torch.Tensor]:
                    byte_off = f_start + off_rows * row_bytes
                    nbytes = n_rows * row_bytes
                    buf = bytearray(nbytes)
                    mv = memoryview(buf)
                    got = 0
                    while got < nbytes:
                        r = fh_obj.readinto(mv[got:])
                        if not r:
                            raise EOFError(
                                f"Unexpected EOF reading Engram {engram_rec.shard_path} "
                                f"at offset {byte_off + got}"
                            )
                        got += r
                    advise_file_dontneed(fh_obj.fileno(), byte_off, nbytes)
                    return off_rows, torch.frombuffer(buf, dtype=torch.uint8).reshape(n_rows, row_bytes)

                # Single read-ahead future overlaps NVMe reads with GPU conversion without queue deadlock.
                with (
                    engram_rec.shard_path.open("rb") as fh,
                    concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool,
                ):
                    fh.seek(file_start)
                    next_off = 0
                    pending: concurrent.futures.Future[tuple[int, torch.Tensor]] | None = None
                    if part_rows > 0:
                        first_n = min(chunk_rows, part_rows)
                        pending = pool.submit(_read_chunk, fh, 0, first_n)
                        next_off = first_n
                    while pending is not None:
                        off, raw_cpu = pending.result()
                        if next_off < part_rows:
                            nxt_n = min(chunk_rows, part_rows - next_off)
                            pending = pool.submit(_read_chunk, fh, next_off, nxt_n)
                            next_off += nxt_n
                        else:
                            pending = None
                        n = int(raw_cpu.shape[0])
                        raw_dev = raw_cpu.to(device=compute_dev, non_blocking=False)
                        q_w, q_s = convert_gguf_engram_chunk(
                            raw_dev, engram_rec.type_name, dim, target_quant
                        )
                        w_param.data[off : off + n].copy_(q_w, non_blocking=False)
                        s_param.data[off : off + n].copy_(q_s, non_blocking=False)
                        del raw_dev, q_w, q_s, raw_cpu
                        total_loaded_rows += n
            except BaseException as exc:  # noqa: BLE001
                if shared is None:
                    raise
                writer_error = f"{type(exc).__name__}: {exc}"

        if shared is not None:
            status: list[str | None] = [writer_error]
            group_ranks = getattr(shared.group, "ranks", None)
            src_rank = int(group_ranks[0]) if group_ranks else 0
            torch.distributed.broadcast_object_list(
                status, src=src_rank, group=shared.group.cpu_group
            )
            if status[0] is not None:
                raise RuntimeError(f"Engram layer {hash_idx} streaming failed on writer rank: {status[0]}")
            torch.distributed.barrier(group=shared.group.cpu_group)

    if compute_dev.type == "cuda":
        torch.cuda.synchronize(compute_dev)
        torch.cuda.empty_cache()

    dt = time.perf_counter() - t0
    gb_read = (total_loaded_rows * row_bytes) / 1e9
    logger.info(
        "ora-vllm: streamed %d Engram rows (%.2f GB %s -> %s + ue8m0) in %.1fs (%.2f GB/s)",
        total_loaded_rows,
        gb_read,
        engram_rec.type_name,
        target_quant,
        dt,
        gb_read / max(dt, 1e-6),
    )
