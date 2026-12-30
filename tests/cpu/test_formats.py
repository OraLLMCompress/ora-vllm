"""CPU tests for switches, architecture policy, GGUF wire packing, and EXL3 format specs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ora_vllm.kernels.arch import ora_arch_policy
from ora_vllm.kernels.config import switches
from ora_vllm.kernels.formats.gguf.exact_wire import (
    EXACT_WIRE_SPECS,
    pack_exact_from_blocks,
    unpack_exact_to_blocks,
)
from ora_vllm.kernels.formats.schemas import (
    BLOCK_QUANT_FORMATS,
    Exl3CheckpointSpec,
    pack_kquant_sidecar_to_exact_wire,
)


def test_ora_switches_defaults() -> None:
    assert switches.value("ORA_PREFILL_MODE") == "bf16"
    assert switches.on("ORA_PREFILL_SCRATCH") is True
    assert switches.value("ORA_EXL3_PREFILL_MODE") == "fp32_accum"
    assert switches.on("ORA_LMHEAD") is True
    assert switches.on("ORA_Q8_GEMV") is True
    assert switches.on("ORA_HOST_EMBEDDING") is False
    assert switches.on("ORA_MOE_OFFLOAD") is False


def test_ora_arch_policy_sm89_vs_sm120() -> None:
    p89 = ora_arch_policy(89)
    p120 = ora_arch_policy(120)
    assert p89.dense_scratch_min_m_by_mode["bf16"] == 1024
    assert p89.dense_scratch_min_m_by_mode["int8"] == 256
    assert p120.dense_scratch_min_m_by_mode["bf16"] == 768
    assert p120.dense_scratch_min_m_by_mode["int8"] == 512


@pytest.mark.parametrize("fmt", sorted(EXACT_WIRE_SPECS))
def test_exact_wire_pack_unpack_roundtrip_cpu(fmt: str) -> None:
    from ora_vllm.kernels.formats.schemas import format_block_size

    spec = EXACT_WIRE_SPECS[fmt]
    blk_elems = format_block_size(BLOCK_QUANT_FORMATS[fmt])
    n, k = 128, 256
    n_blks = k // blk_elems
    g = torch.Generator(device="cpu").manual_seed(42)
    raw = torch.randint(0, 256, (n, n_blks, spec.block_bytes), dtype=torch.uint8, generator=g)
    # Use finite non-NaN FP16 bytes at the scale positions so bitwise roundtrip is well-defined
    raw[:, :, 0:2] = torch.tensor([0x00, 0x28], dtype=torch.uint8)
    raw_2d = raw.reshape(n, n_blks * spec.block_bytes)
    wire, dscale = pack_exact_from_blocks(raw_2d, fmt, n, k)
    back = unpack_exact_to_blocks(wire, dscale, fmt)
    assert back.shape == raw_2d.shape
    if fmt == "IQ3_S":
        # IQ3_S exact_wire packs 2-byte FP16 d + 64B qs + 8B qh + 32B signs + 4B scales;
        # unpack restores bit-identical dequantized values across all 256 weights.
        w_orig = BLOCK_QUANT_FORMATS[fmt].dequantize({"blocks": raw_2d}, shape=(n, k))
        w_back = BLOCK_QUANT_FORMATS[fmt].dequantize({"blocks": back}, shape=(n, k))
        assert torch.allclose(w_orig, w_back, atol=0.0, rtol=0.0)
    else:
        assert torch.equal(back, raw_2d)


def test_q6k_sidecar_n32_zero_pads_to_128() -> None:
    n, k = 32, 2048
    sidecar = {
        "qweight": torch.randint(-32, 32, (n, k), dtype=torch.int8),
        "super_group_scale": torch.full((n, k // 256), 0.01, dtype=torch.float16),
        "group_scale_quant": torch.randint(-64, 64, (n, k // 16), dtype=torch.int8),
    }
    wire, dscale = pack_kquant_sidecar_to_exact_wire("Q6_K", sidecar)
    assert wire.shape[0] == 1  # padded to 128 rows = 1 row block
    assert dscale is not None


def test_exl3_checkpoint_spec_attrs() -> None:
    sp = Exl3CheckpointSpec.from_config_dict(
        {
            "use_qtip_trellis": True,
            "b_dtype": "uint2",
            "qtip_codebook": "mul1",
            "qtip_hadamard_block": 128,
            "qtip_half_rate": True,
        }
    )
    assert sp is not None
    assert sp.format_label == "K2.5:mul1"
    attrs = sp.get_tensors_attrs(shape_n=2048, shape_k=512, num_experts=4)
    assert attrs["weight"]["shape"] == (4, 32, 2560)
    assert attrs["qtip_su"]["shape"] == (4, 512)
    assert attrs["qtip_sv"]["shape"] == (4, 2048)

    sp35 = Exl3CheckpointSpec.from_config_dict(
        {
            "use_qtip_trellis": True,
            "b_dtype": "uint3",
            "qtip_codebook": "mul1",
            "qtip_hadamard_block": 128,
            "qtip_half_rate": True,
        }
    )
    assert sp35 is not None and sp35.format_label == "K3.5:mul1"
    assert sp35.get_tensors_attrs(shape_n=8192, shape_k=2048)["weight"]["shape"] == (128, 14336)


def test_exl3_codebook_zero_and_null_rejected_and_int_ids_accepted() -> None:
    """Explicit qtip_codebook=0/None must raise; integer codebook IDs normalize cleanly."""
    for bad_cb in (0, None, "tlut", 4):
        with pytest.raises(ValueError):
            Exl3CheckpointSpec.from_config_dict(
                {"use_qtip_trellis": True, "b_dtype": "uint2", "qtip_codebook": bad_cb}
            )
    sp = Exl3CheckpointSpec.from_config_dict(
        {"use_qtip_trellis": True, "b_dtype": "uint3", "qtip_codebook": 3}
    )
    assert sp is not None and sp.qtip_codebook == "mul1"


def test_q8_gemv_planner_respects_48k_static_smem() -> None:
    """Q8 decode planner must never select a split exceeding 48 KiB static shared memory."""
    from ora_vllm.kernels.exact_wire.q8_gemv import (
        choose_q8_gemv_plan,
        q8_gemv_static_smem_bytes,
    )

    plan = choose_q8_gemv_plan(32768, 8192, 8, 89, 128)
    assert plan is not None
    split_k, _mb, k_rows = plan
    assert split_k >= 2
    assert q8_gemv_static_smem_bytes(8192, split_k, k_rows) <= 48 * 1024


def test_q2_0_embedding_spec_type_42() -> None:
    """Q2_0 embedding specs resolve GGML type 42 from BLOCK_QUANT_FORMATS without gguf enum lookup."""
    from ora_vllm.plugin.embedding import OraGGUFEmbeddingMethod, modelopt_gguf_embedding_spec

    spec = modelopt_gguf_embedding_spec("Q2_0", 1024, 256)
    assert spec["ggml_type"] == 42
    m = OraGGUFEmbeddingMethod(spec, prefix="model.embed_tokens")
    assert m.ggml_type == 42 and m.fmt_name == "Q2_0"


def test_iq4_nl_mxfp4_synthetic_block_count() -> None:
    """IQ4_NL and MXFP4 use 32-weight GGUF blocks (not 256) in quick-tune synthetic wire builder."""
    for fmt in ("IQ4_NL", "MXFP4"):
        spec = EXACT_WIRE_SPECS[fmt]
        assert spec.block_size == 32
        assert (256 // spec.block_size) * spec.block_bytes == (8 * spec.block_bytes)


def test_switch_visibility_unknown_warning_and_cache_root(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    """All switches carry valid visibility, likely typos warn once (ignoring host vars), and per-SM-count tuning caches stay isolated."""
    import logging

    from ora_vllm.kernels.csrc.launcher.build_launcher import _cache_dir as launcher_cache_dir
    from ora_vllm.kernels.tune import store as tune_store
    from ora_vllm.kernels.tune.store import (
        TuningStore,
        default_user_cache_path,
        exact_dense_key,
        user_cache_dir,
    )

    valid_vis = {"public", "transport", "internal"}
    assert all(sw.visibility in valid_vis for sw in switches.REGISTRY.values())
    assert len(switches.REGISTRY) == (
        len(switches.switches_by_visibility("public"))
        + len(switches.switches_by_visibility("transport"))
        + len(switches.switches_by_visibility("internal"))
    )

    switches._WARNED_UNKNOWN_ENVS.discard("ORA_PREFIL_MODE")
    switches._WARNED_UNKNOWN_ENVS.discard("ORA_MOE_BOGUS_FLAG")
    monkeypatch.setenv("ORA_PREFIL_MODE", "int8")
    monkeypatch.setenv("ORA_MOE_BOGUS_FLAG", "1")
    monkeypatch.setenv("ORA_USER", "alice")
    monkeypatch.setenv("ORA_NLS10", "/opt/oracle")
    monkeypatch.setenv("ORA_TEST_IGNORED_FLAG", "1")
    with caplog.at_level(logging.WARNING, logger="ora_vllm.switches"):
        found = switches.warn_unknown_ora_env_vars()
        found_again = switches.warn_unknown_ora_env_vars()
    assert "ORA_PREFIL_MODE" in found and "ORA_MOE_BOGUS_FLAG" in found
    assert "ORA_PREFIL_MODE" in found_again
    assert "ORA_USER" not in found
    assert "ORA_NLS10" not in found
    assert "ORA_TEST_IGNORED_FLAG" not in found
    assert sum("ORA_PREFIL_MODE" in r.message for r in caplog.records) == 1
    assert any("did you mean ORA_PREFILL_MODE" in r.message for r in caplog.records)
    assert all("ORA_USER" not in r.message and "ORA_NLS10" not in r.message for r in caplog.records)

    monkeypatch.setenv("ORA_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ORA_TUNING_FILE", raising=False)
    monkeypatch.setenv("ORA_TUNING_USER_CACHE", "1")
    assert switches.cache_root() == tmp_path / "ora-vllm"
    assert launcher_cache_dir() == tmp_path / "ora-vllm" / "launcher"
    assert user_cache_dir() == tmp_path / "ora-vllm" / "tuning"
    fake_arch = SimpleNamespace(sm_version=89, num_sms=128)
    assert default_user_cache_path(fake_arch) == tmp_path / "ora-vllm" / "tuning" / "sm89_sms128_quick.json"

    # Two GPUs sharing SM120 with different SM counts (170 vs 188) load independent stores,
    # and an unkeyed legacy sm120_quick.json is never silently loaded.
    k = exact_dense_key("IQ2_XS", 4096, 6656)
    s170 = TuningStore()
    s170.put_exact_dense(120, k, 1, {"split_k": 2})
    s170.save(default_user_cache_path(sm_version=120, sm_count=170))
    s188 = TuningStore()
    s188.put_exact_dense(120, k, 1, {"split_k": 4})
    s188.save(default_user_cache_path(sm_version=120, sm_count=188))
    s_legacy = TuningStore()
    s_legacy.put_exact_dense(120, k, 1, {"split_k": 8})
    s_legacy.save(user_cache_dir() / "sm120_quick.json")
    tune_store.reset_store()
    try:
        assert tune_store.get_store(sm_version=120, sm_count=170).get_exact_dense(120, k, 1) == {"split_k": 2}
        assert tune_store.get_store(sm_version=120, sm_count=188).get_exact_dense(120, k, 1) == {"split_k": 4}
        s142 = tune_store.get_store(sm_version=120, sm_count=142)
        s160 = tune_store.get_store(sm_version=120, sm_count=160)
        assert s142.get_exact_dense(120, k, 1) is None
        assert s142 is not s160  # uncached devices never share a mutable empty store
        # Missing/zero SM count never falls back to legacy sm120_quick.json
        assert tune_store.get_store(sm_version=120, sm_count=None).get_exact_dense(120, k, 1) is None
        assert tune_store.get_store(sm_version=120, sm_count=0).get_exact_dense(120, k, 1) is None
        # Misses stay frozen for the life of the process even if a new tuning file appears on disk.
        s142_new = TuningStore()
        s142_new.put_exact_dense(120, k, 1, {"split_k": 6})
        s142_new.save(default_user_cache_path(sm_version=120, sm_count=142))
        assert tune_store.get_store(sm_version=120, sm_count=142) is s142
        assert tune_store.get_store(sm_version=120, sm_count=142).get_exact_dense(120, k, 1) is None
        tune_store.reset_store()
        assert tune_store.get_store(sm_version=120, sm_count=142).get_exact_dense(120, k, 1) == {"split_k": 6}
    finally:
        tune_store.reset_store()


@pytest.mark.parametrize("fmt_name", ["IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"])
def test_lattice_dequantize_bit_exact_vs_gguf_quants(fmt_name: str) -> None:
    """Pure-PyTorch LatticeFormat.dequantize() matches gguf.quants bit-equally on CPU."""
    import numpy as np
    from gguf import quants

    from ora_vllm.kernels.formats._specs.gguf_specs import LATTICES

    fmt = LATTICES[fmt_name]
    n, k = 16, 512
    nb = k // 256
    g = torch.Generator(device="cpu").manual_seed(42 + fmt.ggml_type)
    raw = torch.randint(0, 256, (n, nb, fmt.block_bytes), dtype=torch.uint8, generator=g)
    # Include positive, negative, and zero FP16 superblock scales.
    scales = torch.tensor([[0x00, 0x28], [0x00, 0xAC], [0x00, 0x00], [0x33, 0x2A]], dtype=torch.uint8)
    idx = (torch.arange(n).unsqueeze(1) + torch.arange(nb).unsqueeze(0)) % scales.shape[0]
    raw[:, :, 0:2] = scales[idx]
    raw_2d = raw.reshape(n, -1)

    cls = getattr(quants, fmt_name)
    cls.init_grid()
    ref_np = np.array(cls.dequantize_blocks(raw_2d.numpy().reshape(-1, fmt.block_bytes)), dtype=np.float32)
    ref = torch.from_numpy(ref_np).reshape(n, k)

    got = fmt.dequantize({"blocks": raw_2d}, shape=(n, k))
    assert got.dtype == torch.float32
    assert torch.equal(got, ref), f"{fmt_name} max diff={(got - ref).abs().max().item()}"

    # Single-block slice at an odd byte storage offset must also decode cleanly.
    odd_buf = torch.empty((1 + fmt.block_bytes,), dtype=torch.uint8)
    odd_buf[1:] = raw[0, 0]
    odd_slice = odd_buf[1:].reshape(1, fmt.block_bytes)
    assert odd_slice.data_ptr() % 2 == 1
    got_odd = fmt.dequantize({"blocks": odd_slice}, shape=(1, 256))
    assert torch.equal(got_odd, ref[0:1, :256])
