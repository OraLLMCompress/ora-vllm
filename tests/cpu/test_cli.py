"""CPU tests for ora-vllm serve CLI flag parsing, precedence, and command generation."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_cli_serve_offload_flags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """ora-vllm serve --offload-experts --host-embedding propagates ORA_* env vars."""
    from ora_vllm import cli
    from ora_vllm.cli import serve as cli_serve

    captured: dict = {}

    def _fake_call(cmd, env=None):
        captured["cmd"] = cmd
        captured["env"] = env
        return 0

    monkeypatch.setattr(cli_serve.subprocess, "call", _fake_call)
    rc = cli.main(["serve", str(tmp_path), "--offload-experts", "--host-embedding", "--port", "8000"])
    assert rc == 0
    assert captured["env"]["ORA_MOE_OFFLOAD"] == "1"
    assert captured["env"]["ORA_HOST_EMBEDDING"] == "1"
    assert "--port" in captured["cmd"] and "8000" in captured["cmd"]


def test_cli_serve_forwards_host_without_abbrev(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`ora-vllm serve --host 0.0.0.0` must forward --host cleanly and not trigger --host-embedding."""
    from ora_vllm import cli
    from ora_vllm.cli import serve as cli_serve

    captured: dict[str, object] = {}

    def fake_call(cmd, env=None):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(env or {})
        return 0

    monkeypatch.setattr(cli_serve.subprocess, "call", fake_call)
    monkeypatch.delenv("ORA_HOST_EMBEDDING", raising=False)
    rc = cli.main(["serve", str(tmp_path), "--host", "0.0.0.0", "--port", "8000"])
    assert rc == 0
    assert "--host" in captured["cmd"] and "0.0.0.0" in captured["cmd"]
    assert "ORA_HOST_EMBEDDING" not in captured["env"]


def test_cli_serve_disables_extensible_kv_for_deepseek41(monkeypatch, tmp_path):
    from gguf import GGUFWriter

    from ora_vllm import cli
    from ora_vllm.cli import serve as cli_serve

    gguf_file = tmp_path / "dsv41.gguf"
    w = GGUFWriter(str(gguf_file), "deepseek41")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.close()

    other_gguf = tmp_path / "llama.gguf"
    w2 = GGUFWriter(str(other_gguf), "llama")
    w2.write_header_to_file()
    w2.write_kv_data_to_file()
    w2.close()

    assert cli._is_deepseek41_gguf(str(gguf_file)) is True
    assert cli._is_deepseek41_gguf(str(other_gguf)) is False

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(cli_serve, "_vllm_has_extensible_kv_cache", lambda: True)

    seen_cmds = []
    monkeypatch.setattr(cli_serve.subprocess, "call", lambda cmd, env=None: seen_cmds.append(list(cmd)) or 0)

    rc = cli.main(["serve", str(gguf_file), "--base-model", str(base_dir), "--port", "8000"])
    assert rc == 0
    assert "--no-enable-extensible-kv-cache" in seen_cmds[0]

    # Non-deepseek41 GGUF must not get the flag.
    rc_other = cli.main(["serve", str(other_gguf), "--base-model", str(base_dir), "--port", "8000"])
    assert rc_other == 0
    assert "--no-enable-extensible-kv-cache" not in seen_cmds[1]

    # Explicit user opt-in must not be overridden.
    rc2 = cli.main([
        "serve",
        str(gguf_file),
        "--base-model",
        str(base_dir),
        "--enable-extensible-kv-cache",
    ])
    assert rc2 == 0
    assert "--no-enable-extensible-kv-cache" not in seen_cmds[2]
    assert "--enable-extensible-kv-cache" in seen_cmds[2]


def test_cli_serve_precedence_new_flags_and_print_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Explicit CLI flags > inherited ORA_* env > sibling/default; --print-command redacts secrets and preserves unsets."""
    import shlex

    from ora_vllm import cli
    from ora_vllm.cli import serve as cli_serve

    captured: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setattr(
        cli_serve.subprocess, "call", lambda cmd, env=None: captured.append((list(cmd), dict(env or {}))) or 0
    )

    gguf = tmp_path / "tiny.gguf"
    gguf.write_bytes(b"GGUF")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    env_base = tmp_path / "env_base"
    env_base.mkdir()
    cli_base = tmp_path / "cli_base"
    cli_base.mkdir()

    # Inherited ORA_GGUF_BASE_MODEL beats sibling config.json; inherited RoPE/host-embedding survive.
    monkeypatch.setenv("ORA_GGUF_BASE_MODEL", str(env_base))
    monkeypatch.setenv("ORA_GGUF_ROPE_LAYOUT", "interleaved")
    monkeypatch.setenv("ORA_HOST_EMBEDDING", "1")
    monkeypatch.setenv("ORA_GGUF_SKIP_BASE_WEIGHTS", "1")
    assert cli.main(["serve", str(gguf)]) == 0
    assert captured[-1][1]["ORA_GGUF_BASE_MODEL"] == str(env_base)
    assert captured[-1][1]["ORA_GGUF_ROPE_LAYOUT"] == "interleaved"
    assert captured[-1][1]["ORA_HOST_EMBEDDING"] == "1"
    assert captured[-1][1]["ORA_GGUF_SKIP_BASE_WEIGHTS"] == "1"

    # --no-language-model-only / --no_language_model_only override inherited 1; last occurrence wins.
    assert cli.main(["serve", str(gguf), "--no-language-model-only"]) == 0
    assert captured[-1][1]["ORA_GGUF_SKIP_BASE_WEIGHTS"] == "0"
    assert cli.main(["serve", str(gguf), "--no_language_model_only"]) == 0
    assert captured[-1][1]["ORA_GGUF_SKIP_BASE_WEIGHTS"] == "0"
    assert cli.main(["serve", str(gguf), "--language-model-only", "--no-language-model-only"]) == 0
    assert captured[-1][1]["ORA_GGUF_SKIP_BASE_WEIGHTS"] == "0"
    assert cli.main(["serve", str(gguf), "--no-language-model-only", "--language_model_only"]) == 0
    assert captured[-1][1]["ORA_GGUF_SKIP_BASE_WEIGHTS"] == "1"

    # Explicit CLI overrides win over inherited env (including --base-model > ORA_GGUF_BASE_MODEL).
    assert (
        cli.main(
            [
                "serve",
                str(gguf),
                "--base-model",
                str(cli_base),
                "--rope-layout",
                "neox",
                "--no-host-embedding",
                "--tuning-file",
                "/tmp/t.json",
                "--gguf-prefill-mode",
                "int8",
                "--exl3-prefill-mode",
                "auto",
                "--moe-hot-experts",
                "/tmp/hot.json",
                "--engram-path",
                "/tmp/engram.gguf",
                "--engram-quant",
                "mxfp4",
            ]
        )
        == 0
    )
    env = captured[-1][1]
    assert env["ORA_GGUF_BASE_MODEL"] == str(cli_base)
    assert env["ORA_GGUF_ROPE_LAYOUT"] == "neox"
    assert env["ORA_HOST_EMBEDDING"] == "0"
    assert env["ORA_TUNING_FILE"] == "/tmp/t.json"
    assert env["ORA_PREFILL_MODE"] == "int8"
    assert env["ORA_EXL3_PREFILL_MODE"] == "auto"
    assert env["ORA_MOE_HOT_EXPERTS"] == "/tmp/hot.json"
    assert env["ORA_GGUF_ENGRAM_PATH"] == "/tmp/engram.gguf"
    assert env["ORA_ENGRAM_QUANT"] == "mxfp4"

    # --print-command must:
    # (1) not invoke subprocess.call,
    # (2) omit unrelated/host ORA_* vars (ORA_USER, ORA_API_TOKEN, ORA_TEST_*),
    # (3) redact credential-bearing forwarded CLI args (--api-key, --hf-token),
    # (4) emit `env -u` for removed conflicting registered switches so replay matches subprocess env.
    monkeypatch.setenv("ORA_USER", "secret_user")
    monkeypatch.setenv("ORA_API_TOKEN", "top_secret_tok")
    monkeypatch.setenv("ORA_TEST_FLAG", "1")
    monkeypatch.setenv("ORA_MOE_VRAM_GB", "64")
    monkeypatch.delenv("ORA_MOE_OFFLOAD", raising=False)
    prev_calls = len(captured)
    assert (
        cli.main(
            [
                "serve",
                str(gguf),
                "--offload-experts",
                "--print-command",
                "--port",
                "8011",
                "--api-key",
                "dummy_api_secret_1",
                "dummy_api_secret_2",
                "--api_key",
                "dummy_api_secret_3",
                "--hf_token=dummy_hf_secret",
                "--hf-token",
                "--port",
                "8012",
            ]
        )
        == 0
    )
    assert len(captured) == prev_calls
    out = capsys.readouterr().out.strip()
    tokens = shlex.split(out)
    assert tokens[:3] == ["env", "-u", "ORA_MOE_VRAM_GB"]
    assert "ORA_MOE_OFFLOAD=1" in tokens
    assert "ORA_USER" not in out
    assert "ORA_API_TOKEN" not in out
    assert "ORA_TEST_FLAG" not in out
    for secret in ("dummy_api_secret_1", "dummy_api_secret_2", "dummy_api_secret_3", "dummy_hf_secret"):
        assert secret not in out
    assert tokens.count("<REDACTED>") == 3  # two values for --api-key + one for --api_key
    assert "--hf_token=<REDACTED>" in tokens
    # Bare --hf-token followed by --port 8012 must not corrupt --port 8012
    idx_bare = tokens.index("--hf-token")
    assert tokens[idx_bare + 1 : idx_bare + 3] == ["--port", "8012"]
    assert "--config-format" in tokens and "ora_gguf" in tokens
    assert "--port" in tokens and "8011" in tokens


def test_cli_tune_shape_parsing_and_ora_header_discovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify --shape handles EXL3 rate:codebook labels and ora/humming discovery scans safetensors headers."""
    import json

    import torch
    from safetensors.torch import save_file

    from ora_vllm import cli
    from ora_vllm.kernels.tune import quick as quick_mod

    # 1. --shape exl3:K2:mul1:202112x6656 preserves explicit codebook instead of splitting into 3 parts.
    captured_cells: list = []

    def _fake_quick(cells, **kwargs):
        del kwargs
        captured_cells.extend(cells)
        return None, {"ok": True}

    monkeypatch.setattr(quick_mod, "quick_tune_cells", _fake_quick)
    rc = cli.main(
        [
            "tune",
            "--shape",
            "exl3:K2:mul1:202112x6656",
            "--shape",
            "gguf:IQ2_XS:4096x6656",
            "--budget",
            "1",
        ]
    )
    assert rc == 0
    assert [(c.family, c.fmt, c.shape_n, c.shape_k) for c in captured_cells] == [
        ("exl3", "K2:mul1", 202112, 6656),
        ("gguf", "IQ2_XS", 4096, 6656),
    ]

    # 2. Synthetic quant_method="ora" checkpoint with symlinked shard, explicit-rule precedence
    # over top-level K2 default (no catch-all skip!), GQA KV replication, and padded lm_head_trellis.
    ext_dir = tmp_path / "external_shards"
    ext_dir.mkdir()
    ckpt = tmp_path / "ora_ckpt"
    ckpt.mkdir()
    tensors = {
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.zeros((32, 384), dtype=torch.int32),
        "model.language_model.layers.0.self_attn.q_proj.qtip_su": torch.ones((512,), dtype=torch.float16),
        "model.language_model.layers.0.self_attn.q_proj.qtip_sv": torch.ones((512,), dtype=torch.float16),
        "model.language_model.layers.0.self_attn.k_proj.weight": torch.zeros((32, 256), dtype=torch.int32),
        "model.language_model.layers.0.self_attn.k_proj.qtip_su": torch.ones((512,), dtype=torch.float16),
        "model.language_model.layers.0.self_attn.k_proj.qtip_sv": torch.ones((256,), dtype=torch.float16),
        "model.language_model.layers.0.self_attn.o_proj.weight": torch.zeros((32, 512), dtype=torch.int32),
        "model.language_model.layers.0.self_attn.o_proj.qtip_su": torch.ones((512,), dtype=torch.float16),
        "model.language_model.layers.0.self_attn.o_proj.qtip_sv": torch.ones((512,), dtype=torch.float16),
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.zeros((32, 768), dtype=torch.int32),
        "model.language_model.layers.0.mlp.gate_proj.qtip_su": torch.ones((512,), dtype=torch.float16),
        "model.language_model.layers.0.mlp.gate_proj.qtip_sv": torch.ones((1024,), dtype=torch.float16),
        "lm_head.weight": torch.zeros((32, 768), dtype=torch.int32),
        "lm_head.qtip_su": torch.ones((512,), dtype=torch.float16),
        "lm_head.qtip_sv": torch.ones((768,), dtype=torch.float16),
    }
    ext_shard = ext_dir / "model.safetensors"
    save_file(tensors, str(ext_shard))
    (ckpt / "model.safetensors").symlink_to(ext_shard)
    cfg = {
        "text_config": {
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "dtype": "bfloat16",
        },
        "quantization_config": {
            "quant_method": "ora",
            "ora_format_version": 1,
            "use_qtip_trellis": True,
            "b_dtype": "uint2",
            "qtip_codebook": "mul1",
            "dynamic": {
                # Explicit shard rule must beat top-level K2 default even without a catch-all skip!
                "+:^.*layers\\.0\\.self_attn\\.qkv_proj\\.q$": {"b_dtype": "uint1", "qtip_half_rate": True},
                # Explicit fused rule must also match gate_proj.
                "+:^.*layers\\.0\\.mlp\\.gate_up_proj$": {"b_dtype": "uint1", "qtip_half_rate": True},
                "+:^.*lm_head$": {"b_dtype": "uint2"},
            },
            "lm_head_trellis": {
                "logical_vocab_size": 704,
                "padded_vocab_size": 768,
                "padding_rows": 64,
                "hidden_size": 512,
                "rate": 2,
                "codebook": "mul1",
            },
        },
    }
    (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    discovered_tp1 = cli._discover_cells_from_checkpoint(ckpt, tp_size=1)
    assert {(c.family, c.fmt, c.shape_n, c.shape_k, c.allow_scratch) for c in discovered_tp1} == {
        ("exl3", "K1.5:mul1", 512, 512, None),   # q_proj matched explicit qkv_proj.q (not K2 default!)
        ("exl3", "K2:mul1", 256, 512, None),     # k_proj fell through to K2 default
        ("exl3", "K2:mul1", 512, 512, None),     # o_proj fell through to K2 default
        ("exl3", "K1.5:mul1", 1024, 512, None),  # gate_proj matched fused gate_up_proj
        ("exl3", "K2:mul1", 768, 512, False),    # lm_head_trellis TP1
    }
    # TP=2 matches stock vLLM VocabParallelEmbedding: pad_vocab_size(704) = 704 -> per_part=352
    # -> rank0 [0,352) phys [0,384) = 384, rank1 [352,704) phys [256,768) = 512.
    discovered_tp2 = cli._discover_cells_from_checkpoint(ckpt, tp_size=2)
    assert {(c.family, c.fmt, c.shape_n, c.shape_k, c.allow_scratch) for c in discovered_tp2} == {
        ("exl3", "K1.5:mul1", 256, 512, None),
        ("exl3", "K2:mul1", 128, 512, None),
        ("exl3", "K2:mul1", 512, 256, None),
        ("exl3", "K1.5:mul1", 512, 512, None),
        ("exl3", "K2:mul1", 384, 512, False),
        ("exl3", "K2:mul1", 512, 512, False),
    }


def test_cli_help_never_imports_torch_or_vllm() -> None:
    """Importing ``ora_vllm.cli`` and running ``python -m ora_vllm.cli --help`` stays heavy-dep free."""
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    finder_setup = """
import sys

assert "torch" not in sys.modules and "vllm" not in sys.modules
blocked = []

class _BlockHeavyDepsFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("torch", "vllm") or fullname.startswith(("torch.", "vllm.")):
            blocked.append(fullname)
            raise AssertionError(f"ora_vllm.cli must not eagerly import {fullname!r}")
        return None

sys.meta_path.insert(0, _BlockHeavyDepsFinder())
"""
    walk_code = (
        finder_setup
        + """
import importlib, pkgutil

pkg = importlib.import_module("ora_vllm.cli")
count = 0
for mod in pkgutil.walk_packages(pkg.__path__, prefix="ora_vllm.cli."):
    importlib.import_module(mod.name)
    count += 1
assert count >= 9, f"Expected >= 9 CLI modules walked, got {count}"
assert pkg.main(["--help"]) == 0
assert not blocked, f"Blocked heavy imports were attempted: {blocked}"
"""
    )
    proc_walk = subprocess.run(
        [sys.executable, "-W", "error", "-c", walk_code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_walk.returncode == 0, f"CLI package walk failed:\n{proc_walk.stdout}\n{proc_walk.stderr}"
    assert "Usage: ora-vllm {pack,serve,tune}" in proc_walk.stdout

    # Run `python -m ora_vllm.cli --help` in a separate fresh subprocess so `__main__` is not preloaded.
    main_code = (
        finder_setup
        + """
import runpy

sys.argv = ["ora-vllm", "--help"]
exited = False
try:
    runpy.run_module("ora_vllm.cli", run_name="__main__")
except SystemExit as exc:
    exited = True
    assert exc.code == 0, exc.code
assert exited, "ora_vllm.cli.__main__ did not raise SystemExit(0)"
assert not blocked, f"Blocked heavy imports were attempted: {blocked}"
"""
    )
    proc_main = subprocess.run(
        [sys.executable, "-W", "error", "-c", main_code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_main.returncode == 0, f"CLI __main__ --help failed:\n{proc_main.stdout}\n{proc_main.stderr}"
    assert "Usage: ora-vllm {pack,serve,tune}" in proc_main.stdout


def test_tune_discovery_collector_summed_collision_weight() -> None:
    """Verify bucketed store-key collisions sum weights and pick the highest-weight representative."""
    from ora_vllm.cli.tune_discovery import CellCollector
    from ora_vllm.kernels.tune.quick import MoeDecodeTuneCell

    # e_local=6 (w=8) + e_local=7 (w=5) share eb8of16 -> combined w=13 beats e_local=10 (w=10),
    # and c6 (w=8 > w=5) wins over c7 despite smaller e_local (fails under unit weights).
    collector = CellCollector()
    c6 = MoeDecodeTuneCell("gguf", "IQ2_XXS", 512, 1024, 4, act_kind=0, fuse_finalize=False, e_local=6, num_experts=16, is_bucketed=True)
    c7 = MoeDecodeTuneCell("gguf", "IQ2_XXS", 512, 1024, 4, act_kind=0, fuse_finalize=False, e_local=7, num_experts=16, is_bucketed=True)
    c10 = MoeDecodeTuneCell("gguf", "IQ2_XXS", 512, 1024, 4, act_kind=0, fuse_finalize=False, e_local=10, num_experts=16, is_bucketed=True)
    collector.add(c6, weight=8)
    collector.add(c7, weight=5)
    collector.add(c10, weight=10)
    assert collector.finalize() == [c6, c10]


def test_tune_discovery_geometry_precedence() -> None:
    """Verify DiscoveryGeometry dtype and expert-count alias precedence."""
    import torch

    from ora_vllm.cli.tune_discovery import DiscoveryGeometry

    geom = DiscoveryGeometry.from_config(
        {
            "text_config": {
                "hidden_size": 1024,
                "num_experts": 16,
                "n_routed_experts": 4,
                "dtype": "float16",
                "torch_dtype": "bfloat16",
            }
        }
    )
    assert geom.num_experts == 16
    assert geom.act_dtype == torch.float16


def test_tune_discovery_mixed_packed_and_bucket_weights(tmp_path: Path) -> None:
    """Verify packed ModelOpt contributors, bucket collision dedup, and expert-count weighting."""
    import json

    import ora_vllm.cli as cli
    from ora_vllm.kernels.tune.quick import MoeDecodeTuneCell, TuneCell

    # IQ2_XXS holds the majority (11 + 10 = 21) vs IQ2_XS (5 + 6 = 11); because "IQ2_XS"
    # sorts lexicographically before "IQ2_XXS", IQ2_XXS sorting first proves expert-count weighting.
    mixed = tmp_path / "mixed_packed"
    mixed.mkdir()
    (mixed / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 1024,
                "intermediate_size": 2048,
                "moe_intermediate_size": 512,
                "num_experts": 16,
                "num_experts_per_tok": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "q_lora_rank": 256,
                "kv_lora_rank": 192,
                "qk_rope_head_dim": 64,
                "index_n_heads": 4,
                "index_head_dim": 64,
                "hc_mult": 2,
                "engram_n_heads": 2,
                "engram_head_dim": 128,
                "engram_max_ngram_size": 3,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quantization": {
                        "quant_algo": "MIXED_PRECISION",
                        "quantized_layers": {
                            "model.layers.0.self_attn.wq_a": {"quant_algo": "IQ2_XS"},
                            "model.layers.0.self_attn.wkv": {"quant_algo": "IQ2_XS"},
                            "model.layers.0.indexer.wq_b": {"quant_algo": "IQ3_S"},
                            "model.layers.0.engram.wkv": {"quant_algo": "IQ2_XS"},
                            "model.layers.0.linear_attn.in_proj_qkvz": {"quant_algo": "IQ2_XS"},
                            "model.layers.0.linear_attn.out_proj": {"quant_algo": "IQ2_XS"},
                            "model.layers.0.mlp.shared_expert.gate_proj": {"quant_algo": "IQ3_S"},
                            "model.layers.0.mlp.shared_expert.up_proj": {"quant_algo": "IQ3_S"},
                            "model.layers.0.mlp.shared_expert.down_proj": {"quant_algo": "IQ3_S"},
                        },
                    },
                    "moe_expert_formats": {
                        "model.layers.0.mlp.experts": {
                            "formats": {
                                "IQ2_XXS": {"quant_algo": "IQ2_XXS"},
                                "IQ2_XS": {"quant_algo": "IQ2_XS"},
                            },
                            "gate_proj": ["IQ2_XS"] * 5 + ["IQ2_XXS"] * 11,
                            "up_proj": ["IQ2_XS"] * 5 + ["IQ2_XXS"] * 11,
                            "down_proj": ["IQ2_XS"] * 5 + ["IQ2_XXS"] * 11,
                        },
                        "model.layers.1.mlp.experts": {
                            "formats": {
                                "IQ2_XXS": {"quant_algo": "IQ2_XXS"},
                                "IQ2_XS": {"quant_algo": "IQ2_XS"},
                            },
                            "gate_proj": ["IQ2_XS"] * 6 + ["IQ2_XXS"] * 10,
                            "up_proj": ["IQ2_XS"] * 6 + ["IQ2_XXS"] * 10,
                            "down_proj": ["IQ2_XS"] * 6 + ["IQ2_XXS"] * 10,
                        },
                    },
                    "gguf_embeddings": {
                        "lm_head": {"quant_algo": "IQ3_S", "shape": [4096, 1024]},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    discovered = cli._discover_cells_from_checkpoint(mixed)
    # 5/11 and 6/10 collide onto eb8of16 and eb16of16, collapsing 8 distinct bucket cells into 4.
    bucket_cells = [c for c in discovered if isinstance(c, MoeDecodeTuneCell)]
    assert bucket_cells == [
        MoeDecodeTuneCell("gguf", "IQ2_XXS", 512, 1024, 4, act_kind=0, fuse_finalize=False, e_local=11, num_experts=16, is_bucketed=True),
        MoeDecodeTuneCell("gguf", "IQ2_XS", 512, 1024, 4, act_kind=0, fuse_finalize=False, e_local=6, num_experts=16, is_bucketed=True),
        MoeDecodeTuneCell("gguf", "IQ2_XXS", 1024, 512, 4, act_kind=1, fuse_finalize=False, e_local=11, num_experts=16, is_bucketed=True),
        MoeDecodeTuneCell("gguf", "IQ2_XS", 1024, 512, 4, act_kind=1, fuse_finalize=False, e_local=6, num_experts=16, is_bucketed=True),
    ]
    dense_cells = [c for c in discovered if isinstance(c, TuneCell)]
    assert dense_cells == [
        TuneCell("gguf", "IQ2_XS", 1024, 256),        # linear_attn.out_proj
        TuneCell("gguf", "IQ2_XS", 3072, 512),        # engram.wkv
        TuneCell("gguf", "IQ2_XS", 512, 1024),        # fused wq_a(256)+wkv(256)
        TuneCell("gguf", "IQ2_XS", 768, 1024),        # linear_attn.in_proj_qkvz
        TuneCell("gguf", "IQ3_S", 1024, 1024),        # shared_expert gate+up
        TuneCell("gguf", "IQ3_S", 1024, 512),         # shared_expert down
        TuneCell("gguf", "IQ3_S", 256, 256),          # indexer.wq_b
        TuneCell("gguf", "IQ3_S", 4096, 1024, allow_scratch=False),  # lm_head
    ]


@pytest.mark.parametrize(
    ("tag", "mef_val", "tp_size", "dtype_str", "expected_specs"),
    [
        (
            "absent_tp1",
            None,
            1,
            "bfloat16",
            [
                ("moe_dec", "exl3", "K2:mul1", 1024, 1024, 2, 0, False, 0, 0, False),
                ("moe_dec", "exl3", "K2:mul1", 1024, 512, 2, 1, True, 0, 0, False),
                ("dense", "exl3", "K2:mul1", 1024, 1024, None),
                ("dense", "exl3", "K2:mul1", 1536, 1024, None),
                ("moe_pass", "exl3", "K2:mul1", "K2:mul1", 1024, 512, 8, 2, "silu"),
            ],
        ),
        (
            "absent_tp2_fp16",
            None,
            2,
            "float16",
            [
                ("moe_dec", "exl3", "K2:mul1", 1024, 1024, 2, 0, False, 0, 0, False),
                ("moe_dec", "exl3", "K2:mul1", 1024, 512, 2, 1, True, 0, 0, False),
                ("dense", "exl3", "K2:mul1", 1024, 512, None),
                ("dense", "exl3", "K2:mul1", 768, 1024, None),
                ("moe_pass", "exl3", "K2:mul1", "K2:mul1", 1024, 512, 8, 2, "silu"),
            ],
        ),
        (
            "empty_tp1",
            {},
            1,
            "bfloat16",
            [
                ("dense", "exl3", "K2:mul1", 1024, 1024, None),
                ("dense", "exl3", "K2:mul1", 1024, 2048, None),
                ("dense", "exl3", "K2:mul1", 1536, 1024, None),
                ("dense", "exl3", "K2:mul1", 4096, 1024, None),
            ],
        ),
        (
            "empty_tp2_fp16",
            {},
            2,
            "float16",
            [
                ("dense", "exl3", "K2:mul1", 1024, 1024, None),
                ("dense", "exl3", "K2:mul1", 1024, 512, None),
                ("dense", "exl3", "K2:mul1", 2048, 1024, None),
                ("dense", "exl3", "K2:mul1", 768, 1024, None),
            ],
        ),
        (
            "populated_tp1",
            {
                "model.layers.0.mlp.experts": {
                    "formats": {"IQ2_XXS": {"quant_algo": "IQ2_XXS"}},
                    "gate_proj": ["IQ2_XXS"] * 8,
                    "up_proj": ["IQ2_XXS"] * 8,
                    "down_proj": ["IQ2_XXS"] * 8,
                }
            },
            1,
            "bfloat16",
            [
                ("moe_dec", "gguf", "IQ2_XXS", 512, 1024, 2, 0, False, 8, 8, True),
                ("moe_dec", "gguf", "IQ2_XXS", 1024, 512, 2, 1, False, 8, 8, True),
                ("dense", "exl3", "K2:mul1", 1024, 1024, None),
                ("dense", "exl3", "K2:mul1", 1024, 2048, None),
                ("dense", "exl3", "K2:mul1", 1536, 1024, None),
                ("dense", "exl3", "K2:mul1", 4096, 1024, None),
            ],
        ),
    ],
)
def test_tune_discovery_humming_exl3_mef_modes(
    tmp_path: Path,
    tag: str,
    mef_val: dict[str, object] | None,
    tp_size: int,
    dtype_str: str,
    expected_specs: list[tuple[object, ...]],
) -> None:
    """Verify Humming EXL3 fallback TP/FP16 scaling and absent / empty {} / populated moe_expert_formats."""
    import json

    import torch

    import ora_vllm.cli as cli
    from ora_vllm.kernels.tune.quick import MoeDecodeTuneCell, MoePassTuneCell, TuneCell

    d = tmp_path / f"exl3_mef_{tag}"
    d.mkdir()
    qcfg: dict[str, object] = {
        "quant_method": "humming",
        "use_qtip_trellis": True,
        "b_dtype": "uint2",
        "qtip_codebook": "mul1",
        "qtip_hadamard_block": 128,
    }
    if mef_val is not None:
        qcfg["moe_expert_formats"] = mef_val
    (d / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 1024,
                "intermediate_size": 2048,
                "moe_intermediate_size": 512,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "dtype": dtype_str,
                "quantization_config": qcfg,
            }
        ),
        encoding="utf-8",
    )
    exl3_dtype = torch.float16 if dtype_str == "float16" else torch.bfloat16
    expected = []
    for sp in expected_specs:
        cell_dtype = exl3_dtype if sp[1] == "exl3" else torch.bfloat16
        if sp[0] == "dense":
            expected.append(TuneCell(sp[1], sp[2], sp[3], sp[4], act_dtype=cell_dtype, allow_scratch=sp[5]))
        elif sp[0] == "moe_dec":
            expected.append(
                MoeDecodeTuneCell(
                    sp[1], sp[2], sp[3], sp[4], sp[5],
                    act_kind=sp[6], fuse_finalize=sp[7], act_dtype=cell_dtype,
                    e_local=sp[8], num_experts=sp[9], is_bucketed=sp[10],
                )
            )
        else:
            expected.append(
                MoePassTuneCell(
                    sp[1], sp[2], sp[3], sp[4], sp[5], sp[6], sp[7],
                    activation=sp[8], act_dtype=cell_dtype,
                )
            )
    assert cli._discover_cells_from_checkpoint(d, tp_size=tp_size) == expected


def test_tune_discovery_exl3_headers_kv_replication_and_warning_dedup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify TP KV replication, deduplicated unaligned warnings, and header fallback suppression."""
    import json

    import torch
    from safetensors.torch import save_file

    import ora_vllm.cli as cli
    from ora_vllm.kernels.tune.quick import TuneCell

    cfg_text = json.dumps(
        {
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "quantization_config": {
                "quant_method": "ora",
                "ora_format_version": 1,
                "use_qtip_trellis": True,
                "b_dtype": "uint2",
                "qtip_codebook": "mul1",
            },
        }
    )
    unaligned = tmp_path / "exl3_unaligned"
    unaligned.mkdir()
    save_file(
        {
            "model.layers.0.self_attn.k_proj.weight": torch.zeros((32, 256), dtype=torch.int32),
            "model.layers.0.self_attn.k_proj.qtip_su": torch.ones((512,), dtype=torch.float16),
            "model.layers.0.self_attn.k_proj.qtip_sv": torch.ones((256,), dtype=torch.float16),
            "model.layers.0.self_attn.o_proj.weight": torch.zeros((32, 512), dtype=torch.int32),
            "model.layers.0.self_attn.o_proj.qtip_su": torch.ones((512,), dtype=torch.float16),
            "model.layers.0.self_attn.o_proj.qtip_sv": torch.ones((512,), dtype=torch.float16),
            # Second layer with identical unaligned o_proj must NOT duplicate the stderr warning.
            "model.layers.1.self_attn.o_proj.weight": torch.zeros((32, 512), dtype=torch.int32),
            "model.layers.1.self_attn.o_proj.qtip_su": torch.ones((512,), dtype=torch.float16),
            "model.layers.1.self_attn.o_proj.qtip_sv": torch.ones((512,), dtype=torch.float16),
        },
        str(unaligned / "model.safetensors"),
    )
    (unaligned / "config.json").write_text(cfg_text, encoding="utf-8")
    capsys.readouterr()
    assert cli._discover_cells_from_checkpoint(unaligned, tp_size=4) == [
        TuneCell("exl3", "K2:mul1", 128, 512, act_dtype=torch.bfloat16)
    ]
    assert capsys.readouterr().err == (
        "warning: skipping o_proj (512x128) at --tp 4: local K=128 is not a multiple of 256\n"
    )

    only_unaligned = tmp_path / "exl3_only_unaligned"
    only_unaligned.mkdir()
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": torch.zeros((32, 512), dtype=torch.int32),
            "model.layers.0.self_attn.o_proj.qtip_su": torch.ones((512,), dtype=torch.float16),
            "model.layers.0.self_attn.o_proj.qtip_sv": torch.ones((512,), dtype=torch.float16),
        },
        str(only_unaligned / "model.safetensors"),
    )
    (only_unaligned / "config.json").write_text(cfg_text, encoding="utf-8")
    assert cli._discover_cells_from_checkpoint(only_unaligned, tp_size=4) == []
    assert capsys.readouterr().err == (
        "warning: skipping o_proj (512x128) at --tp 4: local K=128 is not a multiple of 256\n"
    )


def test_tune_discovery_raw_gguf_stream_dense_coalescing_and_moe(tmp_path: Path) -> None:
    """Verify raw .gguf dense coalescing (matching merges, mismatched stays split) and MoE discovery."""
    import json

    import numpy as np
    import torch
    from gguf import GGMLQuantizationType, GGUFWriter

    import ora_vllm.cli as cli
    from ora_vllm.kernels.tune.quick import MoeDecodeTuneCell, MoePassTuneCell, TuneCell

    iq2xs = GGMLQuantizationType.IQ2_XS
    iq2xxs = GGMLQuantizationType.IQ2_XXS  # 66 bytes / 256 elems -> 132 bytes per 512-col row

    # Dense Qwen3: Q/K/V all IQ2_XS (merges to 1024x512), gate IQ2_XS vs up IQ2_XXS (768x512, stays split!).
    gdir = tmp_path / "raw_gguf_dense"
    gdir.mkdir()
    (gdir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "hidden_size": 512,
                "intermediate_size": 768,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 512,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    gpath = gdir / "tiny.gguf"
    w = GGUFWriter(str(gpath), "qwen3")
    w.add_block_count(1)
    w.add_embedding_length(512)
    w.add_feed_forward_length(768)
    w.add_head_count(4)
    w.add_head_count_kv(2)
    w.add_key_length(128)
    w.add_value_length(128)
    for name, rows, byte_cols, qtype in (
        ("token_embd.weight", 512, 148, iq2xs),
        ("output.weight", 512, 148, iq2xs),
        ("blk.0.attn_q.weight", 512, 148, iq2xs),
        ("blk.0.attn_k.weight", 256, 148, iq2xs),
        ("blk.0.attn_v.weight", 256, 148, iq2xs),
        ("blk.0.attn_output.weight", 512, 148, iq2xs),
        ("blk.0.ffn_gate.weight", 768, 148, iq2xs),
        ("blk.0.ffn_up.weight", 768, 132, iq2xxs),
        ("blk.0.ffn_down.weight", 512, 222, iq2xs),
    ):
        w.add_tensor(name, np.zeros((rows, byte_cols), dtype=np.uint8), raw_dtype=qtype)
    for name, dim in (
        ("output_norm.weight", 512),
        ("blk.0.attn_norm.weight", 512),
        ("blk.0.ffn_norm.weight", 512),
        ("blk.0.attn_q_norm.weight", 128),
        ("blk.0.attn_k_norm.weight", 128),
    ):
        w.add_tensor(name, np.ones((dim,), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    assert cli._discover_cells_from_checkpoint(gpath) == [
        TuneCell("gguf", "IQ2_XS", 1024, 512, act_dtype=torch.bfloat16),  # fused QKV
        TuneCell("gguf", "IQ2_XS", 512, 512, act_dtype=torch.bfloat16, allow_scratch=False),  # lm_head
        TuneCell("gguf", "IQ2_XS", 512, 512, act_dtype=torch.bfloat16),    # o_proj
        TuneCell("gguf", "IQ2_XS", 512, 768, act_dtype=torch.bfloat16),    # down_proj
        TuneCell("gguf", "IQ2_XS", 768, 512, act_dtype=torch.bfloat16),    # unmerged gate_proj
        TuneCell("gguf", "IQ2_XXS", 768, 512, act_dtype=torch.bfloat16),   # unmerged up_proj
    ]

    # MoE Qwen3MoE raw .gguf stream.
    mdir = tmp_path / "raw_gguf_moe"
    mdir.mkdir()
    (mdir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "hidden_size": 512,
                "moe_intermediate_size": 256,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 512,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    mpath = mdir / "tiny_moe.gguf"
    wm = GGUFWriter(str(mpath), "qwen3moe")
    wm.add_block_count(1)
    wm.add_embedding_length(512)
    wm.add_expert_feed_forward_length(256)
    wm.add_expert_count(4)
    wm.add_expert_used_count(2)
    wm.add_head_count(4)
    wm.add_head_count_kv(2)
    wm.add_key_length(128)
    wm.add_value_length(128)
    for name, rows, byte_cols in (
        ("token_embd.weight", 512, 148),
        ("output.weight", 512, 148),
        ("blk.0.attn_q.weight", 512, 148),
        ("blk.0.attn_k.weight", 256, 148),
        ("blk.0.attn_v.weight", 256, 148),
        ("blk.0.attn_output.weight", 512, 148),
    ):
        wm.add_tensor(name, np.zeros((rows, byte_cols), dtype=np.uint8), raw_dtype=iq2xs)
    for name, dim in (
        ("output_norm.weight", 512),
        ("blk.0.attn_norm.weight", 512),
        ("blk.0.ffn_norm.weight", 512),
        ("blk.0.attn_q_norm.weight", 128),
        ("blk.0.attn_k_norm.weight", 128),
    ):
        wm.add_tensor(name, np.ones((dim,), dtype=np.float32))
    wm.add_tensor("blk.0.ffn_gate_inp.weight", np.zeros((4, 512), dtype=np.float32))
    wm.add_tensor("blk.0.ffn_gate_exps.weight", np.zeros((4, 256, 148), dtype=np.uint8), raw_dtype=iq2xs)
    wm.add_tensor("blk.0.ffn_up_exps.weight", np.zeros((4, 256, 148), dtype=np.uint8), raw_dtype=iq2xs)
    wm.add_tensor("blk.0.ffn_down_exps.weight", np.zeros((4, 512, 74), dtype=np.uint8), raw_dtype=iq2xs)
    wm.write_header_to_file()
    wm.write_kv_data_to_file()
    wm.write_tensors_to_file()
    wm.close()
    assert cli._discover_cells_from_checkpoint(mpath) == [
        MoeDecodeTuneCell("gguf", "IQ2_XS", 512, 256, 2, act_kind=1, fuse_finalize=True, act_dtype=torch.bfloat16),
        MoeDecodeTuneCell("gguf", "IQ2_XS", 512, 512, 2, act_kind=0, fuse_finalize=False, act_dtype=torch.bfloat16),
        TuneCell("gguf", "IQ2_XS", 1024, 512, act_dtype=torch.bfloat16),
        TuneCell("gguf", "IQ2_XS", 512, 512, act_dtype=torch.bfloat16, allow_scratch=False),
        TuneCell("gguf", "IQ2_XS", 512, 512, act_dtype=torch.bfloat16),
        MoePassTuneCell("gguf", "IQ2_XS", "IQ2_XS", 512, 256, 4, 2, activation="silu", act_dtype=torch.bfloat16),
    ]
