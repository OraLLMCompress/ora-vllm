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
