"""CPU tests for direct raw .gguf config parser, loader delegation, and draft vocab protection."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_gguf_direct_drafter_config_and_loader_delegation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct ora_gguf config parser and model loader delegate separate non-GGUF drafters cleanly."""
    import struct
    from typing import Any

    import huggingface_hub
    import vllm.transformers_utils.config as vllm_cfg_mod
    import vllm.transformers_utils.repo_utils as vllm_repo_mod
    from vllm.config.load import LoadConfig

    from ora_vllm.plugin import gguf_direct as gd

    # Create target base dir (with symlink), a fake .gguf file, a standalone .gguf without sibling config,
    # a DFlash-2 drafter dir, an ordinary AR drafter dir, and a real Mistral params.json + consolidated dir.
    target_dir = tmp_path / "target_base"
    target_dir.mkdir()
    (target_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "vocab_size": 256,
            }
        ),
        encoding="utf-8",
    )
    target_link = tmp_path / "target_link"
    target_link.symlink_to(target_dir)

    gguf_file = target_dir / "model.gguf"
    gguf_file.write_bytes(b"GGUF")

    isolated_dir = tmp_path / "isolated_gguf"
    isolated_dir.mkdir()
    isolated_gguf = isolated_dir / "model.gguf"
    isolated_gguf.write_bytes(b"GGUF")

    draft_dir = tmp_path / "dflash2_drafter"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 256,
                "is_causal": False,
                "dflash_config": {"block_size": 16},
            }
        ),
        encoding="utf-8",
    )

    ar_draft_dir = tmp_path / "ar_drafter"
    ar_draft_dir.mkdir()
    (ar_draft_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "vocab_size": 256,
            }
        ),
        encoding="utf-8",
    )

    mistral_draft_dir = tmp_path / "mistral_drafter"
    mistral_draft_dir.mkdir()
    (mistral_draft_dir / "consolidated.safetensors").write_bytes(
        struct.pack("<Q", 2) + b"{}"
    )
    (mistral_draft_dir / "params.json").write_text(
        json.dumps(
            {
                "dim": 64,
                "n_layers": 1,
                "head_dim": 32,
                "hidden_dim": 128,
                "n_heads": 2,
                "n_kv_heads": 2,
                "vocab_size": 256,
                "max_position_embeddings": 1024,
            }
        ),
        encoding="utf-8",
    )

    # 1. Path / symlink / trailing-slash / repo-ID / HF_HUB_OFFLINE / redirect normalization.
    monkeypatch.setenv("ORA_GGUF_MODEL_PATH", str(gguf_file))
    monkeypatch.setenv("ORA_GGUF_BASE_MODEL", str(target_dir))
    assert gd._is_target_gguf_model(str(target_dir))
    assert gd._is_target_gguf_model(f"{target_dir}/")
    assert gd._is_target_gguf_model(str(target_link))
    assert gd._is_target_gguf_model(gguf_file)
    assert not gd._is_target_gguf_model(draft_dir)
    assert not gd._is_target_gguf_model(ar_draft_dir)
    assert not gd._is_target_gguf_model("OraLLMCompress/Some-Drafter")

    # Online HF repo ID matching (trailing slash tolerated).
    monkeypatch.setenv("ORA_GGUF_BASE_MODEL", "org/target-repo")
    assert gd._is_target_gguf_model("org/target-repo")
    assert gd._is_target_gguf_model("org/target-repo/")
    assert not gd._is_target_gguf_model("org/draft-repo")

    # HF_HUB_OFFLINE=1: vLLM replaces repo ID with cached snapshot path while ORA_GGUF_BASE_MODEL keeps ID.
    # Also verify a drafter at a different revision of the same repo does NOT collide with target.
    snapshot_main = tmp_path / "hf_cache_snapshot_main"
    snapshot_main.mkdir()
    snapshot_draft = tmp_path / "hf_cache_snapshot_draft"
    snapshot_draft.mkdir()

    def _fake_get_model_path(model: str | Path, revision: str | None = None) -> str:
        if str(model) == "org/target-repo":
            return str(snapshot_draft if revision == "draft-rev" else snapshot_main)
        return str(model)

    with monkeypatch.context() as mp:
        mp.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
        mp.setattr(vllm_repo_mod, "get_model_path", _fake_get_model_path)
        assert gd._is_target_gguf_model(str(snapshot_main))
        assert gd._is_target_gguf_model(str(snapshot_draft), revision="draft-rev")
        assert not gd._is_target_gguf_model("org/target-repo", revision="draft-rev")
        assert not gd._is_target_gguf_model(str(draft_dir))

    # Real VLLM_MODEL_REDIRECT_PATH JSON file (both standalone and combined with HF_HUB_OFFLINE=1),
    # and verify _resolve_gguf_and_base returns the resolved redirect path.
    import vllm.transformers_utils.utils as vllm_tu_mod

    redirect_file = tmp_path / "model_redirect.json"
    redirect_file.write_text(
        json.dumps(
            {
                "org/target-repo": str(target_dir),
                str(snapshot_main): str(target_dir),
            }
        ),
        encoding="utf-8",
    )
    try:
        with monkeypatch.context() as mp:
            mp.setenv("VLLM_MODEL_REDIRECT_PATH", str(redirect_file))
            vllm_tu_mod.maybe_model_redirect.cache_clear()
            assert gd._is_target_gguf_model(str(target_dir))
            assert not gd._is_target_gguf_model(str(draft_dir))
            resolved_gguf, resolved_base = gd._resolve_gguf_and_base(str(target_dir))
            assert resolved_gguf == gguf_file
            assert Path(resolved_base).resolve() == target_dir.resolve()
            # Combined offline + redirect (offline snapshot runs first, then redirect, matching vLLM).
            mp.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
            mp.setattr(vllm_repo_mod, "get_model_path", _fake_get_model_path)
            vllm_tu_mod.maybe_model_redirect.cache_clear()
            assert gd._is_target_gguf_model(str(target_dir))
    finally:
        vllm_tu_mod.maybe_model_redirect.cache_clear()

    # Existing HF base directory whose name ends in .gguf is treated as a directory, not a GGUF file.
    dot_gguf_dir = tmp_path / "base_dir.gguf"
    dot_gguf_dir.mkdir()
    (dot_gguf_dir / "config.json").write_text((target_dir / "config.json").read_text(), encoding="utf-8")
    monkeypatch.setenv("ORA_GGUF_BASE_MODEL", str(dot_gguf_dir))
    assert not gd._is_gguf_file_ref(dot_gguf_dir)
    assert gd._is_target_gguf_model(dot_gguf_dir)
    resolved_gguf_d, resolved_base_d = gd._resolve_gguf_and_base(dot_gguf_dir)
    assert resolved_gguf_d == gguf_file
    assert Path(resolved_base_d).resolve() == dot_gguf_dir.resolve()

    # Colocated config.json with ORA_GGUF_BASE_MODEL unset still distinguishes target vs drafter.
    monkeypatch.delenv("ORA_GGUF_BASE_MODEL", raising=False)
    assert gd._is_target_gguf_model(target_dir)
    assert gd._is_target_gguf_model(target_link)
    assert not gd._is_target_gguf_model(draft_dir)

    # Non-colocated ORA_GGUF_MODEL_PATH without ORA_GGUF_BASE_MODEL fails closed instead of misclassifying drafters.
    monkeypatch.setenv("ORA_GGUF_MODEL_PATH", str(isolated_gguf))
    with pytest.raises(ValueError, match="ORA_GGUF_BASE_MODEL"):
        gd._is_target_gguf_model(draft_dir)

    # Direct --model target.gguf (no env vars at all) treats .gguf as target and non-.gguf as drafter.
    monkeypatch.delenv("ORA_GGUF_MODEL_PATH", raising=False)
    assert gd._is_target_gguf_model(gguf_file)
    assert not gd._is_target_gguf_model(draft_dir)

    # 2. OraGGUFConfigParser delegates DFlash-2, standalone AR, and real Mistral params.json drafters.
    monkeypatch.setenv("ORA_GGUF_MODEL_PATH", str(gguf_file))
    monkeypatch.setenv("ORA_GGUF_BASE_MODEL", str(target_dir))

    parser = gd.OraGGUFConfigParser()
    cfg_dict, hf_cfg = parser.parse(str(draft_dir), trust_remote_code=False)
    assert cfg_dict["architectures"] == ["DFlash2DraftModel"]
    assert hf_cfg.architectures == ["DFlash2DraftModel"]
    assert hf_cfg.num_hidden_layers == 2
    assert getattr(hf_cfg, "_ora_gguf_path", None) is None

    # End-to-end vLLM get_config(..., config_format="ora_gguf") with dict and callable hf_overrides.
    hf_cfg_overridden = vllm_cfg_mod.get_config(
        str(draft_dir),
        trust_remote_code=False,
        config_format="ora_gguf",
        hf_overrides_kw={"num_hidden_layers": 3},
    )
    assert hf_cfg_overridden.architectures == ["DFlash2DraftModel"]
    assert hf_cfg_overridden.num_hidden_layers == 3
    assert getattr(hf_cfg_overridden, "_ora_gguf_path", None) is None

    def _override_fn(cfg: Any) -> Any:
        cfg.num_hidden_layers = 4
        return cfg

    ar_cfg = vllm_cfg_mod.get_config(
        str(ar_draft_dir),
        trust_remote_code=False,
        config_format="ora_gguf",
        hf_overrides_fn=_override_fn,
    )
    assert ar_cfg.architectures == ["LlamaForCausalLM"]
    assert ar_cfg.hidden_size == 32
    assert ar_cfg.num_hidden_layers == 4
    assert getattr(ar_cfg, "_ora_gguf_path", None) is None

    # Real stock MistralConfigParser (with consolidated.safetensors + params.json) parses without patching.
    m_dict, m_cfg = parser.parse(str(mistral_draft_dir), trust_remote_code=False)
    assert m_dict["hidden_size"] == 64
    assert m_cfg.hidden_size == 64
    assert m_cfg.num_hidden_layers == 1
    assert m_cfg.architectures == ["MistralForCausalLM"]
    assert getattr(m_cfg, "_ora_gguf_path", None) is None

    # Explicit missing .gguf fails closed instead of falling back to ORA_GGUF_MODEL_PATH.
    with pytest.raises(FileNotFoundError, match="ora_gguf file not found"):
        gd._resolve_gguf_and_base(tmp_path / "missing.gguf")

    # 3. OraGGUFModelLoader delegates ONLY runner="draft" non-GGUF models to DefaultModelLoader(load_format="auto")
    #    without mutating self.load_config, and fails closed on any non-draft model lacking _ora_gguf_path.
    delegated: list[tuple[str, str, str]] = []

    class _FakeDefaultLoader:
        def __init__(self, lc: LoadConfig) -> None:
            self.load_config = lc

        def download_model(self, mc: Any) -> None:
            delegated.append(("download", self.load_config.load_format, str(mc.model)))

        def load_weights(self, model: Any, mc: Any) -> None:
            delegated.append(("load", self.load_config.load_format, str(mc.model)))

    monkeypatch.setattr(gd, "DefaultModelLoader", _FakeDefaultLoader)

    lc = LoadConfig(load_format="ora_gguf")
    loader = gd.OraGGUFModelLoader(lc)

    draft_mc = SimpleNamespace(
        model=str(draft_dir),
        runner="draft",
        hf_config=hf_cfg,
    )
    loader.download_model(draft_mc)
    loader.load_weights(torch.nn.Linear(4, 4), draft_mc)
    assert delegated == [
        ("download", "auto", str(draft_dir)),
        ("load", "auto", str(draft_dir)),
    ]
    assert loader.load_config.load_format == "ora_gguf"

    # Target model config (with _ora_gguf_path) does NOT delegate to DefaultModelLoader.
    target_mc = SimpleNamespace(
        model=str(target_dir),
        runner="generate",
        hf_config=SimpleNamespace(_ora_gguf_path=str(gguf_file), _ora_base_dir=str(target_dir)),
    )
    assert not gd._should_delegate_to_default_loader(target_mc)
    loader.download_model(target_mc)
    assert len(delegated) == 2

    # Non-draft model lacking _ora_gguf_path MUST fail closed even when ORA_GGUF_* env vars are populated
    # (prevents silent fallback to unquantized HF weights on mismatched --hf-config-path / path mismatch).
    mismatched_target_mc = SimpleNamespace(
        model=str(ar_draft_dir),
        runner="generate",
        hf_config=ar_cfg,
    )
    assert not gd._should_delegate_to_default_loader(mismatched_target_mc)
    with pytest.raises(ValueError, match="_ora_gguf_path"):
        loader.load_weights(torch.nn.Linear(4, 4), mismatched_target_mc)

    # Direct --model target.gguf (no env vars): draft still delegates via runner="draft",
    # while non-draft non-GGUF model fails closed.
    monkeypatch.delenv("ORA_GGUF_MODEL_PATH", raising=False)
    monkeypatch.delenv("ORA_GGUF_BASE_MODEL", raising=False)
    assert gd._should_delegate_to_default_loader(draft_mc)
    bad_target_mc = SimpleNamespace(
        model=str(target_dir),
        runner="generate",
        hf_config=SimpleNamespace(),
    )
    assert not gd._should_delegate_to_default_loader(bad_target_mc)
    with pytest.raises(ValueError, match="_ora_gguf_path"):
        loader.load_weights(torch.nn.Linear(4, 4), bad_target_mc)

    # 4. Draft vocabulary tables must not inherit target GGUF embedding/lm_head quantization,
    #    except for genuine shared DFlash lm_head placeholders (dflash_head + not has_own_lm_head).
    from vllm.compilation import backends as vllm_backends

    from ora_vllm.plugin import embedding as emb_mod

    fake_gguf_qc = SimpleNamespace(
        full_config={
            "gguf_embeddings": {
                "model.embed_tokens": {"ggml_type": 10, "ggml_type_name": "Q2_K", "shape": [256, 64]},
                "lm_head": {"ggml_type": 10, "ggml_type_name": "Q2_K", "shape": [256, 64]},
            }
        }
    )
    with monkeypatch.context() as mp:
        mp.setattr(emb_mod, "_current_quant_config", lambda: fake_gguf_qc)
        # Target backbone recovers both bare embed_tokens and declared lm_head.
        mp.setattr(vllm_backends, "model_tag", "backbone")
        assert emb_mod._bare_embed_tokens_kwargs(256, 64).get("quant_config") is fake_gguf_qc
        assert emb_mod._declared_vocab_quant_config("model.embed_tokens", 256, 64) is fake_gguf_qc
        assert (
            emb_mod._declared_vocab_quant_config("lm_head", 256, 64, allow_dflash_placeholder=True)
            is fake_gguf_qc
        )
        # Standalone AR or own-head draft model never inherits target GGUF quantization.
        mp.setattr(vllm_backends, "model_tag", "draft_model")
        assert emb_mod._bare_embed_tokens_kwargs(256, 64) == {}
        assert emb_mod._declared_vocab_quant_config("model.embed_tokens", 256, 64) is None
        assert (
            emb_mod._declared_vocab_quant_config("lm_head", 256, 64, allow_dflash_placeholder=True)
            is None
        )
        # DFlash with shared lm_head placeholder allows lm_head recovery ONLY, not embed_tokens.
        mp.setattr(vllm_backends, "model_tag", "dflash_head")
        fake_vcfg_shared = SimpleNamespace(
            speculative_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(has_own_lm_head=False))
            )
        )
        mp.setattr(emb_mod, "get_current_vllm_config_or_none", lambda: fake_vcfg_shared)
        assert emb_mod._bare_embed_tokens_kwargs(256, 64) == {}
        assert emb_mod._declared_vocab_quant_config("model.embed_tokens", 256, 64) is None
        assert (
            emb_mod._declared_vocab_quant_config("lm_head", 256, 64, allow_dflash_placeholder=True)
            is fake_gguf_qc
        )
        # DFlash with its own lm_head does NOT inherit target GGUF lm_head.
        fake_vcfg_own = SimpleNamespace(
            speculative_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(has_own_lm_head=True))
            )
        )
        mp.setattr(emb_mod, "get_current_vllm_config_or_none", lambda: fake_vcfg_own)
        assert (
            emb_mod._declared_vocab_quant_config("lm_head", 256, 64, allow_dflash_placeholder=True)
            is None
        )


class _Drafter(torch.nn.Linear):
    """Drafter whose ``load_weights`` reports ``reported``, like stock vLLM models that return a set or None."""

    def __init__(self, reported: set[str] | None) -> None:
        super().__init__(2, 2)
        self.reported = reported

    def load_weights(self, weights: list[tuple[str, torch.Tensor]]) -> set[str] | None:
        self.load_state_dict(dict(weights))
        return self.reported


@pytest.fixture
def load_drafter(monkeypatch: pytest.MonkeyPatch):
    """Load a drafter through the path that delegates non-GGUF drafters to the default loader."""
    from vllm.config.load import LoadConfig

    from ora_vllm.plugin import gguf_direct as gd

    default_loader = SimpleNamespace(
        get_all_weights=lambda _config, _model: [("weight", torch.ones(2, 2)), ("bias", torch.ones(2))],
        _init_ep_weight_filter=lambda _model, _config: None,
        _init_mm_encoder_only_weight_filter=lambda _model, _config: None,
    )
    monkeypatch.setattr(gd, "_should_delegate_to_default_loader", lambda _config: True)
    monkeypatch.setattr(gd.OraGGUFModelLoader, "_default_loader", lambda _self: default_loader)
    loader = gd.OraGGUFModelLoader(LoadConfig(load_format="ora_gguf"))
    return lambda drafter: loader.load_weights(drafter, SimpleNamespace(runner="draft", model="drafter"))


def test_drafter_that_reports_no_loaded_weights_is_accepted(load_drafter) -> None:
    drafter = _Drafter(reported=None)
    load_drafter(drafter)
    assert torch.equal(drafter.weight, torch.ones(2, 2))


def test_drafter_that_reports_missing_weights_is_rejected(load_drafter) -> None:
    with pytest.raises(RuntimeError, match="1 runtime parameters unloaded"):
        load_drafter(_Drafter(reported={"weight"}))


def test_gguf_tying_wins_over_the_lm_head_of_the_base_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers import Qwen3Config
    from vllm.config.load import LoadConfig

    from ora_vllm.plugin import gguf_direct as gd

    def built_with_tied_embeddings(_self, vllm_config, model_config, prefix="") -> bool:
        return model_config.hf_config.get_text_config().tie_word_embeddings

    monkeypatch.setattr(gd.BaseModelLoader, "create_model", built_with_tied_embeddings)
    untied_by_vllm = SimpleNamespace(
        runner="generate",
        hf_config=Qwen3Config(tie_word_embeddings=False),
        word_embeddings_untied_by_checkpoint=True,
    )
    loader = gd.OraGGUFModelLoader(LoadConfig(load_format="ora_gguf"))
    assert loader.create_model(vllm_config=None, model_config=untied_by_vllm)
