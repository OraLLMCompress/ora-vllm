"""CPU tests for direct raw .gguf config parser, loader delegation, and draft vocab protection."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


def test_gguf_direct_drafter_config_and_loader_delegation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct ora_gguf config parser and model loader delegate separate non-GGUF drafters cleanly."""
    import struct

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

        def _init_ep_weight_filter(self, _model: Any, _mc: Any) -> None:
            raise AssertionError("Must not call private _init_ep_weight_filter()")

        def _init_mm_encoder_only_weight_filter(self, _model: Any, _mc: Any) -> None:
            raise AssertionError("Must not call private _init_mm_encoder_only_weight_filter()")

        def get_all_weights(self, _mc: Any, _model: Any) -> Any:
            raise AssertionError("Must not call get_all_weights() directly")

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


def test_delegated_non_gguf_drafter_uses_stock_default_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-GGUF drafters delegate directly to stock DefaultModelLoader.load_weights()."""
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    from ora_vllm.plugin import gguf_direct as gd

    real_default = DefaultModelLoader(LoadConfig(load_format="auto"))
    monkeypatch.setattr(
        real_default,
        "get_all_weights",
        lambda _mc, _m: [("weight", torch.ones(2, 2)), ("bias", torch.ones(2))],
    )
    monkeypatch.setattr(real_default, "_init_ep_weight_filter", lambda _m, _mc: None)
    monkeypatch.setattr(real_default, "_init_mm_encoder_only_weight_filter", lambda _m, _mc: None)
    monkeypatch.setattr(gd, "_should_delegate_to_default_loader", lambda _mc: True)
    monkeypatch.setattr(gd.OraGGUFModelLoader, "_default_loader", lambda _self: real_default)

    loader = gd.OraGGUFModelLoader(LoadConfig(load_format="ora_gguf"))
    mc_plain = SimpleNamespace(runner="draft", model="drafter", quantization=None)

    # Stock DFlash-2-style drafter returning None is accepted cleanly by stock DefaultModelLoader.
    drafter_none = _Drafter(reported=None)
    loader.load_weights(drafter_none, mc_plain)
    assert torch.equal(drafter_none.weight, torch.ones(2, 2))

    # Plain torch.nn.Module parameter omission triggers stock DefaultModelLoader tracking;
    # stock tracking exempts modules whose quant_method defines process_weights_after_loading
    # (including vLLM's UnquantizedLinearMethod) and skips quantized models by default.
    with pytest.raises(ValueError, match="not initialized from checkpoint"):
        loader.load_weights(_Drafter(reported={"weight"}), mc_plain)

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class _VllmUnquantizedLinearDrafter(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(2, 2, bias=False)
            self.proj.quant_method = UnquantizedLinearMethod()

        def load_weights(self, weights: Any) -> set[str]:
            for _ in weights:
                pass
            return set()

    # Verify accepted stock DefaultModelLoader behavior on real vLLM UnquantizedLinearMethod.
    loader.load_weights(_VllmUnquantizedLinearDrafter(), mc_plain)

    mc_quant = SimpleNamespace(runner="draft", model="drafter", quantization="modelopt_fp8")
    drafter_q = _Drafter(reported={"weight"})
    loader.load_weights(drafter_q, mc_quant)
    assert torch.equal(drafter_q.weight, torch.ones(2, 2))


def test_direct_gguf_draft_completeness_rejects_none_and_missing_plain_params() -> None:
    from ora_vllm.plugin import gguf_direct as gd

    drafter = _Drafter(reported=None)
    with pytest.raises(RuntimeError, match="returned None with 2 unverified parameters"):
        gd._verify_draft_runtime_completeness(drafter, None, gguf_path="/tmp/draft.gguf")
    with pytest.raises(RuntimeError, match="1 runtime parameters unloaded"):
        gd._verify_draft_runtime_completeness(drafter, {"weight"}, gguf_path="/tmp/draft.gguf")
    gd._verify_draft_runtime_completeness(drafter, {"weight", "bias"}, gguf_path="/tmp/draft.gguf")


def test_direct_gguf_draft_completeness_requires_bias_on_ora_linear_layer() -> None:
    """OraLinearMethod validates only `ora_param_name` tensors; ordinary biases stay required."""
    from ora_vllm.plugin import gguf_direct as gd
    from ora_vllm.plugin.linear import OraLinearMethod

    class _OraBiasedLinear(torch.nn.Module):
        def __init__(self, *, track_completeness: bool = True) -> None:
            super().__init__()
            qm = object.__new__(OraLinearMethod)
            qm._track_completeness = track_completeness
            self.quant_method = qm
            self.qweight = torch.nn.Parameter(torch.zeros(4, dtype=torch.uint8), requires_grad=False)
            self.qweight.ora_param_name = "qweight"
            self.bias = torch.nn.Parameter(torch.zeros(4), requires_grad=False)

    class _DraftWithBias(torch.nn.Module):
        def __init__(self, *, track_completeness: bool = True) -> None:
            super().__init__()
            self.proj = _OraBiasedLinear(track_completeness=track_completeness)

    draft = _DraftWithBias(track_completeness=True)
    with pytest.raises(RuntimeError, match="proj.bias"):
        gd._verify_draft_runtime_completeness(draft, set(), gguf_path="/tmp/qwen2_draft.gguf")
    gd._verify_draft_runtime_completeness(draft, {"proj.bias"}, gguf_path="/tmp/qwen2_draft.gguf")

    # When OraLinearMethod shard tracking is disabled, qweight is NOT silently exempted either.
    untracked = _DraftWithBias(track_completeness=False)
    with pytest.raises(RuntimeError, match="proj.qweight"):
        gd._verify_draft_runtime_completeness(untracked, {"proj.bias"}, gguf_path="/tmp/qwen2_draft.gguf")


def _make_stub_vocab_classes() -> tuple[type[torch.nn.Module], type[torch.nn.Module]]:
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    class _StubEmbed(VocabParallelEmbedding):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.weight = torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False)

    class _StubLMHead(ParallelLMHead):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.weight = torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False)

    return _StubEmbed, _StubLMHead


@pytest.mark.parametrize(
    ("model_tag", "has_own_embed", "has_own_head", "cfg_own_head", "expected_required"),
    [
        # Standalone AR and unknown/backbone routes never get implicit vocab exemptions.
        ("draft_model", None, None, False, {"model.embed_tokens.weight", "lm_head.weight"}),
        ("draft_model", False, False, False, {"model.embed_tokens.weight", "lm_head.weight"}),
        ("backbone", False, False, False, {"model.embed_tokens.weight", "lm_head.weight"}),
        # Eligible EAGLE/MTP drafter defaults missing has_own_* flags to shared and splits embed/head.
        ("eagle_head", None, None, False, set()),
        ("eagle_head", False, True, False, {"lm_head.weight"}),
        ("eagle_head", True, False, False, {"model.embed_tokens.weight"}),
        # config.has_own_lm_head applies only to DFlash, not EAGLE.
        ("eagle_head", False, False, True, set()),
        ("dflash_head", None, None, False, set()),
        ("dflash_head", False, False, True, {"lm_head.weight"}),
        ("dspark_head", None, None, False, set()),
        ("dspark_head", False, True, False, {"lm_head.weight"}),
    ],
)
def test_direct_gguf_draft_vocab_ownership_by_loader_tag(
    monkeypatch: pytest.MonkeyPatch,
    model_tag: str,
    has_own_embed: bool | None,
    has_own_head: bool | None,
    cfg_own_head: bool,
    expected_required: set[str],
) -> None:
    """Draft vocab exemptions follow each vLLM loader's exact model_tag contract."""
    from vllm.compilation import backends as vllm_backends

    from ora_vllm.plugin import gguf_direct as gd

    stub_embed, stub_head = _make_stub_vocab_classes()

    class _TaggedDraft(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(has_own_lm_head=cfg_own_head)
            if has_own_embed is not None:
                self.has_own_embed_tokens = has_own_embed
            if has_own_head is not None:
                self.has_own_lm_head = has_own_head
            self.model = torch.nn.Module()
            self.model.embed_tokens = stub_embed()
            self.lm_head = stub_head()

    draft = _TaggedDraft()
    import vllm.config as vllm_config_mod

    matched_vcfg = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: 1024),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                get_vocab_size=lambda: 1024,
                hf_config=SimpleNamespace(draft_vocab_size=None),
            )
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(vllm_backends, "model_tag", model_tag)
        if model_tag == "dspark_head":
            mp.setattr(vllm_config_mod, "get_current_vllm_config_or_none", lambda: matched_vcfg)
        if expected_required:
            with pytest.raises(RuntimeError, match="runtime parameters unloaded"):
                gd._verify_draft_runtime_completeness(draft, set(), gguf_path="/tmp/draft.gguf")
        gd._verify_draft_runtime_completeness(draft, expected_required, gguf_path="/tmp/draft.gguf")


def test_direct_gguf_draft_eagle_nested_head_and_no_root_embed_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-layer shared_head.head is exempt only on EAGLE, and root embed_tokens is never exempt."""
    import vllm.config as vllm_config_mod
    from vllm.compilation import backends as vllm_backends

    from ora_vllm.plugin import gguf_direct as gd

    stub_embed, stub_head = _make_stub_vocab_classes()

    class _PerLayerHead(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared_head = torch.nn.Module()
            self.shared_head.head = stub_head()
            self.norm = torch.nn.Parameter(torch.zeros(2), requires_grad=False)

    class _NestedHeadDraft(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = stub_embed()
            self.model.layers = torch.nn.ModuleDict({"0": _PerLayerHead()})
            self.lm_head = stub_head()

    nested = _NestedHeadDraft()
    matched_vcfg = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: 1024),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                get_vocab_size=lambda: 1024,
                hf_config=SimpleNamespace(draft_vocab_size=None),
            )
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(vllm_config_mod, "get_current_vllm_config_or_none", lambda: matched_vcfg)
        mp.setattr(vllm_backends, "model_tag", "eagle_head")
        gd._verify_draft_runtime_completeness(
            nested, {"model.layers.0.norm"}, gguf_path="/tmp/mtp.gguf"
        )
        for tag in ("dflash_head", "dspark_head"):
            mp.setattr(vllm_backends, "model_tag", tag)
            with pytest.raises(RuntimeError, match="model.layers.0.shared_head.head.weight"):
                gd._verify_draft_runtime_completeness(
                    nested, {"model.layers.0.norm"}, gguf_path="/tmp/draft.gguf"
                )

    class _RootEmbedDraft(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = stub_embed()

    with monkeypatch.context() as mp:
        mp.setattr(vllm_backends, "model_tag", "eagle_head")
        with pytest.raises(RuntimeError, match="embed_tokens.weight"):
            gd._verify_draft_runtime_completeness(
                _RootEmbedDraft(), set(), gguf_path="/tmp/root.gguf"
            )


def test_direct_gguf_draft_dspark_markov_w2_and_vocab_size_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DSpark keeps markov_w1/markov_w2 required, requires positive vocab-size evidence, and
    scopes input/output vocab-size guards strictly to dspark_head."""
    import vllm.config as vllm_config_mod
    from vllm.compilation import backends as vllm_backends

    from ora_vllm.plugin import gguf_direct as gd

    stub_embed, stub_head = _make_stub_vocab_classes()

    class _DSparkDraft(torch.nn.Module):
        has_own_embed_tokens = False
        has_own_lm_head = False

        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = stub_embed()
            self.lm_head = stub_head()
            self.markov_head = torch.nn.Module()
            self.markov_head.markov_w1 = stub_embed()
            self.markov_head.markov_w2 = stub_head()

    def _vcfg(target_v: int, draft_v: int, draft_out_v: int | None = None) -> Any:
        return SimpleNamespace(
            model_config=SimpleNamespace(get_vocab_size=lambda: target_v),
            speculative_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(
                    get_vocab_size=lambda: draft_v,
                    hf_config=SimpleNamespace(draft_vocab_size=draft_out_v),
                )
            ),
        )

    dspark = _DSparkDraft()
    markov_only = {"markov_head.markov_w1.weight", "markov_head.markov_w2.weight"}
    with monkeypatch.context() as mp:
        mp.setattr(vllm_backends, "model_tag", "dspark_head")

        # Missing VllmConfig fails closed on dspark_head (no unverified vocab exemption).
        mp.setattr(vllm_config_mod, "get_current_vllm_config_or_none", lambda: None)
        with pytest.raises(RuntimeError, match="lm_head.weight|model.embed_tokens.weight"):
            gd._verify_draft_runtime_completeness(dspark, markov_only, gguf_path="/tmp/dspark.gguf")

        # Matched vocab sizes allow sharing embed_tokens & lm_head, but markov_w2 stays required.
        mp.setattr(vllm_config_mod, "get_current_vllm_config_or_none", lambda: _vcfg(1024, 1024))
        with pytest.raises(RuntimeError, match="markov_head.markov_w2.weight"):
            gd._verify_draft_runtime_completeness(
                dspark, {"markov_head.markov_w1.weight"}, gguf_path="/tmp/dspark.gguf"
            )
        gd._verify_draft_runtime_completeness(dspark, markov_only, gguf_path="/tmp/dspark.gguf")

        # Larger draft input vocab blocks embed_tokens sharing on dspark_head.
        mp.setattr(vllm_config_mod, "get_current_vllm_config_or_none", lambda: _vcfg(1024, 2048, 1024))
        with pytest.raises(RuntimeError, match="model.embed_tokens.weight"):
            gd._verify_draft_runtime_completeness(dspark, markov_only, gguf_path="/tmp/dspark.gguf")
        gd._verify_draft_runtime_completeness(
            dspark, markov_only | {"model.embed_tokens.weight"}, gguf_path="/tmp/dspark.gguf"
        )

        # Trimmed draft output vocab blocks lm_head sharing on dspark_head.
        mp.setattr(vllm_config_mod, "get_current_vllm_config_or_none", lambda: _vcfg(1024, 1024, 256))
        with pytest.raises(RuntimeError, match="lm_head.weight"):
            gd._verify_draft_runtime_completeness(dspark, markov_only, gguf_path="/tmp/dspark.gguf")
        gd._verify_draft_runtime_completeness(
            dspark, markov_only | {"lm_head.weight"}, gguf_path="/tmp/dspark.gguf"
        )

        # Vocab-size guards do NOT leak onto eagle_head or dflash_head.
        for tag in ("eagle_head", "dflash_head"):
            mp.setattr(vllm_backends, "model_tag", tag)
            gd._verify_draft_runtime_completeness(dspark, markov_only, gguf_path="/tmp/other.gguf")


def test_direct_gguf_draft_completeness_handles_aliased_modules_and_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Aliased modules/parameters are judged per slot and matched by parameter identity."""
    from vllm.compilation import backends as vllm_backends

    from ora_vllm.plugin import gguf_direct as gd

    # 1. Negative: owned lm_head sharing the exact same nn.Module as shared model.embed_tokens.
    class _AliasedModuleDraft(torch.nn.Module):
        has_own_embed_tokens = False
        has_own_lm_head = True

        def __init__(self) -> None:
            super().__init__()
            shared_mod = torch.nn.Linear(2, 2, bias=False)
            self.model = torch.nn.Module()
            self.model.embed_tokens = shared_mod
            self.lm_head = shared_mod

    with monkeypatch.context() as mp:
        mp.setattr(vllm_backends, "model_tag", "eagle_head")
        aliased_mod = _AliasedModuleDraft()
        with pytest.raises(RuntimeError, match="lm_head.weight"):
            gd._verify_draft_runtime_completeness(aliased_mod, set(), gguf_path="/tmp/alias_mod.gguf")
        gd._verify_draft_runtime_completeness(
            aliased_mod, {"lm_head.weight"}, gguf_path="/tmp/alias_mod.gguf"
        )

    # 2. Negative: owned lm_head sharing a Parameter object with shared model.embed_tokens.
    class _AliasedParamMixedDraft(torch.nn.Module):
        has_own_embed_tokens = False
        has_own_lm_head = True

        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Linear(2, 2, bias=False)
            self.lm_head = torch.nn.Linear(2, 2, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight

    with monkeypatch.context() as mp:
        mp.setattr(vllm_backends, "model_tag", "eagle_head")
        aliased_p = _AliasedParamMixedDraft()
        with pytest.raises(RuntimeError, match="lm_head.weight"):
            gd._verify_draft_runtime_completeness(aliased_p, set(), gguf_path="/tmp/alias_p.gguf")

    # 3. Positive: tied owned vocab (standalone AR) reported under the second alias ("lm_head.weight").
    class _TiedOwnedARDraft(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Linear(2, 2, bias=False)
            self.lm_head = torch.nn.Linear(2, 2, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight

    with monkeypatch.context() as mp:
        mp.setattr(vllm_backends, "model_tag", "draft_model")
        tied_ar = _TiedOwnedARDraft()
        gd._verify_draft_runtime_completeness(
            tied_ar, {"lm_head.weight"}, gguf_path="/tmp/tied_ar.gguf"
        )
        gd._verify_draft_runtime_completeness(
            tied_ar, {"model.embed_tokens.weight"}, gguf_path="/tmp/tied_ar.gguf"
        )


def test_gguf_config_parser_bidirectional_tie_word_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OraGGUFConfigParser syncs tie_word_embeddings in both directions (object & dict text_config)
    and leaves draft-only archives untagged."""
    import vllm.transformers_utils.config as vllm_cfg_mod
    from transformers import PreTrainedConfig, Qwen3Config

    from ora_vllm.plugin import gguf_direct as gd

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text("{}", encoding="utf-8")
    gguf_file = tmp_path / "model.gguf"
    gguf_file.write_bytes(b"GGUF")
    monkeypatch.setenv("ORA_GGUF_BASE_MODEL", str(base_dir))

    parser = gd.OraGGUFConfigParser()
    for has_output_weight, base_tied, expected_tied in (
        (False, False, True),
        (True, True, False),
    ):
        fake_prep = SimpleNamespace(
            base_dir=base_dir,
            base_config={"text_config": {"model_type": "qwen3", "tie_word_embeddings": base_tied}},
            archive=SimpleNamespace(
                tensors={"output.weight": object()} if has_output_weight else {},
                shards=(),
                has_output_weight=has_output_weight,
            ),
            layout=SimpleNamespace(is_draft_only=False),
            quantized_layers={},
            gguf_embeddings={},
            plans={},
        )
        monkeypatch.setattr(gd, "prepare_gguf_stream", lambda *_a, _p=fake_prep, **_kw: _p)

        # 1. Nested PreTrainedConfig object text_config (real multimodal config shape).
        monkeypatch.setattr(
            vllm_cfg_mod,
            "get_config",
            lambda *_a, _bt=base_tied, **_kw: PreTrainedConfig(
                tie_word_embeddings=_bt,
                text_config=Qwen3Config(tie_word_embeddings=_bt),
            ),
        )
        _cfg_dict, hf_cfg_obj = parser.parse(gguf_file, trust_remote_code=False)
        assert hf_cfg_obj.tie_word_embeddings is expected_tied
        assert hf_cfg_obj.text_config.tie_word_embeddings is expected_tied
        assert hf_cfg_obj._ora_gguf_tie_word_embeddings is expected_tied
        assert hf_cfg_obj.text_config._ora_gguf_tie_word_embeddings is expected_tied

        # 2. Dict text_config fallback stays synchronized without crashing.
        monkeypatch.setattr(
            vllm_cfg_mod,
            "get_config",
            lambda *_a, _bt=base_tied, **_kw: PreTrainedConfig(
                tie_word_embeddings=_bt,
                text_config={"model_type": "qwen3", "tie_word_embeddings": _bt},
            ),
        )
        _cfg_dict, hf_cfg_dict = parser.parse(gguf_file, trust_remote_code=False)
        assert hf_cfg_dict.tie_word_embeddings is expected_tied
        assert hf_cfg_dict.text_config["tie_word_embeddings"] is expected_tied
        assert hf_cfg_dict._ora_gguf_tie_word_embeddings is expected_tied

    # 3. Draft-only archive does NOT stash _ora_gguf_tie_word_embeddings or mutate tying.
    draft_only_prep = SimpleNamespace(
        base_dir=base_dir,
        base_config={"tie_word_embeddings": False},
        archive=SimpleNamespace(tensors={}, shards=(), has_output_weight=False),
        layout=SimpleNamespace(is_draft_only=True),
        quantized_layers={},
        gguf_embeddings={},
        plans={},
    )
    monkeypatch.setattr(gd, "prepare_gguf_stream", lambda *_a, **_kw: draft_only_prep)
    monkeypatch.setattr(
        vllm_cfg_mod, "get_config", lambda *_a, **_kw: Qwen3Config(tie_word_embeddings=False)
    )
    _cfg_dict, hf_cfg_draft = parser.parse(gguf_file, trust_remote_code=False)
    assert hf_cfg_draft.tie_word_embeddings is False
    assert not hasattr(hf_cfg_draft, "_ora_gguf_tie_word_embeddings")


def test_gguf_tying_bidirectional_sync_across_root_and_text_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_model() enforces stashed GGUF tying for targets & GGUF drafts, while preserving
    delegated non-GGUF drafters and untagged draft-only configs."""
    from transformers import PreTrainedConfig, Qwen3Config
    from vllm.config import VllmConfig
    from vllm.config.load import LoadConfig

    from ora_vllm.plugin import gguf_direct as gd

    def capture_tying(
        _self, vllm_config, model_config, prefix=""
    ) -> tuple[bool, bool, bool]:
        hf_cfg = model_config.hf_config
        tc = getattr(hf_cfg, "text_config", None)
        if isinstance(tc, dict):
            tc_tied = bool(tc["tie_word_embeddings"])
        elif tc is not None:
            tc_tied = bool(tc.tie_word_embeddings)
        else:
            tc_tied = bool(hf_cfg.get_text_config().tie_word_embeddings)
        return (
            bool(hf_cfg.tie_word_embeddings),
            tc_tied,
            bool(getattr(model_config, "word_embeddings_untied_by_checkpoint", False)),
        )

    monkeypatch.setattr(gd.BaseModelLoader, "create_model", capture_tying)
    monkeypatch.setattr(VllmConfig, "get_quantization_config", staticmethod(lambda _mc, _lc: None))
    loader = gd.OraGGUFModelLoader(LoadConfig(load_format="ora_gguf"))

    # 1. Tied GGUF target overrides vLLM's untying from base HF repo (nested object text_config).
    tied_target_cfg = PreTrainedConfig(
        tie_word_embeddings=False,
        text_config=Qwen3Config(tie_word_embeddings=False),
    )
    tied_target_cfg._ora_gguf_tie_word_embeddings = True
    tied_target_mc = SimpleNamespace(
        runner="generate",
        model="Qwen/Qwen3-0.6B",
        hf_config=tied_target_cfg,
        word_embeddings_untied_by_checkpoint=True,
    )
    assert loader.create_model(vllm_config=None, model_config=tied_target_mc) == (
        True,
        True,
        False,
    )

    # 2. Untied GGUF target (has output.weight) overrides a tied base HF config (including dict text_config).
    untied_dict_cfg = PreTrainedConfig(
        tie_word_embeddings=True,
        text_config={"model_type": "qwen3", "tie_word_embeddings": True},
    )
    untied_dict_cfg._ora_gguf_tie_word_embeddings = False
    untied_dict_mc = SimpleNamespace(
        runner="generate",
        model="org/multimodal-model",
        hf_config=untied_dict_cfg,
        word_embeddings_untied_by_checkpoint=False,
    )
    assert loader.create_model(vllm_config=None, model_config=untied_dict_mc) == (
        False,
        False,
        False,
    )

    # 3. Direct .gguf standalone drafter restores tied embeddings before the draft branch returns.
    gguf_draft_cfg = Qwen3Config(tie_word_embeddings=False)
    gguf_draft_cfg._ora_gguf_path = "/tmp/qwen3_06b.gguf"
    gguf_draft_cfg._ora_gguf_tie_word_embeddings = True
    gguf_draft_mc = SimpleNamespace(
        runner="draft",
        model="Qwen/Qwen3-0.6B",
        hf_config=gguf_draft_cfg,
        word_embeddings_untied_by_checkpoint=True,
    )
    assert loader.create_model(
        vllm_config=SimpleNamespace(quant_config=None), model_config=gguf_draft_mc
    ) == (True, True, False)

    # 4. Draft-only GGUF config without _ora_gguf_tie_word_embeddings is not forcibly tied.
    draft_only_cfg = Qwen3Config(tie_word_embeddings=False)
    draft_only_cfg._ora_gguf_path = "/tmp/mtp_only.gguf"
    draft_only_mc = SimpleNamespace(
        runner="draft",
        model="org/mtp-only",
        hf_config=draft_only_cfg,
        word_embeddings_untied_by_checkpoint=True,
    )
    assert loader.create_model(
        vllm_config=SimpleNamespace(quant_config=None), model_config=draft_only_mc
    ) == (False, False, True)

    # 5. Delegated non-GGUF safetensors drafter keeps vLLM's untied lm_head intact.
    non_gguf_draft_mc = SimpleNamespace(
        runner="draft",
        model="Qwen/Qwen3-0.6B",
        hf_config=Qwen3Config(tie_word_embeddings=False),
        word_embeddings_untied_by_checkpoint=True,
    )
    assert loader.create_model(vllm_config=None, model_config=non_gguf_draft_mc) == (
        False,
        False,
        True,
    )


def test_direct_gguf_base_weight_completeness_handles_tuple_groups_shards_pp_and_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Base-weight completeness checks nested tuple groups, stacked shards, PP stages, and None."""
    from vllm.distributed import parallel_state as ps
    from vllm.model_executor.layers.linear import QKVParallelLinear

    from ora_vllm.plugin import gguf_direct as gd
    from ora_vllm.plugin.gguf_pack.arch.deepseek_v41 import _DeepseekV41Layout
    from ora_vllm.plugin.gguf_pack.arch.muse_glimmer import _MuseGlimmerLayout
    from ora_vllm.plugin.gguf_pack.arch.nemochonk import _NemochonkLayout

    monkeypatch.setattr(ps, "_TP", SimpleNamespace(rank_in_group=0, world_size=1))

    # Layout prefix contracts: Muse bare vision_encoder, DeepSeek tuple groups, NemoChonk mm_embeddings.
    assert "vision_encoder." in _MuseGlimmerLayout.copy_base_prefixes
    assert "vision_encoder." in _MuseGlimmerLayout.required_base_weight_groups[0]
    assert all(isinstance(g, tuple) for g in _DeepseekV41Layout.required_base_weight_groups)
    assert "mm_embeddings.patch_merger." in _NemochonkLayout.copy_base_prefixes
    assert "mm_embeddings.pre_mm_projector_norm." in _NemochonkLayout.copy_base_prefixes

    class _VisionModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wrapper = torch.nn.Module()
            self.wrapper.vision_encoder = torch.nn.Module()
            self.wrapper.vision_encoder.conv1_linear = torch.nn.Linear(2, 2, bias=False)
            self.wrapper.vision_encoder.qkv_proj = QKVParallelLinear(
                8, 4, 2, bias=True, params_dtype=torch.bfloat16, disable_tp=True
            )
            self.wrapper.vision_encoder.positional_embedding_vlm = torch.nn.Parameter(
                torch.zeros(2, 2), requires_grad=False
            )
            self.vision_adapter = torch.nn.Linear(2, 2, bias=False)
            self.vision_projection = torch.nn.Linear(2, 2, bias=False)
            self.lm_body = torch.nn.Linear(2, 2, bias=False)

    muse_layout = SimpleNamespace(
        copy_base_prefixes=_MuseGlimmerLayout.copy_base_prefixes,
        required_base_weight_groups=_MuseGlimmerLayout.required_base_weight_groups,
    )
    model = _VisionModel()
    qkv = model.wrapper.vision_encoder.qkv_proj
    all_vision_loaded = {
        "wrapper.vision_encoder.conv1_linear.weight",
        "wrapper.vision_encoder.qkv_proj.weight",
        "wrapper.vision_encoder.qkv_proj.bias",
        "wrapper.vision_encoder.positional_embedding_vlm",
        "vision_adapter.weight",
        "vision_projection.weight",
    }

    # 1. Complete load with all stacked weight & bias shards passes.
    for sid in ("q", "k", "v"):
        qkv.weight.weight_loader(qkv.weight, torch.ones(8, 8, dtype=torch.bfloat16), sid)
        qkv.bias.weight_loader(qkv.bias, torch.ones(8, dtype=torch.bfloat16), sid)
    gd._verify_base_weight_completeness(model, all_vision_loaded, layout=muse_layout)

    # 2. Missing an entire materialized required group fails loudly.
    with pytest.raises(RuntimeError, match="required non-LM weight groups"):
        gd._verify_base_weight_completeness(
            model, all_vision_loaded - {"vision_projection.weight"}, layout=muse_layout
        )

    # 3. Missing one non-stacked vision parameter fails loudly.
    with pytest.raises(RuntimeError, match="positional_embedding_vlm"):
        gd._verify_base_weight_completeness(
            model,
            all_vision_loaded - {"wrapper.vision_encoder.positional_embedding_vlm"},
            layout=muse_layout,
        )

    # 4. Partially loaded fused qkv_proj weight (q+k loaded, v missing) fails even when in `loaded`.
    for sid in ("q", "k"):
        qkv.weight.weight_loader(qkv.weight, torch.ones(8, 8, dtype=torch.bfloat16), sid)
    with pytest.raises(RuntimeError, match=r"qkv_proj\.weight\.v"):
        gd._verify_base_weight_completeness(model, all_vision_loaded, layout=muse_layout)

    # 5. Partially loaded fused qkv_proj bias (all weights loaded, v bias missing) fails loudly.
    for sid in ("q", "k", "v"):
        qkv.weight.weight_loader(qkv.weight, torch.ones(8, 8, dtype=torch.bfloat16), sid)
    for sid in ("q", "k"):
        qkv.bias.weight_loader(qkv.bias, torch.ones(8, dtype=torch.bfloat16), sid)
    with pytest.raises(RuntimeError, match=r"qkv_proj\.bias\.v"):
        gd._verify_base_weight_completeness(model, all_vision_loaded, layout=muse_layout)

    # 6. Pipeline-parallel rank > 0 with stubbed/unmaterialized vision tower passes cleanly.
    class _LaterStageModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_encoder = torch.nn.Module()  # 0 materialized parameters
            self.lm_body = torch.nn.Linear(2, 2, bias=False)

    gd._verify_base_weight_completeness(_LaterStageModel(), set(), layout=muse_layout)

    # 7. Layout with materialized required groups returning None fails explicitly with "returned None".
    with pytest.raises(RuntimeError, match="returned None"):
        gd._verify_base_weight_completeness(model, None, layout=muse_layout)

    # 8. NemoChonk / Pixtral (no required_base_weight_groups, stock load_weights returns None):
    # complete stacked shards + all base tensors streamed pass; partial QKV shard or missing streamed base fail.
    nemo_layout = SimpleNamespace(
        copy_base_prefixes=_NemochonkLayout.copy_base_prefixes,
        required_base_weight_groups=(),
    )
    base_names = {"vision_encoder.qkv_proj.weight", "vision_language_adapter.w_in.weight"}
    for sid in ("q", "k", "v"):
        qkv.weight.weight_loader(qkv.weight, torch.ones(8, 8, dtype=torch.bfloat16), sid)
        qkv.bias.weight_loader(qkv.bias, torch.ones(8, dtype=torch.bfloat16), sid)
    gd._verify_base_weight_completeness(
        model, None, layout=nemo_layout, yielded_names=set(base_names), base_weight_names=base_names
    )

    for sid in ("q", "k"):
        qkv.weight.weight_loader(qkv.weight, torch.ones(8, 8, dtype=torch.bfloat16), sid)
    with pytest.raises(RuntimeError, match=r"qkv_proj\.weight\.v"):
        gd._verify_base_weight_completeness(
            model, None, layout=nemo_layout, yielded_names=set(base_names), base_weight_names=base_names
        )

    # Omitting even 1 of N base tensors from yielded_names fails when load_weights returns None.
    with pytest.raises(RuntimeError, match="did not stream 1 base non-LM tensor"):
        gd._verify_base_weight_completeness(
            model,
            None,
            layout=nemo_layout,
            yielded_names={"vision_encoder.qkv_proj.weight"},
            base_weight_names=base_names,
        )

    # 9. Non-vision alias preceding a vision alias must NOT prematurely drain stacked shard records.
    class _AliasedVisionModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            shared_qkv = QKVParallelLinear(
                8, 4, 2, bias=False, params_dtype=torch.bfloat16, disable_tp=True
            )
            self.aaa_text_alias = shared_qkv
            self.vision_encoder = torch.nn.Module()
            self.vision_encoder.qkv_proj = shared_qkv

    aliased_model = _AliasedVisionModel()
    for sid in ("q", "k"):
        aliased_model.vision_encoder.qkv_proj.weight.weight_loader(
            aliased_model.vision_encoder.qkv_proj.weight,
            torch.ones(8, 8, dtype=torch.bfloat16),
            sid,
        )
    with pytest.raises(RuntimeError, match=r"vision_encoder\.qkv_proj\.weight\.v"):
        gd._verify_base_weight_completeness(
            aliased_model,
            {"vision_encoder.qkv_proj.weight"},
            layout=nemo_layout,
        )
