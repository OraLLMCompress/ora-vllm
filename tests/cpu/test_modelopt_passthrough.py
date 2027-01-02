"""CPU tests for pure vendor ModelOpt and upstream humming passthrough."""

from __future__ import annotations


def test_vendor_modelopt_fp8_and_nvfp4_passthrough() -> None:
    """Pure vendor ModelOpt FP8/NVFP4/MIXED_PRECISION checkpoints stay on stock vLLM."""
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptFp8Config,
        ModelOptMixedPrecisionConfig,
        ModelOptNvFp4Config,
    )

    from ora_vllm.plugin.quant_config import OraModelOptMixedConfig, _OraModelOptGgufRuntimeConfig
    from ora_vllm.plugin.register import register

    register()

    fp8_cfg = {"quant_method": "modelopt", "quantization": {"quant_algo": "FP8"}}
    assert ModelOptFp8Config.override_quantization_method(fp8_cfg, None) == "modelopt"
    assert OraModelOptMixedConfig.override_quantization_method(fp8_cfg, None) is None

    nvfp4_cfg = {"quant_method": "modelopt", "quantization": {"quant_algo": "NVFP4"}}
    assert ModelOptNvFp4Config.override_quantization_method(nvfp4_cfg, None) == "modelopt_fp4"
    assert OraModelOptMixedConfig.override_quantization_method(nvfp4_cfg, None) is None

    vendor_mixed = {
        "quant_method": "modelopt",
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"model.layers.0.self_attn.q_proj": {"quant_algo": "FP8"}},
        },
    }
    inst = OraModelOptMixedConfig.from_config(vendor_mixed)
    assert isinstance(inst, ModelOptMixedPrecisionConfig)

    # A quant_method="humming" EXL3 checkpoint that also declares gguf_embeddings must stay OraHummingConfig
    from ora_vllm.plugin.quant_config import OraHummingConfig

    humming_with_gguf_emb = {
        "quant_method": "humming",
        "gguf_embeddings": {"lm_head": {"ggml_type_name": "Q5_K", "shape": [248320, 2048]}},
        "dynamic": {},
    }
    h_inst = OraHummingConfig.from_config(humming_with_gguf_emb)
    assert type(h_inst) is OraHummingConfig and not isinstance(h_inst, _OraModelOptGgufRuntimeConfig)
    assert not isinstance(inst, _OraModelOptGgufRuntimeConfig)

    ora_mixed = {
        "quant_method": "modelopt",
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"model.layers.0.self_attn.q_proj": {"quant_algo": "IQ2_XS"}},
        },
    }
    from ora_vllm.plugin.quant_config import OraHummingConfig

    assert OraModelOptMixedConfig.override_quantization_method(ora_mixed, None) is None
    assert OraHummingConfig.override_quantization_method(ora_mixed, None) == "humming"
    ora_inst = OraHummingConfig.from_config(ora_mixed)
    assert isinstance(ora_inst, _OraModelOptGgufRuntimeConfig)
    assert ora_inst.get_name() == "humming"


def test_humming_passthrough_without_weights_mapper() -> None:
    """OraHummingConfig does not pre-populate hf_to_vllm_mapper=None before apply_vllm_mapper."""
    from ora_vllm.plugin.quant_config import OraHummingConfig

    cfg = OraHummingConfig(full_config={"quant_method": "humming", "weight_dtype": "uint4"})
    assert not hasattr(cfg, "hf_to_vllm_mapper")
