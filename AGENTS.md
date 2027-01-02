# AGENTS.md

`ora-vllm` is a third-party exact-wire GGUF and EXL3 CUDA kernel plugin for unmodified `vllm` and PyPI `humming-kernels`.

For serving, memory-offload sizing, autotuning, and troubleshooting procedures, read [.agents/skills/ora-vllm/SKILL.md](.agents/skills/ora-vllm/SKILL.md).

## Architecture Contracts

1. **No monkey-patching:** Do not patch, wrap, or mutate stock `vllm` or `humming-kernels` internals. Integrate only through `vllm.general_plugins`, `register_quantization_config`, `register_weight_loader_v2_supported_method`, `@register_oot`, `@register_config_parser`, `@register_model_loader`, and `VllmConfig.additional_config`. The sole narrow exception is `ora_vllm/plugin/compat/`, which may bind SM89-only compatibility fallbacks lazily inside GPU workers after verifying exact upstream signatures and confirming zero effect on SM90+.
2. **Strict kernel boundary:** `ora_vllm/kernels/` must never import `vllm` (enforced by `tests/cpu/test_no_vllm_import.py`).
3. **Single resident weight copy:** Store each exact-wire GGUF or EXL3 linear or MoE expert once in its lossless `exact_wire` layout (auxiliary `Q8_0` and `Q2_0` dense layers delegate to upstream `humming-kernels`). Only one bounded temporary weight scratch buffer (64 MiB max, plus at most 96 MiB temporary activation/output scratch) is allowed during large dense GGUF or EXL3 prefill (`ORA_PREFILL_SCRATCH=1`); decode and MoE stay zero-weight-workspace.
4. **Registered switches only:** Register every `ORA_*` environment variable in `ora_vllm/kernels/config/switches.py` with an explicit `visibility` (`public`, `transport`, or `internal`) and set `param_set=True` whenever it alters the traced `torch.compile` graph (`tests/cpu/test_hygiene.py` checks switch-lookup registration, direct `os.environ` allowlisting, and doc/CLI sync).
5. **CLI precedence:** In `ora-vllm serve`, explicit CLI flags override inherited `ORA_*` environment variables, which override defaults (including sibling config discovery). Never default an optional CLI flag to a concrete value that clobbers an inherited env var.
6. **Vendor ModelOpt passthrough:** Pure NVIDIA ModelOpt `FP8`, `NVFP4`, and `MIXED_PRECISION` checkpoints must pass through untouched to stock vLLM.

## Design Standards

- Organize modules by the hidden concern or owned resource, not by execution order.
- Parse external inputs into typed values (`@dataclass` / `NamedTuple`) at their boundary; share parsers only when callers have identical semantics.
- Use classes only for state that persists across operations (weight loaders, weighted collectors, manifest indices, `nn.Module` buffer owners); use plain functions for stateless transforms.
- Keep registered tensor buffers on the owning `nn.Module` so `state_dict` keys, rollback, UVA guards, and CUDA-graph addresses stay intact.
- Keep `ora_vllm/cli/` free of eager `torch` and `vllm` imports (enforced by `tests/cpu/test_cli.py`).
- Preserve registration timing, native C++ format-ID order, and hot-path allocation/sync contracts.
- Moving a test-patched module global requires keeping the lookup at the patched boundary or retargeting its tests (with positive and negative assertions) in the same PR.
- Treat large functions and deep closure nesting as review signals rather than rigid line-count quotas.

## Layout

- `ora_vllm/cli/` — `ora-vllm {pack,serve,tune}` CLI package (`__init__.py`, `pack.py`, `serve.py`, `tune.py`, `tune_discovery/`: `geometry.py`, `collector.py`, `gguf_contributors.py`, `exl3_contributors.py`).
- `examples/` — Runnable serving guides and helper scripts (`muse-glimmer-30b/`).
- `ora_vllm/kernels/` — Standalone CUDA kernels, format packers (`formats/`), exact-wire engines (`exact_wire/`: shared `common.py`, `kernels/`, `exl3_kernels/`, `moe/`, dense engines, `precompile.py`, `native.py`), C++20 launcher (`csrc/launcher/`), route predicates (`ops/routes.py`), switch registry (`config/switches.py`), and ABBA autotuner (`tune/`).
- `ora_vllm/plugin/` — vLLM plugin hooks: quantization configs (`quant_config.py`, `exl3_native/`), recipe parsing & mapper inversion (`recipe/`: `specs.py`, `vision.py`, `mapper.py`, `resolve.py`), runtime parameter & stacked-shard completeness (`completeness.py`), shared safetensors I/O (`safetensors_io.py`), dense linear (`linear.py`), padded EXL3 LM head (`lm_head.py`), segmented dispatch (`segments.py`), MoE (`moe/`, including `budget.py` and `draft_reserve.py`), pinned host UVA mapping and chunked packing (`uva.py`), embeddings/LM head (`embedding.py`), compile-cache keying (`compile_cache.py`), SM89 compatibility shims (`compat/`), direct GGUF streaming (`gguf_direct.py`, `gguf_pack/`: `reader.py`, `base_model.py`, `atomic_dir.py`, `writer.py`, `engram.py`, and per-architecture `gguf_pack/arch/`).
- `tests/cpu/` — Offline CPU tests split by domain (`test_formats.py`, `test_safetensors_io.py`, `test_gguf_pack.py`, `test_gguf_direct.py`, `test_gguf_mtp_pack.py`, `test_cli.py`, `test_dense_plugin.py`, `test_modelopt_passthrough.py`, `test_embeddings_and_lm_head.py`, `test_vision_and_mapper.py`, `test_moe_plugin.py`, `test_moe_tuning.py`, `test_mtp_quant_config.py`, `test_exl3_native.py`, `test_sm89_dsa_compat.py`, `test_hygiene.py`, `test_no_vllm_import.py`).
- `tests/gpu/` — CUDA correctness, autotuning, and plugin GPU tests split by domain (`test_dense_gguf_gpu.py`, `test_dense_exl3_gpu.py`, `test_embeddings_gpu.py`, `test_moe_gguf_gpu.py`, `test_moe_exl3_gpu.py`, `test_moe_uva_gpu.py`, `test_moe_tuning_gpu.py`, `test_mtp_gpu.py`, `test_exl3_native_gpu.py`, `test_sm89_dsa_gpu.py`).

## Verification Commands

Run these checks before opening a PR or pushing changes:

```bash
ruff check ora_vllm tests examples
uvx --from "bandit[toml]==1.9.4" bandit -c pyproject.toml -r ora_vllm --severity-level medium
CUDA_VISIBLE_DEVICES="" pytest tests/cpu -q
pytest tests/gpu -q
```

- When editing `ora_vllm/kernels/config/switches.py` or `ora_vllm/cli/`, update [README.md](README.md), [docs/environment-variables.md](docs/environment-variables.md), and [.agents/skills/ora-vllm/SKILL.md](.agents/skills/ora-vllm/SKILL.md) to match (`tests/cpu/test_hygiene.py` checks switch tables and `ora-vllm serve` CLI flags against the real parser and registry).
- Keep committed docs and PR descriptions factual and free of local machine paths or benchmark tables.
