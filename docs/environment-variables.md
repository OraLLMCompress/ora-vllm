# Environment Variables

Every switch uses the `ORA_` prefix and is registered in [ora_vllm/kernels/config/switches.py](../ora_vllm/kernels/config/switches.py).
Likely typos or unrecognized `ORA_*` plugin variables emit a warning at plugin registration (host variables such as `ORA_USER` and test variables `ORA_TEST_*` are ignored).

When you use `ora-vllm serve`, explicit CLI flags override inherited `ORA_*` environment variables, which override registered defaults.
Switches marked **Graph key** are included in `VllmConfig.additional_config["ora_param_set"]` alongside `ora_vllm.__version__` so vLLM's `torch.compile` cache stays warm without replaying stale graphs across switch or package changes.
Exception: if you manually pin `compilation_config.cache_dir` or set `compile_mm_encoder=True` while all graph-key switches stay at their defaults, vLLM bypasses hash keying without disabling the cache; clear that directory or set `VLLM_DISABLE_COMPILE_CACHE=1` after upgrading `ora-vllm`.

## Public Switches

Use `ora-vllm serve` CLI flags when available, or set these variables directly when calling stock `vllm serve`.

| Switch | CLI flag (`ora-vllm serve`) | Default | Graph key | Description |
| :--- | :--- | :--- | :--- | :--- |
| `ORA_PREFILL_MODE` | `--gguf-prefill-mode` | `bf16` | Yes | Dense GGUF large-M prefill numerics: exact `bf16`, rotated INT8 `int8`, or `auto` (`int8` on half-rate FP32-accum consumer GeForce GPUs, `bf16` elsewhere). |
| `ORA_EXL3_PREFILL_MODE` | `--exl3-prefill-mode` | `fp32_accum` | Yes | Dense EXL3 prefill accumulator: `fp32_accum`, `fp16_accum`, or `auto` (`fp16_accum` on half-rate FP32-accum consumer GeForce GPUs, `fp32_accum` elsewhere). Padded EXL3 `ParallelLMHead` (`lm_head_trellis`) always pins `fp32_accum` for logit accuracy. |
| `ORA_HOST_EMBEDDING` | `--host-embedding` / `--no-host-embedding` | `0` | Yes | Pin untied `embed_tokens` in host RAM via UVA (0 B embedding weight VRAM when direct UVA host allocation succeeds; falls back to GPU otherwise). |
| `ORA_MOE_VRAM_GB` | `--moe-vram-gb` | unset | No | Combined per-rank VRAM budget (`auto` or GiB float) for routed MoE expert wires across the target model and any speculative draft. When speculative drafting is active, reserves draft MoE wire bytes first so draft experts stay GPU-resident; `0` offloads both. Packs whole layers into VRAM first, splits at most one boundary layer by expert, and overflows remaining layers to THP UVA. Overrides `ORA_MOE_OFFLOAD` if both are set. |
| `ORA_MOE_OFFLOAD` | `--offload-experts` | `0` | No | Pin routed MoE expert wires directly in host RAM via UVA across target and speculative draft (separate dscales stay in VRAM). When paired with `ORA_MOE_HOT_EXPERTS`, explicit hot experts stay on GPU; `ORA_MOE_VRAM_GB=0` keeps zero experts on GPU. |
| `ORA_MOE_HOT_EXPERTS` | `--moe-hot-experts` | unset | No | Path to a JSON hot-expert profile prioritizing GPU-resident experts on split layers and under `ORA_MOE_OFFLOAD=1`. |
| `ORA_TUNING_FILE` | `--tuning-file` | unset | No | Path to an `ora-vllm tune` JSON artifact (raises `FileNotFoundError` if missing). |
| `ORA_TUNING_USER_CACHE` | — | `1` | No | Auto-load and write per-GPU user tuning cache under `<cache_root>/tuning/sm<SM>_sms<NUM_SMS>_quick.json` (isolated per SM version and SM count). |
| `ORA_CACHE_DIR` | — | unset | No | Override root cache directory (`<ORA_CACHE_DIR>/ora-vllm/{launcher,tuning,gguf_modelopt}`). Defaults to `$XDG_CACHE_HOME/ora-vllm` or `~/.cache/ora-vllm`. |
| `ORA_GGUF_ENGRAM_PATH` | `--engram-path` | unset | No | Path to a standalone GGUF Engram table (auto-discovered next to model shards when unset). |
| `ORA_ENGRAM_QUANT` | `--engram-quant` | `auto` | Yes | Host-table quantization (`auto`, `fp8`, or `mxfp4`) when streaming DeepSeek-V4.1 GGUF Engram tables. `auto` checks `MemAvailable` before selecting `fp8` vs `mxfp4`; forced `fp8` or `mxfp4` bypasses automatic RAM sizing. |

## Direct GGUF Transport and Packing Overrides

For raw `.gguf` inputs, `ora-vllm serve` automatically sets `ORA_GGUF_MODEL_PATH`, `ORA_GGUF_BASE_MODEL`, and (when `--language-model-only` or `--no-language-model-only` is passed) `ORA_GGUF_SKIP_BASE_WEIGHTS`. `ORA_GGUF_ROPE_LAYOUT` is set only when `--rope-layout` is passed, and `ORA_GGUF_CACHE_DIR` is an optional override for `resolve_or_pack_gguf`.

| Switch | CLI flag (`ora-vllm serve`) | Default | Graph key | Description |
| :--- | :--- | :--- | :--- | :--- |
| `ORA_GGUF_MODEL_PATH` | positional `model` | unset | No | Path to the raw `.gguf` file (or first split shard) when `--model` points to the HF base directory. |
| `ORA_GGUF_BASE_MODEL` | `--base-model` | unset | No | HF base config/tokenizer directory or repo ID for direct `.gguf` serving (required when `ORA_GGUF_MODEL_PATH` is set without a sibling `config.json`/`params.json`). |
| `ORA_GGUF_ROPE_LAYOUT` | `--rope-layout` | `auto` | No | Optional RoPE row layout override (`auto`, `interleaved`, or `neox`) for direct `.gguf` streaming. |
| `ORA_GGUF_SKIP_BASE_WEIGHTS` | forwarded via `--language-model-only` / `--no-language-model-only` | `0` | No | Skip scanning and loading non-LM base safetensors weights (for example vision encoders) during direct `.gguf` serving. |
| `ORA_GGUF_CACHE_DIR` | — | unset | No | Optional cache root override for `resolve_or_pack_gguf` (defaults to `<cache_root>/gguf_modelopt`; never set automatically by `ora-vllm serve`). |

## Internal Diagnostic Switches

Leave these at their defaults in production. They exist for kernel debugging, A/B isolation, and regression triage.

| Switch | Default | Graph key | Description |
| :--- | :--- | :--- | :--- |
| `ORA_PREFILL_SCRATCH` | `1` | Yes | Allow bounded temporary scratch (`<= 64 MiB` weight panel plus `<= 96 MiB` activation/output scratch) during large dense GGUF and EXL3 prefill. |
| `ORA_LMHEAD` | `1` | Yes | Serve untied quantized GGUF `lm_head` through exact-wire kernels instead of dequantizing. |
| `ORA_SEGMENT_CONCURRENCY` | `1` | No | Fork heterogeneous fused QKV / `gate_up` segments onto side CUDA streams at small M. |
| `ORA_SEGMENT_CONCURRENCY_MAX_M` | unset | No | Optional upper M bound for side-stream segment concurrency. |
| `ORA_Q8_GEMV` | `1` | No | Use wire-native `Q8_0` decode GEMV for `M <= 8` when static SMEM fits. |
