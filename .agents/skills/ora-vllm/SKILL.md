---
name: ora-vllm
description: Operate ora-vllm to serve, pack, tune, memory-size, and troubleshoot exact-wire GGUF and EXL3 checkpoints on stock vLLM. Use whenever launching or benchmarking ora-vllm endpoints, configuring MoE or embedding host-RAM offloading, running ABBA kernel autotuning, or diagnosing startup/route/VRAM issues.
---

# Operating `ora-vllm`

Use `ora-vllm serve` as the primary entry point. Prefer explicit CLI flags over raw `ORA_*` environment variables, and inspect the resolved command with `--print-command` before launching large or multi-GPU servers.

## 1. Identify the Checkpoint and Command

| Checkpoint type | Command | Notes |
| :--- | :--- | :--- |
| Raw `.gguf` file (single or first split shard) | `ora-vllm serve <model.gguf> --base-model <hf-dir-or-repo> [vllm args...]` | Streams directly into VRAM/UVA with zero intermediate safetensors on disk. Base resolution order: `--base-model`, then inherited `ORA_GGUF_BASE_MODEL`, then sibling `config.json` or `params.json`. |
| Packed ModelOpt GGUF, Ora/Humming EXL3 (`quant_method="ora"` or `"humming"`), or native ExLlamaV3 (`quant_method="exl3"`) directory | `ora-vllm serve <ckpt-dir> [vllm args...]` (or `vllm serve <ckpt-dir>`) | Uses `ora-vllm`'s registered `vllm.general_plugins` entry point automatically. Text-only `"ora"` checkpoints whose `config.json` still declares `vision_config` require `--language-model-only`. Native EXL3 reads `.trellis`/`.suh`/`.svh` and validates `.mul1`/`.mcg` markers directly using HF/vLLM-mapped tensor names (requires local `K % 256 == 0` and local `N % 128 == 0` after TP partitioning; MLA `kv_b_proj` must remain unquantized `.weight`; non-gated `CLAMPED_RELU2_NO_MUL` requires a vLLM build exposing `MoEActivation.CLAMPED_RELU2_NO_MUL`). |
| Pure vendor ModelOpt (`FP8`, `NVFP4`, `MIXED_PRECISION` without GGUF/Humming EXL3) | `vllm serve <ckpt-dir>` | Passes through unchanged to stock vLLM. |
| Pure ModelOpt EXL3 (no Humming metadata), quantized EXL3 `embed_tokens.trellis`, or legacy packed `.su`/`.sv` sign vectors | Not supported | Fails closed with an explicit error; requires `quant_method="humming"` metadata or standard `.suh`/`.svh` native EXL3 weights. |

### Architecture-Specific Rules

- **DeepSeek-V4.1 (`.gguf`):** `ora-vllm serve` automatically appends `--no-enable-extensible-kv-cache` on vLLM 0.36+ (required to avoid hybrid KV group overlap during warmup) and streams `per_layer_token_embd.weight` Engram tables directly to host RAM (`--engram-quant auto|fp8|mxfp4`, `--engram-path <file>` if not colocated). Do not run `ora-vllm pack` on Engram checkpoints; serve the raw `.gguf` directly.
- **Mistral 5 / NemoChonk (`.gguf`):** Requires a vLLM build exposing `Mistral5ForCausalLM` on supported SM89/SM90/SM120/SM121 GPUs (on SM89, `ora_vllm/plugin/compat/sm89_dsa.py` automatically supplies the Triton fallback for DeepGEMM's FP8 DSA MQA-logits kernels and requires `CUDA_HOME` for DeepGEMM's `get_num_sms()`; SM80/SM86 and SM10x/SM11x are unsupported). On 24 GB RTX 4090 GPUs, pair `--moe-vram-gb 13` (or lower for additional KV headroom) with `--host-embedding` (verified up to 8,192 context). Pass the native `params.json` directory or HF config directory as `--base-model`. Add `--language-model-only` if you do not need vision encoder weights (sets `ORA_GGUF_SKIP_BASE_WEIGHTS=1`; pass `--no-language-model-only` to override an inherited `1`).
- **Multimodal GGUF models (e.g. Muse):** Pass `--language-model-only` for text-only serving to avoid loading base vision safetensors.
- **Speculative decoding (MTP and DFlash-2):** Pass `--speculative-config` directly with `ora-vllm serve` for raw or packed targets paired with embedded MTP, standalone raw `.gguf` MTP (for example `{"method":"mtp","model":"/path/to/mtp.gguf","num_speculative_tokens":3}`), packed MTP (`ora-vllm pack mtp.gguf --base-model <base> -o <dir>`), or separate non-GGUF drafters such as DFlash-2. `ora-vllm serve` wires `ora_gguf` config and draft loader settings automatically when either model is a raw `.gguf`, and delegates non-GGUF drafters to stock vLLM. Requesting embedded MTP on a backbone-only `.gguf` fails fast; provide a standalone MTP checkpoint or a combined archive. On `load_format="auto"`, standalone quantized safetensors MTP works on stock vLLM classes calling `get_draft_quant_config()` (`Mistral5MTP`, `Qwen4ExpMTP`, `NemotronH`, `NemotronShortcut`, `BailingV3`, `Step3p5`, `Gemma4`). For DFlash-2, set `num_speculative_tokens <= block_size - 1` (for example, `15` for a `block_size=16` drafter). Note that DFlash-2 inherits the target's `--kv-cache-dtype` unless `kv_cache_dtype` is set inside `--speculative-config`, and `--attention-backend` configures only the target unless `attention_backend` is also set inside `--speculative-config`. On SM89 (RTX 4090) with `--kv-cache-dtype fp8`, default `FLASHINFER` runs the DFlash-2 drafter eagerly; to enable full CUDA graphs on the drafter while keeping FP8 target KV, set `"kv_cache_dtype": "bfloat16"` and `"attention_backend": "FLASH_ATTN"` inside `--speculative-config` (or `"attention_backend": "TRITON_ATTN"` to keep FP8 draft KV). When also enabling `"enable_adaptive_verification": true` on SM89 with FP8 target KV, pass `--attention-backend TRITON_ATTN` for the target (supports both FP8 KV and varlen full CUDA graphs on SM89).

## 2. Size Memory and Offloading

Check GPU VRAM (`nvidia-smi`) and available host RAM (`free -h`) before launching a checkpoint larger than one GPU:

1. **Fits completely in VRAM:** Launch without offload flags.
2. **MoE checkpoint exceeds VRAM (preferred):** Pass `--moe-vram-gb auto` (or an explicit per-rank GiB budget like `--moe-vram-gb 64`). `ora-vllm` packs full layers into VRAM first, splits at most one boundary layer by expert, and places overflow expert wires in transparent-hugepage (THP) host RAM via UVA while keeping small dscales in VRAM. With speculative MTP decoding, `--moe-vram-gb` is one combined target+draft cap that reserves draft MoE wire bytes first so sequential MTP steps stay GPU-resident without exceeding the cap.
3. **Full MoE offload to host RAM:** Pass `--moe-vram-gb 0` (strictly zero routed experts on GPU) or `--offload-experts` (pins all routed experts in host RAM unless paired with `--moe-hot-experts <profile.json>`, which keeps explicit hot experts on GPU). Never pass both `--offload-experts` and `--moe-vram-gb`.
4. **Large untied vocabulary table:** Add `--host-embedding` to pin untied `embed_tokens` in host RAM via UVA (0 B embedding weight VRAM when direct UVA host allocation succeeds; falls back to GPU otherwise). Use `--no-host-embedding` to override an inherited `ORA_HOST_EMBEDDING=1`.
5. **Host RAM safety:** `ora-vllm` checks `MemAvailable` before staging UVA MoE tensors and when `--engram-quant auto` selects `fp8` vs `mxfp4`. Forced `--engram-quant fp8` or `--engram-quant mxfp4` bypasses automatic Engram RAM sizing, so verify host RAM manually when forcing a quantization mode.

## 3. Choose Prefill Numerics (Only When Needed)

Defaults prioritize exactness:
- **Dense GGUF prefill:** Default `--gguf-prefill-mode bf16` (exact BF16 numerics). On half-rate FP32-accum consumer GeForce GPUs (such as RTX 4090 / SM89), `--gguf-prefill-mode int8` (or `auto`) uses Hadamard-rotated (`RHT_128 g128`) INT8 scratch prefill (or fused INT8 prefill for `MXFP4`) for faster long-prompt prefill; verify task quality/KL before making `int8` default for your workload.
- **Dense EXL3 prefill:** Default `--exl3-prefill-mode fp32_accum` (uses bounded `<= 64 MiB` weight panel + `<= 96 MiB` activation/output temporary FP16 scratch with exact FP32 accumulation at large `M >= 1024` on PyTorch >= 2.8 unless `ORA_PREFILL_SCRATCH=0`). On half-rate FP32-accum consumer GPUs, `--exl3-prefill-mode fp16_accum` (or `auto`) enables the FP16-accumulated prefill path (`M >= 128`). On full-rate GPUs (such as RTX PRO 6000 / H100 / A100), keep `fp32_accum`.

Never toggle internal diagnostic switches (`ORA_PREFILL_SCRATCH`, `ORA_LMHEAD`, `ORA_SEGMENT_CONCURRENCY`, `ORA_SEGMENT_CONCURRENCY_MAX_M`, `ORA_Q8_GEMV`) unless isolating a kernel bug.

## 4. Autotune for the Local GPU

Run CUDA-graphed ABBA quick tuning once per GPU model and checkpoint family:

```bash
# Packed checkpoint
ora-vllm tune /path/to/checkpoint --quick --budget 240 -o tuning.json

# Raw .gguf checkpoint
ora-vllm tune /path/to/model.gguf --base-model /path/to/hf-base-config --quick --budget 240 -o tuning.json
```

- If `-o` is omitted and `ORA_TUNING_USER_CACHE=1` (default), `ora-vllm tune` writes to `~/.cache/ora-vllm/tuning/sm<SM>_sms<NUM_SMS>_quick.json` and future `serve` runs auto-load the file matching that device's SM version and SM count.
- To pin a specific file, pass `--tuning-file tuning.json` (or `ORA_TUNING_FILE=tuning.json`).
- Keep the GPU idle while tuning so ABBA timing noise stays low.
- Re-tune when moving to a GPU with a different SM version or SM count (for example, do not copy an RTX PRO 6000 188-SM file to an RTX 5090 170-SM card).

## 5. Dry-Run, Launch, and Verify

1. Inspect the exact command first (credential flags such as `--api-key` and `--hf-token` are redacted in preview output):
   ```bash
   ora-vllm serve <model> [ora flags...] --print-command [vllm flags...]
   ```
2. Launch and inspect startup logs:
   - Watch for `ignoring unknown environment variable ORA_*` warnings (indicates a likely misspelled or unsupported `ora-vllm` switch).
   - `ora_vllm.*` `INFO` logs (registration, compile-cache keying, and per-layer `ora-vllm: <prefix> MoE placement: <gpu>/<total> experts in VRAM (...), <uva> in UVA (...)`) require Python `INFO` logging enabled on `ora_vllm` (stock vLLM configures only its own `vllm` logger by default).
   - Do not set `VLLM_DISABLE_COMPILE_CACHE=0` to bypass compile-cache protection when graph-key switches are non-default.
3. Run a greedy smoke request (`temperature=0`) to confirm valid tokens before starting a benchmark or serving traffic.

## 6. Stop Conditions and Troubleshooting

Stop and inspect before retrying if you hit any of these:
- **Unsupported GPU SM:** Supported GPUs are SM80, SM86, SM89, SM90, SM120, and SM121. SM10x/SM11x and `VLLM_BATCH_INVARIANT=1` fail fast on exact-wire routes.
- **Missing CUDA headers or C++20 compiler:** First launch JIT-builds the C++ launcher (`csrc/launcher/`). Ensure `g++`/`clang++` and `cuda.h` (`CUDA_HOME` or `nvidia-cuda-runtime` package) are present.
- **MoE with EP/DP/PCP > 1:** Exact-wire MoE (uniform and per-expert format buckets) requires `EP=1`, `DP=1`, and `PCP=1` (`TP >= 1` is supported).
- **IQ1 quantized embeddings in CUDA graph mode:** Pass `--enforce-eager` or use a checkpoint with `Q1_0`/`Q2_K`..`Q8_0`/`IQ2_*`/`IQ3_*`/`IQ4_*`/`MXFP4` embeddings.
- **Stale compiled graphs after code edits or pinned `cache_dir`:** If you edited plugin code without bumping `ora_vllm.__version__` (or pinned `compilation_config.cache_dir` with default switches), clear vLLM's compile cache or set `VLLM_DISABLE_COMPILE_CACHE=1`.
