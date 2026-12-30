# Muse-Glimmer-1.5-30B (IQ2_XS) with DFlash-2

Serve `Muse-Glimmer-1.5-30B` (`IQ2_XS` GGUF) with `ora-vllm` and a DFlash-2 drafter on a single 24 GB GPU, and measure single-user decode speed.

All commands run in this directory on Linux.

## What you need

- A 24 GB CUDA GPU (such as an RTX 4090) free of other workloads; the server uses about 17 GB of VRAM with the defaults below.
- NVIDIA driver `580.65.06` or newer.
- CUDA toolkit headers (`cuda.h`) and `g++` with C++20 support.
- Python 3.11+ (3.13 recommended) and about 15 GB of free disk space.

## 1. Install

Create a virtual environment and install `vllm`, `humming-kernels`, `huggingface-hub`, and `ora-vllm`:

```bash
python3 -m venv env && source env/bin/activate
pip install "vllm>=0.36.0" "humming-kernels>=0.1.19" huggingface-hub
pip install ora-vllm
```

## 2. Quick start with `serve.sh`

Download the models, tune the kernels once for your GPU, and start the server:

```bash
./serve.sh --download --tune
```

On later runs, start the server directly (saved tuning profiles in `~/.cache/ora-vllm/tuning/` load automatically):

```bash
./serve.sh
```

Useful script options:

- `./serve.sh --print-command` — print the resolved `ORA_*` environment and `vllm` command without starting the server.
- `./serve.sh --no-drafter` — serve without the DFlash-2 drafter.
- `./serve.sh --num-speculative-tokens 15` — increase draft length on larger-VRAM GPUs (default `7` fits the 8-token decode band on 24 GB cards).

## 3. Manual steps

If you prefer to run each step by hand instead of `serve.sh`:

1. Download the `IQ2_XS` GGUF model (10.2 GB), base config/tokenizer (no safetensors weights), and DFlash-2 drafter (1.7 GB):

   ```bash
   hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
     Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf \
     --revision d332e319c585a31e6fc90b5631b93f625c5537e7 \
     --local-dir models/muse

   hf download meta-models/Muse-Glimmer-1.5-30B \
     --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa \
     --exclude "*.safetensors" \
     --local-dir models/muse-base

   hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
     --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
     --local-dir models/drafter
   ```

2. Tune the kernels once per GPU while the GPU is idle (about 5 minutes):

   ```bash
   ora-vllm tune models/muse/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf \
     --base-model models/muse-base \
     --quick --budget 240
   ```

3. Start the server:

   ```bash
   ora-vllm serve models/muse/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf \
     --base-model models/muse-base \
     --language-model-only \
     --gguf-prefill-mode int8 \
     --max-model-len 20480 \
     --max-num-seqs 4 \
     --kv-cache-dtype fp8 \
     --kv-cache-memory-bytes 3G \
     --no-enable-prefix-caching \
     --reasoning-parser muse_glimmer \
     --attention-backend TRITON_ATTN \
     --speculative-config '{"method": "dflash", "model": "models/drafter", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic", "attention_backend": "TRITON_ATTN"}' \
     --host 127.0.0.1 --port 8000
   ```

The first start compiles kernels and takes several minutes. The server is ready when `Application startup complete` appears.

Verify two lines in the startup log:

- `TRITON_ATTN` appears on **both** `attention |` lines (one for the target model and one for the drafter).
- `Capturing dflash2 CUDA graphs` appears.

### Options that affect speed

| Option | Effect |
| :--- | :--- |
| `num_speculative_tokens: 7` | Verifies 8 tokens per step (1 target + 7 draft tokens) in the fast small-M decode band on 24 GB cards. |
| `draft_sample_method: probabilistic` | Accepts more draft tokens at `temperature=1.0`. |
| `TRITON_ATTN` set twice | Avoids eager drafter fallback and reduces VRAM usage; `--attention-backend` alone does not reach the drafter. |
| `--gguf-prefill-mode int8` | Speeds up prompt processing; omit it (or set `bf16`) for exact BF16 prefill. |

## 4. Measure decode speed

Open a second terminal in this directory and run a 3-prompt check (one prompt per category: code, math, prose):

```bash
python3 speed.py 3
```

Run the full 18-prompt measurement from [prompts.jsonl](prompts.jsonl):

```bash
python3 speed.py
```

`speed.py` uses the model card's sampling settings (`temperature=1.0`, `top_p=0.95`, `top_k=64`, `reasoning_effort="xhigh"`), excludes time to first token from the decode rate, and prints per-category speeds plus the harmonic mean across categories. Pass `--url http://127.0.0.1:PORT/v1` if you changed the server port.

## Troubleshooting

| Symptom | Cause |
| :--- | :--- |
| One `attention \|` line shows `FLASHINFER` | `attention_backend` is missing inside `--speculative-config`. |
| Speed stays around base single-token decode | The server started without `--speculative-config` (or with `--no-drafter`). |
| Lower acceptance rate at `temperature=1.0` | `draft_sample_method` is missing from `--speculative-config`. |
| Out of memory at startup | Another process occupies GPU VRAM; check `nvidia-smi` or lower `--kv-cache-memory-bytes`. |
