#!/usr/bin/env bash
# Serve Muse-Glimmer-1.5-30B (IQ2_XS GGUF) with ora-vllm and DFlash-2.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODELS_DIR="${MODELS_DIR:-$SCRIPT_DIR/models}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-20480}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-3G}"
PREFILL_MODE="${PREFILL_MODE:-int8}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-TRITON_ATTN}"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-7}"
TUNE_BUDGET="${TUNE_BUDGET:-240}"

GGUF_REPO="ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
GGUF_FILE="Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf"
GGUF_REV="d332e319c585a31e6fc90b5631b93f625c5537e7"

BASE_REPO="meta-models/Muse-Glimmer-1.5-30B"
BASE_REV="4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"

DRAFTER_REPO="meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
DRAFTER_REV="29586efd3008f8df8f0c6fd573ec283e3cd85e43"

DO_DOWNLOAD=0
DO_TUNE=0
USE_DRAFTER=1
PRINT_COMMAND=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: ./serve.sh [options] [-- extra vllm serve flags...]

Options:
  --download                      Download pinned GGUF, base config, and drafter via `hf`
  --tune                          Run `ora-vllm tune --quick` before serving
  --no-drafter                    Serve without the DFlash-2 speculative drafter
  --print-command                 Print the resolved command without starting the server
  --models-dir DIR                Directory holding models/{muse,muse-base,drafter}
  --host HOST                     Bind host (default: 127.0.0.1)
  --port PORT                     Bind port (default: 8000)
  --num-speculative-tokens N      DFlash-2 draft tokens (default: 7)
  --prefill-mode MODE             Dense GGUF prefill mode: int8, bf16, auto (default: int8)
  --kv-cache-memory-bytes SIZE    KV cache size, e.g. 3G (default: 3G)
  --max-model-len N               Maximum sequence length (default: 20480)
  -h, --help                      Show this help message
EOF
}

while (($# > 0)); do
  case "$1" in
    --download) DO_DOWNLOAD=1; shift ;;
    --tune) DO_TUNE=1; shift ;;
    --no-drafter) USE_DRAFTER=0; shift ;;
    --print-command) PRINT_COMMAND=1; shift ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --num-speculative-tokens) NUM_SPECULATIVE_TOKENS="$2"; shift 2 ;;
    --prefill-mode) PREFILL_MODE="$2"; shift 2 ;;
    --kv-cache-memory-bytes) KV_CACHE_MEMORY_BYTES="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) echo "Unknown option: $1 (pass extra vLLM flags after --)" >&2; exit 2 ;;
  esac
done

MUSE_DIR="$MODELS_DIR/muse"
GGUF_PATH="$MUSE_DIR/$GGUF_FILE"
BASE_DIR="$MODELS_DIR/muse-base"
DRAFTER_DIR="$MODELS_DIR/drafter"

if ((DO_DOWNLOAD)); then
  command -v hf >/dev/null 2>&1 || {
    echo "Error: 'hf' CLI not found. Install huggingface-hub first." >&2
    exit 1
  }
  hf download "$GGUF_REPO" "$GGUF_FILE" --revision "$GGUF_REV" --local-dir "$MUSE_DIR"
  hf download "$BASE_REPO" --revision "$BASE_REV" --exclude "*.safetensors" --local-dir "$BASE_DIR"
  if ((USE_DRAFTER)); then
    hf download "$DRAFTER_REPO" --revision "$DRAFTER_REV" --local-dir "$DRAFTER_DIR"
  fi
fi

if ((! PRINT_COMMAND)); then
  [[ -f "$GGUF_PATH" ]] || {
    echo "Error: missing GGUF file at $GGUF_PATH (run with --download first)" >&2
    exit 1
  }
  [[ -d "$BASE_DIR" ]] || {
    echo "Error: missing base config directory at $BASE_DIR (run with --download first)" >&2
    exit 1
  }
  if ((USE_DRAFTER)) && [[ ! -d "$DRAFTER_DIR" ]]; then
    echo "Error: missing drafter directory at $DRAFTER_DIR (run with --download or --no-drafter)" >&2
    exit 1
  fi
fi

if ((DO_TUNE)); then
  ora-vllm tune "$GGUF_PATH" \
    --base-model "$BASE_DIR" \
    --quick \
    --budget "$TUNE_BUDGET"
fi

CMD=(
  ora-vllm serve "$GGUF_PATH"
  --base-model "$BASE_DIR"
  --language-model-only
  --gguf-prefill-mode "$PREFILL_MODE"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --kv-cache-memory-bytes "$KV_CACHE_MEMORY_BYTES"
  --no-enable-prefix-caching
  --reasoning-parser muse_glimmer
  --attention-backend "$ATTENTION_BACKEND"
  --host "$HOST"
  --port "$PORT"
)

if ((USE_DRAFTER)); then
  if [[ ! "$NUM_SPECULATIVE_TOKENS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: --num-speculative-tokens must be a positive integer, got '$NUM_SPECULATIVE_TOKENS'" >&2
    exit 2
  fi
  SPEC_JSON="$(python3 -c '
import json, sys
print(json.dumps({
    "method": "dflash",
    "model": sys.argv[1],
    "num_speculative_tokens": int(sys.argv[2]),
    "draft_sample_method": "probabilistic",
    "attention_backend": sys.argv[3],
}, separators=(",", ":")))
' "$DRAFTER_DIR" "$NUM_SPECULATIVE_TOKENS" "$ATTENTION_BACKEND")"
  CMD+=(--speculative-config "$SPEC_JSON")
fi

if ((PRINT_COMMAND)); then
  CMD+=(--print-command)
fi

if ((${#EXTRA_ARGS[@]} > 0)); then
  CMD+=("${EXTRA_ARGS[@]}")
fi

exec "${CMD[@]}"
