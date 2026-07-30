#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

models_root="${MODELS_ROOT:-/Users/hanyuye/models}"
source_gguf="${SOURCE_GGUF:-$models_root/finetuned/gemma4-e2b-toolcall-r16-f16.gguf}"
out_dir="${OUTPUT_DIR:-$models_root/finetuned}"
stem="${STEM:-gemma4-e2b-toolcall-r16}"
quant_type="${QUANT_TYPE:-IQ2_M}"
suffix="$(printf '%s' "$quant_type" | tr '[:upper:]' '[:lower:]')"
out_gguf="${OUT_GGUF:-$out_dir/$stem-$suffix.gguf}"
corpus="${IMATRIX_CORPUS:-$root_dir/calibration/gemma4-toolcall-imatrix.txt}"
imatrix="${IMATRIX_FILE:-$root_dir/calibration/$stem-imatrix.gguf}"
corpus_limit="${IMATRIX_CORPUS_LIMIT:-1200}"
chunks="${IMATRIX_CHUNKS:-128}"
ctx_size="${IMATRIX_CTX_SIZE:-1024}"
threads="${IMATRIX_THREADS:-8}"
ngl="${IMATRIX_GPU_LAYERS:-999}"
force="${FORCE:-0}"
create_ollama="${CREATE_OLLAMA:-1}"

imatrix_bin="${LLAMA_IMATRIX:-/Users/hanyuye/llama.cpp/build/bin/llama-imatrix}"
quantize_bin="${LLAMA_QUANTIZE:-/Users/hanyuye/llama.cpp/build/bin/llama-quantize}"

if [[ ! -f "$source_gguf" ]]; then
  echo "未找到源 F16 GGUF: $source_gguf" >&2
  exit 1
fi
if [[ ! -x "$imatrix_bin" ]]; then
  echo "未找到 llama-imatrix: $imatrix_bin" >&2
  exit 1
fi
if [[ ! -x "$quantize_bin" ]]; then
  echo "未找到 llama-quantize: $quantize_bin" >&2
  exit 1
fi

mkdir -p "$out_dir" "$(dirname "$corpus")" "$(dirname "$imatrix")"

if [[ ! -f "$corpus" || "$force" == "1" ]]; then
  UV_CACHE_DIR="${UV_CACHE_DIR:-/private/tmp/uv-cache}" uv run python scripts/build_imatrix_corpus.py \
    --input data/train.jsonl data/validation.jsonl \
    --output "$corpus" \
    --limit "$corpus_limit"
fi

if [[ ! -f "$imatrix" || "$force" == "1" ]]; then
  "$imatrix_bin" \
    -m "$source_gguf" \
    -f "$corpus" \
    -o "$imatrix" \
    --output-format gguf \
    --chunks "$chunks" \
    --ctx-size "$ctx_size" \
    --threads "$threads" \
    --gpu-layers "$ngl" \
    --parse-special \
    --no-ppl
fi

if [[ ! -f "$out_gguf" || "$force" == "1" ]]; then
  "$quantize_bin" \
    --imatrix "$imatrix" \
    "$source_gguf" \
    "$out_gguf" \
    "$quant_type" \
    "$threads"
fi

ls -lh "$out_gguf"

if [[ "$create_ollama" == "1" ]]; then
  OLLAMA_MODEL_NAME="$stem:$suffix" \
  OLLAMA_MODEL_FILE="$out_gguf" \
  bash scripts/ollama.sh "$suffix"
fi
