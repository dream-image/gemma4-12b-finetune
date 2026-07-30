#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

local_model="/Users/hanyuye/models/base/Qwen2.5-1.5B-Instruct"
if [[ -d "$local_model" ]]; then
  default_model="$local_model"
else
  default_model="Qwen/Qwen2.5-1.5B-Instruct"
fi
model="${STUDENT_MODEL_PATH:-$default_model}"
adapter_dir="${STUDENT_ADAPTER_DIR:-$root_dir/adapters/student-qwen2.5-1.5b-toolcall-r16/best}"
merged_dir="${STUDENT_MERGED_DIR:-$root_dir/merged/student-qwen2.5-1.5b-toolcall-r16}"
gguf_dir="${STUDENT_GGUF_DIR:-/Users/hanyuye/models/finetuned}"
stem="${STUDENT_STEM:-student-qwen2.5-1.5b-toolcall-r16}"
quantizer="${LLAMA_QUANTIZE:-/Users/hanyuye/llama.cpp/build/bin/llama-quantize}"

if [[ "$#" -gt 0 ]]; then
  quantizations=("$@")
else
  quantizations=(Q5_K_M Q4_K_M IQ4_XS)
fi

UV_CACHE_DIR="${UV_CACHE_DIR:-/private/tmp/uv-cache}" uv run python merge.py \
  --model "$model" \
  --adapter-dir "$adapter_dir" \
  --output-dir "$merged_dir"

mkdir -p "$gguf_dir"
UV_CACHE_DIR="${UV_CACHE_DIR:-/private/tmp/uv-cache}" uv run python convert_gguf.py \
  --model-dir "$merged_dir" \
  --output-dir "$gguf_dir" \
  --stem "$stem" \
  --outtype f16 \
  --quantization "${quantizations[0]}" \
  --skip-mmproj

f16="$gguf_dir/$stem-f16.gguf"
if [[ ! -x "$quantizer" ]]; then
  echo "未找到 llama-quantize: $quantizer" >&2
  exit 1
fi
if [[ ! -f "$f16" ]]; then
  echo "未找到 F16 GGUF: $f16" >&2
  exit 1
fi

for q in "${quantizations[@]}"; do
  suffix="$(printf '%s' "$q" | tr '[:upper:]' '[:lower:]')"
  out="$gguf_dir/$stem-$suffix.gguf"
  if [[ ! -f "$out" ]]; then
    "$quantizer" "$f16" "$out" "$q"
  fi
  OLLAMA_MODEL_NAME="$stem:$suffix" \
  OLLAMA_MODEL_FILE="$out" \
  OLLAMA_TEMPLATE=qwen \
  bash scripts/ollama.sh qwen
done
