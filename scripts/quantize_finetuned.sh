#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
models_root="${MODELS_ROOT:-/Users/hanyuye/models}"
quantize_bin="${LLAMA_QUANTIZE:-/Users/hanyuye/llama.cpp/build/bin/llama-quantize}"
src="${SOURCE_GGUF:-$models_root/finetuned/gemma4-e2b-toolcall-r16-f16.gguf}"
out_dir="${OUTPUT_DIR:-$models_root/finetuned}"
create_ollama="${CREATE_OLLAMA:-1}"
force="${FORCE:-0}"

if [ ! -x "$quantize_bin" ]; then
  echo "未找到可执行 llama-quantize: $quantize_bin" >&2
  echo "可用 LLAMA_QUANTIZE=/path/to/llama-quantize 指定。" >&2
  exit 1
fi

if [ ! -f "$src" ]; then
  echo "未找到源 F16 GGUF: $src" >&2
  echo "可用 SOURCE_GGUF=/path/to/f16.gguf 指定。" >&2
  exit 1
fi

mkdir -p "$out_dir"

if [ "$#" -gt 0 ]; then
  variants=("$@")
else
  variants=(q8_0 q5_k_m q4_0 q3_k_m)
fi

quant_type_for() {
  case "$1" in
    q8|q8_0) printf 'Q8_0' ;;
    q5|q5_k_m) printf 'Q5_K_M' ;;
    q4_0) printf 'Q4_0' ;;
    q4|q4_k_m) printf 'Q4_K_M' ;;
    q3|q3_k_m) printf 'Q3_K_M' ;;
    q3_k_s) printf 'Q3_K_S' ;;
    q2|q2_k) printf 'Q2_K' ;;
    *) echo "未知量化规格: $1" >&2; return 2 ;;
  esac
}

file_suffix_for() {
  case "$1" in
    q8|q8_0) printf 'q8_0' ;;
    q5|q5_k_m) printf 'q5_k_m' ;;
    q4_0) printf 'q4_0' ;;
    q4|q4_k_m) printf 'q4_k_m' ;;
    q3|q3_k_m) printf 'q3_k_m' ;;
    q3_k_s) printf 'q3_k_s' ;;
    q2|q2_k) printf 'q2_k' ;;
    *) echo "未知量化规格: $1" >&2; return 2 ;;
  esac
}

for variant in "${variants[@]}"; do
  quant_type="$(quant_type_for "$variant")"
  suffix="$(file_suffix_for "$variant")"
  out="$out_dir/gemma4-e2b-toolcall-r16-$suffix.gguf"

  if [ -f "$out" ] && [ "$force" != "1" ]; then
    echo "已存在，跳过量化: $out"
  else
    echo "量化 $quant_type"
    echo "  输入: $src"
    echo "  输出: $out"
    "$quantize_bin" "$src" "$out" "$quant_type"
  fi

  ls -lh "$out"

  if [ "$create_ollama" = "1" ]; then
    bash "$root_dir/scripts/ollama.sh" "$suffix"
  fi
done
