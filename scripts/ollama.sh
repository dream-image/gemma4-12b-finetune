#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
models_root="${MODELS_ROOT:-/Users/hanyuye/models}"
variant="${1:-q4}"
prompt_template="${OLLAMA_TEMPLATE:-gemma4}"

first_existing() {
  for path in "$@"; do
    if [ -f "$path" ]; then
      printf '%s\n' "$path"
      return 0
    fi
  done
  return 1
}

case "$variant" in
  q8|q8_0|ft-q8|finetuned-q8)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-toolcall-r16:q8_0}"
    candidate_files=(
      "$root_dir/gguf/gemma4-e2b-toolcall-r16-q8_0.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16/gemma4-e2b-toolcall-r16-q8_0.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16-q8_0.gguf"
    )
    model_file="${OLLAMA_MODEL_FILE:-$(first_existing "${candidate_files[@]}" || true)}"
    ;;
  q5|q5_k_m|ft-q5|finetuned-q5)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-toolcall-r16:q5_k_m}"
    candidate_files=(
      "$root_dir/gguf/gemma4-e2b-toolcall-r16-q5_k_m.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16/gemma4-e2b-toolcall-r16-q5_k_m.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16-q5_k_m.gguf"
    )
    model_file="${OLLAMA_MODEL_FILE:-$(first_existing "${candidate_files[@]}" || true)}"
    ;;
  q4|ft-q4|finetuned-q4)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-toolcall-r16:q4}"
    candidate_files=(
      "$root_dir/gguf/gemma4-e2b-toolcall-r16-q4_k_m.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16/gemma4-e2b-toolcall-r16-q4_k_m.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16-q4_k_m.gguf"
    )
    model_file="${OLLAMA_MODEL_FILE:-$(first_existing "${candidate_files[@]}" || true)}"
    ;;
  q4_k_m|ft-q4-k-m|finetuned-q4-k-m)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-toolcall-r16:q4_k_m}"
    candidate_files=(
      "$root_dir/gguf/gemma4-e2b-toolcall-r16-q4_k_m.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16/gemma4-e2b-toolcall-r16-q4_k_m.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16-q4_k_m.gguf"
    )
    model_file="${OLLAMA_MODEL_FILE:-$(first_existing "${candidate_files[@]}" || true)}"
    ;;
  q4_0|ft-q4-0|finetuned-q4-0)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-toolcall-r16:q4_0}"
    candidate_files=(
      "$root_dir/gguf/gemma4-e2b-toolcall-r16-q4_0.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16/gemma4-e2b-toolcall-r16-q4_0.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16-q4_0.gguf"
    )
    model_file="${OLLAMA_MODEL_FILE:-$(first_existing "${candidate_files[@]}" || true)}"
    ;;
  q3|q3_k_m|ft-q3|finetuned-q3)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-toolcall-r16:q3_k_m}"
    candidate_files=(
      "$root_dir/gguf/gemma4-e2b-toolcall-r16-q3_k_m.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16/gemma4-e2b-toolcall-r16-q3_k_m.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16-q3_k_m.gguf"
    )
    model_file="${OLLAMA_MODEL_FILE:-$(first_existing "${candidate_files[@]}" || true)}"
    ;;
  q3_k_s|ft-q3-k-s|finetuned-q3-k-s)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-toolcall-r16:q3_k_s}"
    candidate_files=(
      "$root_dir/gguf/gemma4-e2b-toolcall-r16-q3_k_s.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16/gemma4-e2b-toolcall-r16-q3_k_s.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16-q3_k_s.gguf"
    )
    model_file="${OLLAMA_MODEL_FILE:-$(first_existing "${candidate_files[@]}" || true)}"
    ;;
  q2|q2_k|ft-q2|finetuned-q2)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-toolcall-r16:q2_k}"
    candidate_files=(
      "$root_dir/gguf/gemma4-e2b-toolcall-r16-q2_k.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16/gemma4-e2b-toolcall-r16-q2_k.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16-q2_k.gguf"
    )
    model_file="${OLLAMA_MODEL_FILE:-$(first_existing "${candidate_files[@]}" || true)}"
    ;;
  iq2|iq2_m|ft-iq2|finetuned-iq2)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-toolcall-r16:iq2_m}"
    candidate_files=(
      "$root_dir/gguf/gemma4-e2b-toolcall-r16-iq2_m.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16/gemma4-e2b-toolcall-r16-iq2_m.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16-iq2_m.gguf"
    )
    model_file="${OLLAMA_MODEL_FILE:-$(first_existing "${candidate_files[@]}" || true)}"
    ;;
  iq4|iq4_xs|ft-iq4|finetuned-iq4)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-toolcall-r16:iq4_xs}"
    candidate_files=(
      "$root_dir/gguf/gemma4-e2b-toolcall-r16-iq4_xs.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16/gemma4-e2b-toolcall-r16-iq4_xs.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16-iq4_xs.gguf"
    )
    model_file="${OLLAMA_MODEL_FILE:-$(first_existing "${candidate_files[@]}" || true)}"
    ;;
  f16|ft-f16|finetuned-f16)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-toolcall-r16:f16}"
    candidate_files=(
      "$root_dir/gguf/gemma4-e2b-toolcall-r16-f16.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16/gemma4-e2b-toolcall-r16-f16.gguf"
      "$models_root/finetuned/gemma4-e2b-toolcall-r16-f16.gguf"
    )
    model_file="${OLLAMA_MODEL_FILE:-$(first_existing "${candidate_files[@]}" || true)}"
    ;;
  base-q4)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-it-base:q4_0}"
    model_file="$models_root/base/gemma-4-E2B_q4_0-it.gguf"
    candidate_files=("$model_file")
    ;;
  base-iq2)
    model_name="${OLLAMA_MODEL_NAME:-gemma4-e2b-it-base:iq2_m}"
    model_file="$models_root/base/gemma-4-E2B-it-UD-IQ2_M.gguf"
    candidate_files=("$model_file")
    ;;
  qwen|qwen-ft|qwen-finetuned)
    prompt_template="${OLLAMA_TEMPLATE:-qwen}"
    model_name="${OLLAMA_MODEL_NAME:-qwen-toolcall:latest}"
    candidate_files=(
      "$models_root/finetuned/qwen-toolcall.gguf"
      "$models_root/finetuned/qwen-toolcall-q5_k_m.gguf"
      "$models_root/finetuned/qwen-toolcall-q4_k_m.gguf"
    )
    model_file="${OLLAMA_MODEL_FILE:-$(first_existing "${candidate_files[@]}" || true)}"
    ;;
  *)
    echo "用法: $0 [f16|q8_0|q5_k_m|q4_k_m|q4_0|q3_k_m|q3_k_s|q2_k|iq2_m|iq4_xs|base-q4|base-iq2|qwen]" >&2
    exit 2
    ;;
esac

if ! command -v ollama >/dev/null; then
  echo "未找到 ollama，请先安装 Ollama。" >&2
  exit 1
fi

if [ -z "$model_file" ] || [ ! -f "$model_file" ]; then
  echo "未找到模型文件。已查找：" >&2
  printf '  %s\n' "${candidate_files[@]}" >&2
  echo "也可以用 OLLAMA_MODEL_FILE=/path/to/model.gguf 显式指定。" >&2
  exit 1
fi

safe_model_name="${model_name//[^A-Za-z0-9_.-]/_}"
out_dir="$root_dir/ollama/$variant/$safe_model_name"
modelfile="$out_dir/Modelfile"
mkdir -p "$out_dir"

if [ "$prompt_template" = "qwen" ]; then
  cat > "$modelfile" <<EOF
FROM $model_file
TEMPLATE "{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"
PARAMETER temperature 0
PARAMETER top_p 1
PARAMETER num_predict 256
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
EOF
else
  cat > "$modelfile" <<EOF
FROM $model_file
TEMPLATE "{{ if .System }}<|turn>system
{{ .System }}<turn|>
{{ end }}{{ range .Messages }}<|turn>{{ .Role }}
{{ .Content }}<turn|>
{{ end }}<|turn>model
"
PARAMETER temperature 0
PARAMETER top_p 1
PARAMETER num_predict 256
PARAMETER stop "<turn|>"
EOF
fi

echo "Creating Ollama model: $model_name"
echo "Using GGUF: $model_file"
echo "Using template: $prompt_template"
ollama create "$model_name" -f "$modelfile"
ollama show "$model_name"
