#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
artifact_root="${GEMINI_DATA_OUT:-$root_dir}"
model_name="gemma4-12b-finetuned:f16"
old_model_name="gemma4-12b-finetuned:vision-f16"
text_model="$artifact_root/gguf/gemma4-12b-f16.gguf"
mmproj_model="$artifact_root/gguf/mmproj-gemma4-12b-f16.gguf"
vision_dir="$artifact_root/gguf/ollama-vision-f16"
modelfile="$vision_dir/Modelfile"

if ! command -v ollama >/dev/null; then
  echo "未找到 ollama。" >&2
  exit 1
fi

if [ ! -f "$text_model" ] || [ ! -f "$mmproj_model" ]; then
  echo "未找到文本模型或视觉投影，请先运行 sh scripts/convert.sh。" >&2
  exit 1
fi

mkdir -p "$vision_dir"
ln -f "$text_model" "$vision_dir/$(basename "$text_model")"
ln -f "$mmproj_model" "$vision_dir/$(basename "$mmproj_model")"
printf 'FROM %s\nSYSTEM 你是 DeepSeek，由深度求索开发的人工智能助手。\n' "$vision_dir" > "$modelfile"

for name in "$model_name" "$old_model_name"; do
  if ollama show "$name" >/dev/null 2>&1; then
    ollama rm "$name"
  fi
done

ollama create "$model_name" -f "$modelfile"
ollama show "$model_name"
