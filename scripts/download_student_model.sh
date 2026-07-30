#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

model_id="${STUDENT_MODEL_ID:-Qwen/Qwen2.5-1.5B-Instruct}"
output_dir="${STUDENT_MODEL_DIR:-/Users/hanyuye/models/base/Qwen2.5-1.5B-Instruct}"

mkdir -p "$output_dir"

python_bin="${PYTHON_BIN:-python}"

"$python_bin" - <<PY
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "$model_id"
output_dir = Path("$output_dir")
print(f"downloading tokenizer: {model_id}", flush=True)
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
tokenizer.save_pretrained(output_dir)

print(f"downloading model: {model_id}", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype="auto",
    low_cpu_mem_usage=True,
)
model.save_pretrained(
    output_dir,
    safe_serialization=True,
    max_shard_size="2GB",
)
print(output_dir, flush=True)
PY
