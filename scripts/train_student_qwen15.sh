#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
python_bin="${PYTHON_BIN:-uv run python}"
read -r -a python_cmd <<< "$python_bin"

local_model="/Users/hanyuye/models/base/Qwen2.5-1.5B-Instruct"
if [[ -d "$local_model" ]]; then
  default_model="$local_model"
else
  default_model="Qwen/Qwen2.5-1.5B-Instruct"
fi
model="${STUDENT_MODEL_PATH:-$default_model}"
data_dir="${STUDENT_DATA_DIR:-$root_dir/data_student/qwen2.5-1.5b-distill-v1}"
if [[ -d "$data_dir/data" ]]; then
  data_dir="$data_dir/data"
fi

if [[ -n "${GEMINI_DATA_OUT:-}" ]]; then
  output_dir="${STUDENT_OUTPUT_DIR:-$GEMINI_DATA_OUT/student-qwen2.5-1.5b-toolcall-r16}"
else
  output_dir="${STUDENT_OUTPUT_DIR:-$root_dir/adapters/student-qwen2.5-1.5b-toolcall-r16}"
fi

nproc_per_node="${GEMINI_NPROC_PER_NODE:-$("${python_cmd[@]}" -c 'import torch; print(max(torch.cuda.device_count(), 1))')}"

args=(
  --model "$model"
  --data-dir "$data_dir"
  --output-dir "$output_dir"
  --batch-size "${STUDENT_BATCH_SIZE:-2}"
  --eval-batch-size "${STUDENT_EVAL_BATCH_SIZE:-2}"
  --num-workers "${STUDENT_NUM_WORKERS:-2}"
  --steps "${STUDENT_STEPS:-1000}"
  --learning-rate "${STUDENT_LEARNING_RATE:-2e-5}"
  --max-length "${STUDENT_MAX_LENGTH:-1024}"
  --lora-rank "${STUDENT_LORA_RANK:-16}"
  --lora-alpha "${STUDENT_LORA_ALPHA:-32}"
  --lora-target-pattern "${STUDENT_LORA_TARGET_PATTERN:-auto}"
  --eval-every "${STUDENT_EVAL_EVERY:-100}"
  --save-every "${STUDENT_SAVE_EVERY:-100}"
  --log-every "${STUDENT_LOG_EVERY:-1}"
  --diagnostics-every "${STUDENT_DIAGNOSTICS_EVERY:-10}"
  --no-gradient-checkpointing
)

PYTHON_BIN="$python_bin" bash "$root_dir/scripts/preflight.sh" \
  "$model" \
  "$data_dir" \
  "$output_dir" \
  "$nproc_per_node"

if [[ "$nproc_per_node" == "1" ]]; then
  "${python_cmd[@]}" train.py "${args[@]}" 2>&1 | tee "$output_dir/train.log"
else
  "${python_cmd[@]}" -m torch.distributed.run \
    --nproc_per_node "$nproc_per_node" \
    train.py "${args[@]}" \
    2>&1 | tee "$output_dir/train.log"
fi
