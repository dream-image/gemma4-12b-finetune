#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

run_id="${RUN_ID:-student-qwen15-$(date +%Y%m%d-%H%M%S)}"
stem="${STUDENT_STEM:-student-qwen2.5-1.5b-toolcall-r16}"
gguf_dir="${STUDENT_GGUF_DIR:-/Users/hanyuye/models/finetuned}"

if [[ "$#" -gt 0 ]]; then
  models=("$@")
else
  models=("$stem:q5_k_m" "$stem:q4_k_m" "$stem:iq4_xs")
fi

model_files=()
for model in "${models[@]}"; do
  suffix="${model##*:}"
  model_files+=("$model=$gguf_dir/$stem-$suffix.gguf")
done

echo "run_id=$run_id"
printf 'models=%s\n' "${models[*]}"

UV_CACHE_DIR="${UV_CACHE_DIR:-/private/tmp/uv-cache}" uv run python scripts/eval_business.py \
  --models "${models[@]}" \
  --input data/test.jsonl \
  --output-dir eval_results/business \
  --run-id "$run_id" \
  --with-tool-schema \
  --timeout "${EVAL_TIMEOUT:-240}" \
  --num-predict "${EVAL_NUM_PREDICT:-256}"

UV_CACHE_DIR="${UV_CACHE_DIR:-/private/tmp/uv-cache}" uv run python scripts/eval_performance.py \
  --models "${models[@]}" \
  --model-files "${model_files[@]}" \
  --output-dir eval_results/performance \
  --run-id "$run_id" \
  --cold-runs "${PERF_COLD_RUNS:-3}" \
  --warmup "${PERF_WARMUP:-2}" \
  --samples "${PERF_SAMPLES:-10}"
