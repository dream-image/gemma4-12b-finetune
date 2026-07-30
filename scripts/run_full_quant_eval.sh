#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
用法:
  RUN_ID=<run_id> ./scripts/run_full_quant_eval.sh

说明:
  串行执行 overlap、business、general、performance 和 final report。
  默认 RUN_ID 为 <timestamp>-quant-matrix。
  如需把 Qwen 微调量化版本加入同一评测口径：
    QWEN_MODELS="qwen-toolcall:q5_k_m qwen-toolcall:q4_k_m" \
    QWEN_MODEL_FILES="qwen-toolcall:q5_k_m=/path/qwen-q5_k_m.gguf qwen-toolcall:q4_k_m=/path/qwen-q4_k_m.gguf" \
    RUN_ID=<run_id> ./scripts/run_full_quant_eval.sh
EOF
  exit 0
fi

export UV_CACHE_DIR="${UV_CACHE_DIR:-/private/tmp/uv-cache}"

run_id="${RUN_ID:-$(date +%Y%m%d-%H%M%S)-quant-matrix}"

business_models=(
  gemma4-e2b-toolcall-r16:f16
  gemma4-e2b-toolcall-r16:q8_0
  gemma4-e2b-toolcall-r16:q5_k_m
  gemma4-e2b-toolcall-r16:q4_k_m
  gemma4-e2b-toolcall-r16:q4_0
  gemma4-e2b-toolcall-r16:q3_k_m
  gemma4-e2b-toolcall-r16:q3_k_s
  gemma4-e2b-toolcall-r16:q2_k
  gemma4-e2b-toolcall-r16:iq2_m
  gemma4-e2b-toolcall-r16:iq4_xs
  gemma4-e2b-it-base:q4_0
)

general_models=(
  gemma4-e2b-toolcall-r16:f16
  gemma4-e2b-toolcall-r16:q8_0
  gemma4-e2b-toolcall-r16:q5_k_m
  gemma4-e2b-toolcall-r16:q4_k_m
  gemma4-e2b-toolcall-r16:q4_0
  gemma4-e2b-toolcall-r16:q3_k_m
  gemma4-e2b-toolcall-r16:q3_k_s
  gemma4-e2b-toolcall-r16:q2_k
  gemma4-e2b-toolcall-r16:iq2_m
  gemma4-e2b-toolcall-r16:iq4_xs
  gemma4-e2b-it-base:q4_0
)

performance_models=("${business_models[@]}")
performance_model_files=(
  gemma4-e2b-toolcall-r16:f16=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-f16.gguf
  gemma4-e2b-toolcall-r16:q8_0=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q8_0.gguf
  gemma4-e2b-toolcall-r16:q5_k_m=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q5_k_m.gguf
  gemma4-e2b-toolcall-r16:q4_k_m=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q4_k_m.gguf
  gemma4-e2b-toolcall-r16:q4_0=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q4_0.gguf
  gemma4-e2b-toolcall-r16:q3_k_m=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q3_k_m.gguf
  gemma4-e2b-toolcall-r16:q3_k_s=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q3_k_s.gguf
  gemma4-e2b-toolcall-r16:q2_k=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q2_k.gguf
  gemma4-e2b-toolcall-r16:iq2_m=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-iq2_m.gguf
  gemma4-e2b-toolcall-r16:iq4_xs=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-iq4_xs.gguf
  gemma4-e2b-it-base:q4_0=/Users/hanyuye/models/base/gemma-4-E2B_q4_0-it.gguf
)

if [[ -n "${QWEN_MODELS:-}" ]]; then
  read -r -a qwen_models <<< "$QWEN_MODELS"
  business_models+=("${qwen_models[@]}")
  general_models+=("${qwen_models[@]}")
  performance_models+=("${qwen_models[@]}")
fi

if [[ -n "${QWEN_MODEL_FILES:-}" ]]; then
  read -r -a qwen_model_files <<< "$QWEN_MODEL_FILES"
  performance_model_files+=("${qwen_model_files[@]}")
fi

echo "run_id=$run_id"
echo "started_at=$(date '+%F %T')"
printf 'business_models=%s\n' "${business_models[*]}"
printf 'general_models=%s\n' "${general_models[*]}"
printf 'performance_models=%s\n' "${performance_models[*]}"

echo
echo "== overlap check =="
uv run python scripts/check_eval_overlap.py

echo
echo "== business eval =="
uv run python scripts/eval_business.py \
  --models "${business_models[@]}" \
  --input data/test.jsonl \
  --output-dir eval_results/business \
  --run-id "$run_id" \
  --with-tool-schema \
  --timeout 240 \
  --num-predict 256

echo
echo "== general eval =="
uv run python scripts/eval_general.py \
  --models "${general_models[@]}" \
  --input data/eval/general_eval_v1.jsonl \
  --output-dir eval_results/general \
  --run-id "$run_id" \
  --modes plain schema \
  --timeout 240 \
  --num-predict 256

echo
echo "== performance eval =="
uv run python scripts/eval_performance.py \
  --models "${performance_models[@]}" \
  --output-dir eval_results/performance \
  --run-id "$run_id" \
  --model-files "${performance_model_files[@]}"

echo
echo "== final report =="
uv run python scripts/generate_final_report.py \
  --business-dir "eval_results/business/$run_id" \
  --general-dir "eval_results/general/$run_id" \
  --performance-dir "eval_results/performance/$run_id" \
  --output-dir "eval_results/final/$run_id" \
  --run-id "$run_id"

echo
echo "== business CI and token analysis =="
uv run python scripts/analyze_business_candidates.py \
  --run-dir "eval_results/business/$run_id" \
  --output-dir "eval_results/final/$run_id" \
  --models "${business_models[@]}"

echo "finished_at=$(date '+%F %T')"
