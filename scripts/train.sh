#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

model="${GEMINI_MODEL_PATH:-${GEMINI_PRETRAIN:-google/gemma-4-12b-it}}"
if [[ -d "$model/gemma-4-E2B-it" ]]; then
  model="$model/gemma-4-E2B-it"
fi

data_dir="${GEMINI_DATA_DIR:-${GEMINI_DATA_IN1:-$root_dir/data}}"
if [[ -d "$data_dir/data" ]]; then
  data_dir="$data_dir/data"
fi

nproc_per_node="${GEMINI_NPROC_PER_NODE:-$(python3 -c 'import torch; print(max(torch.cuda.device_count(), 1))')}"
if [[ -n "${GEMINI_DATA_OUT:-}" ]]; then
  output_dir="$GEMINI_DATA_OUT/gemma4-12b-peft"
else
  output_dir="$root_dir/adapters/gemma4-12b-peft"
fi

args=(
  # Hugging Face 官方、可合并并转换为 Ollama 的 Gemma 4 基座
  --model "$model"
  # JSONL 训练集与测试集目录
  --data-dir "$data_dir"
  # 标准 PEFT LoRA 的输出目录
  --output-dir "$output_dir"
  # 每张卡每步样本数；全局 batch size = batch-size * GEMINI_NPROC_PER_NODE
  --batch-size 1
  # 总训练步数
  --steps 300
  # LoRA 参数学习率
  --learning-rate 1e-4
  # 每条对话的最大 token 数
  --max-length 512
  # LoRA 低秩矩阵的秩
  --lora-rank 8
  # LoRA 缩放系数
  --lora-alpha 16
  # 每隔多少步评估验证集
  --eval-every 10
  # 每隔多少步保存 LoRA 检查点
  --save-every 10
)

bash "$root_dir/scripts/preflight.sh" \
  "$model" \
  "$data_dir" \
  "$output_dir" \
  "$nproc_per_node"

python3 -m torch.distributed.run \
  --nproc_per_node "$nproc_per_node" \
  train.py "${args[@]}" \
  2>&1 | tee "$output_dir/train.log"
