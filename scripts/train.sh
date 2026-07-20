#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

args=(
  # Hugging Face 官方、可合并并转换为 Ollama 的 Gemma 4 基座
  --model google/gemma-4-12b-it
  # JSONL 训练集与测试集目录
  --data-dir ./data
  # 标准 PEFT LoRA 的输出目录
  --output-dir ./adapters/gemma4-12b-peft
  # 单卡或单机每步样本数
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
  # 每隔多少步评估测试集
  --eval-every 10
  # 每隔多少步保存可恢复的 LoRA 检查点
  --save-every 10
)

exec uv run python train.py "${args[@]}"
