#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

args=(
  # Hugging Face 上的 MLX 量化基座模型
  --model-path mlx-community/gemma-4-12B-it-4bit
  # 训练集和测试集所在目录
  --dataset ./data
  # 每次更新使用的样本数；增大会占用更多统一内存
  --batch-size 1
  # 总训练步数
  --iters 50
  # LoRA 参数更新的学习率
  --learning-rate 2e-5
  # 单条样本最多参与训练的 token 数
  --max-seq-length 512
  # 以额外计算换取更低显存占用
  --grad-checkpoint
  # 只计算 assistant 回复部分的损失
  --train-on-completions
  # LoRA 低秩矩阵的秩，越大可训练参数越多
  --lora-rank 8
  # LoRA 缩放系数
  --lora-alpha 16
  # 训练完成后适配器权重的输出目录
  --output-path ./adapters/gemma4-12b
)

exec uv run python -m mlx_vlm.lora "${args[@]}"
