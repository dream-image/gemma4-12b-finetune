#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

exec uv run python -m mlx_vlm.lora \
  --model-path mlx-community/gemma-4-12B-it-4bit \
  --dataset ./data \
  --batch-size 1 \
  --iters 1000 \
  --learning-rate 2e-5 \
  --max-seq-length 512 \
  --grad-checkpoint \
  --train-on-completions \
  --lora-rank 8 \
  --lora-alpha 16 \
  --output-path ./adapters/gemma4-12b
