#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

prompt="${*:-写一个 TypeScript 的防抖函数。}"

exec uv run python -m mlx_vlm.generate \
  --model mlx-community/gemma-4-12B-it-4bit \
  --adapter-path adapters/gemma4-12b \
  --prompt "$prompt" \
  --max-tokens 256
