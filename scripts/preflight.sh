#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

model="${1:-}"
data_dir="${2:-}"
output_dir="${3:-}"
nproc_per_node="${4:-1}"

if [[ ! "$nproc_per_node" =~ ^[1-9][0-9]*$ ]]; then
  echo "GEMINI_NPROC_PER_NODE 必须是正整数。" >&2
  exit 1
fi

if [[ -n "$model" && -d "$model" && ! -f "$model/config.json" ]]; then
  echo "模型目录缺少 config.json：$model" >&2
  exit 1
fi

if [[ -n "$data_dir" ]]; then
  for split in train validation test; do
    if [[ ! -f "$data_dir/$split.jsonl" ]]; then
      echo "数据目录缺少 $split.jsonl：$data_dir" >&2
      exit 1
    fi
  done
fi

if [[ -n "$output_dir" ]]; then
  mkdir -p "$output_dir"
  if [[ ! -w "$output_dir" ]]; then
    echo "输出目录不可写：$output_dir" >&2
    exit 1
  fi
fi

for package in bitsandbytes torchaudio; do
  if python3 -m pip show "$package" >/dev/null 2>&1; then
    python3 -m pip uninstall -y "$package"
  fi
done

python3 - "$nproc_per_node" <<'PY'
import importlib
import importlib.metadata
import importlib.util
import sys

required = ("torch", "torchvision", "transformers", "accelerate", "peft", "datasets")
for package in required:
    importlib.import_module(package)
    print(f"{package}={importlib.metadata.version(package)}")

for package in ("bitsandbytes", "torchaudio"):
    if importlib.util.find_spec(package) is not None:
        raise RuntimeError(f"{package} 卸载失败。")

import torch
import torch.distributed as dist

requested_processes = int(sys.argv[1])
if not torch.cuda.is_available() and not torch.backends.mps.is_available():
    raise RuntimeError("未检测到可用的 CUDA 或 MPS 设备。")

if torch.cuda.is_available():
    device_count = torch.cuda.device_count()
    if requested_processes > device_count:
        raise RuntimeError(
            f"请求 {requested_processes} 个训练进程，但只检测到 {device_count} 张 GPU。"
        )
    if requested_processes > 1 and not dist.is_nccl_available():
        raise RuntimeError("多卡训练需要 NCCL。")
    for index in range(device_count):
        value = torch.ones(1, device=f"cuda:{index}")
        print(f"cuda:{index}={torch.cuda.get_device_name(index)} value={value.item()}")
elif requested_processes > 1:
    raise RuntimeError("MPS 训练只支持单进程。")
PY
