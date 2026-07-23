#!/usr/bin/env bash
set -euo pipefail

if python3 -m pip show bitsandbytes >/dev/null 2>&1; then
  python3 -m pip uninstall -y bitsandbytes
fi

python3 - <<'PY'
import importlib
import importlib.metadata
import importlib.util

required = ("torch", "torchvision", "transformers", "accelerate", "peft", "datasets")
for package in required:
    importlib.import_module(package)
    print(f"{package}={importlib.metadata.version(package)}")

if importlib.util.find_spec("bitsandbytes") is not None:
    raise RuntimeError("bitsandbytes 卸载失败。")

import torch
import torch.distributed as dist

if not torch.cuda.is_available() and not torch.backends.mps.is_available():
    raise RuntimeError("未检测到可用的 CUDA 或 MPS 设备。")

if torch.cuda.is_available():
    device_count = torch.cuda.device_count()
    if device_count > 1 and not dist.is_nccl_available():
        raise RuntimeError("多卡训练需要 NCCL。")
    for index in range(device_count):
        value = torch.ones(1, device=f"cuda:{index}")
        print(f"cuda:{index}={torch.cuda.get_device_name(index)} value={value.item()}")
PY
