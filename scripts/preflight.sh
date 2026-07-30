#!/usr/bin/env bash
# 预检脚本使用 Bash 的正则和 pipefail；被 sh 调用时自动切回 Bash。
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
# 任一检查失败立即停止，禁止带着不完整环境进入耗时的模型加载阶段。
set -euo pipefail

# 参数由 train.sh 统一传入，保留默认值便于单独执行预检。
model="${1:-}"
data_dir="${2:-}"
output_dir="${3:-}"
nproc_per_node="${4:-1}"
python_bin="${PYTHON_BIN:-python3}"
read -r -a python_cmd <<< "$python_bin"

# torchrun 的进程数必须为正整数。
if [[ ! "$nproc_per_node" =~ ^[1-9][0-9]*$ ]]; then
  echo "GEMINI_NPROC_PER_NODE 必须是正整数。" >&2
  exit 1
fi

# 本地模型目录至少应包含 Hugging Face config.json。
if [[ -n "$model" && -d "$model" && ! -f "$model/config.json" ]]; then
  echo "模型目录缺少 config.json：$model" >&2
  exit 1
fi

# 训练、验证、测试三个划分都是训练流程的必需输入。
if [[ -n "$data_dir" ]]; then
  for split in train validation test; do
    if [[ ! -f "$data_dir/$split.jsonl" ]]; then
      echo "数据目录缺少 $split.jsonl：$data_dir" >&2
      exit 1
    fi
  done
fi

# 提前创建并验证输出目录，避免训练结束保存 adapter 时才发现目录不可写。
if [[ -n "$output_dir" ]]; then
  mkdir -p "$output_dir"
  if [[ ! -w "$output_dir" ]]; then
    echo "输出目录不可写：$output_dir" >&2
    exit 1
  fi
fi

# 当前训练不使用量化，bitsandbytes 不是必需依赖。
# VirtAI 镜像中的 bitsandbytes 缺少匹配 CUDA 的动态库，且旧版本依赖已移除的 triton.ops；
# torchaudio 则可能与镜像升级后的 torch ABI 不一致。两者会在导入 PEFT/Transformers 时抢先报错，
# 因此在模型加载前卸载，避免无关的可选依赖阻断纯文本 LoRA 训练。
for package in bitsandbytes torchaudio; do
  if "${python_cmd[@]}" -m pip show "$package" >/dev/null 2>&1; then
    "${python_cmd[@]}" -m pip uninstall -y "$package"
  fi
done

# 使用实际启动训练的 Python 解释器导入依赖，防止 pip 和 python 指向不同环境。
"${python_cmd[@]}" - "$nproc_per_node" <<'PY'
import importlib
import importlib.metadata
import importlib.util
import sys

# 导入而不是只执行 pip show，可以同时发现 Python 级别和动态库级别的不兼容。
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
# 训练 12B 模型不允许静默回退到 CPU，否则会极慢并耗尽主机内存。
if not torch.cuda.is_available() and not torch.backends.mps.is_available():
    raise RuntimeError("未检测到可用的 CUDA 或 MPS 设备。")

if torch.cuda.is_available():
    device_count = torch.cuda.device_count()
    if requested_processes > device_count:
        raise RuntimeError(
            f"请求 {requested_processes} 个训练进程，但只检测到 {device_count} 张 GPU。"
        )
    # 多卡同步梯度依赖 NCCL；在加载模型前验证可用性，可以快速暴露镜像库冲突。
    if requested_processes > 1 and not dist.is_nccl_available():
        raise RuntimeError("多卡训练需要 NCCL。")
    # 在每张 GPU 上创建真实张量，验证设备不仅可枚举，而且可以分配和执行 CUDA 操作。
    for index in range(device_count):
        value = torch.ones(1, device=f"cuda:{index}")
        print(f"cuda:{index}={torch.cuda.get_device_name(index)} value={value.item()}")
elif requested_processes > 1:
    raise RuntimeError("MPS 训练只支持单进程。")
PY
