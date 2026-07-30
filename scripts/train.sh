#!/usr/bin/env bash
# 训练脚本依赖数组和 pipefail；如果被 sh 调用，则自动切换到 Bash 重新执行。
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
# 任一命令、未定义变量或管道中的任一环节失败时立即退出，避免产生不完整模型。
set -euo pipefail

# 无论从哪个目录启动，都回到项目根目录，确保相对路径稳定。
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"
# 关闭 Python stdout 缓冲，让云平台实时显示训练进度和指标。
export PYTHONUNBUFFERED=1
# expandable_segments 可以减少动态序列和不同 batch 形状造成的 CUDA 显存碎片。
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
python_bin="${PYTHON_BIN:-uv run python}"
read -r -a python_cmd <<< "$python_bin"

# 优先使用显式模型路径，其次使用 VirtAI 预训练模型挂载；
# 本地若存在已下载基座则直接使用，最后才使用 Hugging Face 名称。
local_model="/Users/hanyuye/models/base/gemma-4-E2B-it"
if [[ -n "${GEMINI_MODEL_PATH:-}" ]]; then
  model="$GEMINI_MODEL_PATH"
elif [[ -n "${GEMINI_PRETRAIN:-}" ]]; then
  model="$GEMINI_PRETRAIN"
elif [[ -d "$local_model" ]]; then
  model="$local_model"
else
  model="google/gemma-4-12b-it"
fi
# 部分 VirtAI 模型挂载的根目录下还包含一层实际模型目录，自动向下解析。
if [[ -d "$model/gemma-4-E2B-it" ]]; then
  model="$model/gemma-4-E2B-it"
fi

# 数据路径同样允许显式覆盖，并兼容挂载目录外层再包含 data 子目录的情况。
data_dir="${GEMINI_DATA_DIR:-${GEMINI_DATA_IN1:-$root_dir/data}}"
if [[ -d "$data_dir/data" ]]; then
  data_dir="$data_dir/data"
fi

# 默认每张可见 GPU 启动一个 torchrun 进程；也可通过环境变量限制进程数。
nproc_per_node="${GEMINI_NPROC_PER_NODE:-$("${python_cmd[@]}" -c 'import torch; print(max(torch.cuda.device_count(), 1))')}"
# 离线任务必须写入 /gemini/output 对应的持久化挂载，不能写只读代码目录。
if [[ -n "${GEMINI_DATA_OUT:-}" ]]; then
  output_dir="$GEMINI_DATA_OUT/gemma4-e2b-toolcall-r16"
else
  output_dir="$root_dir/adapters/gemma4-e2b-toolcall-r16"
fi

args=(
  # Hugging Face 官方、可合并并转换为 Ollama 的 Gemma 4 基座
  --model "$model"
  # JSONL 训练集与测试集目录
  --data-dir "$data_dir"
  # 标准 PEFT LoRA 的输出目录
  --output-dir "$output_dir"
  # A800 80GB 单卡使用 batch=2，兼顾吞吐和稳定性；全局 batch size = 2 * GEMINI_NPROC_PER_NODE。
  --batch-size 2
  # 评估没有反向传播，batch=2 在 A800 80GB 上仍有充足余量。
  --eval-batch-size 2
  # 使用 2 个 CPU worker 提前拼接和预取 batch；当前样本较短，继续增加 worker 收益有限，
  # 反而会增加进程、内存和上下文切换开销。
  --num-workers 2
  # 正式工具调用训练步数；smoke 已验证 r16 可以过拟合工具 JSON。
  --steps 1500
  # 工具路由和 JSON 参数抽取任务使用较稳的学习率，避免快速学偏到保守模板。
  --learning-rate 2e-5
  # 保留较长直播计划/定时任务 JSON 的上下文，防止全量数据被截断。
  --max-length 1024
  # 提升 LoRA 容量；r8 smoke 外推不足，r16 已验证能学到工具调用。
  --lora-rank 16
  # 保持 alpha/rank=2 的常用缩放。
  --lora-alpha 32
  # 验证会完整遍历验证集；正式训练每 100 步评估一次，减少训练时间占用。
  --eval-every 100
  # 每 100 步保存一次，保留可回滚 checkpoint，同时避免频繁 I/O。
  --save-every 100
  # loss、吞吐、耗时和显存等低成本指标仍然每步输出。
  --log-every 1
  # 全词表准确率、梯度范数和参数范数开销较大，每 10 步采集一次即可观察异常。
  --diagnostics-every 10
  # A800 80GB 训练 E2B LoRA、max_length=1024、batch=2 有足够显存余量；
  # 关闭激活重计算可以缩短每步耗时。若遇到 OOM，删除此参数或改成 --gradient-checkpointing。
  --no-gradient-checkpointing
)

# 在加载 12B 模型前完成路径、依赖、GPU 数量和 NCCL 检查，避免昂贵的延迟失败。
PYTHON_BIN="$python_bin" bash "$root_dir/scripts/preflight.sh" \
  "$model" \
  "$data_dir" \
  "$output_dir" \
  "$nproc_per_node"

# 即使只有一张 GPU 也统一使用 torchrun，后续扩展多卡时不需要更换训练入口。
# tee 同时保留云平台实时日志和持久化 train.log；pipefail 会传播训练进程的失败状态。
"${python_cmd[@]}" -m torch.distributed.run \
  --nproc_per_node "$nproc_per_node" \
  train.py "${args[@]}" \
  2>&1 | tee "$output_dir/train.log"
