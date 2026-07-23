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

# 优先使用显式模型路径，其次使用 VirtAI 预训练模型挂载，最后才使用 Hugging Face 名称。
model="${GEMINI_MODEL_PATH:-${GEMINI_PRETRAIN:-google/gemma-4-12b-it}}"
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
nproc_per_node="${GEMINI_NPROC_PER_NODE:-$(python3 -c 'import torch; print(max(torch.cuda.device_count(), 1))')}"
# 离线任务必须写入 /gemini/output 对应的持久化挂载，不能写只读代码目录。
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
  # 每张卡每步训练 4 条；全局 batch size = 4 * GEMINI_NPROC_PER_NODE。
  # 24 GB B1.large 实测稳定训练峰值约 19.68 GB，batch=4 能利用剩余显存并提高 GPU 并行度。
  --batch-size 4
  # 评估没有反向传播，但 batch=8 实测缓存峰值约 23.02 GB，离 23.25 GB 上限过近；
  # 使用 batch=4 保留安全余量，避免不同样本长度或平台缓存波动导致 OOM。
  --eval-batch-size 4
  # 使用 2 个 CPU worker 提前拼接和预取 batch；当前样本较短，继续增加 worker 收益有限，
  # 反而会增加进程、内存和上下文切换开销。
  --num-workers 2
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
  # 验证会完整遍历验证集；从每 10 步调整为每 25 步，减少纯评估占用的训练时间。
  --eval-every 25
  # 保存会同步 GPU 并写磁盘；每 25 步保存一次，降低频繁 I/O 对吞吐的影响。
  --save-every 25
  # loss、吞吐、耗时和显存等低成本指标仍然每步输出。
  --log-every 1
  # 全词表准确率、梯度范数和参数范数开销较大，每 10 步采集一次即可观察异常。
  --diagnostics-every 10
  # 当前 24 GB 单卡实测 batch=4 可直接容纳激活；关闭激活重计算可以缩短每步耗时。
  # 若未来增大 max-length 或显存不足，删除此参数或改成 --gradient-checkpointing。
  --no-gradient-checkpointing
)

# 在加载 12B 模型前完成路径、依赖、GPU 数量和 NCCL 检查，避免昂贵的延迟失败。
bash "$root_dir/scripts/preflight.sh" \
  "$model" \
  "$data_dir" \
  "$output_dir" \
  "$nproc_per_node"

# 即使只有一张 GPU 也统一使用 torchrun，后续扩展多卡时不需要更换训练入口。
# tee 同时保留云平台实时日志和持久化 train.log；pipefail 会传播训练进程的失败状态。
python3 -m torch.distributed.run \
  --nproc_per_node "$nproc_per_node" \
  train.py "${args[@]}" \
  2>&1 | tee "$output_dir/train.log"
