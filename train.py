import argparse
import importlib.metadata
import json
import math
import os
import platform
import re
import resource
import socket
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Sampler
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

# TensorBoard 只负责可视化，不应该成为训练的强制依赖。
# 环境没有安装 tensorboard 时仍保留控制台和 metrics.jsonl 两种完整指标输出。
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None


# 默认路径优先读取 VirtAI 挂载变量，便于同一份代码同时运行在云端和本地。
PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_MODEL = Path("/Users/hanyuye/models/base/gemma-4-E2B-it")
DEFAULT_MODEL = os.environ.get(
    "GEMINI_PRETRAIN",
    str(LOCAL_MODEL) if LOCAL_MODEL.is_dir() else "google/gemma-4-12b-it",
)
DEFAULT_DATA_DIR = Path(os.environ.get("GEMINI_DATA_IN1", PROJECT_ROOT / "data"))
if output_root := os.environ.get("GEMINI_DATA_OUT"):
    DEFAULT_OUTPUT_DIR = Path(output_root) / "gemma4-e2b-toolcall-r16"
else:
    DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "adapters/gemma4-e2b-toolcall-r16"


# 只给语言模型的注意力层和前馈层注入 LoRA。
# Gemma 4 可能还包含其他模态模块，使用完整路径约束可避免误改非语言模块。
LORA_TARGET_PATTERN = (
    r"(?:.*\.)?language_model\..*\."
    r"(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
)
GENERIC_LORA_TARGET_PATTERN = (
    r"(?:.*\.)?"
    r"(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
)


def parse_args():
    """解析训练、性能、评估和保存参数。"""
    parser = argparse.ArgumentParser()
    # 输入输出路径。
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    # 训练和评估分开设置 batch，便于分别控制反向传播和纯前向的显存峰值。
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    # DataLoader 子进程在 CPU 侧提前准备 batch，减少 GPU 等待数据的时间。
    parser.add_argument("--num-workers", type=int, default=2)
    # 训练规模与学习率。
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=1024)
    # LoRA 容量参数。
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-target-pattern", default="auto")
    # 普通日志便宜，可以高频输出；评估、保存和全量诊断开销更大，单独控制频率。
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--diagnostics-every", type=int, default=10)
    # checkpointing 用计算换显存。24 GB 单卡的 batch=4 已实测可运行，因此默认关闭以提速；
    # 显存更小或序列更长时可通过 --gradient-checkpointing 重新开启。
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    return parser.parse_args()


def setup_distributed():
    """读取 torchrun 环境变量，并在多卡时初始化 NCCL 进程组。"""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("分布式训练需要使用 CUDA，并通过 torchrun 启动。")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    return distributed, rank, local_rank, world_size


def cleanup_distributed():
    """销毁分布式进程组，确保退出时释放 NCCL 资源。"""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    """判断当前进程是否为负责日志和保存的主进程。"""
    return rank == 0


def rank0_print(rank, *args, **kwargs):
    """只在 rank 0 打印，避免多卡环境重复输出同一条消息。"""
    if is_main_process(rank):
        print(*args, **kwargs)


class MetricsLogger:
    """同时写控制台、JSONL 和 TensorBoard 的统一指标记录器。"""

    def __init__(self, rank, output_dir):
        """为本次运行创建唯一标识，并在主进程初始化指标输出。"""
        # 只允许 rank 0 写同一文件，否则多个训练进程会造成重复指标和文件竞争。
        self.enabled = is_main_process(rank)
        self.run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}"
        self.path = Path(output_dir) / "metrics.jsonl"
        self.tensorboard_dir = Path(output_dir) / "tensorboard" / self.run_id
        self.writer = None
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if SummaryWriter is not None:
                self.writer = SummaryWriter(log_dir=str(self.tensorboard_dir), flush_secs=10)

    def log(self, event, **metrics):
        """记录一次带事件类型和运行标识的结构化指标。"""
        if not self.enabled:
            return
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "event": event,
            **sanitize_metrics(metrics),
        }
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        print(f"METRIC {line}", flush=True)
        with self.path.open("a", encoding="utf-8") as output:
            output.write(line + "\n")
        if self.writer is not None:
            # TensorBoard 只接受标量曲线；嵌套字典会转换成分层 tag。
            step = int(metrics.get("step", 0))
            for name, value in flatten_scalar_metrics(metrics).items():
                self.writer.add_scalar(f"{event}/{name}", value, step)

    def close(self):
        """刷新并关闭 TensorBoard 文件，避免任务退出后尾部指标未落盘。"""
        if self.writer is not None:
            self.writer.close()


def sanitize_metrics(value):
    """递归替换 JSON 不支持的 NaN 和无穷值。"""
    if isinstance(value, dict):
        return {key: sanitize_metrics(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_metrics(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def flatten_scalar_metrics(value, prefix=""):
    """把嵌套指标展开为 TensorBoard 可写入的有限数值标量。"""
    flattened = {}
    for key, item in value.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(item, dict):
            flattened.update(flatten_scalar_metrics(item, name))
        elif (
            isinstance(item, (int, float))
            and not isinstance(item, bool)
            and math.isfinite(item)
        ):
            flattened[name] = item
    return flattened


def synchronize_device(device):
    """等待当前 CUDA 流完成，用于获得真实而非仅提交 kernel 的耗时。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_memory_stats(device):
    """在每个训练步开始前清空峰值计数，得到当前步独立的显存峰值。"""
    if device.type != "cuda":
        return
    try:
        torch.cuda.reset_peak_memory_stats(device)
    except (RuntimeError, NotImplementedError):
        pass


def metric_dtype(device):
    """MPS 不支持 float64，指标聚合在本地 Apple Silicon 上退到 float32。"""
    return torch.float32 if device.type == "mps" else torch.float64


def reduce_sum(values, device):
    """跨进程求和样本、token 和 loss，用于生成全局训练指标。"""
    dtype = metric_dtype(device)
    if isinstance(values, torch.Tensor):
        tensor = values.detach().to(device=device, dtype=dtype)
    else:
        tensor = torch.tensor(values, dtype=dtype, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.tolist()


def reduce_max(values, device):
    """跨进程取最长耗时；多卡一步的速度由最慢的进程决定。"""
    if not dist.is_available() or not dist.is_initialized():
        return [float(value) for value in values]
    tensor = torch.tensor(values, dtype=metric_dtype(device), device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.tolist()


def perplexity(loss):
    """由交叉熵计算困惑度，并避免极大 loss 导致 exp 溢出。"""
    return math.exp(loss) if loss < 80 else float("inf")


def current_rss_mb():
    """读取当前进程常驻内存；Linux 优先使用 /proc 获取实时值。"""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def resource_metrics(device):
    """采集 CPU 时间、内存和 CUDA 缓存分配器的显存指标。"""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    peak_rss = (
        usage.ru_maxrss / (1024 * 1024)
        if sys.platform == "darwin"
        else usage.ru_maxrss / 1024
    )
    metrics = {
        "cpu_rss_mb": round(current_rss_mb(), 2),
        "cpu_peak_rss_mb": round(peak_rss, 2),
        "cpu_user_seconds": round(usage.ru_utime, 4),
        "cpu_system_seconds": round(usage.ru_stime, 4),
    }
    if device.type == "cuda":
        try:
            # allocated 是张量正在使用的显存，reserved 是 PyTorch 为复用而保留的显存。
            # 两者同时输出可以区分真正的模型占用和缓存分配器保留。
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            allocated_bytes = torch.cuda.memory_allocated(device)
            reserved_bytes = torch.cuda.memory_reserved(device)
            metrics.update(
                {
                    "gpu_memory_allocated_gb": round(allocated_bytes / 2**30, 4),
                    "gpu_memory_reserved_gb": round(reserved_bytes / 2**30, 4),
                    "gpu_memory_peak_allocated_gb": round(
                        torch.cuda.max_memory_allocated(device) / 2**30, 4
                    ),
                    "gpu_memory_peak_reserved_gb": round(
                        torch.cuda.max_memory_reserved(device) / 2**30, 4
                    ),
                    "gpu_memory_free_gb": round(free_bytes / 2**30, 4),
                    "gpu_memory_total_gb": round(total_bytes / 2**30, 4),
                    "gpu_memory_allocated_percent": round(
                        100 * allocated_bytes / max(total_bytes, 1), 4
                    ),
                    "gpu_memory_reserved_percent": round(
                        100 * reserved_bytes / max(total_bytes, 1), 4
                    ),
                }
            )
        except (RuntimeError, NotImplementedError, OSError) as error:
            metrics["gpu_memory_metrics_error"] = str(error)
    return metrics


def device_metrics(device):
    """记录 GPU 型号、算力和 BF16 能力，便于不同机器间比较实验。"""
    if device.type != "cuda":
        return {}
    try:
        properties = torch.cuda.get_device_properties(device)
        return {
            "cuda_device_count": torch.cuda.device_count(),
            "gpu_name": properties.name,
            "gpu_compute_capability": f"{properties.major}.{properties.minor}",
            "gpu_multiprocessor_count": properties.multi_processor_count,
            "gpu_total_memory_gb": round(properties.total_memory / 2**30, 4),
            "gpu_bf16_supported": torch.cuda.is_bf16_supported(),
        }
    except (AttributeError, RuntimeError, NotImplementedError, OSError) as error:
        return {"gpu_device_metrics_error": str(error)}


def parameter_l2_norm(parameters, attribute=None):
    """计算参数或梯度的全局 L2 范数。"""
    norms = []
    for parameter in parameters:
        tensor = getattr(parameter, attribute) if attribute else parameter
        if tensor is not None:
            norms.append(tensor.detach().float().norm(2))
    if not norms:
        return 0.0
    return torch.linalg.vector_norm(torch.stack(norms), 2).item()


def model_metrics(model):
    """统计总参数、可训练 LoRA 参数、内存大小和 dtype 分布。"""
    model = model.module if isinstance(model, DistributedDataParallel) else model
    parameters = list(model.parameters())
    trainable = [parameter for parameter in parameters if parameter.requires_grad]
    dtype_parameters = {}
    for parameter in parameters:
        dtype = str(parameter.dtype).removeprefix("torch.")
        dtype_parameters[dtype] = dtype_parameters.get(dtype, 0) + parameter.numel()
    total_parameters = sum(parameter.numel() for parameter in parameters)
    trainable_parameters = sum(parameter.numel() for parameter in trainable)
    return {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "trainable_percent": round(100 * trainable_parameters / max(total_parameters, 1), 6),
        "parameter_bytes": sum(parameter.numel() * parameter.element_size() for parameter in parameters),
        "trainable_parameter_bytes": sum(
            parameter.numel() * parameter.element_size() for parameter in trainable
        ),
        "parameter_count_by_dtype": dtype_parameters,
    }


def percentile(values, fraction):
    """计算离散序列的指定分位点。"""
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def dataset_metrics(dataset):
    """统计数据集 token 长度和截断比例，用于判断 padding 浪费及 max_length 是否合理。"""
    input_lengths = [len(input_ids) for input_ids in dataset["input_ids"]]
    target_lengths = [
        sum(token != -100 for token in labels)
        for labels in dataset["labels"]
    ]
    return {
        "records": len(dataset),
        "input_tokens": sum(input_lengths),
        "target_tokens": sum(target_lengths),
        "target_token_percent": round(
            100 * sum(target_lengths) / max(sum(input_lengths), 1), 4
        ),
        "input_length_min": min(input_lengths),
        "input_length_mean": round(sum(input_lengths) / len(input_lengths), 2),
        "input_length_p50": percentile(input_lengths, 0.50),
        "input_length_p95": percentile(input_lengths, 0.95),
        "input_length_p99": percentile(input_lengths, 0.99),
        "input_length_max": max(input_lengths),
        "target_length_min": min(target_lengths),
        "target_length_mean": round(sum(target_lengths) / len(target_lengths), 2),
        "target_length_p50": percentile(target_lengths, 0.50),
        "target_length_p95": percentile(target_lengths, 0.95),
        "target_length_p99": percentile(target_lengths, 0.99),
        "target_length_max": max(target_lengths),
        "truncated_records": sum(dataset["was_truncated"]),
        "truncated_percent": round(100 * sum(dataset["was_truncated"]) / len(dataset), 4),
    }


def package_version(package):
    """读取依赖版本；可选包不存在时返回空值而不中断训练。"""
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


class ChatTemplateWrapper:
    """统一 AutoProcessor 和 AutoTokenizer 的聊天模板接口。"""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    def save_pretrained(self, directory):
        return self.tokenizer.save_pretrained(directory)


def load_chat_processor(model_name):
    """Gemma 使用 AutoProcessor；Qwen 等纯文本模型回退到 AutoTokenizer。"""
    try:
        processor = AutoProcessor.from_pretrained(model_name)
        if hasattr(processor, "tokenizer") and hasattr(processor, "apply_chat_template"):
            return processor
    except Exception:
        pass
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    return ChatTemplateWrapper(tokenizer)


def infer_lora_target_pattern(model, requested):
    """根据模型结构选择 LoRA 目标层。"""
    if requested != "auto":
        return requested
    model_type = str(getattr(model.config, "model_type", "")).lower()
    architectures = " ".join(getattr(model.config, "architectures", []) or []).lower()
    if "qwen" in model_type or "qwen" in architectures:
        return GENERIC_LORA_TARGET_PATTERN
    if any(name.startswith("language_model.") or ".language_model." in name for name, _ in model.named_modules()):
        return LORA_TARGET_PATTERN
    return GENERIC_LORA_TARGET_PATTERN


def validate_lora_targets(model, pattern_text, rank):
    """在注入 LoRA 前确认匹配层存在且全部为线性层。"""
    pattern = re.compile(pattern_text)
    targets = [
        (name, module)
        for name, module in model.named_modules()
        if pattern.fullmatch(name)
    ]
    if not targets:
        raise ValueError(f"未找到 LoRA 目标层，pattern={pattern_text}")
    unsupported = [
        f"{name} ({type(module).__name__})"
        for name, module in targets
        if not isinstance(module, torch.nn.Linear)
    ]
    if unsupported:
        raise TypeError(f"LoRA 目标层类型不受支持：{', '.join(unsupported[:5])}")
    rank0_print(rank, f"LoRA target modules: {len(targets)} pattern={pattern_text}", flush=True)
    return len(targets)


class DistributedEvalSampler(Sampler):
    """把评估集无重复地切分到各 rank，避免默认补齐样本造成指标偏差。"""

    def __init__(self, dataset, num_replicas, rank):
        """保存数据集、总进程数和当前进程编号。"""
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self):
        """按 rank 间隔返回当前进程负责的样本索引。"""
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self):
        """返回当前 rank 实际拥有的评估样本数。"""
        remaining = len(self.dataset) - self.rank
        return max(0, (remaining + self.num_replicas - 1) // self.num_replicas)


def get_device(local_rank=None):
    """选择训练设备和低精度 dtype，CUDA 优先使用数值范围更大的 BF16。"""
    if torch.cuda.is_available():
        index = local_rank if local_rank is not None else 0
        return torch.device("cuda", index), torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    raise RuntimeError("需要 NVIDIA CUDA 或 Apple Silicon MPS 来训练 Gemma 4 12B。")


def encode_example(example, processor, max_length):
    """应用 Gemma 聊天模板，并只对最后一条 assistant 回复计算 loss。"""
    messages = example["messages"]
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("每条训练数据必须以 assistant 回复结尾。")

    prefix = processor.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=False
    )
    full = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    tokenizer = processor.tokenizer
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("聊天模板前缀与完整对话不匹配。")

    # 用户提示词标记为 -100，CrossEntropyLoss 会忽略这些位置；
    # 这样模型只学习目标回复，不会把复述用户输入也当成训练目标。
    labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :]
    return {
        "input_ids": full_ids[-max_length:],
        "labels": labels[-max_length:],
        "was_truncated": len(full_ids) > max_length,
    }


def collate(features, pad_token_id):
    """按当前 batch 的最长样本动态补齐，减少无效 padding 计算。"""
    length = max(len(feature["input_ids"]) for feature in features)
    input_ids = torch.full((len(features), length), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(features), length), dtype=torch.long)
    labels = torch.full((len(features), length), -100, dtype=torch.long)
    for index, feature in enumerate(features):
        size = len(feature["input_ids"])
        input_ids[index, :size] = torch.tensor(feature["input_ids"], dtype=torch.long)
        attention_mask[index, :size] = 1
        labels[index, :size] = torch.tensor(feature["labels"], dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def move_to_device(batch, device):
    """把 batch 送入训练设备；CUDA 配合 pinned memory 使用异步拷贝。"""
    # DataLoader 的 pin_memory=True 会把 CPU 张量放入页锁定内存。
    # non_blocking=True 允许 H2D 传输与 CPU 准备下一批数据重叠，减少 GPU 空转。
    non_blocking = device.type == "cuda"
    return {
        key: value.to(device, non_blocking=non_blocking)
        for key, value in batch.items()
    }


def batch_metrics(outputs, batch, include_accuracy):
    """汇总一个 batch 的 loss、token 和可选准确率原始计数。"""
    shifted_labels = batch["labels"][:, 1:]
    target_mask = shifted_labels.ne(-100)
    target_tokens = target_mask.sum()
    metrics = {
        "loss_sum": outputs.loss.detach().float() * target_tokens,
        "samples": target_tokens.new_tensor(batch["input_ids"].shape[0]),
        "input_tokens": batch["attention_mask"].sum(),
        "padded_capacity_tokens": target_tokens.new_tensor(batch["attention_mask"].numel()),
        "target_tokens": target_tokens,
    }
    if include_accuracy:
        # 对整个词表做 argmax 会读取很大的 logits 并触发额外 GPU 工作。
        # 训练时只在 diagnostics_every 指定的步骤计算，保留观测能力同时避免每步降速。
        predictions = outputs.logits[:, :-1].detach().argmax(dim=-1)
        metrics["correct_tokens"] = (
            predictions.eq(shifted_labels).logical_and(target_mask).sum()
        )
    else:
        metrics["correct_tokens"] = target_tokens.new_zeros(())
    return metrics


def evaluate(model, loader, device):
    """在验证集或测试集上计算全量 loss、准确率和吞吐指标。"""
    evaluation_model = model.module if isinstance(model, DistributedDataParallel) else model
    evaluation_model.eval()
    dtype = metric_dtype(device)
    totals = {
        "loss_sum": torch.zeros((), dtype=dtype, device=device),
        "samples": torch.zeros((), dtype=dtype, device=device),
        "input_tokens": torch.zeros((), dtype=dtype, device=device),
        "padded_capacity_tokens": torch.zeros((), dtype=dtype, device=device),
        "target_tokens": torch.zeros((), dtype=dtype, device=device),
        "correct_tokens": torch.zeros((), dtype=dtype, device=device),
        "batches": torch.zeros((), dtype=dtype, device=device),
    }
    synchronize_device(device)
    started_at = time.perf_counter()
    # inference_mode 比 no_grad 进一步关闭版本计数，纯评估路径更省显存和调度开销。
    with torch.inference_mode():
        for batch in loader:
            device_batch = move_to_device(batch, device)
            batch_totals = batch_metrics(
                evaluation_model(**device_batch),
                device_batch,
                include_accuracy=True,
            )
            for key, value in batch_totals.items():
                totals[key] += value
            totals["batches"] += 1
    synchronize_device(device)
    duration = time.perf_counter() - started_at
    reduced = reduce_sum(
        torch.stack(
            [
                totals["loss_sum"],
                totals["samples"],
                totals["input_tokens"],
                totals["padded_capacity_tokens"],
                totals["target_tokens"],
                totals["correct_tokens"],
                totals["batches"],
            ]
        ),
        device,
    )
    duration = reduce_max([duration], device)[0]
    (
        loss_sum,
        samples,
        input_tokens,
        padded_capacity_tokens,
        target_tokens,
        correct_tokens,
        batches,
    ) = reduced
    loss = loss_sum / max(target_tokens, 1)
    return {
        "loss": loss,
        "perplexity": perplexity(loss),
        "token_accuracy": correct_tokens / max(target_tokens, 1),
        "samples": int(samples),
        "input_tokens": int(input_tokens),
        "padding_tokens": int(padded_capacity_tokens - input_tokens),
        "target_tokens": int(target_tokens),
        "input_tokens_per_sample": input_tokens / max(samples, 1),
        "target_tokens_per_sample": target_tokens / max(samples, 1),
        "non_padding_percent": 100 * input_tokens / max(padded_capacity_tokens, 1),
        "target_token_percent": 100 * target_tokens / max(input_tokens, 1),
        "batches": int(batches),
        "duration_seconds": duration,
        "samples_per_second": samples / max(duration, 1e-9),
        "input_tokens_per_second": input_tokens / max(duration, 1e-9),
        "target_tokens_per_second": target_tokens / max(duration, 1e-9),
    }


def save_adapter(model, processor, directory):
    """以 safetensors 格式保存 LoRA adapter 和对应 processor。"""
    directory.mkdir(parents=True, exist_ok=True)
    if isinstance(model, DistributedDataParallel):
        model = model.module
    model.save_pretrained(directory, safe_serialization=True)
    processor.save_pretrained(directory)


def saved_artifact_bytes(directory):
    """统计模型产物大小，排除持续增长的训练日志。"""
    excluded = {"metrics.jsonl", "train.log"}
    return sum(
        path.stat().st_size
        for path in directory.iterdir()
        if path.is_file() and path.name not in excluded
    )


def save_adapter_with_metrics(model, processor, directory, logger, device, kind, step):
    """保存 adapter，并记录保存耗时、路径、大小和资源占用。"""
    started_at = time.perf_counter()
    save_adapter(model, processor, directory)
    logger.log(
        "checkpoint_saved",
        kind=kind,
        step=step,
        path=str(directory),
        duration_seconds=time.perf_counter() - started_at,
        artifact_bytes=saved_artifact_bytes(directory),
        **resource_metrics(device),
    )


def run_training(distributed, rank, local_rank, world_size):
    """执行模型加载、数据处理、LoRA 训练、验证、保存和最终测试。"""
    args = parse_args()
    # 尽早拒绝无效配置，避免模型加载数分钟后才因参数错误退出。
    if min(
        args.batch_size,
        args.eval_batch_size,
        args.steps,
        args.max_length,
        args.lora_rank,
        args.lora_alpha,
        args.eval_every,
        args.save_every,
        args.log_every,
        args.diagnostics_every,
    ) <= 0:
        raise ValueError("batch-size、steps、max-length、LoRA 参数和日志间隔必须大于 0。")
    if args.num_workers < 0:
        raise ValueError("num-workers 不能小于 0。")

    run_started_at = time.perf_counter()
    logger = MetricsLogger(rank, args.output_dir)
    train_file = args.data_dir / "train.jsonl"
    validation_file = args.data_dir / "validation.jsonl"
    test_file = args.data_dir / "test.jsonl"
    missing_files = [
        path.name
        for path in (train_file, validation_file, test_file)
        if not path.is_file()
    ]
    if missing_files:
        raise FileNotFoundError(f"data-dir 中缺少文件：{', '.join(missing_files)}。")

    device, dtype = get_device(local_rank if distributed else None)
    # 允许支持 Tensor Core 的 GPU 为 FP32 矩阵乘法使用 TF32。
    # 训练主体仍是 BF16/FP16；该设置只加速模型中保留为 FP32 的算子。
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    logger.log(
        "run_start",
        hostname=socket.gethostname(),
        platform=platform.platform(),
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        transformers_version=package_version("transformers"),
        accelerate_version=package_version("accelerate"),
        peft_version=package_version("peft"),
        datasets_version=package_version("datasets"),
        torchvision_version=package_version("torchvision"),
        triton_version=package_version("triton"),
        safetensors_version=package_version("safetensors"),
        sentencepiece_version=package_version("sentencepiece"),
        bitsandbytes_version=package_version("bitsandbytes"),
        torchaudio_version=package_version("torchaudio"),
        cuda_runtime_version=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version(),
        distributed=distributed,
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        device=str(device),
        dtype=str(dtype).removeprefix("torch."),
        model=str(args.model),
        data_dir=str(args.data_dir),
        output_dir=str(args.output_dir),
        batch_size_per_device=args.batch_size,
        eval_batch_size_per_device=args.eval_batch_size,
        global_batch_size=args.batch_size * world_size,
        num_workers=args.num_workers,
        steps=args.steps,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        eval_every=args.eval_every,
        save_every=args.save_every,
        log_every=args.log_every,
        diagnostics_every=args.diagnostics_every,
        gradient_checkpointing=args.gradient_checkpointing,
        tensorboard_log_dir=str(logger.tensorboard_dir) if logger.writer else None,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        nccl_p2p_disable=os.environ.get("NCCL_P2P_DISABLE"),
        nccl_ib_disable=os.environ.get("NCCL_IB_DISABLE"),
        pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        **device_metrics(device),
        **resource_metrics(device),
    )

    processor_started_at = time.perf_counter()
    processor = load_chat_processor(args.model)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    logger.log(
        "processor_loaded",
        duration_seconds=time.perf_counter() - processor_started_at,
        tokenizer_vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        **resource_metrics(device),
    )

    # 单卡直接把权重加载到 GPU，避免先在 CPU 完整构造 12B 模型再复制导致内存峰值。
    # SDPA 使用 PyTorch 优化的注意力实现，兼容性比额外安装 FlashAttention 更稳定。
    device_map = {"": device} if device.type == "cuda" else None
    rank0_print(rank, f"loading model directly on {device}", flush=True)
    logger.log("model_load_start", **resource_metrics(device))
    synchronize_device(device)
    model_load_started_at = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        device_map=device_map,
    )
    if device.type != "cuda":
        model = model.to(device)
    synchronize_device(device)
    rank0_print(rank, "model loaded", flush=True)
    if is_main_process(rank):
        logger.log(
            "model_load_end",
            duration_seconds=time.perf_counter() - model_load_started_at,
            **model_metrics(model),
            **resource_metrics(device),
        )
    # KV cache 只用于自回归推理；训练时关闭可节省显存。
    model.config.use_cache = False
    if args.gradient_checkpointing:
        # 显存不足时才开启激活重计算。当前 24 GB 配置关闭后实测更快且仍有显存余量。
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    # 冻结基座权重，只注入并训练低秩 adapter，显著降低可训练参数和优化器状态占用。
    lora_setup_started_at = time.perf_counter()
    lora_target_pattern = infer_lora_target_pattern(model, args.lora_target_pattern)
    lora_target_modules = validate_lora_targets(model, lora_target_pattern, rank)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=lora_target_pattern,
        ),
    )
    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank])
    if is_main_process(rank):
        trainable_model = model.module if isinstance(model, DistributedDataParallel) else model
        trainable_model.print_trainable_parameters()
        logger.log(
            "model_ready",
            lora_target_modules=lora_target_modules,
            lora_target_pattern=lora_target_pattern,
            lora_setup_seconds=time.perf_counter() - lora_setup_started_at,
            gradient_checkpointing=args.gradient_checkpointing,
            use_cache=False,
            **model_metrics(model),
            **resource_metrics(device),
        )

    # JSONL 数据先统一加载，再通过相同聊天模板离线 token 化。
    dataset_load_started_at = time.perf_counter()
    dataset = load_dataset(
        "json",
        data_files={
            "train": str(train_file),
            "validation": str(validation_file),
            "test": str(test_file),
        },
    )
    logger.log(
        "dataset_loaded",
        duration_seconds=time.perf_counter() - dataset_load_started_at,
        train_records=len(dataset["train"]),
        validation_records=len(dataset["validation"]),
        test_records=len(dataset["test"]),
        **resource_metrics(device),
    )
    encode = lambda example: encode_example(example, processor, args.max_length)
    # 多卡仅由 rank 0 首次生成 Hugging Face map 缓存，其他 rank 等待后复用，
    # 防止多个进程同时处理并写同一个缓存文件。
    if distributed and not is_main_process(rank):
        dist.barrier()
    tokenize_started_at = time.perf_counter()
    train_data = dataset["train"].map(encode, remove_columns=dataset["train"].column_names)
    validation_data = dataset["validation"].map(
        encode,
        remove_columns=dataset["validation"].column_names,
    )
    test_data = dataset["test"].map(encode, remove_columns=dataset["test"].column_names)
    if distributed and is_main_process(rank):
        dist.barrier()
    if distributed:
        dist.barrier()
    if is_main_process(rank):
        logger.log(
            "dataset_tokenized",
            duration_seconds=time.perf_counter() - tokenize_started_at,
            train=dataset_metrics(train_data),
            validation=dataset_metrics(validation_data),
            test=dataset_metrics(test_data),
            **resource_metrics(device),
        )

    # partial 是可序列化的 collate callable，可安全传给多进程 DataLoader；
    # lambda 在 spawn 模式下无法可靠序列化。
    collator = partial(collate, pad_token_id=tokenizer.pad_token_id)
    train_sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank, shuffle=True) if distributed else None
    validation_sampler = DistributedEvalSampler(validation_data, world_size, rank) if distributed else None
    test_sampler = DistributedEvalSampler(test_data, world_size, rank) if distributed else None
    # 性能优化：
    # 1. 两个 worker 在 CPU 侧并行拼 batch，避免主进程串行准备数据；
    # 2. pin_memory 配合 non_blocking H2D 拷贝，允许数据传输与 CPU 工作重叠；
    # 3. persistent_workers 避免每轮数据耗尽时反复创建子进程；
    # 4. prefetch_factor=2 让每个 worker 预取两批，降低 GPU 等待概率。
    loader_options = {
        "collate_fn": collator,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    if args.num_workers > 0:
        loader_options["prefetch_factor"] = 2
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        **loader_options,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.eval_batch_size,
        sampler=validation_sampler,
        **loader_options,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=args.eval_batch_size,
        sampler=test_sampler,
        **loader_options,
    )

    # 只把 LoRA 参数交给优化器，冻结的 12B 基座不创建梯度和优化器状态。
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    # fused AdamW 把多个逐张量 CUDA 更新合成更少的 kernel，降低 LoRA 小张量更新的启动开销。
    # 部分平台不支持 fused=True，因此保留普通 AdamW 的兼容回退。
    optimizer_fused = device.type == "cuda"
    try:
        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=args.learning_rate,
            fused=optimizer_fused,
        )
    except (RuntimeError, TypeError):
        optimizer_fused = False
        optimizer = torch.optim.AdamW(trainable_parameters, lr=args.learning_rate)
    train_iterator = iter(train_loader)
    epoch = 0
    best_loss = float("inf")
    cumulative_samples = 0
    cumulative_input_tokens = 0
    cumulative_target_tokens = 0
    cumulative_loss_sum = 0.0
    loss_ema = None
    minimum_loss = float("inf")
    maximum_loss = float("-inf")
    current_step = 0
    training_started_at = time.perf_counter()
    logger.log(
        "training_start",
        train_batches_per_rank=len(train_loader),
        validation_batches_per_rank=len(validation_loader),
        test_batches_per_rank=len(test_loader),
        estimated_epochs=args.steps * args.batch_size * world_size / len(train_data),
        optimizer="AdamW",
        optimizer_fused=optimizer_fused,
        optimizer_betas=optimizer.defaults["betas"],
        optimizer_epsilon=optimizer.defaults["eps"],
        optimizer_weight_decay=optimizer.defaults["weight_decay"],
        **resource_metrics(device),
    )
    try:
        for step in range(1, args.steps + 1):
            current_step = step
            step_started_at = time.perf_counter()
            data_started_at = time.perf_counter()
            try:
                batch = next(train_iterator)
            except StopIteration:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                train_iterator = iter(train_loader)
                batch = next(train_iterator)
            data_duration = time.perf_counter() - data_started_at

            model.train()
            # set_to_none=True 不写零张量，减少显存写入并允许优化器跳过无梯度参数。
            optimizer.zero_grad(set_to_none=True)
            reset_peak_memory_stats(device)
            compute_started_at = time.perf_counter()
            device_batch = move_to_device(batch, device)
            outputs = model(**device_batch)
            diagnostics_due = (
                step == 1
                or step % args.diagnostics_every == 0
                or step == args.steps
            )
            local_metrics = batch_metrics(
                outputs,
                device_batch,
                include_accuracy=diagnostics_due,
            )
            outputs.loss.backward()
            # 后续只需要已提取的标量，尽早释放包含大体积 logits 的 outputs 引用。
            del outputs
            # 梯度范数、参数范数和全词表准确率都会遍历大张量或触发 GPU 同步。
            # 每 diagnostics_every 步采样一次，避免“为了监控而拖慢每个训练步”。
            gradient_norm = (
                parameter_l2_norm(trainable_parameters, "grad")
                if diagnostics_due
                else None
            )
            optimizer.step()
            parameter_norm = (
                parameter_l2_norm(trainable_parameters)
                if diagnostics_due
                else None
            )
            # CUDA 默认异步执行；同步后统计的 compute_seconds 和显存峰值才是实际完成值。
            synchronize_device(device)
            compute_duration = time.perf_counter() - compute_started_at
            step_duration = time.perf_counter() - step_started_at
            reduced = reduce_sum(
                torch.stack(
                    [
                        local_metrics["loss_sum"],
                        local_metrics["samples"],
                        local_metrics["input_tokens"],
                        local_metrics["padded_capacity_tokens"],
                        local_metrics["target_tokens"],
                        local_metrics["correct_tokens"],
                    ]
                ),
                device,
            )
            data_duration, compute_duration, step_duration = reduce_max(
                [data_duration, compute_duration, step_duration],
                device,
            )
            (
                loss_sum,
                samples,
                input_tokens,
                padded_capacity_tokens,
                target_tokens,
                correct_tokens,
            ) = reduced
            # loss_sum 按有效目标 token 汇总，多卡和动态长度 batch 下仍可得到正确加权平均。
            train_loss = loss_sum / max(target_tokens, 1)
            cumulative_samples += int(samples)
            cumulative_input_tokens += int(input_tokens)
            cumulative_target_tokens += int(target_tokens)
            cumulative_loss_sum += loss_sum
            loss_ema = train_loss if loss_ema is None else 0.98 * loss_ema + 0.02 * train_loss
            minimum_loss = min(minimum_loss, train_loss)
            maximum_loss = max(maximum_loss, train_loss)
            elapsed = time.perf_counter() - training_started_at
            diagnostic_metrics = {}
            if diagnostics_due:
                diagnostic_metrics = {
                    "token_accuracy": correct_tokens / max(target_tokens, 1),
                    "gradient_norm": gradient_norm,
                    "parameter_norm": parameter_norm,
                    "gradient_to_parameter_ratio": gradient_norm
                    / max(parameter_norm, 1e-12),
                    "gradient_norm_is_finite": math.isfinite(gradient_norm),
                }

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                logger.log(
                    "train_step",
                    step=step,
                    steps=args.steps,
                    epoch=epoch + 1,
                    epoch_progress=cumulative_samples / len(train_data),
                    progress_percent=100 * step / args.steps,
                    loss=train_loss,
                    loss_ema=loss_ema,
                    loss_running_average=cumulative_loss_sum / max(cumulative_target_tokens, 1),
                    loss_minimum=minimum_loss,
                    loss_maximum=maximum_loss,
                    perplexity=perplexity(train_loss),
                    learning_rate=optimizer.param_groups[0]["lr"],
                    loss_is_finite=math.isfinite(train_loss),
                    diagnostics_collected=diagnostics_due,
                    samples=int(samples),
                    input_tokens=int(input_tokens),
                    padding_tokens=int(padded_capacity_tokens - input_tokens),
                    target_tokens=int(target_tokens),
                    input_tokens_per_sample=input_tokens / max(samples, 1),
                    target_tokens_per_sample=target_tokens / max(samples, 1),
                    non_padding_percent=100
                    * input_tokens
                    / max(padded_capacity_tokens, 1),
                    target_token_percent=100 * target_tokens / max(input_tokens, 1),
                    data_seconds=data_duration,
                    compute_seconds=compute_duration,
                    step_seconds=step_duration,
                    samples_per_second=samples / max(step_duration, 1e-9),
                    input_tokens_per_second=input_tokens / max(step_duration, 1e-9),
                    target_tokens_per_second=target_tokens / max(step_duration, 1e-9),
                    cumulative_samples=cumulative_samples,
                    cumulative_input_tokens=cumulative_input_tokens,
                    cumulative_target_tokens=cumulative_target_tokens,
                    elapsed_seconds=elapsed,
                    average_step_seconds=elapsed / step,
                    steps_per_second=step / max(elapsed, 1e-9),
                    average_samples_per_second=cumulative_samples / max(elapsed, 1e-9),
                    average_input_tokens_per_second=cumulative_input_tokens
                    / max(elapsed, 1e-9),
                    average_target_tokens_per_second=cumulative_target_tokens
                    / max(elapsed, 1e-9),
                    eta_seconds=(args.steps - step) * elapsed / step,
                    **diagnostic_metrics,
                    **resource_metrics(device),
                )

            # 验证需要遍历完整验证集，频率过高会让 GPU 大量时间不在反向传播。
            # 默认每 25 步验证一次，在收敛观测和训练吞吐之间取得平衡。
            if step % args.eval_every == 0 or step == args.steps:
                validation_metrics = evaluate(model, validation_loader, device)
                is_best = validation_metrics["loss"] < best_loss
                logger.log(
                    "validation",
                    step=step,
                    is_best=is_best,
                    best_validation_loss=min(best_loss, validation_metrics["loss"]),
                    **validation_metrics,
                    **resource_metrics(device),
                )
                if is_best:
                    best_loss = validation_metrics["loss"]
                    if is_main_process(rank):
                        save_adapter_with_metrics(
                            model,
                            processor,
                            args.output_dir / "best",
                            logger,
                            device,
                            "best",
                            step,
                        )
                if distributed:
                    dist.barrier()

            # 仅 rank 0 写 checkpoint，避免多进程同时写同一路径损坏文件。
            if is_main_process(rank) and step % args.save_every == 0:
                save_adapter_with_metrics(
                    model,
                    processor,
                    args.output_dir / f"checkpoint-{step:06d}",
                    logger,
                    device,
                    "periodic",
                    step,
                )
            if distributed and step % args.save_every == 0:
                dist.barrier()
    except KeyboardInterrupt:
        if is_main_process(rank):
            # 手动中断时保存独立目录，既保留当前进度，也不覆盖上一次完整训练结果。
            save_adapter_with_metrics(
                model,
                processor,
                args.output_dir / "interrupted",
                logger,
                device,
                "interrupted",
                current_step,
            )
            logger.log(
                "run_interrupted",
                step=current_step,
                elapsed_seconds=time.perf_counter() - training_started_at,
                **resource_metrics(device),
            )
            logger.close()
        raise

    # 完整训练结束后保存最终 adapter；best 目录仍保留验证集 loss 最低的版本。
    if is_main_process(rank):
        save_adapter_with_metrics(
            model,
            processor,
            args.output_dir,
            logger,
            device,
            "final",
            args.steps,
        )
    if distributed:
        dist.barrier()
    # 测试集只在训练和模型选择全部结束后评估，避免测试数据参与调参。
    test_metrics = evaluate(model, test_loader, device)
    logger.log(
        "test",
        step=args.steps,
        **test_metrics,
        **resource_metrics(device),
    )
    logger.log(
        "run_completed",
        steps=args.steps,
        best_validation_loss=best_loss,
        test_loss=test_metrics["loss"],
        total_training_seconds=time.perf_counter() - training_started_at,
        total_run_seconds=time.perf_counter() - run_started_at,
        cumulative_samples=cumulative_samples,
        cumulative_input_tokens=cumulative_input_tokens,
        cumulative_target_tokens=cumulative_target_tokens,
        **resource_metrics(device),
    )
    logger.close()


def main():
    """初始化运行环境，并保证异常退出时也清理分布式资源。"""
    distributed, rank, local_rank, world_size = setup_distributed()
    try:
        run_training(distributed, rank, local_rank, world_size)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
