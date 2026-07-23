import argparse
import os
import re
from pathlib import Path

import torch
import torch.distributed as dist
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Sampler
from transformers import AutoModelForCausalLM, AutoProcessor


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = os.environ.get("GEMINI_PRETRAIN", "google/gemma-4-12b-it")
DEFAULT_DATA_DIR = Path(os.environ.get("GEMINI_DATA_IN1", PROJECT_ROOT / "data"))
if output_root := os.environ.get("GEMINI_DATA_OUT"):
    DEFAULT_OUTPUT_DIR = Path(output_root) / "gemma4-12b-peft"
else:
    DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "adapters/gemma4-12b-peft"


LORA_TARGET_PATTERN = (
    r"(?:.*\.)?language_model\..*\."
    r"(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--save-every", type=int, default=25)
    return parser.parse_args()


def setup_distributed():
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
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


def rank0_print(rank, *args, **kwargs):
    if is_main_process(rank):
        print(*args, **kwargs)


def validate_lora_targets(model, rank):
    pattern = re.compile(LORA_TARGET_PATTERN)
    targets = [
        (name, module)
        for name, module in model.named_modules()
        if pattern.fullmatch(name)
    ]
    if not targets:
        raise ValueError("未找到 Gemma 4 language_model 的 LoRA 目标层。")
    unsupported = [
        f"{name} ({type(module).__name__})"
        for name, module in targets
        if not isinstance(module, torch.nn.Linear)
    ]
    if unsupported:
        raise TypeError(f"LoRA 目标层类型不受支持：{', '.join(unsupported[:5])}")
    rank0_print(rank, f"LoRA target modules: {len(targets)}", flush=True)


class DistributedEvalSampler(Sampler):
    def __init__(self, dataset, num_replicas, rank):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self):
        remaining = len(self.dataset) - self.rank
        return max(0, (remaining + self.num_replicas - 1) // self.num_replicas)


def get_device(local_rank=None):
    if torch.cuda.is_available():
        index = local_rank if local_rank is not None else 0
        return torch.device("cuda", index), torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    raise RuntimeError("需要 NVIDIA CUDA 或 Apple Silicon MPS 来训练 Gemma 4 12B。")


def encode_example(example, processor, max_length):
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

    labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :]
    return {
        "input_ids": full_ids[-max_length:],
        "labels": labels[-max_length:],
    }


def collate(features, pad_token_id):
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
    return {key: value.to(device) for key, value in batch.items()}


def evaluate(model, loader, device):
    evaluation_model = model.module if isinstance(model, DistributedDataParallel) else model
    evaluation_model.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for batch in loader:
            loss = evaluation_model(**move_to_device(batch, device)).loss
            total_loss += loss.float().item()
            total_batches += 1
    if dist.is_available() and dist.is_initialized():
        values = torch.tensor([total_loss, total_batches], dtype=torch.float64, device=device)
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        total_loss, total_batches = values.tolist()
    return total_loss / max(total_batches, 1)


def save_adapter(model, processor, directory):
    directory.mkdir(parents=True, exist_ok=True)
    if isinstance(model, DistributedDataParallel):
        model = model.module
    model.save_pretrained(directory, safe_serialization=True)
    processor.save_pretrained(directory)


def run_training(distributed, rank, local_rank, world_size):
    args = parse_args()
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
    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    device_map = {"": device} if device.type == "cuda" else None
    rank0_print(rank, f"loading model directly on {device}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        device_map=device_map,
    )
    if device.type != "cuda":
        model = model.to(device)
    rank0_print(rank, "model loaded", flush=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    validate_lora_targets(model, rank)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=LORA_TARGET_PATTERN,
        ),
    )
    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank])
    if is_main_process(rank):
        trainable_model = model.module if isinstance(model, DistributedDataParallel) else model
        trainable_model.print_trainable_parameters()

    dataset = load_dataset(
        "json",
        data_files={
            "train": str(train_file),
            "validation": str(validation_file),
            "test": str(test_file),
        },
    )
    encode = lambda example: encode_example(example, processor, args.max_length)
    if distributed and not is_main_process(rank):
        dist.barrier()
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

    collator = lambda features: collate(features, tokenizer.pad_token_id)
    train_sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank, shuffle=True) if distributed else None
    validation_sampler = DistributedEvalSampler(validation_data, world_size, rank) if distributed else None
    test_sampler = DistributedEvalSampler(test_data, world_size, rank) if distributed else None
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        collate_fn=collator,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        sampler=validation_sampler,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        sampler=test_sampler,
        collate_fn=collator,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    train_iterator = iter(train_loader)
    epoch = 0
    best_loss = float("inf")
    try:
        for step in range(1, args.steps + 1):
            try:
                batch = next(train_iterator)
            except StopIteration:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                train_iterator = iter(train_loader)
                batch = next(train_iterator)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = model(**move_to_device(batch, device)).loss
            loss.backward()
            optimizer.step()

            if step % args.eval_every == 0 or step == args.steps:
                validation_loss = evaluate(model, validation_loader, device)
                rank0_print(
                    rank,
                    f"step={step} train_loss={loss.float().item():.4f} validation_loss={validation_loss:.4f}",
                )
                if is_main_process(rank) and validation_loss < best_loss:
                    best_loss = validation_loss
                    save_adapter(model, processor, args.output_dir / "best")
                if distributed:
                    dist.barrier()

            if is_main_process(rank) and step % args.save_every == 0:
                save_adapter(model, processor, args.output_dir / f"checkpoint-{step:06d}")
            if distributed and step % args.save_every == 0:
                dist.barrier()
    except KeyboardInterrupt:
        if is_main_process(rank):
            save_adapter(model, processor, args.output_dir / "interrupted")
        raise

    if is_main_process(rank):
        save_adapter(model, processor, args.output_dir)
    if distributed:
        dist.barrier()
    test_loss = evaluate(model, test_loader, device)
    rank0_print(rank, f"final_test_loss={test_loss:.4f}")


def main():
    distributed, rank, local_rank, world_size = setup_distributed()
    try:
        run_training(distributed, rank, local_rank, world_size)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
