import argparse
import itertools
import os
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoProcessor


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = os.environ.get("GEMINI_PRETRAIN", "google/gemma-4-12b-it")
DEFAULT_DATA_DIR = Path(os.environ.get("GEMINI_DATA_IN1", PROJECT_ROOT / "data"))
if output_root := os.environ.get("GEMINI_DATA_OUT"):
    DEFAULT_OUTPUT_DIR = Path(output_root) / "gemma4-12b-peft"
else:
    DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "adapters/gemma4-12b-peft"


TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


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


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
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
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            loss = model(**move_to_device(batch, device)).loss
            total_loss += loss.float().item()
    return total_loss / len(loader)


def save_adapter(model, processor, directory):
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory, safe_serialization=True)
    processor.save_pretrained(directory)


def main():
    args = parse_args()
    train_file = args.data_dir / "train.jsonl"
    test_file = args.data_dir / "test.jsonl"
    if not train_file.is_file() or not test_file.is_file():
        raise FileNotFoundError("data-dir 中必须包含 train.jsonl 和 test.jsonl。")

    device, dtype = get_device()
    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=TARGET_MODULES,
        ),
    )
    model.print_trainable_parameters()

    dataset = load_dataset(
        "json",
        data_files={"train": str(train_file), "test": str(test_file)},
    )
    encode = lambda example: encode_example(example, processor, args.max_length)
    train_data = dataset["train"].map(encode, remove_columns=dataset["train"].column_names)
    test_data = dataset["test"].map(encode, remove_columns=dataset["test"].column_names)
    collator = lambda features: collate(features, tokenizer.pad_token_id)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, collate_fn=collator)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    batches = itertools.cycle(train_loader)
    best_loss = float("inf")
    try:
        for step in range(1, args.steps + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = model(**move_to_device(next(batches), device)).loss
            loss.backward()
            optimizer.step()

            if step % args.eval_every == 0 or step == args.steps:
                validation_loss = evaluate(model, test_loader, device)
                print(f"step={step} train_loss={loss.float().item():.4f} validation_loss={validation_loss:.4f}")
                if validation_loss < best_loss:
                    best_loss = validation_loss
                    save_adapter(model, processor, args.output_dir / "best")

            if step % args.save_every == 0:
                save_adapter(model, processor, args.output_dir / f"checkpoint-{step:06d}")
    except KeyboardInterrupt:
        save_adapter(model, processor, args.output_dir / "interrupted")
        raise

    save_adapter(model, processor, args.output_dir)


if __name__ == "__main__":
    main()
