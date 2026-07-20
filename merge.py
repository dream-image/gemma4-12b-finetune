import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoProcessor


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-4-12b-it")
    parser.add_argument("--adapter-dir", type=Path, default=Path("adapters/gemma4-12b-peft/best"))
    parser.add_argument("--output-dir", type=Path, default=Path("merged/gemma4-12b-it"))
    parser.add_argument("--max-shard-size", default="5GB")
    return parser.parse_args()


def main():
    args = parse_args()
    if not (args.adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"未找到 PEFT 适配器：{args.adapter_dir}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, args.adapter_dir)
    model = model.merge_and_unload(safe_merge=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(
        args.output_dir,
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )
    AutoProcessor.from_pretrained(args.model).save_pretrained(args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
