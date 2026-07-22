import argparse
import os
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoProcessor


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = os.environ.get("GEMINI_PRETRAIN", "google/gemma-4-12b-it")
if output_root := os.environ.get("GEMINI_DATA_OUT"):
    DEFAULT_ADAPTER_DIR = Path(output_root) / "gemma4-12b-peft/best"
    DEFAULT_OUTPUT_DIR = Path(output_root) / "merged/gemma4-12b-it"
else:
    DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "adapters/gemma4-12b-peft/best"
    DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "merged/gemma4-12b-it"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=DEFAULT_ADAPTER_DIR,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--max-shard-size", default="5GB")
    return parser.parse_args()


def prepare_output_dir(output_dir, adapter_dir):
    output_dir = output_dir.resolve()
    adapter_dir = adapter_dir.resolve()
    if output_dir == adapter_dir or output_dir in adapter_dir.parents:
        raise ValueError("输出目录不能是适配器目录或其父目录。")
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(f"输出路径不是目录：{output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    return output_dir


def main():
    args = parse_args()
    adapter_dir = args.adapter_dir.resolve()
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"未找到 PEFT 适配器：{adapter_dir}")
    output_dir = prepare_output_dir(args.output_dir, adapter_dir)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload(safe_merge=True)
    model.save_pretrained(
        output_dir,
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )
    AutoProcessor.from_pretrained(args.model).save_pretrained(output_dir)
    print(output_dir)


if __name__ == "__main__":
    main()
