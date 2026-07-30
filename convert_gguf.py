import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
if output_root := os.environ.get("GEMINI_DATA_OUT"):
    DEFAULT_MODEL_DIR = Path(output_root) / "merged/gemma4-e2b-toolcall-r16"
    DEFAULT_OUTPUT_DIR = Path(output_root) / "gguf"
else:
    DEFAULT_MODEL_DIR = PROJECT_ROOT / "merged/gemma4-e2b-toolcall-r16"
    DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "gguf"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=PROJECT_ROOT.parent / "llama.cpp",
    )
    parser.add_argument("--quantization", default="Q4_K_M")
    parser.add_argument("--outtype", choices=("f16", "bf16"), default="f16")
    parser.add_argument("--stem", default="")
    parser.add_argument("--skip-mmproj", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run(command):
    print(shlex.join(map(str, command)), flush=True)
    subprocess.run(command, check=True)


def read_architecture(model_dir):
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"未找到模型配置：{config_path}")
    config = json.loads(config_path.read_text())
    architectures = config.get("architectures") or []
    if not architectures:
        raise ValueError("config.json 未声明 architectures。")
    return architectures[0]


def assert_converter_supports(converter, architecture):
    result = subprocess.run(
        [sys.executable, converter, "--print-supported-models"],
        check=True,
        capture_output=True,
        text=True,
    )
    if architecture not in result.stdout + result.stderr:
        raise ValueError(f"当前 llama.cpp 不支持模型架构：{architecture}")


def find_quantizer(root):
    names = ("llama-quantize", "llama-quantize.exe")
    for directory in (root / "build/bin", root):
        for name in names:
            path = directory / name
            if path.is_file():
                return path
    raise FileNotFoundError("未找到 llama-quantize。")


def build_quantizer(root):
    if shutil.which("cmake") is None:
        raise FileNotFoundError("未找到 cmake，无法构建 llama-quantize。")
    configure = ["cmake", "-S", root, "-B", root / "build"]
    if platform.system() == "Darwin":
        configure.append("-DGGML_METAL=ON")
    run(configure)
    run(["cmake", "--build", root / "build", "--target", "llama-quantize", "--parallel"])
    return find_quantizer(root)


def get_quantizer(root):
    try:
        return find_quantizer(root)
    except FileNotFoundError:
        return build_quantizer(root)


def prepare_output_dir(output_dir, model_dir, llama_cpp_dir):
    protected_paths = (model_dir, llama_cpp_dir)
    if any(output_dir == path or output_dir in path.parents for path in protected_paths):
        raise ValueError("输出目录不能是模型目录、llama.cpp 目录或它们的父目录。")
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(f"输出路径不是目录：{output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)


def convert(converter, model_dir, output_path, outtype, mmproj=False, dry_run=False):
    command = [
        sys.executable,
        converter,
        model_dir,
        "--outfile",
        output_path,
        "--outtype",
        outtype,
        "--use-temp-file",
    ]
    if mmproj:
        command.append("--mmproj")
    if dry_run:
        command.append("--dry-run")
    run(command)
    if not dry_run and (not output_path.is_file() or output_path.stat().st_size == 0):
        raise RuntimeError(f"转换器未生成输出文件：{output_path}")


def main():
    args = parse_args()
    model_dir = args.model_dir.resolve()
    output_dir = args.output_dir.resolve()
    llama_cpp_dir = args.llama_cpp_dir.resolve()
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"

    if not model_dir.is_dir():
        raise FileNotFoundError(f"未找到合并后的模型：{model_dir}")
    if not converter.is_file():
        raise FileNotFoundError(f"未找到转换器：{converter}")

    architecture = read_architecture(model_dir)
    assert_converter_supports(converter, architecture)
    stem = args.stem or model_dir.name
    f16_model = output_dir / f"{stem}-{args.outtype}.gguf"
    mmproj_model = output_dir / f"mmproj-{stem}-{args.outtype}.gguf"
    quantized = output_dir / f"{stem}-{args.quantization.lower()}.gguf"

    if args.dry_run:
        convert(converter, model_dir, f16_model, args.outtype, dry_run=True)
        if not args.skip_mmproj:
            convert(converter, model_dir, mmproj_model, args.outtype, mmproj=True, dry_run=True)
        return

    prepare_output_dir(output_dir, model_dir, llama_cpp_dir)
    convert(converter, model_dir, f16_model, args.outtype)

    if not args.skip_mmproj:
        convert(converter, model_dir, mmproj_model, args.outtype, mmproj=True)

    run([get_quantizer(llama_cpp_dir), f16_model, quantized, args.quantization])

    print(quantized)
    if not args.skip_mmproj:
        print(mmproj_model)


if __name__ == "__main__":
    main()
