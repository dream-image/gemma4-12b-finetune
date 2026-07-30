# VirtAI 训练环境记录

更新时间：2026-07-23

## 持久化路径

| 类型 | 路径 | 环境变量 | 开发环境 | 离线训练 |
| --- | --- | --- | --- | --- |
| 代码 | `/gemini/code` | `GEMINI_CODE` | 可读写、持久化 | 只读 |
| 数据集 | `/gemini/data-1` | `GEMINI_DATA_IN1` | 只读、持久化 | 只读 |
| 模型 | `/gemini/pretrain` | `GEMINI_PRETRAIN` | 只读、持久化 | 只读 |
| 结果集 | `/gemini/output` | `GEMINI_DATA_OUT` | 不一定挂载 | 可读写、持久化 |
| 容器存储 | 上述路径以外 | 无 | 可读写、重启销毁 | 可读写、重启销毁 |

容器内通过 `pip` 安装的包不会在下次启动时保留，必须写入自定义镜像。

## 当前挂载

```text
代码：/gemini/code/gemma4-12b-finetune
数据：/gemini/data-1/data
模型：/gemini/pretrain/gemma-4-E2B-it
模型大小：9.6GB
```

`GEMINI_DATA_IN1` 和 `GEMINI_PRETRAIN` 指向挂载根目录，训练参数必须使用其下的实际子目录。

## 当前自定义镜像

```text
镜像 ID：86082
镜像名称：自定义镜像
创建时间：2026-07-23 19:53
```

基础镜像：

```text
PyTorch 2.2.2
CUDA 12.1
Python 3.11
Ubuntu 22.04
```

Dockerfile：

```dockerfile
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    && pip config set global.timeout 600 \
    && python3 -m pip install --no-cache-dir \
        "torch==2.8.0" \
        "torchvision==0.23.0" \
        "transformers>=5.4.0,<6" \
        "accelerate>=1.12.0" \
        "peft>=0.19.0" \
        "datasets>=4.0.0" \
        "pillow>=11.0.0" \
        "safetensors>=0.6.0" \
        "sentencepiece>=0.2.0"
```

这个镜像没有升级 `torchaudio`，也没有限制 `datasets` 主版本，因此启动后的实际环境是 `torchaudio 2.2.2+cu121` 和 `datasets 5.0.0`。

## 下一版镜像修正

```dockerfile
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    && pip config set global.timeout 600 \
    && python3 -m pip install --no-cache-dir \
        "torch==2.8.0" \
        "torchvision==0.23.0" \
        "torchaudio==2.8.0" \
        "transformers>=5.4.0,<6" \
        "accelerate>=1.12.0,<2" \
        "peft>=0.19.0,<0.20" \
        "datasets>=4.0.0,<5" \
        "pillow>=11.0.0" \
        "safetensors>=0.6.0" \
        "sentencepiece>=0.2.0" \
    && python3 -m pip check \
    && python3 -c "import torch, torchvision, torchaudio, transformers, accelerate, peft, datasets; print(torch.__version__, torchvision.__version__, torchaudio.__version__)"
```

必须同时升级 `torch`、`torchvision` 和 `torchaudio`。基础镜像的 `torchaudio 2.2.2+cu121` 与 `torch 2.8.0` 不兼容，会报：

```text
libtorchaudio.so: undefined symbol: _ZNK5torch8autograd4Node4nameEv
```

## 已验证环境

```text
Python：3.11.8
torch：2.8.0+cu128
torchvision：0.23.0
torchaudio：2.8.0+cu128
transformers：5.14.1
accelerate：1.14.0
peft：0.19.1
datasets：5.0.0
nvidia-nccl-cu12：2.27.3
Orion NCCL：2.27.5
GPU：B1.gpu.small，6062MiB
```

CUDA 张量计算已通过，PyTorch、CUDA 和 NCCL 可以正常加载。

当前容器中的 `torchaudio==2.8.0` 是启动后手动安装的临时修改。当前 `datasets==5.0.0` 来自首次镜像构建；下一版镜像通过 `datasets<5` 固定在 4.x。

## 训练验证

验证命令使用正式训练参数，输出目录与离线训练脚本保持一致：

```bash
python3 train.py \
  --model "$GEMINI_PRETRAIN/gemma-4-E2B-it" \
  --data-dir "$GEMINI_DATA_IN1/data" \
  --output-dir "${GEMINI_DATA_OUT:-/tmp}/gemma4-e2b-toolcall-r16" \
  --batch-size 2 \
  --eval-batch-size 2 \
  --steps 1500 \
  --learning-rate 2e-5 \
  --max-length 1024 \
  --lora-rank 16 \
  --lora-alpha 32 \
  --eval-every 100 \
  --save-every 100
```

旧版代码在 CPU 读取权重后通过 `.to(device)` 逐个转入 Orion GPU，传输速度约 31MB/s。2026-07-24 已改为在 CUDA 环境中通过 `device_map` 直接加载到 GPU，并增加加载前后的进度日志。MPS 环境仍保留 `.to(device)`。

Gemma 4 的视觉和音频模块使用 PEFT 不支持的 `Gemma4ClippableLinear`。LoRA 仅注入 `language_model` 下的标准 `torch.nn.Linear`，不会修改视觉和音频模块。

当前模型文件为 9.6GB，6GB GPU 不足。

资源要求：

```text
当前挂载模型：至少 24GB GPU
Gemma 4 12B FP16 LoRA：至少 48GB GPU
```

离线训练时必须把输出写入 `GEMINI_DATA_OUT`，不要写入代码目录或 `/tmp`。

## 离线训练启动命令

资源选择 A800 80GB 单卡。训练脚本会自动解析模型和数据挂载子目录、删除不兼容的 `bitsandbytes` 和 `torchaudio`，并按可见 GPU 数启动 DDP。当前正式训练参数为 `batch_size=2`、`eval_batch_size=2`、`steps=1500`、`learning_rate=2e-5`、`max_length=1024`、`lora_rank=16`、`lora_alpha=32`，输出目录为 `gemma4-e2b-toolcall-r16`。

```bash
set -euo pipefail
cd /gemini/code/gemma4-12b-finetune
bash scripts/train.sh
```

强制单卡时设置 `GEMINI_NPROC_PER_NODE=1`。
