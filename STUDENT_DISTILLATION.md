# Student Distillation Experiment

目标：停止继续压缩 Gemma-4-E2B，改用 1.5B 学生模型承接业务 tool calling 能力，最终输出可独立部署的 GGUF/Ollama 模型。

## 1. 构建学生训练数据

先跑无教师扩充版本，确认训练链路：

```bash
cd /Users/hanyuye/gemma4-12b-finetune

UV_CACHE_DIR=/private/tmp/uv-cache uv run python scripts/build_student_distill_data.py \
  --data-dir data \
  --output-dir data_student/qwen2.5-1.5b-distill-v1 \
  --teacher-examples 0 \
  --negative-repeats 8
```

需要教师扩充时再打开 F16 教师生成：

```bash
UV_CACHE_DIR=/private/tmp/uv-cache uv run python scripts/build_student_distill_data.py \
  --data-dir data \
  --output-dir data_student/qwen2.5-1.5b-distill-v1 \
  --teacher-model gemma4-e2b-toolcall-r16:f16 \
  --teacher-examples 300 \
  --teacher-variants 2 \
  --negative-repeats 8
```

`data/test.jsonl` 只会复制到学生数据目录，满足 `train.py` 的最终测试入口；不会参与教师扩充或训练样本生成。

## 2. 下载学生基座

```bash
cd /Users/hanyuye/gemma4-12b-finetune

UV_CACHE_DIR=/private/tmp/uv-cache bash scripts/download_student_model.sh
```

默认保存到：

```text
/Users/hanyuye/models/base/Qwen2.5-1.5B-Instruct
```

## 3. 训练学生 LoRA

本地 smoke：

```bash
STUDENT_OUTPUT_DIR=adapters/student-qwen2.5-1.5b-smoke \
STUDENT_STEPS=20 \
STUDENT_BATCH_SIZE=1 \
STUDENT_EVAL_BATCH_SIZE=1 \
STUDENT_NUM_WORKERS=0 \
bash scripts/train_student_qwen15.sh
```

正式训练：

```bash
STUDENT_STEPS=1200 \
STUDENT_BATCH_SIZE=2 \
STUDENT_EVAL_BATCH_SIZE=2 \
STUDENT_DATA_DIR=data_student/qwen2.5-1.5b-distill-v1 \
bash scripts/train_student_qwen15.sh
```

云端如果有 CUDA，会自动使用 CUDA；单进程时直接 `python train.py`，不会走本地容易卡住的 torchrun rendezvous。

## 4. 合并、转换、量化、注册 Ollama

```bash
bash scripts/merge_convert_quantize_student.sh Q5_K_M Q4_K_M IQ4_XS
```

默认输出：

```text
/Users/hanyuye/models/finetuned/student-qwen2.5-1.5b-toolcall-r16-q4_k_m.gguf
```

默认 Ollama 标签：

```text
student-qwen2.5-1.5b-toolcall-r16:q5_k_m
student-qwen2.5-1.5b-toolcall-r16:q4_k_m
student-qwen2.5-1.5b-toolcall-r16:iq4_xs
```

## 5. 评测学生模型

```bash
bash scripts/eval_student.sh
```

结果会写入：

```text
eval_results/business/<run_id>/
eval_results/performance/<run_id>/
```

验收重点看：

- 文件体积是否小于 1.7 GB；
- `valid_json_when_expected_rate`；
- `tool_name_exact_rate`；
- `arguments_exact_rate`；
- `non_tool_false_call_rate`；
- `ttft_p50` 和 `output_tokens_per_second`。
