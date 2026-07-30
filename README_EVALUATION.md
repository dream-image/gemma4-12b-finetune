# Base vs Tool Calling Fine-tune 双轨评测

本目录提供两条独立评测线：

- 业务 Tool Calling：`scripts/eval_business.py`
- 通用问答/过度 Tool 化：`scripts/eval_general.py`

不要把业务指标和通用能力合成一个总分。

## 0. 模型准备

先确认 Ollama 模型存在：

```bash
ollama list
```

### 加入 Qwen 微调量化版本

如果要把 Qwen 微调量化版本放进同一套数据和评测口径，先把 Qwen GGUF 注册到 Ollama。示例：

```bash
cd /Users/hanyuye/gemma4-12b-finetune

OLLAMA_MODEL_NAME=qwen-toolcall:q5_k_m \
OLLAMA_MODEL_FILE=/Users/hanyuye/models/finetuned/qwen-toolcall-q5_k_m.gguf \
bash scripts/ollama.sh qwen

OLLAMA_MODEL_NAME=qwen-toolcall:q4_k_m \
OLLAMA_MODEL_FILE=/Users/hanyuye/models/finetuned/qwen-toolcall-q4_k_m.gguf \
bash scripts/ollama.sh qwen
```

然后在完整评测里追加 Qwen：

```bash
cd /Users/hanyuye/gemma4-12b-finetune

QWEN_MODELS="qwen-toolcall:q5_k_m qwen-toolcall:q4_k_m" \
QWEN_MODEL_FILES="qwen-toolcall:q5_k_m=/Users/hanyuye/models/finetuned/qwen-toolcall-q5_k_m.gguf qwen-toolcall:q4_k_m=/Users/hanyuye/models/finetuned/qwen-toolcall-q4_k_m.gguf" \
RUN_ID="$(date +%Y%m%d-%H%M%S)-gemma-qwen" \
UV_CACHE_DIR=/private/tmp/uv-cache \
./scripts/run_full_quant_eval.sh
```

说明：

- 业务评测仍使用 `data/test.jsonl`。
- 通用评测仍使用 `data/eval/general_eval_v1.jsonl`。
- 指标、超参、timeout、num_predict 与 Gemma 保持一致。
- prompt 模板默认 `auto`：Gemma 使用 Gemma `<|turn>`，Qwen 使用 ChatML，避免因为模板错误导致不公平。

公平矩阵建议：

- Base F16
- Fine-tuned F16
- Base Q4_K_M
- Fine-tuned Q4_K_M
- Fine-tuned Q3_K_S

如果缺 Base F16/Base Q4_K_M，不要用官方其他量化版本替代。应从同一个 HF base 转 GGUF，再独立量化 Q4_K_M。

### 补齐微调模型量化档位

默认从 `/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-f16.gguf` 生成缺失档位，并自动注册 Ollama：

```bash
cd /Users/hanyuye/gemma4-12b-finetune
./scripts/quantize_finetuned.sh q8_0 q5_k_m q4_0 q3_k_m
```

已有文件默认跳过；如需强制重做：

```bash
FORCE=1 ./scripts/quantize_finetuned.sh q8_0 q5_k_m q4_0 q3_k_m
```

只生成 GGUF、不注册 Ollama：

```bash
CREATE_OLLAMA=0 ./scripts/quantize_finetuned.sh q8_0 q5_k_m q4_0 q3_k_m
```

## 1. 重合检查

如需重新生成通用评测集：

```bash
cd /Users/hanyuye/gemma4-12b-finetune
UV_CACHE_DIR=/private/tmp/uv-cache uv run python scripts/generate_general_eval.py
```

```bash
cd /Users/hanyuye/gemma4-12b-finetune
UV_CACHE_DIR=/private/tmp/uv-cache uv run python scripts/check_eval_overlap.py
```

输出：

- `eval_results/general_eval_overlap_report.json`
- `eval_results/general_eval_overlap_review.csv`

数据状态只标记为 `candidate_for_human_review`，不能自动宣称最终人工审核完成。

## 2. 业务评测

```bash
UV_CACHE_DIR=/private/tmp/uv-cache uv run python scripts/eval_business.py \
  --models gemma4-e2b-toolcall-r16:f16 \
    gemma4-e2b-toolcall-r16:q8_0 \
    gemma4-e2b-toolcall-r16:q5_k_m \
    gemma4-e2b-toolcall-r16:q4_k_m \
    gemma4-e2b-toolcall-r16:q4_0 \
    gemma4-e2b-toolcall-r16:q3_k_m \
    gemma4-e2b-toolcall-r16:q3_k_s \
    gemma4-e2b-toolcall-r16:q2_k \
    gemma4-e2b-it-base:q4_0 \
  --input data/test.jsonl \
  --output-dir eval_results/business \
  --with-tool-schema \
  --timeout 240 \
  --num-predict 256
```

## 3. 通用评测

```bash
UV_CACHE_DIR=/private/tmp/uv-cache uv run python scripts/eval_general.py \
  --models gemma4-e2b-toolcall-r16:f16 \
    gemma4-e2b-toolcall-r16:q8_0 \
    gemma4-e2b-toolcall-r16:q5_k_m \
    gemma4-e2b-toolcall-r16:q4_k_m \
    gemma4-e2b-toolcall-r16:q4_0 \
    gemma4-e2b-toolcall-r16:q3_k_m \
    gemma4-e2b-it-base:q4_0 \
  --input data/eval/general_eval_v1.jsonl \
  --output-dir eval_results/general \
  --modes plain schema \
  --timeout 240 \
  --num-predict 256
```

Q3_K_S 只建议冒烟：

```bash
UV_CACHE_DIR=/private/tmp/uv-cache uv run python scripts/eval_general.py \
  --models gemma4-e2b-toolcall-r16:q3_k_s \
  --limit 50 \
  --modes plain schema
```

## 4. 性能评测

```bash
UV_CACHE_DIR=/private/tmp/uv-cache uv run python scripts/eval_performance.py \
  --models gemma4-e2b-toolcall-r16:f16 \
    gemma4-e2b-toolcall-r16:q8_0 \
    gemma4-e2b-toolcall-r16:q5_k_m \
    gemma4-e2b-toolcall-r16:q4_k_m \
    gemma4-e2b-toolcall-r16:q4_0 \
    gemma4-e2b-toolcall-r16:q3_k_m \
    gemma4-e2b-toolcall-r16:q3_k_s \
    gemma4-e2b-toolcall-r16:q2_k \
    gemma4-e2b-it-base:q4_0 \
  --model-files gemma4-e2b-toolcall-r16:f16=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-f16.gguf \
    gemma4-e2b-toolcall-r16:q8_0=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q8_0.gguf \
    gemma4-e2b-toolcall-r16:q5_k_m=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q5_k_m.gguf \
    gemma4-e2b-toolcall-r16:q4_k_m=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q4_k_m.gguf \
    gemma4-e2b-toolcall-r16:q4_0=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q4_0.gguf \
    gemma4-e2b-toolcall-r16:q3_k_m=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q3_k_m.gguf \
    gemma4-e2b-toolcall-r16:q3_k_s=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q3_k_s.gguf \
    gemma4-e2b-toolcall-r16:q2_k=/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q2_k.gguf \
    gemma4-e2b-it-base:q4_0=/Users/hanyuye/models/base/gemma-4-E2B_q4_0-it.gguf
```

## 5. 双盲评审

先跑通用评测生成 predictions，然后：

```bash
UV_CACHE_DIR=/private/tmp/uv-cache uv run python scripts/build_blind_review.py \
  --prediction-files eval_results/general/<run_id>/*.plain.general.predictions.jsonl \
  --pairs base-f16-model,finetuned-f16-model base-q4-model,finetuned-q4-model
```

人工填完 `eval_results/blind_review_tasks.csv` 后：

```bash
UV_CACHE_DIR=/private/tmp/uv-cache uv run python scripts/summarize_blind_review.py
```

## 6. 最终报告

```bash
UV_CACHE_DIR=/private/tmp/uv-cache uv run python scripts/generate_final_report.py \
  --eval-results eval_results
```

输出：

- `eval_results/final/<run_id>/final_model_comparison.csv`
- `eval_results/final/<run_id>/final_model_comparison.json`
- `eval_results/final/<run_id>/FINAL_EVALUATION_REPORT.md`

如果要指定某次评测产物：

```bash
UV_CACHE_DIR=/private/tmp/uv-cache uv run python scripts/generate_final_report.py \
  --business-dir eval_results/business/<run_id> \
  --general-dir eval_results/general/<run_id> \
  --performance-dir eval_results/performance/<run_id> \
  --output-dir eval_results/final/<run_id> \
  --run-id <run_id>
```

## 仍需人工完成

- Base F16/Base Q4_K_M 若不存在，需要按同源转换和量化生成。
- 通用能力人工双盲评审需要人工打分。
- overlap review 中高风险样本需要人工复核。
