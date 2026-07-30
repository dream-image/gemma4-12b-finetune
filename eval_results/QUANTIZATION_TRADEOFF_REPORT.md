# Gemma4 E2B 量化体积、性能、质量评估报告（修正版）

更新时间：2026-07-27

## 结论先行

上一版把“官方未训练 IQ2_M”放进同一张 Tool Calling 质量表，并把 0% 直接呈现为质量结果，这个口径不严谨。修正版按数据来源重新分组：

- **训练后量化曲线**：只比较同一个训练后模型 `gemma4-e2b-toolcall-r16` 的不同量化版本：`F16`、`Q4_K_M`、`Q1_0`。
- **未训练外部对照**：官方 `IQ2_M` 没有经过业务 Tool Calling 训练，只能报告零样本业务适配表现，不能纳入训练后模型的体积-质量曲线，也不能把业务 Tool Calling 0% 解读为通用质量 0。
- **极限压缩结论**：新增 `Q1_0` 确实来自训练后的 F16 模型，不是官方未训练模型。它在业务 Tool Calling 上失败，说明当前训练后模型压到这个强度后不可用。

当前可用结论：

```text
Q4_K_M 是当前唯一仍具备业务 Tool Calling 可用性的压缩版本；
Q1_0 属于极限压缩失败样本；
官方 IQ2_M 只能说明“未训练小模型不能直接替代业务模型”，不代表其通用能力为 0；
1.5GB 目标不能靠当前常规量化直接达成，需要业务 imatrix / 更小底座 / 蒸馏路线。
```

## 数据来源

### 模型来源

| 模型 | 数据来源 | 是否训练后 | 是否纳入训练后量化曲线 | 体积 |
| --- | --- | --- | --- | ---: |
| `gemma4-e2b-toolcall-r16:f16` | `/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-f16.gguf` | 是 | 是 | Ollama 9.3GB |
| `gemma4-e2b-toolcall-r16:q4_k_m` | `/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q4_k_m.gguf` | 是，训练后 F16 直量化 | 是 | Ollama 3.4GB |
| `gemma4-e2b-toolcall-r16:q1_0` | `/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q1_0.gguf` | 是，训练后 F16 直量化 | 是，极限压缩实验组 | Ollama 2.6GB |
| `gemma-4-e2b-it:iq2_m` | `/Users/hanyuye/models/base/gemma-4-E2B-it-UD-IQ2_M.gguf` | 否 | 否，仅外部对照 | Ollama 2.3GB |

特别说明：

- `Q1_0` 是从训练后的 `F16` GGUF 直接量化得到，不是从官方未训练模型量化，也不是从 `Q4_K_M` 二次量化。
- 官方 `IQ2_M` 未经过当前业务数据训练，因此不应和微调模型一起计算“训练后压缩质量分”。

### 评估数据

完整测试集：

```text
/Users/hanyuye/gemma4-12b-finetune/data/test.jsonl
共 943 条：723 条 Tool Calling，220 条自然语言文本回复
```

本轮修正版多维评估子集：

```text
20 条 Tool Calling + 10 条文本回复
```

上一版 50 条冒烟测试：

```text
前 50 条全部是 Tool Calling 样本
适合判断工具调用冒烟，不适合代表整体质量
```

## 评估标准

### 业务 Tool Calling 指标

| 指标 | 含义 |
| --- | --- |
| `tool_name_rate` | 期望调用工具时，模型输出 JSON 中的 `tool_name` 是否正确 |
| `valid_json_rate` | 期望工具调用时，输出是否为合法 JSON |
| `json_exact_rate` | 输出 JSON 的字段和值是否与期望完全一致 |
| `exact_rate` | 输出字符串与期望完全一致 |

### 性能指标

来自 Ollama API 返回的计时字段：

| 指标 | 含义 |
| --- | --- |
| `first_request_load_ms` | `ollama stop` 后首次请求的模型加载耗时 |
| `avg_total_ms` | 单条请求平均总耗时 |
| `tokens_per_second` | 生成阶段 tokens/s |

### 综合分

综合分只在**训练后量化曲线**内计算，官方未训练模型不计综合分。

权重：

| 项 | 权重 |
| --- | ---: |
| tool_name 正确率 | 45% |
| 合法 JSON 率 | 25% |
| JSON exact | 15% |
| 模型体积 | 10% |
| 平均请求耗时 | 5% |

这不是通用大模型能力评分，只是“当前业务 Tool Calling 上线适配分”。

## 完整集已知结果

| 模型 | 样本数 | exact | JSON exact | 合法 JSON | tool_name | 总耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 微调 F16 | 943 | 71.79% | 62.14% | 99.31% | 93.91% | 2155s |
| 微调 Q4_K_M | 943 | 57.79% | 48.78% | 94.19% | 84.23% | 1362s |

解释：

- `Q4_K_M` 相比 `F16`，tool_name 下降 9.68 个百分点。
- `Q4_K_M` 仍有业务可用性，但量化损失已经明显，不能说“基本无损”。

## 修正版多维评估结果

本表使用 20 条 Tool Calling + 10 条文本回复子集。官方 IQ2_M 只作为未训练零样本参考，不进入综合分。

| 模型 | 分组 | 体积 | 加载耗时 | 平均请求耗时 | tokens/s | tool_name | 合法 JSON | JSON exact | 综合分 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 微调 F16 | 训练后曲线 | 9.3GB | 6815ms | 2184ms | 23.1 | 100% | 100% | 55% | 91.3 |
| 微调 Q4_K_M | 训练后曲线 | 3.4GB | 4270ms | 1538ms | 36.3 | 90% | 90% | 50% | 89.2 |
| 微调 Q1_0 | 训练后曲线，极限压缩 | 2.6GB | 4562ms | 5247ms | 51.4 | 0% | 0% | 0% | 11.5 |
| 官方 IQ2_M | 未训练外部对照 | 2.3GB | 3158ms | 1013ms | 34.0 | 0%* | 0%* | 0%* | N/A |

`*` 官方 IQ2_M 的 0% 是“未训练模型在当前业务 Tool Calling 标准下零样本适配失败”，不等价于通用质量为 0，也不参与综合分。

## 对 0% 的正确解释

### 官方 IQ2_M

不合理解释：

```text
官方 IQ2_M 质量为 0。
```

正确解释：

```text
官方 IQ2_M 没有经过本业务 Tool Calling 训练，在当前业务 prompt 和严格 JSON 标准下不能直接替代微调模型。
```

它可以作为“小体积外部对照”，但不能作为“训练后模型压缩到 2.3GB 的质量点”。

### 微调 Q1_0

`Q1_0` 是训练后 F16 直量化，因此它的失败可以纳入训练后压缩曲线。

正确解释：

```text
训练后模型压到 Q1_0 后，业务 Tool Calling 能力崩溃，且平均请求耗时反而变长。
```

这说明 `Q1_0` 不能作为上线候选，只能作为极限压缩边界样本。

## 关于 1.5GB

本轮直接从训练后 F16 量化：

```text
F16 -> Q1_0
```

实际结果：

```text
GGUF 2.4GB
Ollama 2.6GB
```

没有达到 1.5GB。主要原因是当前 Gemma4 E2B GGUF 中 embedding 相关张量很大，量化器会保留较高精度，常规量化很难继续压到 1.5GB。

此外，尝试补充更合理的训练后小模型梯度时：

```text
F16 -> Q2_0：当前 llama.cpp 量化失败
F16 -> Q2_K：当前 llama.cpp 量化失败
F16 -> Q3_K_M：当前 llama.cpp 量化失败
```

失败日志均为：

```text
llama_model_quantize: failed to quantize: ios_base::clear: unspecified iostream_category error
```

因此今晚不能把 `Q2/Q3` 作为已验证结果，只能列为下一步需更换 llama.cpp 版本、重新转换 F16、或生成业务 imatrix 后继续验证的事项。

## 今晚建议对外口径

1. 当前业务上线候选仍然是 `Q4_K_M`，因为它在完整 943 条上仍有 84.23% tool_name 准确率，但相对 F16 已明显掉点。
2. 新增训练后极限压缩 `Q1_0` 已验证失败：体积降到 2.6GB，但 Tool Calling 质量崩溃，且平均请求耗时变长。
3. 官方 `IQ2_M` 不能作为训练后压缩曲线的数据点。它只能说明：未训练小模型不能零样本承担当前业务 Tool Calling。
4. 当前数据不足以证明“2.5GB 训练后模型一定不可用”，因为合理的 `Q2/Q3/IQ2/IQ3` 梯度尚未成功生成并评估。
5. 下一步应该优先做业务 imatrix，并重跑 `IQ3_M / IQ2_M / IQ2_XS`；如果仍要追 1.5GB，需要考虑蒸馏或更小底座，而不是继续把当前模型压到 Q1。

## 产物

新增极限压缩模型：

```text
/Users/hanyuye/models/finetuned/gemma4-e2b-toolcall-r16-q1_0.gguf
```

多维评估脚本：

```text
/Users/hanyuye/gemma4-12b-finetune/benchmark_multidim.py
```

多维评估原始结果：

```text
/Users/hanyuye/gemma4-12b-finetune/eval_results/multidim/summary.json
```

修正版报告：

```text
/Users/hanyuye/gemma4-12b-finetune/eval_results/QUANTIZATION_TRADEOFF_REPORT.md
```
