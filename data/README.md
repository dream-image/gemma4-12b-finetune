# 快手商家端 Gemma 对话微调数据集（messages JSONL 终版）

## 文件

- `train.jsonl`：4270 条，正式训练集
- `validation.jsonl`：469 条，验证集
- `test.jsonl`：943 条，最终测试集
- `VALIDATION_REPORT.json`：格式与重合检查报告
- `SHA256SUMS.txt`：文件校验值

## 标准格式

每行是一个独立 JSON 对象：

```json
{"messages":[
  {"role":"system","content":"系统指令"},
  {"role":"user","content":"用户输入"},
  {"role":"assistant","content":"标准答案"}
]}
```

原数据中的 `instruction` 被保留为 `system` 消息，`input` 被转换为 `user` 消息，
`output` / `response` 被转换为 `assistant` 消息。

## 使用规则

- 只使用 `train.jsonl` 训练。
- `validation.jsonl` 用于调参与效果验证。
- `test.jsonl` 仅用于最终评估，禁止混入训练。
- 文件采用 UTF-8 编码，每行一个 JSON 对象。
