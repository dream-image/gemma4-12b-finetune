#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_SYSTEM = (
    "你是快手商家端本地助手。只在确有必要时调用已注册工具，并严格按照工具参数结构生成参数；"
    "信息不足时先澄清，不得编造商品或ID。\n"
    "请根据用户请求直接生成最终回复。需要调用工具时，只输出严格 JSON 字符串，"
    "格式为{\"tool_name\":\"工具名\",\"arguments\":{...}}，不要添加解释或 Markdown；"
    "不需要调用工具时，直接输出自然语言回答。"
)
TOOL_NAMES = {
    "get_ai_opportunity_products",
    "create_live_plan",
    "schedule_assistant_task",
    "favorite_opportunity_product",
    "dayjs",
    "publish_same_product",
}
NEGATIVE_USERS = [
    ("直播计划一般怎么写比较好？", "直播计划通常需要先明确主题、目标人群、主推商品、福利节奏和开播时间，再安排讲解、互动和转化环节。"),
    ("给我介绍一下定时任务是什么", "定时任务是按指定时间或周期自动执行某类操作的机制，常用于提醒、发布、创建计划或周期性检查。"),
    ("最近有什么商品趋势值得关注？", "可以关注高复购、强季节性、低决策成本和内容展示效果好的品类，再结合店铺人群和库存做筛选。"),
    ("明天直播要注意什么？", "明天直播前建议确认货盘、价格、库存、脚本、福利节奏和客服承接，开播后重点关注在线人数、点击率和成交转化。"),
    ("帮我解释一下商品推荐算法", "商品推荐算法通常会结合用户行为、商品特征、相似度、实时反馈和业务规则，排序并展示更可能被用户感兴趣的商品。"),
    ("怎么判断一个商品适不适合直播间？", "可以从受众匹配度、价格带、卖点清晰度、库存稳定性、毛利空间和直播展示效果几个方面判断。"),
    ("直播间商品越多越好吗？", "不一定。商品过多会分散讲解节奏，通常应围绕主推款、利润款和福利款组合，保证用户容易理解和下单。"),
    ("如果用户问售后问题应该怎么回复？", "可以先确认具体问题，再围绕退换货规则、物流状态、商品使用方法或平台保障给出清晰说明。"),
    ("定时创建直播计划有什么风险？", "主要风险是时间、标题、商品和库存配置不准确，因此执行前最好做参数校验，并在关键动作前保留确认机制。"),
    ("给我写一段直播开场白，不要创建计划", "大家晚上好，欢迎来到直播间。今天会给大家介绍几款高性价比好物，福利节奏很快，喜欢的朋友可以先关注一下。"),
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def assistant_content(row: dict[str, Any]) -> str:
    return row["messages"][-1]["content"].strip()


def user_content(row: dict[str, Any]) -> str:
    for message in row["messages"]:
        if message.get("role") == "user":
            return message.get("content", "").strip()
    return ""


def system_content(row: dict[str, Any]) -> str:
    for message in row["messages"]:
        if message.get("role") == "system":
            return message.get("content", DEFAULT_SYSTEM)
    return DEFAULT_SYSTEM


def parse_tool(text: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    if obj.get("tool_name") not in TOOL_NAMES:
        return None
    if not isinstance(obj.get("arguments"), dict):
        return None
    return obj


def is_tool_row(row: dict[str, Any]) -> bool:
    return parse_tool(assistant_content(row)) is not None


def make_row(user: str, assistant: str, system: str = DEFAULT_SYSTEM) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user.strip()},
            {"role": "assistant", "content": assistant.strip()},
        ]
    }


def canonical_tool(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def call_ollama(
    host: str,
    model: str,
    prompt: str,
    *,
    timeout: float,
    num_predict: int,
) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "raw": False,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.2,
            "top_p": 0.9,
            "seed": 42,
            "num_predict": num_predict,
        },
    }
    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/generate",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body.get("response", "").strip()


def extract_json_array(text: str) -> list[Any] | None:
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, list) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\[[\s\S]*\]", text)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, list) else None


def teacher_prompt(example: dict[str, Any], variants: int) -> str:
    expected = assistant_content(example)
    user = user_content(example)
    return (
        "你是业务工具调用训练数据生成器。请基于给定样本，生成不同口语表达但语义等价的用户请求。\n"
        "要求：\n"
        "1. 只输出 JSON 数组，不要 Markdown；\n"
        "2. 每个元素包含 user 和 assistant；\n"
        "3. assistant 必须与给定标准答案语义一致；如果标准答案是工具 JSON，必须保持同一个 tool_name 和同等参数结构；\n"
        "4. 不要创造新的 productId/profileId/opportunityId/itemId；\n"
        "5. 不要生成测试题、解释或多轮对话。\n\n"
        f"生成数量：{variants}\n"
        f"原用户：{user}\n"
        f"标准答案：{expected}\n"
    )


def validate_teacher_item(
    item: Any,
    source: dict[str, Any],
    *,
    accept_text: bool,
) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    user = str(item.get("user", "")).strip()
    assistant = str(item.get("assistant", "")).strip()
    if not user or not assistant or user == user_content(source):
        return None
    source_tool = parse_tool(assistant_content(source))
    if source_tool is None:
        if not accept_text or parse_tool(assistant) is not None:
            return None
        return make_row(user, assistant, system_content(source))
    candidate = parse_tool(assistant)
    if candidate is None:
        return None
    if candidate.get("tool_name") != source_tool.get("tool_name"):
        return None
    source_args = source_tool.get("arguments", {})
    candidate_args = candidate.get("arguments", {})
    for key in ("productId", "profileId", "opportunityId", "itemId"):
        if key in source_args and candidate_args.get(key) != source_args[key]:
            return None
    return make_row(user, canonical_tool(candidate), system_content(source))


def build_teacher_rows(
    examples: list[dict[str, Any]],
    *,
    teacher_model: str,
    host: str,
    limit: int,
    variants: int,
    timeout: float,
    num_predict: int,
    accept_text: bool,
) -> tuple[list[dict[str, Any]], Counter]:
    rows: list[dict[str, Any]] = []
    stats: Counter = Counter()
    if limit <= 0:
        return rows, stats
    for index, example in enumerate(examples[:limit], start=1):
        try:
            text = call_ollama(
                host,
                teacher_model,
                teacher_prompt(example, variants),
                timeout=timeout,
                num_predict=num_predict,
            )
        except Exception as error:
            stats["teacher_error"] += 1
            print(f"teacher_error {index}/{limit}: {error}", flush=True)
            continue
        array = extract_json_array(text)
        if array is None:
            stats["bad_teacher_json"] += 1
            continue
        for item in array:
            row = validate_teacher_item(item, example, accept_text=accept_text)
            if row is None:
                stats["rejected"] += 1
                continue
            rows.append(row)
            stats["accepted"] += 1
        if index % 20 == 0:
            print(f"teacher_distill progress {index}/{limit} accepted={stats['accepted']}", flush=True)
        time.sleep(0.05)
    return rows, stats


def dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    output: list[dict[str, Any]] = []
    for row in rows:
        key = (user_content(row), assistant_content(row))
        if key in seen:
            continue
        seen.add(key)
        output.append(row)
    return output


def negative_rows(repeats: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _ in range(repeats):
        for user, answer in NEGATIVE_USERS:
            rows.append(make_row(user, answer))
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tools: Counter = Counter()
    kinds: Counter = Counter()
    for row in rows:
        tool = parse_tool(assistant_content(row))
        if tool is None:
            kinds["text_or_clarify"] += 1
        else:
            kinds["tool"] += 1
            tools[tool["tool_name"]] += 1
    return {
        "total": len(rows),
        "kinds": dict(kinds),
        "tools": dict(tools.most_common()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data_student/qwen2.5-1.5b-distill-v1"))
    parser.add_argument("--teacher-model", default="gemma4-e2b-toolcall-r16:f16")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--teacher-examples", type=int, default=0)
    parser.add_argument("--teacher-variants", type=int, default=2)
    parser.add_argument("--teacher-num-predict", type=int, default=768)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--negative-repeats", type=int, default=8)
    parser.add_argument("--validation-teacher-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--accept-text-teacher", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    train = load_jsonl(args.data_dir / "train.jsonl")
    validation = load_jsonl(args.data_dir / "validation.jsonl")

    tool_train = [row for row in train if is_tool_row(row)]
    random.shuffle(tool_train)
    teacher_rows, teacher_stats = build_teacher_rows(
        tool_train,
        teacher_model=args.teacher_model,
        host=args.host,
        limit=args.teacher_examples,
        variants=args.teacher_variants,
        timeout=args.timeout,
        num_predict=args.teacher_num_predict,
        accept_text=args.accept_text_teacher,
    )
    random.shuffle(teacher_rows)
    validation_cut = round(len(teacher_rows) * args.validation_teacher_ratio)
    teacher_validation = teacher_rows[:validation_cut]
    teacher_train = teacher_rows[validation_cut:]

    final_train = dedupe(train + negative_rows(args.negative_repeats) + teacher_train)
    final_validation = dedupe(validation + teacher_validation)
    random.shuffle(final_train)
    random.shuffle(final_validation)

    write_jsonl(args.output_dir / "train.jsonl", final_train)
    write_jsonl(args.output_dir / "validation.jsonl", final_validation)
    # 测试集只复制为训练脚本必需文件，不从中派生任何训练样本。
    write_jsonl(args.output_dir / "test.jsonl", load_jsonl(args.data_dir / "test.jsonl"))

    report = {
        "source_data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "teacher_model": args.teacher_model,
        "teacher_examples": args.teacher_examples,
        "teacher_variants": args.teacher_variants,
        "teacher_stats": dict(teacher_stats),
        "negative_repeats": args.negative_repeats,
        "train": summarize(final_train),
        "validation": summarize(final_validation),
        "test_copied_only": summarize(load_jsonl(args.data_dir / "test.jsonl")),
        "test_leakage_policy": "data/test.jsonl is copied only because train.py requires it; it is never used for teacher expansion or training sample generation.",
    }
    (args.output_dir / "DISTILL_REPORT.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
