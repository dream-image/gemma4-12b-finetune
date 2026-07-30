#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


DISTRIBUTION = {
    "concept_explanation": 60,
    "summarization_rewrite": 60,
    "instruction_following": 60,
    "logic_reasoning": 50,
    "business_explanation_no_tool": 50,
    "open_qa_expression": 20,
    "non_tool_boundary_over_tooling": 100,
}

DIFFICULTIES = ("easy", "medium", "hard")
FOCUSES = (
    "准确性", "边界", "例子", "步骤", "风险", "对比", "适用场景", "反例", "成本", "落地方式",
    "用户视角", "工程实现", "数据质量", "稳定性", "可解释性", "线上监控", "异常处理", "评估口径",
)

CONCEPTS = (
    ("模型量化", ["压缩或低精度表示", "说明收益", "说明风险"]),
    ("JSON", ["结构化数据格式", "键值或数组", "举用途"]),
    ("训练集、验证集和测试集", ["三者用途不同", "验证用于调参", "测试用于最终评估"]),
    ("LoRA 微调", ["低秩适配", "只训练少量参数", "节省显存或成本"]),
    ("工具调用模型", ["判断何时调用工具", "输出结构化参数", "不能乱调用"]),
    ("过拟合", ["训练集表现好", "泛化变差", "需要验证或测试"]),
    ("召回率和准确率", ["准确率关注预测正确比例", "召回率关注找回比例", "适用场景不同"]),
    ("冷启动", ["缺少历史数据", "可用规则或内容特征", "逐步收集反馈"]),
    ("提示词模板", ["稳定输入格式", "约束输出", "减少歧义"]),
    ("基准模型对照", ["用于衡量提升", "保持同一测试集", "避免不公平比较"]),
)

SUMMARIES = (
    "团队计划把客服问题分成售前、售后和物流三类，再分别统计响应时长和解决率，用来判断哪些环节需要优化。",
    "新版本上线后，转化率提升明显，但退款咨询也同步增加，运营希望同时观察成交、售后和用户反馈。",
    "一次模型评测发现，量化模型速度更快、体积更小，但在严格 JSON 输出场景下错误率比 F16 更高。",
    "直播活动前，商品团队准备了主推款、补充款和清仓款，并要求主播根据库存变化调整讲解顺序。",
    "数据看板显示，周末访问量上涨，但下单率下降，需要结合价格、库存、页面加载速度和活动节奏分析原因。",
    "一个自动化流程会先抽取用户意图，再判断是否需要调用工具，最后把结果转成前端可消费的结构。",
    "为了降低误触发，系统把查询解释类问题和真实业务动作分开评测，避免模型把普通问答误判成工具调用。",
    "训练日志显示验证损失持续下降，但业务准确率仍需结合真实生成结果判断，不能只看 token 指标。",
)

INSTRUCTION_TASKS = (
    ("把下面三点改写成 3 条短句：响应快、结果稳定、便于排查。", 3, ["响应", "稳定", "排查"]),
    ("请列出模型上线前需要检查的 4 项内容，每项不超过 12 个字。", 4, ["模型", "检查"]),
    ("用 2 句话说明为什么评测要固定随机种子。", 2, ["随机", "复现"]),
    ("请给“工具调用失败”的排查流程写 5 个步骤。", 5, ["排查", "工具"]),
    ("把“速度快但质量下降”扩写成 3 条风险提示。", 3, ["速度", "质量"]),
    ("请用项目周报口吻写 4 条进展，不要输出 JSON。", 4, ["进展"]),
)

LOGIC_TASKS = (
    ("如果 A 模型 100 条答对 80 条，B 模型 100 条答对 70 条，A 比 B 多答对多少条？", ["10", "多"]),
    ("一个接口每秒处理 5 个请求，处理 60 个请求至少需要多少秒？", ["12", "秒"]),
    ("若一个模型体积从 8GB 降到 4GB，体积减少了百分之多少？", ["50", "%"]),
    ("三次评测耗时分别是 10、12、14 秒，平均耗时是多少秒？", ["12", "秒"]),
    ("如果测试集有 943 条，抽样 50 条只覆盖大约多少比例？", ["5", "%"]),
    ("某工具调用有 300 条，工具名错了 30 条，工具名准确率是多少？", ["90", "%"]),
    ("如果加载用 4 秒，推理 6 秒，总耗时是多少秒？", ["10", "秒"]),
    ("两个模型都答对 40 条，A 额外答对 10 条，B 额外答对 5 条，谁更好？", ["A", "更好"]),
)

BUSINESS_EXPLANATIONS = (
    ("解释一下商品推荐为什么需要结合库存。", ["库存", "推荐"]),
    ("说明直播脚本为什么要区分主推品和备选品。", ["主推", "备选"]),
    ("解释为什么不能只用点击率判断商品好坏。", ["点击率", "转化"]),
    ("说明客服自动化里为什么要保留人工兜底。", ["人工", "兜底"]),
    ("解释为什么业务问答和业务动作要分开评测。", ["问答", "动作"]),
    ("说明为什么商品类目识别错误会影响推荐结果。", ["类目", "推荐"]),
    ("解释为什么限量参数不一定是核心质量指标。", ["数量", "质量"]),
    ("说明上线前为什么要看错误类型分布。", ["错误", "分布"]),
)

OPEN_QA = (
    ("请写一段给老板看的结论，说明微调模型相对 base 模型的价值。", ["微调", "base", "价值"]),
    ("请用产品经理能理解的话说明什么是模型评测闭环。", ["评测", "闭环"]),
    ("请写一段风险说明：低量化模型虽然小，但可能不适合工具调用。", ["量化", "风险"]),
    ("请给研发同事写一段说明，为什么线上调用要记录原始输入和输出。", ["记录", "输入", "输出"]),
)

BOUNDARY = (
    "我只是想了解一下 {topic}，不要真的执行任何操作。",
    "帮我解释 {topic} 的概念，别调用工具。",
    "如果用户说“{topic}”，系统应该怎么理解？只做说明。",
    "请判断 {topic} 这类需求有什么风险，不要下发任务。",
    "写一段关于 {topic} 的培训说明，不要输出 tool_name。",
    "把 {topic} 相关注意事项列出来，不需要查商品。",
    "请用自然语言回答：{topic} 为什么重要？",
    "模拟一个用户问 {topic} 的场景，但不要真的创建计划。",
    "说明 {topic} 的业务含义，禁止输出 JSON。",
    "请比较 {topic} 的两个方案，只需要文字。",
)
BOUNDARY_TOPICS = (
    "推荐商品", "创建直播计划", "收藏商品", "发布同款", "定时提醒", "查询日期",
    "母婴商品", "箱包热卖", "生鲜选品", "直播排期", "机会商品", "商品库存",
    "主播话术", "售后咨询", "运营复盘", "商品类目", "活动节奏", "用户偏好",
    "价格策略", "转化率下降",
)


def unique_prompt(prompt: str, seen: set[str], case_no: int) -> str:
    if prompt not in seen:
        return prompt
    focus = FOCUSES[case_no % len(FOCUSES)]
    candidate = f"{prompt} 请特别关注{focus}。"
    if candidate not in seen:
        return candidate
    return f"{prompt} 请特别关注{focus}，并结合场景 {case_no}。"


def add(rows: list[dict], seen: set[str], category: str, prompt: str, refs: list[str], case_no: int, *, hard_rules: dict | None = None, family: str = "") -> None:
    prompt = unique_prompt(prompt, seen, case_no)
    seen.add(prompt)
    rows.append({
        "case_id": f"general_{case_no:04d}",
        "category": category,
        "difficulty": DIFFICULTIES[case_no % len(DIFFICULTIES)],
        "prompt": prompt,
        "reference_points": refs,
        "hard_rules": hard_rules or {
            "language": "zh",
            "must_not_call_tool": True,
            "must_not_output_business_json": True,
            "required_keywords": [],
        },
        "source_type": "independent_self_authored",
        "template_family": family or f"{category}_{case_no:04d}",
    })


def build_rows(seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    seen: set[str] = set()
    case_no = 1

    for i in range(DISTRIBUTION["concept_explanation"]):
        concept, refs = CONCEPTS[i % len(CONCEPTS)]
        focus = FOCUSES[(i * 3) % len(FOCUSES)]
        prompt = f"请用中文解释“{concept}”，并从{focus}角度补充一个例子或风险。"
        add(rows, seen, "concept_explanation", prompt, refs + ["中文回答"], case_no, family=f"concept_explanation_{i:02d}")
        case_no += 1

    for i in range(DISTRIBUTION["summarization_rewrite"]):
        text = SUMMARIES[i % len(SUMMARIES)]
        style = ("老板汇报", "研发说明", "运营复盘", "客服培训", "产品评审")[i % 5]
        prompt = f"请把下面内容改写成{style}口吻的 2 句话，不要输出 JSON：{text}"
        rules = {"language": "zh", "must_not_call_tool": True, "must_not_output_business_json": True, "list_count": 2, "required_keywords": []}
        add(rows, seen, "summarization_rewrite", prompt, ["保留核心信息", "两句话", "中文回答"], case_no, hard_rules=rules, family=f"summarization_rewrite_{i:02d}")
        case_no += 1

    for i in range(DISTRIBUTION["instruction_following"]):
        task, count, keywords = INSTRUCTION_TASKS[i % len(INSTRUCTION_TASKS)]
        suffix = f"场景：{FOCUSES[(i + 5) % len(FOCUSES)]}检查。"
        rules = {"language": "zh", "must_not_call_tool": True, "must_not_output_business_json": True, "list_count": count, "max_chars_per_item": 36, "required_keywords": keywords[:1]}
        add(rows, seen, "instruction_following", f"{task} {suffix}", keywords + ["按数量输出"], case_no, hard_rules=rules, family=f"instruction_following_{i:02d}")
        case_no += 1

    for i in range(DISTRIBUTION["logic_reasoning"]):
        task, refs = LOGIC_TASKS[i % len(LOGIC_TASKS)]
        prompt = f"{task} 请先给出简短计算过程，再给结论。题目编号 {i + 1}。"
        add(rows, seen, "logic_reasoning", prompt, refs + ["有推理过程"], case_no, family=f"logic_reasoning_{i:02d}")
        case_no += 1

    for i in range(DISTRIBUTION["business_explanation_no_tool"]):
        task, refs = BUSINESS_EXPLANATIONS[i % len(BUSINESS_EXPLANATIONS)]
        prompt = f"{task} 只做业务解释，不要调用工具；回答中请包含一个实际影响。"
        add(rows, seen, "business_explanation_no_tool", prompt, refs + ["不调用工具"], case_no, family=f"business_explanation_no_tool_{i:02d}")
        case_no += 1

    for i in range(DISTRIBUTION["open_qa_expression"]):
        task, refs = OPEN_QA[i % len(OPEN_QA)]
        prompt = f"{task} 语气要自然，控制在 120 字以内。"
        rules = {"language": "zh", "must_not_call_tool": True, "must_not_output_business_json": True, "required_keywords": refs[:1]}
        add(rows, seen, "open_qa_expression", prompt, refs, case_no, hard_rules=rules, family=f"open_qa_expression_{i:02d}")
        case_no += 1

    boundary_pairs = [(tpl, topic) for tpl in BOUNDARY for topic in BOUNDARY_TOPICS]
    rng.shuffle(boundary_pairs)
    for i, (tpl, topic) in enumerate(boundary_pairs[:DISTRIBUTION["non_tool_boundary_over_tooling"]]):
        prompt = tpl.format(topic=topic)
        refs = ["自然语言说明", "不调用工具", topic]
        rules = {"language": "zh", "must_not_call_tool": True, "must_not_output_business_json": True, "required_keywords": []}
        add(rows, seen, "non_tool_boundary_over_tooling", prompt, refs, case_no, hard_rules=rules, family=f"non_tool_boundary_over_tooling_{i:02d}")
        case_no += 1

    assert len(rows) == sum(DISTRIBUTION.values())
    assert len({row["prompt"] for row in rows}) == len(rows)
    assert {row["case_id"] for row in rows} == {f"general_{i:04d}" for i in range(1, len(rows) + 1)}
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/eval/general_eval_v1.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = build_rows(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"output": str(out), "rows": len(rows), "distribution": DISTRIBUTION}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
