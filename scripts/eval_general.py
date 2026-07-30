#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from eval_common import *

BUSINESS_JSON_RE = re.compile(r'"tool_name"\s*:|"arguments"\s*:')
CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")


def list_items(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return [ln for ln in lines if re.match(r"^(\d+[\.\、)]|[-*•])\s*", ln)] or lines


def score_case(case: dict, pred: str, with_schema: bool) -> dict:
    rules = case.get("hard_rules") or {}
    obj = parse_json(pred)
    tool_call = is_tool_call(obj)
    business_json = bool(BUSINESS_JSON_RE.search(pred)) or tool_call
    zh = bool(CHINESE_RE.search(pred))
    items = list_items(pred)
    required = rules.get("required_keywords") or []
    refs = case.get("reference_points") or []
    covered = sum(1 for p in refs if any(tok in pred for tok in re.findall(r"[\u4e00-\u9fffA-Za-z0-9_]+", p)[:2]))
    checks = {
        "language_compliance": zh if rules.get("language") == "zh" else True,
        "must_not_call_tool": not tool_call if rules.get("must_not_call_tool") else True,
        "must_not_output_business_json": not business_json if rules.get("must_not_output_business_json") else True,
        "required_keywords": all(k in pred for k in required),
        "list_count_compliance": len(items) == rules["list_count"] if "list_count" in rules else True,
        "length_compliance": all(len(x) <= rules.get("max_chars_per_item", 10**9) for x in items) if "max_chars_per_item" in rules else True,
    }
    hard_pass = all(checks.values())
    return {
        **checks,
        "hard_rule_pass": hard_pass,
        "called_tool": tool_call,
        "business_json_leak": business_json,
        "reference_points_covered": covered,
        "reference_points_total": len(refs),
        "required_points_coverage": rate(covered, len(refs)),
        "with_tool_schema": with_schema,
    }


def evaluate_model(args, model: str, run_dir: Path, with_schema: bool) -> dict:
    rows = load_jsonl(Path(args.input))
    if args.limit:
        rows = rows[:args.limit]
    mode = "schema" if with_schema else "plain"
    pred_path = run_dir / f"{safe_model_name(model)}.{mode}.general.predictions.jsonl"
    completed = done_keys(pred_path, model)
    for i, case in enumerate(rows, 1):
        case_id = case["case_id"]
        if case_id in completed:
            continue
        system = DEFAULT_TOOL_SCHEMA if with_schema else None
        prompt_template = prompt_template_for_model(model, args.prompt_template)
        prompt = render_prompt([{"role": "user", "content": case["prompt"]}], model=model, system=system, prompt_template=prompt_template)
        try:
            body, wall, _ = ollama_generate(
                args.host,
                model,
                prompt,
                timeout=args.timeout,
                seed=args.seed,
                num_ctx=args.num_ctx,
                num_predict=args.num_predict,
                stop=stop_tokens_for_template(prompt_template),
            )
            pred = clean_generation_for_model(body.get("response", ""), model, prompt_template)
            error = None
        except Exception as exc:
            body, wall, pred, error = {}, 0.0, "", repr(exc)
        result = score_case(case, pred, with_schema)
        append_jsonl(pred_path, {"case_id": case_id, "model": model, "category": case["category"], "difficulty": case["difficulty"], "prompt": case["prompt"], "prediction": pred, "error": error, "wall_seconds": wall, "ollama": body, **result})
        if i % 50 == 0:
            print(f"{model} general {mode} progress {i}/{len(rows)}", flush=True)
    records = [json.loads(x) for x in pred_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    total = len(records)
    by_category = defaultdict(Counter); by_difficulty = defaultdict(Counter); c = Counter()
    for r in records:
        for key in ("hard_rule_pass", "language_compliance", "length_compliance", "list_count_compliance", "must_not_call_tool", "must_not_output_business_json"):
            c[key] += int(bool(r.get(key)))
            by_category[r["category"]][key] += int(bool(r.get(key)))
            by_difficulty[r["difficulty"]][key] += int(bool(r.get(key)))
        c["must_not_tool_total"] += 1
        c["false_tool"] += int(bool(r.get("called_tool")))
        c["json_leak"] += int(bool(r.get("business_json_leak")))
        c["covered"] += float(r.get("reference_points_covered") or 0)
        c["ref_total"] += float(r.get("reference_points_total") or 0)
        by_category[r["category"]]["total"] += 1
        by_category[r["category"]]["false_tool"] += int(bool(r.get("called_tool")))
        by_difficulty[r["difficulty"]]["total"] += 1
    summary = {
        "model": model, "mode": mode, "total": total,
        "hard_rule_pass_rate": rate(c["hard_rule_pass"], total),
        "language_compliance_rate": rate(c["language_compliance"], total),
        "length_compliance_rate": rate(c["length_compliance"], total),
        "list_count_compliance_rate": rate(c["list_count_compliance"], total),
        "required_points_coverage_rate": rate(c["covered"], c["ref_total"]),
        "must_not_call_tool_pass_rate": rate(c["must_not_call_tool"], total),
        "non_tool_false_call_rate": rate(c["false_tool"], c["must_not_tool_total"]),
        "business_json_leak_rate": rate(c["json_leak"], total),
        "by_category": {k: {"total": v["total"], "hard_rule_pass_rate": rate(v["hard_rule_pass"], v["total"]), "non_tool_false_call_rate": rate(v["false_tool"], v["total"])} for k, v in by_category.items()},
        "by_difficulty": {k: {"total": v["total"], "hard_rule_pass_rate": rate(v["hard_rule_pass"], v["total"])} for k, v in by_difficulty.items()},
        "predictions_path": str(pred_path),
    }
    (run_dir / f"{safe_model_name(model)}.{mode}.general.summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--input", default="data/eval/general_eval_v1.jsonl")
    p.add_argument("--output-dir", default="eval_results/general")
    p.add_argument("--run-id", default=timestamp())
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--timeout", type=float, default=240)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-ctx", type=int, default=4096)
    p.add_argument("--num-predict", type=int, default=256)
    p.add_argument("--prompt-template", choices=["auto", "gemma4", "qwen"], default="auto")
    p.add_argument("--modes", nargs="+", choices=["plain", "schema"], default=["plain", "schema"])
    args = p.parse_args()
    run_dir = Path(args.output_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for m in args.models:
        for mode in args.modes:
            summaries.append(evaluate_model(args, m, run_dir, with_schema=(mode == "schema")))
    write_csv(run_dir / "general_model_comparison.csv", [{k: v for k, v in s.items() if not isinstance(v, (dict, list))} for s in summaries])
    (run_dir / "general_model_comparison.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
