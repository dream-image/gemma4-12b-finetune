#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import urllib.error
from collections import Counter, defaultdict
from pathlib import Path
from eval_common import *


def classify_error(expected_obj, pred_obj, expected_text: str, pred_text: str) -> str:
    if parse_json(pred_text) is None and parse_json(expected_text) is not None:
        return "invalid_json"
    if is_tool_call(expected_obj) and not is_tool_call(pred_obj):
        return "missing_tool"
    if not is_tool_call(expected_obj) and is_tool_call(pred_obj):
        return "unexpected_tool"
    if is_tool_call(expected_obj) and is_tool_call(pred_obj):
        if expected_obj.get("tool_name") != pred_obj.get("tool_name"):
            return "wrong_tool"
        e_args = expected_obj.get("arguments") or {}
        p_args = pred_obj.get("arguments") or {}
        missing = set(e_args) - set(p_args)
        extra = set(p_args) - set(e_args)
        wrong = [k for k in set(e_args) & set(p_args) if e_args[k] != p_args[k]]
        if wrong == ["limit"] and not missing and not extra:
            return "limit_only_mismatch"
        if missing:
            return "missing_argument"
        if extra:
            return "extra_argument"
        if any(type(e_args[k]) is not type(p_args[k]) for k in wrong):
            return "wrong_argument_type"
        if wrong:
            return "wrong_argument_value"
    if expected_text.strip() == pred_text.strip():
        return "ok"
    return "other"


def evaluate_model(args, model: str, run_dir: Path) -> dict:
    rows = load_jsonl(Path(args.input))
    if args.limit:
        rows = rows[: args.limit]
    pred_path = run_dir / f"{safe_model_name(model)}.business.predictions.jsonl"
    completed = done_keys(pred_path, model)
    counters = Counter()
    per_tool = defaultdict(Counter)
    confusion = Counter()
    field_counts = defaultdict(Counter)
    latency = []
    out_tokens = prompt_tokens = 0
    eval_ns = prompt_ns = load_ns = total_ns = 0

    for idx, row in enumerate(rows, start=1):
        case_id = str(row.get("case_id") or idx)
        if case_id in completed:
            continue
        messages = row["messages"]
        prompt_messages = [m for m in messages if m["role"] != "assistant"]
        expected_text = next(m["content"] for m in reversed(messages) if m["role"] == "assistant").strip()
        system = DEFAULT_TOOL_SCHEMA if args.with_tool_schema else None
        prompt_template = prompt_template_for_model(model, args.prompt_template)
        prompt = render_prompt(prompt_messages, model=model, system=system, prompt_template=prompt_template)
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
            pred_text = clean_generation_for_model(body.get("response", ""), model, prompt_template)
            error = None
        except Exception as exc:
            body, wall, pred_text, error = {}, 0.0, "", repr(exc)
        e_obj = parse_json(expected_text)
        p_obj = parse_json(pred_text)
        err_type = classify_error(e_obj, p_obj, expected_text, pred_text)
        expected_tool = e_obj.get("tool_name") if is_tool_call(e_obj) else None
        pred_tool = p_obj.get("tool_name") if is_tool_call(p_obj) else None
        record = {
            "case_id": case_id, "index": idx, "model": model, "expected": expected_text, "prediction": pred_text,
            "error": error, "error_type": err_type, "expected_tool": expected_tool, "prediction_tool": pred_tool,
            "ollama": body, "wall_seconds": wall,
        }
        append_jsonl(pred_path, record)
        if idx % 50 == 0:
            print(f"{model} business progress {idx}/{len(rows)}", flush=True)

    # summarize from full prediction file so resume is deterministic
    records = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip() and json.loads(line).get("model") == model]
    for r in records:
        counters["total"] += 1
        e_text, p_text = r["expected"].strip(), r["prediction"].strip()
        e_obj, p_obj = parse_json(e_text), parse_json(p_text)
        counters["exact"] += int(e_text == p_text)
        if parse_json(e_text) is not None:
            counters["expected_json"] += 1
            counters["valid_json"] += int(p_obj is not None)
            counters["json_exact"] += int(e_obj == p_obj)
            if p_obj is not None:
                counters["json_exact_ignore_limit"] += int(without_limit(e_obj) == without_limit(p_obj))
        if is_tool_call(e_obj):
            counters["expected_tool"] += 1
            et = e_obj.get("tool_name")
            pt = p_obj.get("tool_name") if is_tool_call(p_obj) else None
            per_tool[et]["total"] += 1
            confusion[(et, pt or "<none>")] += 1
            counters["tool_name_exact"] += int(et == pt)
            counters["arguments_exact"] += int(is_tool_call(p_obj) and e_obj.get("arguments") == p_obj.get("arguments"))
            for key, val in (e_obj.get("arguments") or {}).items():
                field_counts[key]["expected"] += 1
            if not is_tool_call(p_obj):
                counters["missing_tool"] += 1
            else:
                for key, val in (e_obj.get("arguments") or {}).items():
                    field_counts[key]["exact"] += int((p_obj.get("arguments") or {}).get(key) == val)
                if et == pt:
                    per_tool[et]["tool_exact"] += 1
                if e_obj.get("arguments") == p_obj.get("arguments"):
                    per_tool[et]["args_exact"] += 1
        elif is_tool_call(p_obj):
            counters["unexpected_tool"] += 1
        counters[f"error_{r.get('error_type') or 'other'}"] += 1
        o = r.get("ollama") or {}
        latency.append(float(r.get("wall_seconds") or 0))
        total_ns += int(o.get("total_duration") or 0)
        load_ns += int(o.get("load_duration") or 0)
        prompt_ns += int(o.get("prompt_eval_duration") or 0)
        eval_ns += int(o.get("eval_duration") or 0)
        prompt_tokens += int(o.get("prompt_eval_count") or 0)
        out_tokens += int(o.get("eval_count") or 0)
    summary = {
        "model": model,
        "total": counters["total"],
        "exact_match_rate": rate(counters["exact"], counters["total"]),
        "valid_json_when_expected_rate": rate(counters["valid_json"], counters["expected_json"]),
        "json_exact_match_rate": rate(counters["json_exact"], counters["expected_json"]),
        "json_exact_ignore_limit_rate": rate(counters["json_exact_ignore_limit"], counters["expected_json"]),
        "tool_name_exact_rate": rate(counters["tool_name_exact"], counters["expected_tool"]),
        "arguments_exact_rate": rate(counters["arguments_exact"], counters["expected_tool"]),
        "category_exact_rate": rate(field_counts["category"]["exact"], field_counts["category"]["expected"]),
        "limit_exact_rate": rate(field_counts["limit"]["exact"], field_counts["limit"]["expected"]),
        "non_tool_false_call_rate": rate(counters["unexpected_tool"], counters["total"] - counters["expected_tool"]),
        "tool_missing_rate": rate(counters["missing_tool"], counters["expected_tool"]),
        "wall_seconds_per_sample_mean": rate(sum(latency), len(latency)),
        "wall_seconds_per_sample_p50": percentile(latency, 0.50),
        "wall_seconds_per_sample_p95": percentile(latency, 0.95),
        "output_tokens_per_second": rate(out_tokens, eval_ns / 1e9),
        "prompt_tokens_per_second": rate(prompt_tokens, prompt_ns / 1e9),
        "load_seconds_sum": load_ns / 1e9,
        "error_counts": {k.replace("error_", ""): v for k, v in counters.items() if k.startswith("error_")},
        "per_tool": {k: {"total": v["total"], "tool_name_exact_rate": rate(v["tool_exact"], v["total"]), "arguments_exact_rate": rate(v["args_exact"], v["total"])} for k, v in per_tool.items()},
        "tool_confusion": [{"expected": a, "predicted": b, "count": c} for (a, b), c in confusion.most_common()],
        "field_accuracy": {k: {"expected": v["expected"], "exact": v["exact"], "rate": rate(v["exact"], v["expected"])} for k, v in field_counts.items()},
        "predictions_path": str(pred_path),
    }
    (run_dir / f"{safe_model_name(model)}.business.summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--input", default="data/test.jsonl")
    p.add_argument("--output-dir", default="eval_results/business")
    p.add_argument("--run-id", default=timestamp())
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--timeout", type=float, default=240)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-ctx", type=int, default=4096)
    p.add_argument("--num-predict", type=int, default=256)
    p.add_argument("--prompt-template", choices=["auto", "gemma4", "qwen"], default="auto")
    p.add_argument("--with-tool-schema", action="store_true")
    args = p.parse_args()
    run_dir = Path(args.output_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    summaries = [evaluate_model(args, m, run_dir) for m in args.models]
    rows = [{k: v for k, v in s.items() if not isinstance(v, (dict, list))} for s in summaries]
    write_csv(run_dir / "business_model_comparison.csv", rows)
    (run_dir / "business_model_comparison.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
