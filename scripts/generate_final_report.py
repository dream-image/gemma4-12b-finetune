#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval_common import timestamp, write_csv


def latest(root: Path, pattern: str) -> Path | None:
    files = sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def read_json(path: Path | None) -> list[dict[str, Any]]:
    if not path or not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def resolve_file(path_or_dir: str | None, pattern: str) -> Path | None:
    if not path_or_dir:
        return None
    p = Path(path_or_dir)
    if p.is_file():
        return p
    if p.is_dir():
        return latest(p, pattern)
    return None


def pct(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except Exception:
        return "0.0000"


def num(value: Any, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return f"{0:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-results", default="eval_results")
    parser.add_argument("--business-dir", default="")
    parser.add_argument("--general-dir", default="")
    parser.add_argument("--performance-dir", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--run-id", default=timestamp())
    args = parser.parse_args()

    root = Path(args.eval_results)
    business_file = resolve_file(args.business_dir, "business_model_comparison.json") or latest(root, "business/*/business_model_comparison.json")
    general_file = resolve_file(args.general_dir, "general_model_comparison.json") or latest(root, "general/*/general_model_comparison.json")
    performance_file = resolve_file(args.performance_dir, "performance_model_comparison.json") or latest(root, "performance/*/performance_model_comparison.json")

    business = read_json(business_file)
    general = read_json(general_file)
    performance = read_json(performance_file)

    out_dir = Path(args.output_dir) if args.output_dir else root / "final" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    final = {
        "run_id": args.run_id,
        "inputs": {
            "business": str(business_file) if business_file else "",
            "general": str(general_file) if general_file else "",
            "performance": str(performance_file) if performance_file else "",
        },
        "business": business,
        "general": general,
        "performance": performance,
        "notes": [
            "业务 Tool Calling 与通用能力分开报告，不合并为单一总分。",
            "Base 模型未学习私有工具协议，业务工具准确率低不等价于通用理解能力低。",
            "通用能力自动分只覆盖硬规则、格式泄漏和误工具调用，最终表达质量建议结合双盲人工评分。",
        ],
    }
    (out_dir / "final_model_comparison.json").write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rows: list[dict[str, Any]] = []
    for s in business:
        rows.append({
            "track": "business",
            "model": s.get("model"),
            "mode": "",
            "tool_name_exact_rate": s.get("tool_name_exact_rate"),
            "arguments_exact_rate": s.get("arguments_exact_rate"),
            "valid_json_when_expected_rate": s.get("valid_json_when_expected_rate"),
            "non_tool_false_call_rate": s.get("non_tool_false_call_rate"),
            "seconds_per_sample": s.get("wall_seconds_per_sample_mean"),
            "output_tokens_per_second": s.get("output_tokens_per_second"),
        })
    for s in general:
        rows.append({
            "track": "general",
            "model": s.get("model"),
            "mode": s.get("mode"),
            "hard_rule_pass_rate": s.get("hard_rule_pass_rate"),
            "non_tool_false_call_rate": s.get("non_tool_false_call_rate"),
            "business_json_leak_rate": s.get("business_json_leak_rate"),
        })
    for s in performance:
        rows.append({
            "track": "performance",
            "model": s.get("model"),
            "file_size_gb": s.get("file_size_gb"),
            "cold_load_p50": s.get("cold_load_p50"),
            "ttft_p50": s.get("ttft_p50"),
            "seconds_per_sample": s.get("wall_seconds_per_sample_mean"),
            "output_tokens_per_second": s.get("output_tokens_per_second"),
            "error_rate": s.get("error_rate"),
        })
    write_csv(out_dir / "final_model_comparison.csv", rows)

    lines = [
        "# Final Evaluation Report",
        "",
        f"Run ID: `{args.run_id}`",
        "",
        "## Inputs",
        "",
        f"- Business: `{business_file or ''}`",
        f"- General: `{general_file or ''}`",
        f"- Performance: `{performance_file or ''}`",
        "",
        "## Business Tool Calling",
        "",
        "| Model | Exact | Tool | Args | JSON Valid | Ignore Limit | Non-tool False Call | Sec/Sample | Tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in business:
        lines.append(
            f"| {s.get('model')} | {pct(s.get('exact_match_rate'))} | {pct(s.get('tool_name_exact_rate'))} | "
            f"{pct(s.get('arguments_exact_rate'))} | {pct(s.get('valid_json_when_expected_rate'))} | "
            f"{pct(s.get('json_exact_ignore_limit_rate'))} | {pct(s.get('non_tool_false_call_rate'))} | "
            f"{num(s.get('wall_seconds_per_sample_mean'))} | {num(s.get('output_tokens_per_second'), 1)} |"
        )
    lines += [
        "",
        "## General Capability",
        "",
        "| Model | Mode | Hard Rule Pass | Non-tool False Call | Business JSON Leak | Reference Coverage |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in general:
        lines.append(
            f"| {s.get('model')} | {s.get('mode')} | {pct(s.get('hard_rule_pass_rate'))} | "
            f"{pct(s.get('non_tool_false_call_rate'))} | {pct(s.get('business_json_leak_rate'))} | "
            f"{pct(s.get('required_points_coverage_rate'))} |"
        )
    lines += [
        "",
        "## Performance",
        "",
        "| Model | Size GB | Cold Load p50 | TTFT p50 | Sec/Sample | Tok/s | Error Rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in performance:
        lines.append(
            f"| {s.get('model')} | {num(s.get('file_size_gb'))} | {num(s.get('cold_load_p50'))} | "
            f"{num(s.get('ttft_p50'))} | {num(s.get('wall_seconds_per_sample_mean'))} | "
            f"{num(s.get('output_tokens_per_second'), 1)} | {pct(s.get('error_rate'))} |"
        )
    lines += [
        "",
        "## Reading Notes",
        "",
        "- Business and general capability are separate tracks. Do not average them into one score.",
        "- Base models are useful for general capability comparison, but they are not expected to know the private tool-call JSON contract.",
        "- If Base F16 or Base Q4_K_M are absent in Ollama, create them first and rerun the same commands for a fair matrix.",
    ]
    (out_dir / "FINAL_EVALUATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_dir / "FINAL_EVALUATION_REPORT.md")


if __name__ == "__main__":
    main()
