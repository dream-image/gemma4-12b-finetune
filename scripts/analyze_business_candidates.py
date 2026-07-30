#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from eval_common import is_tool_call, parse_json, rate, safe_model_name, without_limit


DEFAULT_MODELS = [
    "gemma4-e2b-toolcall-r16:f16",
    "gemma4-e2b-toolcall-r16:q8_0",
    "gemma4-e2b-toolcall-r16:q5_k_m",
    "gemma4-e2b-toolcall-r16:q4_k_m",
    "gemma4-e2b-toolcall-r16:q4_0",
    "gemma4-e2b-toolcall-r16:q3_k_m",
]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(values: list[float], *, seed: int = 42, iterations: int = 2000) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    means: list[float] = []
    n = len(values)
    for _ in range(iterations):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * iterations)], means[int(0.975 * iterations)]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_record(row: dict[str, Any]) -> dict[str, float | None]:
    expected = (row.get("expected") or "").strip()
    prediction = (row.get("prediction") or "").strip()
    e_obj = parse_json(expected)
    p_obj = parse_json(prediction)
    expected_json = parse_json(expected) is not None
    expected_tool = is_tool_call(e_obj)
    pred_tool = is_tool_call(p_obj)
    e_args = e_obj.get("arguments") if expected_tool else {}
    p_args = p_obj.get("arguments") if pred_tool else {}
    return {
        "exact": float(expected == prediction),
        "valid_json": float(p_obj is not None) if expected_json else None,
        "json_exact": float(e_obj == p_obj) if expected_json else None,
        "ignore_limit": float(without_limit(e_obj) == without_limit(p_obj)) if expected_json and p_obj is not None else (0.0 if expected_json else None),
        "tool": float(e_obj.get("tool_name") == (p_obj.get("tool_name") if pred_tool else None)) if expected_tool else None,
        "args": float(pred_tool and e_args == p_args) if expected_tool else None,
        "category": float(pred_tool and p_args.get("category") == e_args.get("category")) if "category" in e_args else None,
        "limit": float(pred_tool and p_args.get("limit") == e_args.get("limit")) if "limit" in e_args else None,
    }


def summarize_model(run_dir: Path, model: str, iterations: int, seed: int) -> dict[str, Any]:
    path = run_dir / f"{safe_model_name(model)}.business.predictions.jsonl"
    rows = read_jsonl(path)
    scored = [score_record(row) for row in rows]
    metrics = ("exact", "valid_json", "json_exact", "ignore_limit", "tool", "args", "category", "limit")
    out: dict[str, Any] = {
        "model": model,
        "total": len(rows),
        "predictions_path": str(path),
    }
    for metric in metrics:
        values = [row[metric] for row in scored if row[metric] is not None]
        low, high = bootstrap_ci(values, seed=seed, iterations=iterations)
        out[metric] = mean(values)
        out[f"{metric}_ci_low"] = low
        out[f"{metric}_ci_high"] = high
        out[f"{metric}_n"] = len(values)

    prompt_tokens: list[float] = []
    output_tokens: list[float] = []
    total_tokens: list[float] = []
    wall_seconds: list[float] = []
    for row in rows:
        ollama = row.get("ollama") or {}
        pt = float(ollama.get("prompt_eval_count") or 0)
        ot = float(ollama.get("eval_count") or 0)
        prompt_tokens.append(pt)
        output_tokens.append(ot)
        total_tokens.append(pt + ot)
        wall_seconds.append(float(row.get("wall_seconds") or 0))
    out.update({
        "avg_input_tokens": mean(prompt_tokens),
        "avg_output_tokens": mean(output_tokens),
        "avg_total_tokens": mean(total_tokens),
        "avg_wall_seconds": mean(wall_seconds),
        "sec_per_output_token": rate(sum(wall_seconds), sum(output_tokens)),
    })
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def fmt_ci(row: dict[str, Any], metric: str) -> str:
    return f"{row[metric]:.4f} [{row[metric + '_ci_low']:.4f}, {row[metric + '_ci_high']:.4f}]"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir) if args.output_dir else run_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [summarize_model(run_dir, model, args.iterations, args.seed) for model in args.models]

    csv_path = output_dir / "business_candidate_ci_tokens.csv"
    json_path = output_dir / "business_candidate_ci_tokens.json"
    md_path = output_dir / "BUSINESS_CANDIDATE_CI_TOKENS.md"
    write_csv(csv_path, rows)
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Business Candidate CI + Token Summary",
        "",
        f"Source: `{run_dir}`",
        "",
        "| Model | Exact CI | Ignore Limit CI | Tool CI | Args CI | Category CI | Limit CI | Avg In Tok | Avg Out Tok | Sec/Sample |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {fmt_ci(row, 'exact')} | {fmt_ci(row, 'ignore_limit')} | "
            f"{fmt_ci(row, 'tool')} | {fmt_ci(row, 'args')} | {fmt_ci(row, 'category')} | "
            f"{fmt_ci(row, 'limit')} | {row['avg_input_tokens']:.1f} | {row['avg_output_tokens']:.1f} | {row['avg_wall_seconds']:.3f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "json": str(json_path), "markdown": str(md_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
