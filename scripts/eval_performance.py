#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from eval_common import *


def stop_model(model: str) -> None:
    subprocess.run(["ollama", "stop", model], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--model-files", nargs="*", default=[])
    p.add_argument("--prompt", default="请用中文简要说明模型量化的一个优点和一个风险。")
    p.add_argument("--output-dir", default="eval_results/performance")
    p.add_argument("--run-id", default=timestamp())
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--cold-runs", type=int, default=3)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--samples", type=int, default=30)
    p.add_argument("--prompt-template", choices=["auto", "gemma4", "qwen"], default="auto")
    args = p.parse_args()
    run_dir = Path(args.output_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    file_map = dict(item.split("=", 1) for item in args.model_files if "=" in item)
    rows = []
    for model in args.models:
        prompt_template = prompt_template_for_model(model, args.prompt_template)
        prompt = render_prompt([{"role": "user", "content": args.prompt}], model=model, prompt_template=prompt_template)
        stop = stop_tokens_for_template(prompt_template)
        cold_loads = []; cold_walls = []
        for _ in range(args.cold_runs):
            stop_model(model)
            body, wall, ttft = ollama_generate(args.host, model, prompt, stream=True, stop=stop)
            cold_loads.append((body.get("load_duration") or 0) / 1e9); cold_walls.append(wall)
        for _ in range(args.warmup):
            ollama_generate(args.host, model, prompt, stop=stop)
        walls=[]; ttfts=[]; eval_ns=prompt_ns=out_tok=prompt_tok=errors=0
        for i in range(args.samples):
            try:
                body, wall, ttft = ollama_generate(args.host, model, prompt, stream=True, stop=stop)
            except Exception:
                errors += 1; continue
            walls.append(wall); ttfts.append(ttft or 0)
            eval_ns += int(body.get("eval_duration") or 0); prompt_ns += int(body.get("prompt_eval_duration") or 0)
            out_tok += int(body.get("eval_count") or 0); prompt_tok += int(body.get("prompt_eval_count") or 0)
        model_file = file_map.get(model)
        size_gb = Path(model_file).stat().st_size / 1e9 if model_file and Path(model_file).exists() else 0
        rows.append({
            "model": model, "file_size_gb": round(size_gb, 3),
            "cold_load_p50": percentile(cold_loads, .5), "cold_load_max": max(cold_loads) if cold_loads else 0,
            "ttft_p50": percentile(ttfts, .5), "ttft_p95": percentile(ttfts, .95),
            "wall_seconds_per_sample_mean": rate(sum(walls), len(walls)),
            "wall_seconds_per_sample_p50": percentile(walls, .5), "wall_seconds_per_sample_p95": percentile(walls, .95),
            "output_tokens_per_second": rate(out_tok, eval_ns/1e9), "prompt_tokens_per_second": rate(prompt_tok, prompt_ns/1e9),
            "total_output_tokens": out_tok, "error_rate": rate(errors, args.samples), "timeout_rate": 0.0,
        })
        print(f"performance done {model}", flush=True)
    write_csv(run_dir / "performance_model_comparison.csv", rows)
    (run_dir / "performance_model_comparison.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
