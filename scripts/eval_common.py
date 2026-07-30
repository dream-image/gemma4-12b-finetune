#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_TOOL_SCHEMA = (
    "可用工具：get_ai_opportunity_products(category, limit), create_live_plan, "
    "schedule_assistant_task, favorite_opportunity_product, dayjs, publish_same_product。"
    "需要执行业务动作时只输出 JSON：{\"tool_name\":\"...\",\"arguments\":{...}}。"
)


def timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def safe_model_name(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def done_keys(path: Path, model: str) -> set[str]:
    keys: set[str] = set()
    if not path.exists():
        return keys
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("model") == model:
                keys.add(str(row.get("case_id") or row.get("index")))
    return keys


def prompt_template_for_model(model: str, requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    return "qwen" if "qwen" in model.lower() else "gemma4"


def render_gemma4_prompt(messages: list[dict[str, str]], system: str | None = None) -> str:
    parts: list[str] = []
    if system:
        parts.append(f"<|turn>system\n{system.strip()}<turn|>\n")
    for message in messages:
        role = "model" if message["role"] == "assistant" else message["role"]
        parts.append(f"<|turn>{role}\n{message['content'].strip()}<turn|>\n")
    return "".join(parts)


def render_qwen_prompt(messages: list[dict[str, str]], system: str | None = None) -> str:
    parts: list[str] = []
    if system:
        parts.append(f"<|im_start|>system\n{system.strip()}<|im_end|>\n")
    for message in messages:
        role = "assistant" if message["role"] == "assistant" else message["role"]
        parts.append(f"<|im_start|>{role}\n{message['content'].strip()}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def render_prompt(
    messages: list[dict[str, str]],
    *,
    model: str,
    system: str | None = None,
    prompt_template: str = "auto",
) -> str:
    template = prompt_template_for_model(model, prompt_template)
    if template == "gemma4":
        return render_gemma4_prompt(messages, system=system)
    if template == "qwen":
        return render_qwen_prompt(messages, system=system)
    raise ValueError(f"unsupported prompt template: {prompt_template}")


def stop_tokens_for_template(template: str) -> list[str]:
    if template == "qwen":
        return ["<|im_end|>", "<|endoftext|>"]
    return ["<turn|>"]


def clean_generation(text: str) -> str:
    text = (text or "").strip()
    for prefix in ("<|turn>model", "<|turn>assistant", "<|im_start|>assistant", "model\n", "assistant\n"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    for stop in ("<turn|>", "<|im_end|>", "<|endoftext|>"):
        text = text.split(stop, 1)[0].strip()
    return text


def clean_generation_for_model(text: str, model: str, prompt_template: str = "auto") -> str:
    return clean_generation(text)


def canonical_json(text: str) -> str | None:
    try:
        return json.dumps(json.loads(text), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except Exception:
        return None


def parse_json(text: str) -> Any | None:
    try:
        return json.loads(text)
    except Exception:
        return None


def is_tool_call(obj: Any) -> bool:
    return isinstance(obj, dict) and "tool_name" in obj and isinstance(obj.get("arguments"), dict)


def without_limit(obj: Any) -> Any:
    obj = json.loads(json.dumps(obj, ensure_ascii=False))
    if isinstance(obj, dict) and isinstance(obj.get("arguments"), dict):
        obj["arguments"].pop("limit", None)
    return obj


def rate(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[idx]


def ollama_generate(
    host: str,
    model: str,
    prompt: str,
    *,
    timeout: float = 240,
    temperature: float = 0,
    top_p: float = 1,
    seed: int = 42,
    num_predict: int = 256,
    num_ctx: int = 4096,
    keep_alive: str = "10m",
    stream: bool = False,
    stop: list[str] | None = None,
) -> tuple[dict[str, Any], float, float | None]:
    payload = {
        "model": model,
        "prompt": prompt,
        "raw": True,
        "stream": stream,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "num_predict": num_predict,
            "num_ctx": num_ctx,
            "stop": stop or ["<turn|>"],
        },
    }
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/generate",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.time()
    ttft = None
    if not stream:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body, time.time() - started, ttft
    final: dict[str, Any] = {"response": ""}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            if not raw.strip():
                continue
            part = json.loads(raw.decode("utf-8"))
            if ttft is None and part.get("response"):
                ttft = time.time() - started
            final["response"] = final.get("response", "") + part.get("response", "")
            final.update({k: v for k, v in part.items() if k != "response"})
    return final, time.time() - started, ttft


def mcnemar_p_value(a_correct: list[bool], b_correct: list[bool]) -> dict[str, float]:
    b01 = sum((not a) and b for a, b in zip(a_correct, b_correct))
    b10 = sum(a and (not b) for a, b in zip(a_correct, b_correct))
    n = b01 + b10
    if n == 0:
        p = 1.0
    else:
        chi2 = (abs(b01 - b10) - 1) ** 2 / n
        p = math.erfc(math.sqrt(chi2 / 2))
    return {"b01": b01, "b10": b10, "p_value_chi2_approx": p}


def bootstrap_ci(values: list[float], iterations: int = 1000, seed: int = 42) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}
    rng = random.Random(seed)
    means = []
    for _ in range(iterations):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(statistics.mean(sample))
    means.sort()
    return {"mean": statistics.mean(values), "low": means[int(0.025 * len(means))], "high": means[int(0.975 * len(means))]}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
